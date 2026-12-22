#include "jpeg_dct_exact_verifier.hpp"

#if FASTLENS_WITH_JPEG_DCT

#include "fastlens/jpeg_dct_storage.hpp"
#include "jpeg_dct_metadata.hpp"
#include "jpeg_dct_order.hpp"
#include "jpeg_dct_shard_reader.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace fastlens::jpeg {

namespace {

using BlockKey = std::tuple<uint32_t, uint32_t, uint32_t>;

struct ShardTask {
	JpegDctShardManifestEntry entry;
};

void verify_image_metadata(const JpegImageMetadata&      source,
                           const JpegImageMetadata&      stored,
                           const JpegDctDatasetMetadata& dataset,
                           const uint32_t                image_index) {
	const auto require = [&](const bool matches, const std::string& field) {
		if (!matches) {
			throw std::runtime_error("JPEG DCT metadata mismatch for image " + std::to_string(image_index) + ": " +
			                         field);
		}
	};
	require(stored.image_width == source.image_width, "image_width");
	require(stored.image_height == source.image_height, "image_height");
	require(stored.data_precision == source.data_precision, "data_precision");
	require(stored.jpeg_color_space == source.jpeg_color_space, "jpeg_color_space");
	require(static_cast<size_t>(std::count_if(stored.components.begin(),
	                                          stored.components.end(),
	                                          [](const auto& component) { return component.present; })) ==
	            source.components.size(),
	        "component count");

	// Resolve semantic components and quantization tables rather than comparing
	// shard-local dictionary IDs, component order, or dataset padding.
	for (const auto& expected : source.components) {
		const auto context           = "component " + std::to_string(expected.local_component_index) + " ";
		const auto matches_component = [&](const auto& component) {
			return component.present && component.local_component_index == expected.local_component_index;
		};
		require(std::count_if(stored.components.begin(), stored.components.end(), matches_component) == 1,
		        context + "identity");
		const auto& actual = *std::find_if(stored.components.begin(), stored.components.end(), matches_component);
		require(actual.component_id == expected.component_id, context + "component_id");
		const auto slot =
		    std::find_if(dataset.semantic_components.begin(),
		                 dataset.semantic_components.end(),
		                 [&](const auto& candidate) { return candidate.semantic_slot_id == actual.semantic_slot_id; });
		require(slot != dataset.semantic_components.end() && slot->component_id == expected.component_id,
		        context + "semantic slot");
		require(actual.width_in_blocks == expected.width_in_blocks, context + "width_in_blocks");
		require(actual.height_in_blocks == expected.height_in_blocks, context + "height_in_blocks");
		require(actual.h_samp_factor == expected.h_samp_factor, context + "h_samp_factor");
		require(actual.v_samp_factor == expected.v_samp_factor, context + "v_samp_factor");
		require(actual.quant_tbl_no == expected.quant_tbl_no, context + "quant_tbl_no");
		const auto matches_table = [&](const auto& table) {
			return table.table_id == expected.quant_tbl_no;
		};
		const auto source_table = std::find_if(source.quant_tables.begin(), source.quant_tables.end(), matches_table);
		require(std::count_if(stored.quant_tables.begin(), stored.quant_tables.end(), matches_table) == 1,
		        context + "quantization table ID");
		const auto table = std::find_if(stored.quant_tables.begin(), stored.quant_tables.end(), matches_table);
		require(table->values == source_table->values, context + "quantization values");
		const auto profile =
		    std::find_if(dataset.encoding_profiles.begin(),
		                 dataset.encoding_profiles.end(),
		                 [&](const auto& candidate) { return candidate.profile_id == actual.encoding_profile_id; });
		require(profile != dataset.encoding_profiles.end() && profile->quant_table_values == source_table->values,
		        context + "encoding profile quantization values");
	}
}

auto mismatch_order_key(const JpegDctExactMismatch& mismatch) {
	return std::tuple {mismatch.global_image_index,
	                   mismatch.semantic_slot_id,
	                   mismatch.block_y,
	                   mismatch.block_x,
	                   mismatch.coefficient,
	                   static_cast<uint8_t>(mismatch.kind)};
}

void consider_mismatch(JpegDctExactVerificationResult& result, const JpegDctExactMismatch& candidate) {
	if (!candidate.present) {
		return;
	}
	if (!result.first_mismatch.present || mismatch_order_key(candidate) < mismatch_order_key(result.first_mismatch)) {
		result.first_mismatch = candidate;
	}
}

JpegDctExactMismatch make_mismatch(const uint32_t                 image_index,
                                   const BlockKey&                key,
                                   const uint32_t                 coefficient,
                                   const int16_t                  expected,
                                   const int16_t                  actual,
                                   const JpegDctExactMismatchKind kind) {
	const auto [semantic_slot_id, block_y, block_x] = key;
	return {true, image_index, semantic_slot_id, block_y, block_x, coefficient, expected, actual, kind};
}

constexpr uint64_t kMissingPhysicalRowKey = std::numeric_limits<uint64_t>::max();
constexpr size_t   kMissingMetadataGroupIndex = std::numeric_limits<size_t>::max();

struct CachedSourceGroupMapping {
	uint64_t key                  = 0U;
	size_t   metadata_group_index = kMissingMetadataGroupIndex;
};

uint64_t pack_physical_row_key(const uint32_t image_index, const BlockKey& key) {
	const auto [semantic_slot_id, block_y, block_x] = key;
	if (semantic_slot_id > 0xFFU || block_y > 0xFFFU || block_x > 0xFFFU) {
		throw std::runtime_error("JPEG DCT exact-verifier block key exceeds packed bounds");
	}
	return (static_cast<uint64_t>(image_index) << 32U) |
	       (static_cast<uint64_t>(semantic_slot_id) << 24U) |
	       (static_cast<uint64_t>(block_y) << 12U) | static_cast<uint64_t>(block_x);
}

uint64_t pack_group_key(const uint32_t semantic_slot_id, const uint32_t block_y, const uint32_t block_x) {
	if (semantic_slot_id > 0xFFU || block_y > 0xFFFU || block_x > 0xFFFU) {
		throw std::runtime_error("JPEG DCT exact-verifier block-group key exceeds packed bounds");
	}
	return (static_cast<uint64_t>(semantic_slot_id) << 24U) |
	       (static_cast<uint64_t>(block_y) << 12U) | static_cast<uint64_t>(block_x);
}

std::pair<uint32_t, BlockKey> unpack_physical_row_key(const uint64_t packed) {
	const auto image_index = static_cast<uint32_t>(packed >> 32U);
	const auto semantic_slot_id = static_cast<uint32_t>((packed >> 24U) & 0xFFU);
	const auto block_y = static_cast<uint32_t>((packed >> 12U) & 0xFFFU);
	const auto block_x = static_cast<uint32_t>(packed & 0xFFFU);
	return {image_index, BlockKey {semantic_slot_id, block_y, block_x}};
}

JpegDctExactVerificationResult verify_image_major_shard(const std::filesystem::path&              manifest_path,
                                                        const JpegDctShardManifestEntry&          entry,
                                                        const std::vector<std::filesystem::path>& source_paths) {
	const auto                                 path     = manifest_path.parent_path() / entry.fls_file_name;
	const auto                                 metadata = detail::read_jpeg_dct_metadata_file(path);
	detail::JpegDctSelectedVectorProfileReader reader(path);
	JpegDctExactVerificationResult             result;
	for (uint32_t i = 0; i < entry.image_count; ++i) {
		const auto global = entry.first_global_image_index + i;
		if (global > std::numeric_limits<uint32_t>::max())
			throw std::runtime_error("manifest global image index exceeds the reader index type");
		const auto  source = read_jpeg_dct_file(source_paths.at(global));
		const auto& stored = metadata.images.at(i);
		verify_image_metadata(source.metadata.images.front(), stored, metadata, static_cast<uint32_t>(global));

		const auto& group = metadata.image_group_index.at(i);
		const auto  end =
            i + 1 < entry.image_count ? metadata.image_group_index[i + 1].fls_rowgroup_index : entry.rowgroup_count;
		std::array<std::vector<int16_t>, 64> columns;
		for (auto rg = group.fls_rowgroup_index; rg < end; ++rg)
			reader.AppendFullRowgroup(rg, columns);

		// Source rows use the JPEG component order. Stored rows use semantic slots.
		std::vector<size_t> offsets(source.metadata.images.front().components.size());
		size_t              rows = 0;
		for (const auto& c : stored.components) {
			if (c.present) {
				offsets.at(c.local_component_index) = rows;
				rows += static_cast<size_t>(c.width_in_blocks) * c.height_in_blocks;
			}
		}
		if (rows != group.row_count || rows != source.row_count || columns.front().size() < rows)
			throw std::runtime_error("image-major verification row count mismatch");
		++result.source_images;
		result.actual_blocks += rows;
		result.expected_blocks += source.row_count;
		for (const auto& block : source.metadata.block_group_index) {
			const auto& c   = source.metadata.images.front().components.at(block.semantic_slot_id);
			const auto  row = offsets[block.semantic_slot_id] + detail::block_order_rank(c.width_in_blocks,
                                                                                        c.height_in_blocks,
                                                                                        block.block_x,
                                                                                        block.block_y,
                                                                                        JpegDctSpatialOrder::kTiledZ32);
			for (uint32_t frequency = 0; frequency < columns.size(); ++frequency) {
				const auto expected = source.columns[frequency][block.row_start];
				const auto actual   = columns[frequency][row];
				if (expected == actual)
					continue;
				++result.coefficient_mismatches;
				result.max_abs_difference = std::max(result.max_abs_difference, std::abs(expected - actual));
				consider_mismatch(result,
				                  make_mismatch(static_cast<uint32_t>(global),
				                                {block.semantic_slot_id, block.block_y, block.block_x},
				                                frequency,
				                                expected,
				                                actual,
				                                JpegDctExactMismatchKind::kCoefficient));
			}
		}
	}
	return result;
}

JpegDctExactVerificationResult verify_spatial_major_shard(
    const std::filesystem::path&              manifest_path,
    const JpegDctShardManifestEntry&          entry,
    const std::vector<std::filesystem::path>& source_paths) {
	if (entry.physical_row_count > std::numeric_limits<size_t>::max()) {
		throw std::runtime_error("spatial-major verification shard exceeds addressable memory");
	}
	std::vector<JpegDctCoefficientRow> expected_rows(static_cast<size_t>(entry.physical_row_count));
	std::vector<uint64_t> physical_row_keys(static_cast<size_t>(entry.physical_row_count), kMissingPhysicalRowKey);
	const auto metadata_path = manifest_path.parent_path() / entry.metadata_file_name;
	const auto metadata = detail::read_jpeg_dct_metadata_file(metadata_path);
	if (metadata.row_ordering != JpegDctRowOrdering::kDatasetComponentMajorBlockMajorImageMinor) {
		throw std::runtime_error("spatial-major exact verifier received non-spatial shard metadata");
	}
	std::unordered_map<uint64_t, size_t> group_lookup;
	group_lookup.reserve(metadata.block_group_index.size());
	for (size_t group_index = 0U; group_index < metadata.block_group_index.size(); ++group_index) {
		const auto& group = metadata.block_group_index[group_index];
		const auto key = pack_group_key(group.semantic_slot_id, group.block_y, group.block_x);
		if (!group_lookup.emplace(key, group_index).second) {
			throw std::runtime_error("spatial-major verification metadata contains a duplicate block group");
		}
	}
	std::vector<uint32_t> group_ranks(metadata.block_group_index.size(), 0U);
	std::vector<CachedSourceGroupMapping> cached_source_mapping;
	JpegDctExactVerificationResult result;

	for (uint32_t local_image = 0U; local_image < entry.image_count; ++local_image) {
		const auto global_image_u64 = entry.first_global_image_index + local_image;
		if (global_image_u64 > std::numeric_limits<uint32_t>::max()) {
			throw std::runtime_error("manifest global image index exceeds the reader index type");
		}
		const auto global_image = static_cast<uint32_t>(global_image_u64);
		const auto source_table = read_jpeg_dct_file(source_paths.at(static_cast<size_t>(global_image)));
		verify_image_metadata(
		    source_table.metadata.images.front(), metadata.images.at(local_image), metadata, global_image);
		if (std::any_of(source_table.columns.begin(), source_table.columns.end(), [&](const auto& column) {
			    return column.size() < source_table.row_count;
		    })) {
			throw std::runtime_error("source JPEG coefficient column is shorter than its row count");
		}
		++result.source_images;
		if (source_table.row_count > std::numeric_limits<uint64_t>::max() - result.expected_blocks) {
			throw std::runtime_error("spatial-major verification expected-block count overflow");
		}
		result.expected_blocks += source_table.row_count;

		const auto& source_groups = source_table.metadata.block_group_index;
		bool        mapping_matches = cached_source_mapping.size() == source_groups.size();
		if (mapping_matches) {
			for (size_t source_group_index = 0U; source_group_index < source_groups.size(); ++source_group_index) {
				const auto& source_group = source_groups[source_group_index];
				if (cached_source_mapping[source_group_index].key !=
				    pack_group_key(source_group.semantic_slot_id, source_group.block_y, source_group.block_x)) {
					mapping_matches = false;
					break;
				}
			}
		}
		if (!mapping_matches) {
			cached_source_mapping.clear();
			cached_source_mapping.reserve(source_groups.size());
			for (const auto& source_group : source_groups) {
				const auto key =
				    pack_group_key(source_group.semantic_slot_id, source_group.block_y, source_group.block_x);
				const auto found = group_lookup.find(key);
				cached_source_mapping.push_back(
				    {key, found == group_lookup.end() ? kMissingMetadataGroupIndex : found->second});
			}
		}

		for (size_t source_group_index = 0U; source_group_index < source_groups.size(); ++source_group_index) {
			const auto& source_group = source_groups[source_group_index];
			const BlockKey key {source_group.semantic_slot_id, source_group.block_y, source_group.block_x};
			const auto metadata_group_index = cached_source_mapping[source_group_index].metadata_group_index;
			for (uint32_t row_offset = 0U; row_offset < source_group.row_count; ++row_offset) {
				const auto source_row_u64 = source_group.row_start + row_offset;
				if (source_row_u64 >= source_table.row_count) {
					throw std::runtime_error("source JPEG block-group row is outside the coefficient table");
				}
				if (metadata_group_index == kMissingMetadataGroupIndex) {
					++result.missing_blocks;
					consider_mismatch(
					    result, make_mismatch(global_image, key, 0U, 0, 0, JpegDctExactMismatchKind::kMissingBlock));
					continue;
				}
				const auto& group = metadata.block_group_index[metadata_group_index];
				const auto rank = group_ranks[metadata_group_index]++;
				if (rank >= group.row_count) {
					++result.missing_blocks;
					consider_mismatch(
					    result, make_mismatch(global_image, key, 0U, 0, 0, JpegDctExactMismatchKind::kMissingBlock));
					continue;
				}
				const auto physical_row_u64 = group.row_start + rank;
				if (physical_row_u64 >= entry.physical_row_count) {
					throw std::runtime_error("spatial-major verification row reference is outside its shard");
				}
				const auto row = static_cast<size_t>(physical_row_u64);
				if (physical_row_keys[row] != kMissingPhysicalRowKey) {
					throw std::runtime_error("spatial-major verification found duplicate physical row ownership");
				}
				for (size_t coefficient = 0U; coefficient < expected_rows[row].size(); ++coefficient) {
					expected_rows[row][coefficient] =
					    source_table.columns[coefficient][static_cast<size_t>(source_row_u64)];
				}
				physical_row_keys[row] = pack_physical_row_key(global_image, key);
			}
		}
	}
	for (size_t group_index = 0U; group_index < metadata.block_group_index.size(); ++group_index) {
		const auto expected_rows_in_group = metadata.block_group_index[group_index].row_count;
		if (group_ranks[group_index] < expected_rows_in_group) {
			result.extra_blocks += expected_rows_in_group - group_ranks[group_index];
		}
	}
	result.actual_blocks = entry.real_row_count;
	if (result.extra_blocks != 0U) {
		consider_mismatch(result,
		                  make_mismatch(static_cast<uint32_t>(entry.first_global_image_index),
		                                BlockKey {0U, 0U, 0U},
		                                0U,
		                                0,
		                                0,
		                                JpegDctExactMismatchKind::kExtraBlock));
	}

	const auto fls_path = manifest_path.parent_path() / entry.fls_file_name;
	detail::JpegDctSelectedVectorProfileReader physical_reader(fls_path);
	std::vector<std::vector<size_t>> rowgroup_groups(entry.rowgroup_count);
	for (size_t group_index = 0U; group_index < metadata.block_group_index.size(); ++group_index) {
		const auto rowgroup_index = metadata.block_group_index[group_index].fls_rowgroup_index;
		if (rowgroup_index >= entry.rowgroup_count) {
			throw std::runtime_error("spatial-major verification block group references an invalid rowgroup");
		}
		rowgroup_groups[rowgroup_index].push_back(group_index);
	}
	for (uint32_t rowgroup = 0U; rowgroup < entry.rowgroup_count; ++rowgroup) {
		std::array<std::vector<int16_t>, 64> actual_columns;
		physical_reader.AppendFullRowgroup(rowgroup, actual_columns);
		const auto materialized_rows = actual_columns.front().size();
		for (const auto& column : actual_columns) {
			if (column.size() != materialized_rows) {
				throw std::runtime_error("spatial-major verification materialized inconsistent coefficient columns");
			}
		}
		for (const auto group_index : rowgroup_groups[rowgroup]) {
			const auto& group = metadata.block_group_index[group_index];
			if (group.row_start > entry.physical_row_count ||
			    group.row_count > entry.physical_row_count - group.row_start) {
				throw std::runtime_error("spatial-major verification block group exceeds physical shard rows");
			}
			if (group.row_start_in_rowgroup > materialized_rows ||
			    group.row_count > materialized_rows - group.row_start_in_rowgroup) {
				throw std::runtime_error("spatial-major verification block group exceeds its materialized rowgroup");
			}
			for (uint32_t row_offset = 0U; row_offset < group.row_count; ++row_offset) {
				const auto physical_row = static_cast<size_t>(group.row_start + row_offset);
				const auto actual_row = static_cast<size_t>(group.row_start_in_rowgroup) + row_offset;
				const auto packed_key = physical_row_keys[physical_row];
				if (packed_key == kMissingPhysicalRowKey) {
					continue;
				}
				const auto [image_index, key] = unpack_physical_row_key(packed_key);
				for (size_t coefficient = 0U; coefficient < actual_columns.size(); ++coefficient) {
					const auto expected = expected_rows[physical_row][coefficient];
					const auto actual = actual_columns[coefficient][actual_row];
					if (expected == actual) {
						continue;
					}
					++result.coefficient_mismatches;
					result.max_abs_difference = std::max(
					    result.max_abs_difference, std::abs(static_cast<int>(expected) - static_cast<int>(actual)));
					consider_mismatch(result,
					                  make_mismatch(image_index,
					                                key,
					                                static_cast<uint32_t>(coefficient),
					                                expected,
					                                actual,
					                                JpegDctExactMismatchKind::kCoefficient));
				}
			}
		}
	}
	return result;
}

void merge_result(JpegDctExactVerificationResult& total, const JpegDctExactVerificationResult& local) {
	total.source_images += local.source_images;
	total.expected_blocks += local.expected_blocks;
	total.actual_blocks += local.actual_blocks;
	total.missing_blocks += local.missing_blocks;
	total.extra_blocks += local.extra_blocks;
	total.coefficient_mismatches += local.coefficient_mismatches;
	total.max_abs_difference = std::max(total.max_abs_difference, local.max_abs_difference);
	consider_mismatch(total, local.first_mismatch);
}

std::vector<ShardTask> make_shard_tasks(const JpegDctShardManifest& manifest) {
	std::vector<ShardTask> tasks;
	tasks.reserve(manifest.shards.size());
	for (const auto& entry : manifest.shards) {
		if (entry.first_global_image_index > manifest.image_count ||
		    entry.image_count > manifest.image_count - entry.first_global_image_index) {
			throw std::runtime_error("manifest shard image range is outside the manifest image count");
		}
		tasks.push_back({entry});
	}

	std::sort(tasks.begin(), tasks.end(), [](const ShardTask& left, const ShardTask& right) {
		return std::tie(left.entry.first_global_image_index, left.entry.shard_id) <
		       std::tie(right.entry.first_global_image_index, right.entry.shard_id);
	});
	uint64_t expected_first_image = 0U;
	for (const auto& task : tasks) {
		if (task.entry.first_global_image_index != expected_first_image) {
			throw std::runtime_error("manifest shard image ranges contain a gap or overlap");
		}
		expected_first_image += task.entry.image_count;
	}
	if (expected_first_image != manifest.image_count) {
		throw std::runtime_error("manifest shard image ranges do not cover the manifest image count");
	}

	std::sort(tasks.begin(), tasks.end(), [](const ShardTask& left, const ShardTask& right) {
		return left.entry.shard_id < right.entry.shard_id;
	});
	for (size_t idx = 1U; idx < tasks.size(); ++idx) {
		if (tasks[idx - 1U].entry.shard_id == tasks[idx].entry.shard_id) {
			throw std::runtime_error("manifest contains duplicate shard ids");
		}
	}
	return tasks;
}

} // namespace

JpegDctExactVerificationResult verify_jpeg_dct_manifest_exact(const std::filesystem::path&              manifest_path,
                                                              const std::vector<std::filesystem::path>& source_paths,
                                                              const size_t verify_workers) {
	if (verify_workers == 0U || verify_workers > kMaxJpegDctExactVerificationWorkers) {
		throw std::invalid_argument("verify_workers must be in [1, 32]");
	}

	const auto manifest = detail::read_jpeg_dct_shard_manifest_file(manifest_path);
	if (source_paths.size() != manifest.image_count) {
		throw std::runtime_error("source JPEG count does not match the manifest image count");
	}
	const auto tasks = make_shard_tasks(manifest);
	if (tasks.empty()) {
		return {};
	}

	const auto                                  worker_count = std::min(verify_workers, tasks.size());
	std::vector<JpegDctExactVerificationResult> shard_results(tasks.size());
	std::atomic<size_t>                         next_task {0U};
	std::atomic<bool>                           cancelled {false};
	std::mutex                                  exception_mutex;
	std::exception_ptr                          first_exception;

	const auto worker = [&]() {
		try {
			while (!cancelled.load(std::memory_order_relaxed)) {
				const auto task_index = next_task.fetch_add(1U, std::memory_order_relaxed);
				if (task_index >= tasks.size()) {
					return;
				}
				const auto&                    entry = tasks[task_index].entry;
				auto                           shard_result = manifest.is_image_major()
				                                                  ? verify_image_major_shard(manifest_path, entry, source_paths)
				                                                  : verify_spatial_major_shard(manifest_path, entry, source_paths);
				shard_results[task_index] = std::move(shard_result);
			}
		} catch (...) {
			{
				std::lock_guard<std::mutex> lock(exception_mutex);
				if (!first_exception) {
					first_exception = std::current_exception();
				}
			}
			cancelled.store(true, std::memory_order_relaxed);
		}
	};

	std::vector<std::thread> workers;
	workers.reserve(worker_count);
	try {
		for (size_t worker_index = 0U; worker_index < worker_count; ++worker_index) {
			workers.emplace_back(worker);
		}
	} catch (...) {
		cancelled.store(true, std::memory_order_relaxed);
		for (auto& thread : workers) {
			if (thread.joinable()) {
				thread.join();
			}
		}
		throw;
	}
	for (auto& thread : workers) {
		thread.join();
	}
	if (first_exception) {
		std::rethrow_exception(first_exception);
	}

	JpegDctExactVerificationResult result;
	for (const auto& shard_result : shard_results) {
		merge_result(result, shard_result);
	}
	return result;
}

} // namespace fastlens::jpeg

#endif // FASTLENS_WITH_JPEG_DCT
