#include "core/sha256.hpp"
#include "fastlens/jpeg_dct_storage.hpp"
#include "fls/cfg/cfg.hpp"
#include "fls/connection.hpp"
#include "fls/table/memory_table.hpp"
#include "format/compact_descriptor_v3.hpp"
#include "format/read_columns.hpp"
#include "format/write_fls.hpp"
#include "jpeg/jpeg_dct_container.hpp"
#include "jpeg/jpeg_dct_decode.hpp"
#include "jpeg/jpeg_dct_expression_validation.hpp"
#include "jpeg/jpeg_dct_order.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <iomanip>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fastlens::jpeg {

namespace {

using detail::ComponentSlot;
using detail::DecodedImage;
using detail::find_component_for_slot;

std::string dct_column_name(const size_t col) {
	std::ostringstream out;
	out << "dct_zz_" << std::setw(2) << std::setfill('0') << col;
	return out.str();
}

class StagedFileCleanup {
public:
	explicit StagedFileCleanup(std::vector<std::filesystem::path> paths)
	    : paths_(std::move(paths)) {
	}

	~StagedFileCleanup() {
		if (!active_) {
			return;
		}
		for (const auto& path : paths_) {
			std::error_code ignored;
			std::filesystem::remove(path, ignored);
		}
	}

	void release() noexcept {
		active_ = false;
	}

private:
	std::vector<std::filesystem::path> paths_;
	bool                               active_ = true;
};

struct DatasetGenerationPaths {
	std::string           name;
	std::filesystem::path staged_dir;
	std::filesystem::path final_dir;
};

class DatasetGenerationCleanup {
public:
	explicit DatasetGenerationCleanup(DatasetGenerationPaths paths)
	    : paths_(std::move(paths)) {
	}

	~DatasetGenerationCleanup() {
		if (!active_) {
			return;
		}
		std::error_code ignored;
		std::filesystem::remove_all(paths_.staged_dir, ignored);
		if (published_) {
			ignored.clear();
			std::filesystem::remove_all(paths_.final_dir, ignored);
		}
	}

	void mark_published() noexcept {
		published_ = true;
	}

	void release() noexcept {
		active_ = false;
	}

private:
	DatasetGenerationPaths paths_;
	bool                   active_    = true;
	bool                   published_ = false;
};

DatasetGenerationPaths create_dataset_generation(const std::filesystem::path& output_dir) {
	DatasetGenerationPaths paths {"partitions", output_dir / ".partitions.tmp", output_dir / "partitions"};
	if (std::filesystem::exists(paths.final_dir) || std::filesystem::exists(output_dir / "manifest.bin"))
		throw std::runtime_error("release v1 writer requires a new dataset destination");
	if (!std::filesystem::create_directory(paths.staged_dir))
		throw std::runtime_error("partition staging directory already exists");
	return paths;
}

void replace_with_staged_file(const std::filesystem::path& staged_path, const std::filesystem::path& final_path) {
	std::error_code error;
	std::filesystem::rename(staged_path, final_path, error);
	if (error) {
		throw std::runtime_error("failed to commit staged JPEG DCT file '" + staged_path.string() + "' as '" +
		                         final_path.string() + "': " + error.message());
	}
}

void publish_staged_generation(const DatasetGenerationPaths& paths) {
	std::error_code error;
	std::filesystem::rename(paths.staged_dir, paths.final_dir, error);
	if (error) {
		throw std::runtime_error("failed to publish staged JPEG DCT generation '" + paths.staged_dir.string() +
		                         "' as '" + paths.final_dir.string() + "': " + error.message());
	}
}

std::vector<uint64_t> make_block_group_aligned_rowgroups(JpegDctDatasetMetadata& metadata,
                                                         const size_t            row_count,
                                                         const uint32_t          rowgroup_vectors) {
	if (rowgroup_vectors == 0) {
		throw std::runtime_error("JPEG DCT shard rowgroup_vectors must be greater than zero");
	}
	const uint64_t        target_rows = static_cast<uint64_t>(rowgroup_vectors) * fastlanes::CFG::VEC_SZ;
	std::vector<uint64_t> rowgroups;
	uint64_t              current_rowgroup_rows = 0;

	for (auto& group : metadata.block_group_index) {
		if (group.row_count == 0) {
			continue;
		}
		if (current_rowgroup_rows != 0 && current_rowgroup_rows + group.row_count > target_rows) {
			rowgroups.push_back(current_rowgroup_rows);
			current_rowgroup_rows = 0;
		}
		group.fls_rowgroup_index    = static_cast<uint32_t>(rowgroups.size());
		group.row_start_in_rowgroup = static_cast<uint32_t>(current_rowgroup_rows);
		current_rowgroup_rows += group.row_count;
	}
	if (current_rowgroup_rows != 0) {
		rowgroups.push_back(current_rowgroup_rows);
	}

	uint64_t sum = 0;
	for (const auto n_tuples : rowgroups) {
		sum += n_tuples;
	}
	if (sum != row_count) {
		std::ostringstream msg;
		msg << "JPEG DCT rowgroup layout covers " << sum << " rows; expected " << row_count;
		throw std::runtime_error(msg.str());
	}
	return rowgroups;
}

fastlens::format::CompactV3BuildOptions make_image_vector_rowgroups(JpegDctTable& table) {
	fastlens::format::CompactV3BuildOptions options;
	options.vector_size   = fastlanes::CFG::VEC_SZ;
	options.spatial_order = static_cast<uint32_t>(JpegDctSpatialOrder::kTiledZ32);
	options.images.reserve(table.metadata.images.size());
	for (size_t i = 0; i < table.metadata.images.size(); ++i) {
		auto& group              = table.metadata.image_group_index[i];
		group.fls_rowgroup_index = static_cast<uint32_t>(table.rowgroup_n_tuples.size());
		for (uint32_t left = group.row_count; left != 0;) {
			const auto rows = std::min(left, options.vector_size);
			table.rowgroup_n_tuples.push_back(rows);
			left -= rows;
		}
		auto& image              = options.images.emplace_back();
		image.first_rowgroup     = group.fls_rowgroup_index;
		image.rowgroup_count     = static_cast<uint32_t>(table.rowgroup_n_tuples.size() - image.first_rowgroup);
		image.first_physical_row = group.row_start;
		image.real_row_count     = group.row_count;
		uint32_t offset          = 0;
		for (const auto& c : table.metadata.images[i].components) {
			if (!c.present)
				continue;
			image.components.push_back({c.semantic_slot_id,
			                            c.width_in_blocks,
			                            c.height_in_blocks,
			                            c.padded_width_in_blocks,
			                            c.padded_height_in_blocks,
			                            offset,
			                            static_cast<uint32_t>(c.local_component_index)});
			offset += c.width_in_blocks * c.height_in_blocks;
		}
	}
	return options;
}

uint64_t decoded_image_vector_count(const DecodedImage& image) {
	uint64_t image_rows = 0U;
	for (const auto& component : image.components) {
		const auto component_rows =
		    static_cast<uint64_t>(component.metadata.width_in_blocks) * component.metadata.height_in_blocks;
		if (component_rows > std::numeric_limits<uint64_t>::max() - image_rows) {
			throw std::runtime_error("JPEG DCT image-major row count overflow");
		}
		image_rows += component_rows;
	}
	return (image_rows + fastlanes::CFG::VEC_SZ - 1U) / fastlanes::CFG::VEC_SZ;
}

struct ShardSizingContext {
	std::vector<std::vector<detail::MortonBlockCoord>> block_orders; // [slot]
	std::vector<std::vector<uint32_t>>                 slot_width;   // [slot][image] (0 when component absent)
	std::vector<std::vector<uint32_t>>                 slot_height;  // [slot][image] (0 when component absent)
	std::vector<uint32_t>                              max_width;    // [slot]
	std::vector<uint32_t>                              max_height;   // [slot]
	uint64_t                                           target_rows = 0;
};

ShardSizingContext build_shard_sizing_context(const std::vector<DecodedImage>&  layout_images,
                                              const std::vector<ComponentSlot>& global_slots,
                                              const JpegDctReaderOptions&       options,
                                              const uint32_t                    rowgroup_vectors) {
	ShardSizingContext ctx;
	ctx.target_rows      = static_cast<uint64_t>(rowgroup_vectors) * fastlanes::CFG::VEC_SZ;
	const size_t n_slots = global_slots.size();
	ctx.block_orders.resize(n_slots);
	ctx.slot_width.assign(n_slots, std::vector<uint32_t>(layout_images.size(), 0));
	ctx.slot_height.assign(n_slots, std::vector<uint32_t>(layout_images.size(), 0));
	ctx.max_width.resize(n_slots);
	ctx.max_height.resize(n_slots);
	for (size_t slot_idx = 0; slot_idx < n_slots; ++slot_idx) {
		const auto& slot           = global_slots[slot_idx];
		ctx.max_width[slot_idx]    = slot.max_width_in_blocks;
		ctx.max_height[slot_idx]   = slot.max_height_in_blocks;
		ctx.block_orders[slot_idx] = detail::make_block_order(
		    slot.max_width_in_blocks, slot.max_height_in_blocks, options.use_z_curve_block_order);
		for (size_t image_idx = 0; image_idx < layout_images.size(); ++image_idx) {
			const auto* component = find_component_for_slot(layout_images[image_idx], slot);
			if (component != nullptr) {
				ctx.slot_width[slot_idx][image_idx]  = component->metadata.width_in_blocks;
				ctx.slot_height[slot_idx][image_idx] = component->metadata.height_in_blocks;
			}
		}
	}
	return ctx;
}

// Mirrors the greedy packing in make_block_group_aligned_rowgroups. For each slot the per-block-group row count is the
// number of images in [first_image, first_image + image_count) whose component reaches that block. We obtain those
// counts in O(1) via a 2D suffix histogram over (width_in_blocks, height_in_blocks): group_row_count(x, y) is the
// number of images with width > x and height > y. `scratch` is reused across probes to avoid per-call allocation.
size_t estimate_shard_rowgroup_count(const ShardSizingContext& ctx,
                                     const size_t              first_image,
                                     const size_t              image_count,
                                     std::vector<uint64_t>&    scratch) {
	const uint64_t target_rows           = ctx.target_rows;
	size_t         rowgroup_count        = 0;
	uint64_t       current_rowgroup_rows = 0;

	const auto pack_group = [&](const uint64_t group_row_count) {
		if (group_row_count == 0) {
			return;
		}
		if (current_rowgroup_rows != 0 && current_rowgroup_rows + group_row_count > target_rows) {
			++rowgroup_count;
			current_rowgroup_rows = 0;
		}
		current_rowgroup_rows += group_row_count;
	};

	for (size_t slot_idx = 0; slot_idx < ctx.block_orders.size(); ++slot_idx) {
		const uint32_t max_w  = ctx.max_width[slot_idx];
		const uint32_t max_h  = ctx.max_height[slot_idx];
		const size_t   stride = static_cast<size_t>(max_h) + 2;
		scratch.assign((static_cast<size_t>(max_w) + 2) * stride, 0);
		const auto& widths  = ctx.slot_width[slot_idx];
		const auto& heights = ctx.slot_height[slot_idx];
		for (size_t image_idx = first_image; image_idx < first_image + image_count; ++image_idx) {
			const uint32_t w = widths[image_idx];
			const uint32_t h = heights[image_idx];
			if (w == 0 || h == 0) {
				continue;
			}
			const size_t cw = w > max_w ? max_w : w;
			const size_t ch = h > max_h ? max_h : h;
			++scratch[cw * stride + ch];
		}
		// Suffix sum so that scratch[x][y] becomes the number of images with width >= x and height >= y.
		for (size_t x = static_cast<size_t>(max_w) + 1; x-- > 0;) {
			for (size_t y = static_cast<size_t>(max_h) + 1; y-- > 0;) {
				scratch[x * stride + y] +=
				    scratch[(x + 1) * stride + y] + scratch[x * stride + (y + 1)] - scratch[(x + 1) * stride + (y + 1)];
			}
		}
		for (const auto& block_coord : ctx.block_orders[slot_idx]) {
			// group_row_count(x, y) = images with width > x and height > y = suffix at (x + 1, y + 1).
			pack_group(scratch[(static_cast<size_t>(block_coord.x) + 1) * stride + (block_coord.y + 1)]);
		}
	}
	if (current_rowgroup_rows != 0) {
		++rowgroup_count;
	}
	return rowgroup_count;
}

size_t choose_shard_image_count(const ShardSizingContext&  ctx,
                                const size_t               first_image,
                                const size_t               max_image_count,
                                const JpegDctShardOptions& shard_options,
                                std::vector<uint64_t>&     scratch) {
	if (estimate_shard_rowgroup_count(ctx, first_image, max_image_count, scratch) <=
	    shard_options.rowgroups_per_shard) {
		return max_image_count;
	}

	size_t lo = 1;
	size_t hi = max_image_count;
	while (lo < hi) {
		const auto mid = lo + (hi - lo + 1) / 2;
		if (estimate_shard_rowgroup_count(ctx, first_image, mid, scratch) <= shard_options.rowgroups_per_shard) {
			lo = mid;
		} else {
			hi = mid - 1;
		}
	}

	if (estimate_shard_rowgroup_count(ctx, first_image, lo, scratch) > shard_options.rowgroups_per_shard) {
		std::ostringstream msg;
		msg << "JPEG DCT single-image shard at global image index " << first_image << " requires more than "
		    << shard_options.rowgroups_per_shard << " rowgroups; increase --rowgroups-per-shard or --rowgroup-vectors";
		throw std::runtime_error(msg.str());
	}
	return lo;
}

void write_jpeg_dct_fls_data(const JpegDctTable&             table,
                             const std::filesystem::path&    fls_output_path,
                             fastlanes::n_t                  vectors       = fastlanes::CFG::N_VEC_PER_RG,
                             std::span<const fastlanes::n_t> groups        = {},
                             const bool                      inline_footer = false,
                             fastlanes::n_t                  worker_count  = 1) {
	std::array<fastlanes::MemoryColumn, 64> columns;
	for (size_t col = 0; col < columns.size(); ++col) {
		columns[col].name = dct_column_name(col);
		columns[col].data = std::span<const int16_t>(table.columns[col].data(), table.columns[col].size());
	}

	fastlanes::Connection connection;
	fastlens::format::read_columns(connection, columns, vectors, groups);
	if (inline_footer) {
		connection.inline_footer();
	}
	fastlens::format::write_fls(connection, fls_output_path, worker_count);
}

std::string shard_file_name(const uint32_t shard_id, const std::string_view suffix) {
	std::ostringstream out;
	out << std::setw(6) << std::setfill('0') << shard_id << suffix;
	return out.str();
}

JpegDctShardOptions effective_shard_options(JpegDctShardOptions options) {
	constexpr size_t   kBalancedShardImages       = 8192;
	constexpr uint32_t kBalancedRowgroupVectors   = 128;
	constexpr uint32_t kBalancedRowgroupsPerShard = 256;
	size_t             preset_shard_images        = kBalancedShardImages;
	uint32_t           preset_rowgroup_vectors    = kBalancedRowgroupVectors;
	uint32_t           preset_rowgroups_per_shard = kBalancedRowgroupsPerShard;

	switch (options.preset) {
	case JpegDctShardPreset::kCropLatency:
		preset_shard_images     = 4096;
		preset_rowgroup_vectors = 64;
		break;
	case JpegDctShardPreset::kBalanced:
		break;
	case JpegDctShardPreset::kThroughput:
		preset_rowgroup_vectors = 256;
		break;
	}

	if (!options.shard_images_specified && options.shard_images == kBalancedShardImages) {
		options.shard_images = preset_shard_images;
	}
	if (!options.rowgroup_vectors_specified && options.rowgroup_vectors == kBalancedRowgroupVectors) {
		options.rowgroup_vectors = preset_rowgroup_vectors;
	}
	if (!options.rowgroups_per_shard_specified && options.rowgroups_per_shard == kBalancedRowgroupsPerShard) {
		options.rowgroups_per_shard = preset_rowgroups_per_shard;
	}
	if (options.physical_layout == JpegDctPhysicalLayout::kImageMajor) {
		if (options.rowgroup_vectors_specified && options.rowgroup_vectors != 1)
			throw std::invalid_argument("image-major requires one vector per rowgroup");
		options.rowgroup_vectors = 1;
		if (!options.rowgroups_per_shard_specified && options.rowgroups_per_shard == kBalancedRowgroupsPerShard)
			options.rowgroups_per_shard = 8192;
	}

	const bool shared_threads_selected = options.threads_specified || options.threads != 1U;
	const bool layout_threads_selected = options.layout_threads_specified || options.layout_threads != 1U;
	const bool decode_threads_selected =
	    options.shard_decode_threads_specified || options.shard_decode_threads != 1U;
	if (shared_threads_selected) {
		if (layout_threads_selected && options.layout_threads != options.threads) {
			throw std::invalid_argument("threads conflict with layout_threads");
		}
		if (decode_threads_selected && options.shard_decode_threads != options.threads) {
			throw std::invalid_argument("threads conflict with shard_decode_threads");
		}
		options.layout_threads       = options.threads;
		options.shard_decode_threads = options.threads;
	}
	return options;
}

} // namespace
JpegDctShardManifest compress_jpeg_dct_dataset_to_sharded_fls(const std::vector<std::filesystem::path>& jpeg_paths,
                                                              const std::filesystem::path&              output_dir,
                                                              const JpegDctReaderOptions&               options,
                                                              const JpegDctShardOptions&                shard_options,
                                                              const JpegDctMetadataWriterOptions& metadata_options) {
	auto effective_options = effective_shard_options(shard_options);
	if (jpeg_paths.empty()) {
		throw std::runtime_error("JPEG DCT sharded dataset requires at least one image");
	}
	if (effective_options.shard_images == 0) {
		throw std::runtime_error("JPEG DCT shard_images must be greater than zero");
	}
	if (effective_options.rowgroup_vectors == 0) {
		throw std::runtime_error("JPEG DCT rowgroup_vectors must be greater than zero");
	}
	if (effective_options.rowgroups_per_shard == 0) {
		throw std::runtime_error("JPEG DCT rowgroups_per_shard must be greater than zero");
	}
	if (effective_options.layout_threads == 0) {
		throw std::runtime_error("JPEG DCT layout threads must be greater than zero");
	}
	if (effective_options.shard_decode_threads == 0) {
		throw std::runtime_error("JPEG DCT shard decode threads must be greater than zero");
	}
	if (effective_options.shard_workers == 0) {
		throw std::runtime_error("JPEG DCT shard workers must be greater than zero");
	}
	if (effective_options.encoding_workers_per_shard == 0) {
		throw std::runtime_error("JPEG DCT encoding workers per shard must be greater than zero");
	}
	constexpr size_t kMaxConcurrentPipelineThreads = 256U;
	const auto per_shard_threads =
	    std::max(effective_options.shard_decode_threads, effective_options.encoding_workers_per_shard);
	if (effective_options.layout_threads > kMaxConcurrentPipelineThreads ||
	    effective_options.shard_workers > kMaxConcurrentPipelineThreads / per_shard_threads) {
		throw std::runtime_error("JPEG DCT configured pipeline parallelism exceeds the 256-thread safety bound");
	}

	std::filesystem::create_directories(output_dir);

	auto read_options = options;
	if (metadata_options.profile == JpegMetadataProfile::kPreserveOriginalMarkers) {
		read_options.capture_metadata_markers = true;
	}
	auto global_layout_images =
	    detail::decode_jpeg_layouts_parallel(jpeg_paths, read_options, effective_options.layout_threads);
	detail::validate_supported_layout_options(read_options);
	detail::validate_decoded_dataset(global_layout_images);
	const auto global_slots = detail::normalize_component_slots(global_layout_images);
	JpegDctShardManifest manifest;
	const bool           image_major = effective_options.physical_layout == JpegDctPhysicalLayout::kImageMajor;
	manifest.physical_layout         = image_major ? kImageMajorLayout : kBlockMajorLayout;
	manifest.rowgroup_vectors    = effective_options.rowgroup_vectors;
	manifest.rowgroups_per_shard = effective_options.rowgroups_per_shard;
	manifest.image_count         = jpeg_paths.size();
	fastlens::detail::Sha256 source_order;
	for (const auto& path : jpeg_paths) {
		source_order.update(std::filesystem::weakly_canonical(path).string());
		source_order.update("\n");
	}
	manifest.source_order_sha256 = source_order.finish();

	struct ShardWorkItem {
		size_t first_image = 0;
		size_t image_count = 0;
	};
	std::vector<ShardWorkItem>        shard_work_items;
	std::optional<ShardSizingContext> sizing_ctx;
	if (!image_major) {
		sizing_ctx.emplace(build_shard_sizing_context(
		    global_layout_images, global_slots, read_options, effective_options.rowgroup_vectors));
	}
	std::vector<uint64_t> sizing_scratch;
	for (size_t first_image = 0; first_image < jpeg_paths.size();) {
		const auto max_shard_image_count = std::min(effective_options.shard_images, jpeg_paths.size() - first_image);
		size_t     shard_image_count     = 0;
		if (image_major) {
			uint64_t shard_rowgroups = 0U;
			while (shard_image_count < max_shard_image_count) {
				const auto image_vectors =
				    decoded_image_vector_count(global_layout_images[first_image + shard_image_count]);
				if (image_vectors == 0U || image_vectors > effective_options.rowgroups_per_shard) {
					throw std::runtime_error(
					    "JPEG DCT image requires more vector rowgroups than --rowgroups-per-shard permits");
				}
				if (shard_rowgroups + image_vectors > effective_options.rowgroups_per_shard) {
					break;
				}
				shard_rowgroups += image_vectors;
				++shard_image_count;
			}
		} else {
			shard_image_count = choose_shard_image_count(
			    *sizing_ctx, first_image, max_shard_image_count, effective_options, sizing_scratch);
		}
		if (shard_image_count == 0) {
			throw std::runtime_error("JPEG DCT shard sizing produced an empty shard");
		}
		shard_work_items.push_back(ShardWorkItem {first_image, shard_image_count});
		first_image += shard_image_count;
	}

	struct ShardOutputPaths {
		std::string           fls_name;
		std::string           metadata_name;
		std::filesystem::path fls_staged;
		std::filesystem::path metadata_staged;
	};
	const auto                    generation = create_dataset_generation(output_dir);
	DatasetGenerationCleanup      generation_cleanup(generation);
	std::vector<ShardOutputPaths> shard_output_paths;
	shard_output_paths.reserve(shard_work_items.size());
	for (size_t shard_id = 0; shard_id < shard_work_items.size(); ++shard_id) {
		ShardOutputPaths paths;
		const auto       fls_base      = shard_file_name(static_cast<uint32_t>(shard_id), ".container");
		const auto       metadata_base = fls_base;
		paths.fls_name                 = (std::filesystem::path(generation.name) / fls_base).generic_string();
		paths.metadata_name            = (std::filesystem::path(generation.name) / metadata_base).generic_string();
		paths.fls_staged               = generation.staged_dir / fls_base;
		paths.metadata_staged          = generation.staged_dir / metadata_base;
		shard_output_paths.push_back(std::move(paths));
	}
	const auto        manifest_path        = output_dir / "manifest.bin";
	const auto        manifest_staged_path = output_dir / ("manifest.bin." + generation.name + ".tmp");
	StagedFileCleanup manifest_cleanup({manifest_staged_path});

	std::vector<JpegDctShardManifestEntry> shard_entries(shard_work_items.size());
	const auto                             process_shard = [&](const size_t shard_id) {
        const auto&                        work              = shard_work_items[shard_id];
        const auto                         first_image       = work.first_image;
        const auto                         shard_image_count = work.image_count;
        const auto                         shard_begin = jpeg_paths.begin() + static_cast<std::ptrdiff_t>(first_image);
        const auto                         shard_end = shard_begin + static_cast<std::ptrdiff_t>(shard_image_count);
        std::vector<std::filesystem::path> shard_paths(shard_begin, shard_end);

        auto shard_images = detail::decode_jpeg_coefficients_parallel(
            shard_paths, read_options, effective_options.shard_decode_threads);
		auto                                    table = detail::make_dataset_table(std::move(shard_images),
                                                read_options,
                                                &global_slots,
                                                effective_options.physical_layout,
                                                nullptr,
                                                effective_options.encoding_workers_per_shard);
		fastlens::format::CompactV3BuildOptions compact;
		if (image_major)
			compact = make_image_vector_rowgroups(table);
		else
			table.rowgroup_n_tuples =
			    make_block_group_aligned_rowgroups(table.metadata, table.row_count, effective_options.rowgroup_vectors);
		if (table.rowgroup_n_tuples.size() > effective_options.rowgroups_per_shard) {
			std::ostringstream msg;
			msg << "JPEG DCT shard produced " << table.rowgroup_n_tuples.size()
                << " rowgroups after layout estimation selected " << shard_image_count
                << " images; configured maximum is " << effective_options.rowgroups_per_shard;
            throw std::runtime_error(msg.str());
		}

		const auto& output_paths = shard_output_paths[shard_id];

		const auto& partition = output_paths.fls_staged;
		const auto  standard  = image_major ? std::filesystem::path(partition.string() + ".standard.tmp") : partition;
		write_jpeg_dct_fls_data(table,
		                        standard,
		                        effective_options.rowgroup_vectors,
		                        table.rowgroup_n_tuples,
		                        true,
		                        effective_options.encoding_workers_per_shard);
		detail::validate_jpeg_dct_fls_gpu_expressions(standard, static_cast<uint32_t>(shard_id));
		JpegDctShardManifestEntry entry;
		if (image_major) {
			const auto report   = fastlens::format::compact_standard_fls_to_v3(standard, partition, compact);
			entry.payload_crc64 = report.payload_crc64;
			std::filesystem::remove(standard);
		}
		entry.shard_id                 = static_cast<uint32_t>(shard_id);
		entry.first_global_image_index = first_image;
        entry.image_count              = static_cast<uint32_t>(shard_image_count);
        entry.real_row_count           = table.real_row_count;
        entry.padding_row_count        = table.padding_row_count;
        entry.physical_row_count       = table.row_count;
        entry.rowgroup_count     = static_cast<uint32_t>(table.rowgroup_n_tuples.size());
        entry.block_group_count  = static_cast<uint32_t>(table.block_group_count);
        entry.fls_file_size      = std::filesystem::file_size(output_paths.fls_staged);
        entry.fls_file_name      = output_paths.fls_name;
        entry.metadata_file_name = output_paths.metadata_name;
		detail::append_partition_container(output_paths.fls_staged, manifest, entry, table.metadata, metadata_options);
		shard_entries[shard_id] = std::move(entry);
	};

	const size_t shard_worker_count =
	    std::max<size_t>(1, std::min(effective_options.shard_workers, shard_work_items.size()));
	if (shard_worker_count == 1) {
		for (size_t shard_id = 0; shard_id < shard_work_items.size(); ++shard_id) {
			process_shard(shard_id);
		}
	} else {
		std::vector<std::future<void>> futures;
		futures.reserve(shard_worker_count);
		for (size_t worker = 0; worker < shard_worker_count; ++worker) {
			futures.push_back(std::async(std::launch::async, [&, worker] {
				for (size_t shard_id = worker; shard_id < shard_work_items.size(); shard_id += shard_worker_count) {
					process_shard(shard_id);
				}
			}));
		}
		for (auto& future : futures) {
			future.get();
		}
	}

	manifest.shards = std::move(shard_entries);
	// Build the complete manifest before changing any final path. Unsupported
	// expressions and serialization failures therefore leave the previous
	// committed dataset untouched.
	write_jpeg_dct_shard_manifest(manifest, manifest_staged_path);
	// Publish this immutable generation under names that no committed manifest
	// references yet. Existing readers therefore continue to resolve every shard
	// from the previous generation until the manifest replacement below.
	publish_staged_generation(generation);
	generation_cleanup.mark_published();
	// The manifest replacement is the only visibility/commit point. If it fails,
	// generation_cleanup removes the unreferenced published generation while the
	// previous manifest and all of its shards remain untouched.
	replace_with_staged_file(manifest_staged_path, manifest_path);
	manifest_cleanup.release();
	generation_cleanup.release();
	return manifest;
}

} // namespace fastlens::jpeg
