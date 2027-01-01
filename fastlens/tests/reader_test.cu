// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// fastlens/tests/reader_test.cu
// ────────────────────────────────────────────────────────
#include "fls/gpu/decode.hpp"
#include "fls/gpu/engine/pipeline/rowgroup_prefetch_queue.cuh"
#include "fls/connection.hpp"
#include "fls/expression/data_type.hpp"
#include "fls/expression/rpn.hpp"
#include "fls/footer/segment_descriptor.hpp"
#include "fls/io/file.hpp"
#include "fls/reader/table_reader.hpp"
#include "fls/table/memory_table.hpp"
#include "fls/table/rowgroup.hpp"
#include "format/compact_descriptor_v3.hpp"
#include "fls/reader/vector_read_plan.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <variant>

namespace {

// Discovered CTest cases run in separate processes. Never remove/rebuild a
// sibling test's fixture while it is opening or mapping the same files.
std::filesystem::path reader_fixture_root(const std::string& label) {
	struct Directories {
		std::vector<std::filesystem::path> paths;
		~Directories() {
			for (const auto& path : paths) {
				std::error_code ignored;
				std::filesystem::remove_all(path, ignored);
			}
		}
	};
	static Directories directories;
	const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto root = std::filesystem::temp_directory_path() /
	                  (std::string("fastlens_reader_") + test->name() + "_" + label + "_" + std::to_string(suffix));
	directories.paths.push_back(root);
	return root;
}

std::filesystem::path make_compact_coefficient_read_fixture() {
	const auto root = reader_fixture_root("compact_coefficient_ranges");
	std::filesystem::remove_all(root);
	std::filesystem::create_directories(root);
	const auto standard_path = root / "standard.fls";
	const auto compact_path  = root / "compact.fls";

	std::array<std::vector<int16_t>, 8> values;
	std::array<fastlanes::MemoryColumn, 8> columns;
	for (size_t column = 0U; column < columns.size(); ++column) {
		values[column].reserve(3U * fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);
		for (size_t row = 0U; row < 3U * fastlanes::gpu::codec::consts::VALUES_PER_VECTOR; ++row) {
			values[column].push_back(static_cast<int16_t>((row * 17U + column * 29U) % 509U));
		}
		columns[column].name = "dct_zz_" + std::to_string(column);
		columns[column].data = std::span<const int16_t>(values[column]);
	}
	fastlanes::Connection writer;
	writer.force_schema(
	    fastlanes::vector<fastlanes::OperatorToken>(columns.size(), fastlanes::OperatorToken::EXP_CROSS_RLE_I16));
	writer.set_n_vectors_per_rowgroup(1U).read_memory(columns);
	writer.inline_footer();
	writer.to_fls(standard_path);

	fastlens::format::CompactV3BuildOptions compact_options;
	compact_options.vector_size   = fastlanes::gpu::codec::consts::VALUES_PER_VECTOR;
	compact_options.spatial_order = 3U;
	for (uint32_t image_index = 0U; image_index < 3U; ++image_index) {
		fastlens::format::CompactV3ImageInput image;
		image.first_rowgroup     = image_index;
		image.rowgroup_count     = 1U;
		image.real_row_count     = fastlanes::gpu::codec::consts::VALUES_PER_VECTOR;
		image.first_physical_row =
		    static_cast<uint64_t>(image_index) * fastlanes::gpu::codec::consts::VALUES_PER_VECTOR;
		image.components.push_back(fastlens::format::CompactV3ComponentInput {
		    0U, 32U, 32U, 32U, 32U, 0U, 0U});
		compact_options.images.push_back(std::move(image));
	}
	(void)fastlens::format::compact_standard_fls_to_v3(
	    standard_path, compact_path, compact_options);
	return compact_path;
}

std::filesystem::path make_compact_mixed_payload_fixture() {
	const auto root = reader_fixture_root("compact_mixed_payload_rowgroups");
	std::filesystem::remove_all(root);
	std::filesystem::create_directories(root);
	const auto standard_path = root / "standard.fls";
	const auto compact_path  = root / "compact.fls";

	std::array<std::vector<int16_t>, 2> values;
	for (size_t row = 0U; row < 3U * fastlanes::gpu::codec::consts::VALUES_PER_VECTOR; ++row) {
		const size_t rowgroup = row / fastlanes::gpu::codec::consts::VALUES_PER_VECTOR;
		const size_t local    = row % fastlanes::gpu::codec::consts::VALUES_PER_VECTOR;
		if (rowgroup == 1U) {
			values[0].push_back(17);
			values[1].push_back(-23);
		} else {
			values[0].push_back(
			    static_cast<int16_t>(static_cast<int>((local * 17U + rowgroup * 31U) % 509U) - 254));
			values[1].push_back(
			    static_cast<int16_t>(static_cast<int>((local * 29U + rowgroup * 47U) % 997U) - 498));
		}
	}
	std::array<fastlanes::MemoryColumn, 2> columns;
	columns[0].name = "dct_zz_00";
	columns[0].data = std::span<const int16_t>(values[0]);
	columns[1].name = "dct_zz_01";
	columns[1].data = std::span<const int16_t>(values[1]);
	const std::array<fastlanes::n_t, 3> rowgroup_rows {{fastlanes::gpu::codec::consts::VALUES_PER_VECTOR,
	                                                   fastlanes::gpu::codec::consts::VALUES_PER_VECTOR,
	                                                   fastlanes::gpu::codec::consts::VALUES_PER_VECTOR}};
	fastlanes::Connection writer;

	writer.set_n_vectors_per_rowgroup(1U).read_memory(columns, rowgroup_rows);
	writer.inline_footer();
	writer.to_fls(standard_path);

	fastlens::format::CompactV3BuildOptions compact_options;
	compact_options.vector_size   = fastlanes::gpu::codec::consts::VALUES_PER_VECTOR;
	compact_options.spatial_order = 3U;
	(void)fastlens::format::compact_standard_fls_to_v3(standard_path, compact_path, compact_options);
	return compact_path;
}

fastlanes::gpu::format::FlsReaderOptions compact_reader_options() {
	fastlanes::gpu::format::FlsReaderOptions options;
	options.open_vector_source = fastlens::format::open_compact_vector_source;
	return options;
}

TEST(Reader, CompactV3StaticMetadataRebindPreservesDescriptorAndBoundsPayloadHandles) {
	const auto compact_path = make_compact_coefficient_read_fixture();
	const auto mapping_before = fastlens::format::compact_descriptor_v3_mapping_stats();
#if defined(FASTLENS_HAVE_FD_STATS)
	const auto handles_before = fastlanes::File::read_handle_stats();
#endif
	{
		auto options = compact_reader_options();
		auto original = std::make_unique<fastlanes::gpu::format::FlsReader>(compact_path, options);
		ASSERT_TRUE(original->vector_source());
		auto static_metadata = original->share_static_metadata();
		ASSERT_NE(static_metadata, nullptr);
		EXPECT_GT(static_metadata->retained_bytes(), 0U);
		EXPECT_EQ(original->static_metadata_bytes(), static_metadata->retained_bytes());

		const auto mapped = fastlens::format::compact_descriptor_v3_mapping_stats();
		EXPECT_EQ(mapped.current_mapping_count, mapping_before.current_mapping_count + 1U);
		{
			fastlanes::gpu::format::FlsReader rebound(compact_path, options, static_metadata);
			EXPECT_TRUE(rebound.vector_source());
			EXPECT_EQ(rebound.share_static_metadata(), static_metadata);
			EXPECT_EQ(rebound.rowgroup_count(), original->rowgroup_count());
			EXPECT_EQ(rebound.sparse_initialization_stats().descriptor_open_ms, 0.0);
			fastlanes::gpu::format::ZeroCopyReadTiming timing {};
			auto rowgroup = rebound.read_rowgroup_zero_copy(0U, &timing);
			EXPECT_FALSE(rowgroup.backing_span.empty());
#if defined(FASTLENS_HAVE_FD_STATS)
			const auto handles_live = fastlanes::File::read_handle_stats();
			EXPECT_EQ(handles_live.current_open_handles, handles_before.current_open_handles + 1U);
#endif
		}
#if defined(FASTLENS_HAVE_FD_STATS)
		const auto handles_released = fastlanes::File::read_handle_stats();
		EXPECT_EQ(handles_released.current_open_handles, handles_before.current_open_handles);
#endif

		const auto different_path = compact_path.parent_path() / "different-name.fls";
		std::filesystem::copy_file(compact_path, different_path,
		                           std::filesystem::copy_options::overwrite_existing);
		EXPECT_THROW((void)fastlanes::gpu::format::FlsReader(different_path, options, static_metadata),
		             std::invalid_argument);
		EXPECT_EQ(fastlens::format::compact_descriptor_v3_mapping_stats().current_mapping_count,
		          mapping_before.current_mapping_count + 1U);
	}
	const auto mapping_after = fastlens::format::compact_descriptor_v3_mapping_stats();
	EXPECT_EQ(mapping_after.current_mapping_count, mapping_before.current_mapping_count);
	EXPECT_EQ(mapping_after.unmap_count, mapping_before.unmap_count + 1U);
}

size_t get_n_values(const fastlanes::gpu::format::HostColumnVariant& host) {
	return std::visit([](auto&& col) { return col.get_n_values(); }, host);
}

TEST(Reader, CompactV3BatchOutlivesPayloadReader) {
	const auto path = make_compact_coefficient_read_fixture();
	const auto before = fastlens::format::compact_descriptor_v3_mapping_stats().current_mapping_count;
	auto batch = fastlanes::gpu::format::FlsReader(path, compact_reader_options())
	                 .read_vector_rowgroups_zero_copy_selected_columns({1U, 0U}, {0U});
	ASSERT_EQ(fastlens::format::compact_descriptor_v3_mapping_stats().current_mapping_count, before + 1U);
	ASSERT_EQ(batch.size(), 2U);
	EXPECT_EQ(batch[0].rowgroup_index, 1U);
	EXPECT_EQ(batch[1].rowgroup_index, 0U);
	for (const auto& view : batch) {
		ASSERT_NE(view.direct_owner, nullptr);
		EXPECT_EQ(view.direct_owner->payload.payload_offset,
		          view.vector_source_owner->payload(view.rowgroup_index).payload_offset);
		EXPECT_EQ(view.direct_owner->columns.front().schema->encoding_rpn()->operator_tokens()->Get(0U),
		          fastlanes::OperatorToken::EXP_CROSS_RLE_I16);
		EXPECT_FALSE(view.backing_span.empty());
	}
	batch.clear();
	EXPECT_EQ(fastlens::format::compact_descriptor_v3_mapping_stats().current_mapping_count, before);
}

TEST(Reader, CompactV3CoefficientPrefixReadsExactPhysicalRanges) {
	const auto compact_path = make_compact_coefficient_read_fixture();
	fastlanes::gpu::format::FlsReader reader(compact_path, compact_reader_options());
	ASSERT_TRUE(reader.vector_source());
	EXPECT_FALSE(reader.has_sparse_vector_bundle());
	EXPECT_THROW((void)reader.table_descriptor(), std::runtime_error);

	fastlanes::gpu::format::ZeroCopyReadTiming full_timing {};
	auto full = reader.read_rowgroup_zero_copy(0U, &full_timing);
	fastlanes::gpu::format::ZeroCopyReadTiming prefix_timing {};
	auto prefix = reader.read_rowgroup_zero_copy_selected_columns(0U, {0U, 1U, 2U, 3U}, &prefix_timing);
	EXPECT_TRUE(prefix_timing.sparse_read_supported);
	EXPECT_TRUE(prefix_timing.used_sparse_read);
	EXPECT_TRUE(prefix_timing.used_column_range_read);
	EXPECT_EQ(prefix_timing.selected_column_count, 4U);
	EXPECT_EQ(prefix_timing.full_column_count, 8U);
	EXPECT_EQ(prefix_timing.pread_count, prefix_timing.coalesced_read_run_count);
	EXPECT_LT(prefix_timing.storage_bytes, full_timing.storage_bytes);
	EXPECT_EQ(prefix_timing.selected_storage_bytes, prefix_timing.logical_storage_bytes);
	EXPECT_LE(prefix_timing.logical_storage_bytes, prefix_timing.storage_bytes);
	EXPECT_LE(prefix_timing.physical_page_bytes, prefix_timing.full_physical_page_bytes);

	ASSERT_NE(prefix.direct_owner, nullptr);
	const auto ranges = reader.vector_source()->column_ranges(0U);
	ASSERT_EQ(ranges.size(), 8U);
	EXPECT_EQ(prefix_timing.selected_storage_bytes, ranges[0].size + ranges[1].size + ranges[2].size + ranges[3].size);
	for (size_t column = 0U; column < 4U; ++column) {
		const auto range = ranges[column];
		ASSERT_LE(static_cast<size_t>(range.offset) + range.size, prefix.backing_span.size());
		EXPECT_EQ(
		    std::memcmp(prefix.backing_span.data() + range.offset, full.backing_span.data() + range.offset, range.size),
		    0)
		    << "column=" << column;
	}

	auto materialized_prefix = reader.materialize_zero_copy_rowgroup(std::move(prefix));
	EXPECT_EQ(materialized_prefix.materialized_column_indices, (std::vector<uint8_t> {0U, 1U, 2U, 3U}));
	ASSERT_EQ(materialized_prefix.columns.size(), 8U);
	for (size_t column = 0U; column < 4U; ++column) {
		EXPECT_EQ(materialized_prefix.columns[column].token, fastlanes::OperatorToken::EXP_CROSS_RLE_I16);
		EXPECT_EQ(get_n_values(materialized_prefix.columns[column].host), materialized_prefix.n_values);
	}
}

TEST(Reader, CompactV3FullRowgroupsUseScatterReadsAndPreserveCallerOrder) {
	const auto              compact_path = make_compact_coefficient_read_fixture();
	fastlanes::gpu::format::FlsReader reader(compact_path, compact_reader_options());
	ASSERT_TRUE(reader.vector_source());
	ASSERT_EQ(reader.rowgroup_count(), 3U);
	const auto largest_images = dynamic_cast<const fastlens::format::CompactDescriptorV3&>(*reader.vector_source())
	                                .largest_image_backing_bytes(2U);
	ASSERT_EQ(largest_images.size(), 2U);
	std::vector<size_t> expected_image_bytes;
	for (size_t rowgroup = 0U; rowgroup < reader.rowgroup_count(); ++rowgroup) {
		const size_t payload = reader.rowgroup_storage_bytes(rowgroup);
		constexpr size_t alignment = fastlanes::kBatchRowgroupAlignment;
		expected_image_bytes.push_back((payload + alignment - 1U) & ~(alignment - 1U));
	}
	std::sort(expected_image_bytes.begin(), expected_image_bytes.end(), std::greater<size_t> {});
	EXPECT_EQ(largest_images,
	          (std::vector<size_t> {expected_image_bytes[0U], expected_image_bytes[1U]}));

	std::vector<fastlanes::gpu::format::ZeroCopyReadTiming> scatter_timings;
	auto scatter = reader.read_vector_rowgroups_zero_copy_scatter({2U, 0U, 1U}, &scatter_timings);
	ASSERT_EQ(scatter.size(), 3U);
	ASSERT_EQ(scatter_timings.size(), 3U);
	EXPECT_EQ(scatter[0].rowgroup_index, 2U);
	EXPECT_EQ(scatter[1].rowgroup_index, 0U);
	EXPECT_EQ(scatter[2].rowgroup_index, 1U);
	for (const auto& rowgroup : scatter) {
		EXPECT_NE(rowgroup.direct_owner, nullptr);
		EXPECT_EQ(rowgroup.rowgroup_descriptor, nullptr);
	}

	size_t scatter_bytes   = 0U;
	size_t scatter_preads  = 0U;
	size_t scatter_preadvs = 0U;
	size_t scatter_runs    = 0U;
	for (size_t index = 0U; index < scatter.size(); ++index) {
		scatter_bytes += scatter_timings[index].storage_bytes;
		scatter_preads += scatter_timings[index].pread_count;
		scatter_preadvs += scatter_timings[index].preadv_count;
		scatter_runs += scatter_timings[index].coalesced_read_run_count;
		fastlanes::gpu::format::ZeroCopyReadTiming individual_timing {};
		auto individual = reader.read_rowgroup_zero_copy(scatter[index].rowgroup_index, &individual_timing);
		ASSERT_EQ(scatter[index].backing_span.size(), individual.backing_span.size());
		EXPECT_EQ(std::memcmp(scatter[index].backing_span.data(),
		                      individual.backing_span.data(),
		                      scatter[index].backing_span.size()),
		          0);
	}
	EXPECT_EQ(scatter_preads, 1U);
	EXPECT_EQ(scatter_preadvs, 1U);
	EXPECT_EQ(scatter_runs, 1U);
	EXPECT_EQ(scatter_bytes,
	          reader.rowgroup_storage_bytes(0U) + reader.rowgroup_storage_bytes(1U) +
	              reader.rowgroup_storage_bytes(2U));
	ASSERT_NE(scatter[0].backing_owner, nullptr);
	EXPECT_EQ(scatter[0].backing_owner.get(), scatter[1].backing_owner.get());
	EXPECT_EQ(scatter[0].backing_owner.get(), scatter[2].backing_owner.get());

	std::vector<fastlanes::gpu::format::ZeroCopyReadTiming> parallel_timings;
	auto parallel =
	    reader.read_vector_rowgroups_zero_copy_scatter({2U, 0U, 1U}, &parallel_timings, /*view_workers=*/4U);
	ASSERT_EQ(parallel.size(), scatter.size());
	ASSERT_EQ(parallel_timings.size(), scatter_timings.size());
	for (size_t index = 0U; index < parallel.size(); ++index) {
		EXPECT_EQ(parallel[index].rowgroup_index, scatter[index].rowgroup_index);
		ASSERT_EQ(parallel[index].backing_span.size(), scatter[index].backing_span.size());
		EXPECT_EQ(std::memcmp(parallel[index].backing_span.data(),
		                      scatter[index].backing_span.data(),
		                      scatter[index].backing_span.size()),
		          0);
	}
	ASSERT_NE(parallel[0].backing_owner, nullptr);
	EXPECT_EQ(parallel[0].backing_owner.get(), parallel[1].backing_owner.get());
	EXPECT_EQ(parallel[0].backing_owner.get(), parallel[2].backing_owner.get());

	auto runtime_options = compact_reader_options();
	runtime_options.load_column_names                  = false;
	runtime_options.enable_sparse_vector_reads         = false;
	runtime_options.build_shared_zero_copy_schema_plan = false;
	fastlanes::gpu::format::FlsReader runtime_reader(compact_path, runtime_options);
	auto runtime_views = runtime_reader.read_vector_rowgroups_zero_copy_scatter(
	    {2U, 0U, 1U}, nullptr, /*view_workers=*/4U);
	ASSERT_EQ(runtime_views.size(), scatter.size());
	for (size_t index = 0U; index < runtime_views.size(); ++index) {
		EXPECT_EQ(runtime_views[index].rowgroup_index, scatter[index].rowgroup_index);
		EXPECT_NE(runtime_views[index].schema_plan, nullptr);
		EXPECT_EQ(runtime_views[index].rowgroup_view, nullptr);
		EXPECT_TRUE(runtime_views[index].columns.empty());
	}

	const std::vector<size_t> scatter_order {2U, 0U, 1U};
	const size_t external_capacity = reader.batch_backing_bytes(scatter_order);
	ASSERT_GE(external_capacity, scatter_bytes);
	auto external_backing = std::make_shared<std::vector<std::byte>>(external_capacity);
	std::vector<fastlanes::gpu::format::ZeroCopyReadTiming> external_timings;
	auto external = reader.read_vector_rowgroups_zero_copy_scatter_into(
	    scatter_order,
	    std::static_pointer_cast<void>(external_backing),
	    external_backing->data(),
	    external_backing->size(),
	    /*backing_is_pinned=*/true,
	    &external_timings);
	ASSERT_EQ(external.size(), scatter.size());
	ASSERT_EQ(external_timings.size(), scatter.size());
	for (size_t index = 0U; index < external.size(); ++index) {
		EXPECT_TRUE(external[index].backing_is_pinned);
		EXPECT_TRUE(external_timings[index].used_pinned_backing);
		EXPECT_EQ(external[index].backing_owner.get(), external_backing.get());
		ASSERT_EQ(external[index].backing_span.size(), scatter[index].backing_span.size());
		EXPECT_EQ(std::memcmp(external[index].backing_span.data(),
		                      scatter[index].backing_span.data(),
		                      scatter[index].backing_span.size()),
		          0);
	}
	const auto* const first_backing = external.front().backing_span.data();
	bool              observed_alignment_padding = false;
	size_t            previous_end = external.front().backing_span.size();
	for (size_t index = 1U; index < external.size(); ++index) {
		const size_t offset = static_cast<size_t>(external[index].backing_span.data() - first_backing);
		EXPECT_EQ(offset % fastlanes::kBatchRowgroupAlignment, 0U);
		EXPECT_GE(offset, previous_end);
		observed_alignment_padding = observed_alignment_padding || offset > previous_end;
		previous_end = offset + external[index].backing_span.size();
	}
	EXPECT_TRUE(observed_alignment_padding);
	size_t registered_columns = 0U;
	for (auto& rowgroup : external) {
		auto materialized = reader.materialize_zero_copy_rowgroup(std::move(rowgroup));
		for (const auto& column : materialized.columns) {
			if (!column.host_owned_by_backing) {
				continue;
			}
			++registered_columns;
			EXPECT_TRUE(column.backing_is_pinned);
			EXPECT_EQ(column.backing_base, external_backing->data());
			EXPECT_EQ(column.backing_bytes, external_capacity);
		}
	}
	EXPECT_GT(registered_columns, 0U);

	const std::vector<uint8_t>                    selected_columns {0U, 1U, 2U, 3U};
	std::vector<fastlanes::gpu::format::ZeroCopyReadTiming> prefix_timings;
	auto                                          prefix =
	    reader.read_vector_rowgroups_zero_copy_selected_columns({2U, 0U, 1U}, selected_columns, &prefix_timings);
	ASSERT_EQ(prefix.size(), 3U);
	ASSERT_EQ(prefix_timings.size(), 3U);
	for (const auto& rowgroup : prefix) {
		EXPECT_NE(rowgroup.direct_owner, nullptr);
		EXPECT_EQ(rowgroup.rowgroup_descriptor, nullptr);
	}
	const auto   descriptor   = fastlens::format::CompactDescriptorV3::Open(compact_path);
	const auto   prefix_plan  = fastlanes::compile_vector_read_plan(descriptor, {0U, 1U, 2U}, selected_columns);
	const size_t prefix_bytes = std::accumulate(
	    prefix_timings.begin(), prefix_timings.end(), size_t {0U}, [](const size_t sum, const auto& timing) {
		    return sum + timing.storage_bytes;
	    });
	const size_t prefix_pages = std::accumulate(
	    prefix_timings.begin(), prefix_timings.end(), size_t {0U}, [](const size_t sum, const auto& timing) {
		    return sum + timing.physical_page_bytes;
	    });
	EXPECT_EQ(prefix_bytes, prefix_plan.stats().read_bytes);
	EXPECT_EQ(prefix_pages, prefix_plan.stats().physical_page_bytes);
	EXPECT_LT(prefix_bytes, scatter_bytes);
	EXPECT_TRUE(std::all_of(prefix_timings.begin(), prefix_timings.end(), [](const auto& timing) {
		return timing.preadv_count == 0U && timing.used_column_range_read;
	}));
}

TEST(Reader, CompactV3MetadataOnlyRowgroupsUseValidatedZeroIoPaths) {
	const auto compact_path = make_compact_mixed_payload_fixture();
	const auto descriptor   = fastlens::format::CompactDescriptorV3::Open(compact_path);
	ASSERT_EQ(descriptor.rowgroup_count(), 3U);
	EXPECT_GT(descriptor.rowgroup(0U).payload_size, 0U);
	EXPECT_EQ(descriptor.rowgroup(1U).payload_size, 0U);
	EXPECT_GT(descriptor.rowgroup(2U).payload_size, 0U);

	fastlanes::gpu::format::FlsReader reader(compact_path, compact_reader_options());
	EXPECT_EQ(reader.rowgroup_storage_bytes(1U), 0U);
	fastlanes::gpu::format::ZeroCopyReadTiming full_timing {};
	auto full = reader.read_rowgroup_zero_copy(1U, &full_timing);
	EXPECT_EQ(full.backing_span.size(), 0U);
	EXPECT_NE(full.backing_span.data(), nullptr);
	EXPECT_FALSE(full.backing_is_pinned);
	EXPECT_EQ(full_timing.storage_bytes, 0U);
	EXPECT_EQ(full_timing.pread_count, 0U);
	EXPECT_EQ(full_timing.preadv_count, 0U);
	EXPECT_EQ(full_timing.coalesced_read_run_count, 0U);
	EXPECT_EQ(full_timing.selected_column_count, 2U);
	const auto materialized = reader.materialize_zero_copy_rowgroup(std::move(full));
	ASSERT_EQ(materialized.columns.size(), 2U);
	const auto constant_value = [](const fastlanes::gpu::format::Column& column) -> int16_t {
		if (const auto* value = std::get_if<fastlanes::gpu::codec::host::CONSTANTColumn<int8_t>>(&column.host)) {
			return value->value;
		}
		if (const auto* value = std::get_if<fastlanes::gpu::codec::host::CONSTANTColumn<int16_t>>(&column.host)) {
			return value->value;
		}
		throw std::runtime_error("metadata-only test column did not materialize as an I8/I16 constant");
	};
	EXPECT_EQ(constant_value(materialized.columns[0]), 17);
	EXPECT_EQ(constant_value(materialized.columns[1]), -23);

	fastlanes::gpu::format::ZeroCopyReadTiming vector_timing {};
	auto selected_vector = reader.read_rowgroup_zero_copy_selected_vectors(1U, {0U}, &vector_timing);
	EXPECT_EQ(selected_vector.backing_span.size(), 0U);
	EXPECT_EQ(vector_timing.pread_count, 0U);

	fastlanes::gpu::format::ZeroCopyReadTiming column_timing {};
	auto selected_columns = reader.read_rowgroup_zero_copy_selected_columns(1U, {0U, 1U}, &column_timing);
	EXPECT_EQ(selected_columns.backing_span.size(), 0U);
	EXPECT_EQ(selected_columns.materialized_column_indices, (std::vector<uint8_t> {0U, 1U}));
	EXPECT_EQ(column_timing.storage_bytes, 0U);
	EXPECT_EQ(column_timing.pread_count, 0U);
	EXPECT_TRUE(column_timing.used_column_range_read);
	EXPECT_EQ(column_timing.sparse_fallback_reason, "metadata-only-rowgroup-zero-io");

	std::vector<fastlanes::gpu::format::ZeroCopyReadTiming> scatter_timings;
	auto scatter = reader.read_vector_rowgroups_zero_copy_scatter({2U, 1U, 0U}, &scatter_timings);
	ASSERT_EQ(scatter.size(), 3U);
	ASSERT_EQ(scatter_timings.size(), 3U);
	EXPECT_EQ(scatter[0].rowgroup_index, 2U);
	EXPECT_EQ(scatter[1].rowgroup_index, 1U);
	EXPECT_EQ(scatter[2].rowgroup_index, 0U);
	EXPECT_GT(scatter[0].backing_span.size(), 0U);
	EXPECT_EQ(scatter[1].backing_span.size(), 0U);
	EXPECT_GT(scatter[2].backing_span.size(), 0U);
	EXPECT_NE(scatter[1].direct_owner, nullptr);
	EXPECT_EQ(scatter[1].rowgroup_descriptor, nullptr);
	EXPECT_EQ(scatter[1].schema_plan, nullptr);
	EXPECT_EQ(scatter[1].rowgroup_view, nullptr);
	EXPECT_EQ(scatter[1].columns.size(), 2U);
	EXPECT_EQ(scatter_timings[1].storage_bytes, 0U);
	EXPECT_EQ(scatter_timings[1].physical_page_bytes, 0U);
	EXPECT_EQ(scatter_timings[1].pread_count, 0U);
	const size_t total_preads = scatter_timings[0].pread_count + scatter_timings[1].pread_count +
	                            scatter_timings[2].pread_count;
	const size_t total_preadvs = scatter_timings[0].preadv_count + scatter_timings[1].preadv_count +
	                             scatter_timings[2].preadv_count;
	EXPECT_EQ(total_preads, 1U);
	EXPECT_EQ(total_preadvs, 1U);
	EXPECT_THROW((void)reader.read_vector_rowgroups_zero_copy_scatter({1U, 1U}), std::invalid_argument);

	std::vector<fastlanes::gpu::format::ZeroCopyReadTiming> batch_column_timings;
	auto batch_columns =
	    reader.read_vector_rowgroups_zero_copy_selected_columns({2U, 1U, 0U}, {0U}, &batch_column_timings);
	ASSERT_EQ(batch_columns.size(), 3U);
	ASSERT_EQ(batch_column_timings.size(), 3U);
	for (size_t i = 0; i < batch_columns.size(); ++i) {
		const auto expected = descriptor.column_ranges(batch_columns[i].rowgroup_index).front().size;
		EXPECT_EQ(batch_column_timings[i].logical_storage_bytes, expected);
		EXPECT_EQ(batch_column_timings[i].selected_storage_bytes, expected);
	}
	EXPECT_EQ(batch_columns[1].backing_span.size(), 0U);
	EXPECT_EQ(batch_column_timings[1].pread_count, 0U);
	EXPECT_EQ(batch_column_timings[1].sparse_fallback_reason, "metadata-only-rowgroup-zero-io");

	auto prefetch_reader = std::make_shared<fastlanes::gpu::format::FlsReader>(compact_path, compact_reader_options());
	auto pinned_pool     = fastlanes::gpu::runtime::PinnedRowgroupBufferPool::create(1U);
	fastlanes::gpu::runtime::RowgroupPrefetchQueue queue(prefetch_reader,
	                                           std::vector<size_t> {1U},
	                                           /*depth=*/1U,
	                                           /*num_workers=*/1U,
	                                           pinned_pool);
	auto prefetched = queue.pop();
	EXPECT_EQ(prefetched.rowgroup_index, 1U);
	EXPECT_EQ(prefetched.storage_bytes, 0U);
	EXPECT_EQ(prefetched.pread_count, 0U);
	EXPECT_FALSE(prefetched.used_pinned_backing);
	EXPECT_EQ(prefetched.timing.pinned_acquire_ms, 0.0);
	fastlanes::gpu::execution::free_rowgroup(prefetched.rowgroup);
}

TEST(Reader, CompactV3Strict1kMetadataOnlyIntegration) {
	const char* const path = std::getenv("FASTLENS_COMPACT_V3_ZERO_PAYLOAD_TEST_FILE");
	if (path == nullptr || *path == '\0') {
		GTEST_SKIP() << "FASTLENS_COMPACT_V3_ZERO_PAYLOAD_TEST_FILE is not set";
	}
	const auto descriptor = fastlens::format::CompactDescriptorV3::Open(path);
	std::vector<size_t>   zero_rowgroups;
	std::vector<uint32_t> image_indices;
	for (size_t rowgroup_index = 0U; rowgroup_index < descriptor.rowgroup_count(); ++rowgroup_index) {
		const auto record = descriptor.rowgroup(rowgroup_index);
		if (record.payload_size == 0U) {
			zero_rowgroups.push_back(rowgroup_index);
			image_indices.push_back(record.local_image_index);
		}
	}
	ASSERT_EQ(zero_rowgroups.size(), 6U);
	std::sort(image_indices.begin(), image_indices.end());
	image_indices.erase(std::unique(image_indices.begin(), image_indices.end()), image_indices.end());
	EXPECT_EQ(image_indices, (std::vector<uint32_t> {6U, 106U, 286U, 917U}));

	fastlanes::gpu::format::FlsReader reader(path, compact_reader_options());
	std::vector<fastlanes::gpu::format::ZeroCopyReadTiming> scatter_timings;
	auto scatter = reader.read_vector_rowgroups_zero_copy_scatter(zero_rowgroups, &scatter_timings);
	ASSERT_EQ(scatter.size(), zero_rowgroups.size());
	ASSERT_EQ(scatter_timings.size(), zero_rowgroups.size());
	for (size_t position = 0U; position < scatter.size(); ++position) {
		EXPECT_EQ(scatter[position].rowgroup_index, zero_rowgroups[position]);
		EXPECT_EQ(scatter[position].backing_span.size(), 0U);
		EXPECT_NE(scatter[position].backing_span.data(), nullptr);
		EXPECT_EQ(scatter_timings[position].storage_bytes, 0U);
		EXPECT_EQ(scatter_timings[position].physical_page_bytes, 0U);
		EXPECT_EQ(scatter_timings[position].pread_count, 0U);
		auto materialized = reader.materialize_zero_copy_rowgroup(std::move(scatter[position]));
		ASSERT_EQ(materialized.columns.size(), descriptor.column_count());
		for (const auto& column : materialized.columns) {
			EXPECT_TRUE((std::holds_alternative<fastlanes::gpu::codec::host::CONSTANTColumn<int8_t>>(column.host) ||
			             std::holds_alternative<fastlanes::gpu::codec::host::CONSTANTColumn<int16_t>>(column.host)));
			EXPECT_TRUE(column.token == fastlanes::OperatorToken::EXP_CONSTANT_I08 ||
			            column.token == fastlanes::OperatorToken::EXP_CONSTANT_I16 ||
			            column.token == fastlanes::OperatorToken::EXP_EQUAL);
		}
	}
}

} // namespace
