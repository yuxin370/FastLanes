#include "fls/gpu/decode.hpp"
#include "fastlens/config.hpp"
#if FASTLENS_WITH_JPEG_DCT
#include "fastlens/jpeg_dct_diagnostics.hpp"
#include "jpeg/jpeg_dct_cuda_internal.cuh"
#endif
#include <algorithm>
#include <array>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if FASTLENS_WITH_JPEG_DCT
TEST(WorksetSelectedVectors, JpegDctColumnProjectionAppendsOnlySelectedColumnsAndAliases) {
	const auto vec_values = static_cast<size_t>(fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);

	fastlanes::gpu::execution::Rowgroup rowgroup;
	rowgroup.n_values = 2U * vec_values;
	rowgroup.n_vecs   = 2U;
	rowgroup.n_tuples = 2U * vec_values;
	rowgroup.columns.resize(fastlens::jpeg::detail::kJpegDctCoefficientCount);
	for (size_t coeff = 0; coeff < rowgroup.columns.size(); ++coeff) {
		auto& column = rowgroup.columns[coeff];
		column.name  = "dct_" + std::to_string(coeff);
		column.host = fastlanes::gpu::codec::host::CONSTANTColumn<int8_t> {rowgroup.n_values, static_cast<int8_t>(coeff)};
	}
	rowgroup.columns[9].alias_of        = 3U;
	rowgroup.columns[9].skip_decompress = true;

	if (int count = 0; cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
		GTEST_SKIP() << "CUDA device unavailable";
	}
	const std::vector<uint8_t> selected_coefficients {0U, 5U, 9U};
	fastlanes::gpu::DecodeContext context;
	const fastlanes::gpu::RowgroupRequest requests[] {{rowgroup, 100U, selected_coefficients}};
	auto batch = context.decode_async(requests);
	ASSERT_EQ(batch.i8().size(), 3U);
	EXPECT_EQ(batch.i8()[0].index, 100U);
	EXPECT_EQ(batch.i8()[1].index, 103U);
	EXPECT_EQ(batch.i8()[2].index, 105U);
	EXPECT_EQ(batch.metrics().upload.output_arena.requested_bytes, 3U * rowgroup.n_values * sizeof(int8_t));
}

TEST(WorksetSelectedVectors, JpegDctFusedProjectionPlanCoversPrefixListAndAliasSelections) {
	fastlanes::gpu::execution::Rowgroup rowgroup;
	rowgroup.columns.resize(fastlens::jpeg::detail::kJpegDctCoefficientCount);
	rowgroup.columns[9].alias_of        = 3U;
	rowgroup.columns[9].skip_decompress = true;

	const std::vector<fastlens::jpeg::detail::JpegDctDeviceGatherItem> blocks {
	    fastlens::jpeg::detail::JpegDctDeviceGatherItem {7U, 11U, 2U},
	    fastlens::jpeg::detail::JpegDctDeviceGatherItem {7U, 19U, 3U}};

	const auto make_projection_items_for_blocks =
	    [](const std::vector<fastlens::jpeg::detail::JpegDctDeviceGatherItem>& block_items,
	       const std::vector<uint8_t>& selected_coefficients) {
		    std::vector<fastlens::jpeg::detail::JpegDctDeviceProjectionItem> projection_items;
		    projection_items.reserve(block_items.size() * selected_coefficients.size());
		    for (const auto& block_item : block_items) {
			    for (size_t coeff_slot = 0; coeff_slot < selected_coefficients.size(); ++coeff_slot) {
				    const auto logical_coeff = selected_coefficients[coeff_slot];
				    projection_items.push_back(fastlens::jpeg::detail::JpegDctDeviceProjectionItem {
				        block_item.rowgroup_index,
				        block_item.row_in_rowgroup,
				        block_item.output_block_index,
				        static_cast<uint16_t>(coeff_slot),
				        logical_coeff,
				        logical_coeff});
			    }
		    }
		    return projection_items;
	    };

	const std::vector<uint8_t> prefix_coefficients {0U, 1U, 2U};
	const auto                 prefix_projection = make_projection_items_for_blocks(blocks, prefix_coefficients);
	ASSERT_EQ(prefix_projection.size(), blocks.size() * prefix_coefficients.size());
	EXPECT_EQ(prefix_projection[0].output_block_index, 2U);
	EXPECT_EQ(prefix_projection[0].rowgroup_index, 7U);
	EXPECT_EQ(prefix_projection[0].row_in_rowgroup, 11U);
	EXPECT_EQ(prefix_projection[0].selected_coefficient_slot, 0U);
	EXPECT_EQ(prefix_projection[0].logical_coefficient_id, 0U);
	const auto resolved_prefix =
	    fastlens::jpeg::detail::resolve_projection_physical_columns(rowgroup, prefix_projection);
	EXPECT_EQ(resolved_prefix.active_physical_coefficients, prefix_coefficients);

	const std::vector<uint8_t> list_coefficients {5U, 9U, 2U};
	const auto                 list_projection = make_projection_items_for_blocks(blocks, list_coefficients);
	const auto resolved_list   = fastlens::jpeg::detail::resolve_projection_physical_columns(rowgroup, list_projection);
	ASSERT_EQ(resolved_list.items.size(), blocks.size() * list_coefficients.size());
	EXPECT_EQ(resolved_list.items[1].selected_coefficient_slot, 1U);
	EXPECT_EQ(resolved_list.items[1].logical_coefficient_id, 9U);
	EXPECT_EQ(resolved_list.items[1].physical_coefficient_column_id, 3U);
	EXPECT_EQ(resolved_list.active_physical_coefficients, (std::vector<uint8_t> {2U, 3U, 5U}));

	std::vector<int16_t> compact(list_coefficients.size());
	std::array<int16_t, fastlens::jpeg::detail::kJpegDctCoefficientCount> physical_values {};
	for (size_t coeff = 0; coeff < physical_values.size(); ++coeff) {
		physical_values[coeff] = static_cast<int16_t>(coeff);
	}
	for (const auto& item : resolved_list.items) {
		if (item.output_block_index != 2U) {
			continue;
		}
		compact[fastlens::jpeg::detail::selected_dct_output_offset(
		    0U, item.selected_coefficient_slot, list_coefficients.size())] =
		    physical_values[item.physical_coefficient_column_id];
	}
	EXPECT_EQ(compact, (std::vector<int16_t> {5, 3, 2}));

	const std::vector<uint8_t> alias_only_coefficients {9U};
	const auto                 alias_only_projection = make_projection_items_for_blocks(blocks, alias_only_coefficients);
	const auto resolved_alias_only =
	    fastlens::jpeg::detail::resolve_projection_physical_columns(rowgroup, alias_only_projection);
	ASSERT_EQ(resolved_alias_only.items.size(), blocks.size());
	EXPECT_EQ(resolved_alias_only.items[0].selected_coefficient_slot, 0U);
	EXPECT_EQ(resolved_alias_only.items[0].logical_coefficient_id, 9U);
	EXPECT_EQ(resolved_alias_only.items[0].physical_coefficient_column_id, 3U);
	EXPECT_EQ(resolved_alias_only.active_physical_coefficients, (std::vector<uint8_t> {3U}));
}
#endif
