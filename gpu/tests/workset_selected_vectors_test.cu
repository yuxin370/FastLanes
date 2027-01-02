// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/tests/workset_selected_vectors_test.cu
// ────────────────────────────────────────────────────────
#include "engine/workset/append.cuh"
#include "fls/gpu/decode.hpp"
#include <algorithm>
#include <array>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

TEST(WorksetSelectedVectors, BuildsExplicitCompactChunks) {
	const auto vec_values = static_cast<size_t>(fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);

	fastlanes::gpu::execution::Column column;
	column.name = "selected_i8";
	column.host = fastlanes::gpu::codec::host::CONSTANTColumn<int8_t> {12U * vec_values, 7};

	fastlanes::gpu::runtime::ExecutionWorkset  workset;
	fastlanes::gpu::memory::DeviceArena        arena(nullptr);
	fastlanes::gpu::execution::ExecutionConfig cfg;
	cfg.write_out        = true;
	cfg.unpack_n_vectors = 4;

	const std::vector<uint32_t> selected_vectors {0, 8};
	fastlanes::gpu::runtime::append_column_to_workset(workset,
	                                                  column,
	                                                  12U * vec_values,
	                                                  cfg,
	                                                  /*materialize_expr_index=*/11,
	                                                  arena,
	                                                  nullptr,
	                                                  /*emit_typed_work_items=*/true,
	                                                  /*register_backing=*/false,
	                                                  &selected_vectors,
	                                                  cfg.unpack_n_vectors);

	const auto& batch = workset.buffers.host_batches.get<int8_t>();
	ASSERT_EQ(batch.device_exprs.size(), 1U);
	ASSERT_EQ(batch.expr_indices.size(), 1U);
	ASSERT_EQ(batch.output_offsets.size(), 1U);
	ASSERT_EQ(batch.work_items.size(), 2U);
	EXPECT_TRUE(batch.work_items_explicit);
	EXPECT_EQ(fastlanes::gpu::runtime::count_work_items(workset), 2U);
	EXPECT_EQ(fastlanes::gpu::runtime::count_expr_work_items(workset), 2U);
	EXPECT_EQ(batch.expr_indices[0], 11U);
	EXPECT_EQ(batch.device_exprs[0].n_values, 12U * vec_values);
	EXPECT_EQ(batch.device_exprs[0].output_n_values, 8U * vec_values);
	EXPECT_EQ(workset.outputs.used_bytes, 8U * vec_values * sizeof(int8_t));
	EXPECT_EQ(batch.work_items[0].vector_index, 0U);
	EXPECT_EQ(batch.work_items[0].output_vector_index, 0U);
	EXPECT_EQ(batch.work_items[1].vector_index, 8U);
	EXPECT_EQ(batch.work_items[1].output_vector_index, 4U);
	EXPECT_EQ(batch.work_items[0].type, fastlanes::gpu::execution::TypeTag::I8);
	EXPECT_EQ(batch.work_items[1].type, fastlanes::gpu::execution::TypeTag::I8);
}

TEST(WorksetSelectedVectors, RejectsTailChunkOverrun) {
	const auto vec_values = static_cast<size_t>(fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);

	fastlanes::gpu::execution::Column column;
	column.name = "selected_i8";
	column.host = fastlanes::gpu::codec::host::CONSTANTColumn<int8_t> {3U * vec_values, 7};

	fastlanes::gpu::runtime::ExecutionWorkset  workset;
	fastlanes::gpu::memory::DeviceArena        arena(nullptr);
	fastlanes::gpu::execution::ExecutionConfig cfg;
	cfg.write_out        = true;
	cfg.unpack_n_vectors = 2;

	const std::vector<uint32_t> selected_vectors {2};
	EXPECT_THROW(fastlanes::gpu::runtime::append_column_to_workset(workset,
	                                                               column,
	                                                               3U * vec_values,
	                                                               cfg,
	                                                               /*materialize_expr_index=*/0,
	                                                               arena,
	                                                               nullptr,
	                                                               /*emit_typed_work_items=*/true,
	                                                               /*register_backing=*/false,
	                                                               &selected_vectors,
	                                                               cfg.unpack_n_vectors),
	             std::out_of_range);
}

TEST(WorksetSelectedVectors, BuildsFullDecodeChunksForMultiVectorUnpack) {
	const auto vec_values = static_cast<size_t>(fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);

	fastlanes::gpu::execution::Column column;
	column.name = "full_i8";
	column.host = fastlanes::gpu::codec::host::CONSTANTColumn<int8_t> {12U * vec_values, 42};

	fastlanes::gpu::runtime::ExecutionWorkset  workset;
	fastlanes::gpu::memory::DeviceArena        arena(nullptr);
	fastlanes::gpu::execution::ExecutionConfig cfg;
	cfg.write_out        = true;
	cfg.unpack_n_vectors = 4;

	fastlanes::gpu::runtime::append_column_to_workset(workset,
	                                                  column,
	                                                  12U * vec_values,
	                                                  cfg,
	                                                  /*materialize_expr_index=*/5,
	                                                  arena,
	                                                  nullptr,
	                                                  /*emit_typed_work_items=*/true,
	                                                  /*register_backing=*/false);

	const auto& batch = workset.buffers.host_batches.get<int8_t>();
	ASSERT_EQ(batch.device_exprs.size(), 1U);
	ASSERT_EQ(batch.work_items.size(), 3U);
	EXPECT_FALSE(batch.work_items_explicit);
	EXPECT_EQ(batch.device_exprs[0].output_n_values, 12U * vec_values);
	EXPECT_EQ(batch.work_items[0].vector_index, 0U);
	EXPECT_EQ(batch.work_items[0].output_vector_index, 0U);
	EXPECT_EQ(batch.work_items[1].vector_index, 4U);
	EXPECT_EQ(batch.work_items[1].output_vector_index, 4U);
	EXPECT_EQ(batch.work_items[2].vector_index, 8U);
	EXPECT_EQ(batch.work_items[2].output_vector_index, 8U);
}

TEST(WorksetSelectedVectors, BuildsFullDecodeScalarTailForMultiVectorUnpack) {
	const auto vec_values = static_cast<size_t>(fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);

	fastlanes::gpu::execution::Column column;
	column.name = "tail_i8";
	column.host = fastlanes::gpu::codec::host::CONSTANTColumn<int8_t> {10U * vec_values, 42};

	fastlanes::gpu::runtime::ExecutionWorkset  workset;
	fastlanes::gpu::memory::DeviceArena        arena(nullptr);
	fastlanes::gpu::execution::ExecutionConfig cfg;
	cfg.write_out        = true;
	cfg.unpack_n_vectors = 4;

	fastlanes::gpu::runtime::append_column_to_workset(workset,
	                                                  column,
	                                                  10U * vec_values,
	                                                  cfg,
	                                                  /*materialize_expr_index=*/5,
	                                                  arena,
	                                                  nullptr,
	                                                  /*emit_typed_work_items=*/true,
	                                                  /*register_backing=*/false);

	const auto& batch = workset.buffers.host_batches.get<int8_t>();
	ASSERT_EQ(batch.device_exprs.size(), 1U);
	ASSERT_EQ(batch.work_items.size(), 2U);
	ASSERT_EQ(batch.scalar_tail_work_items.size(), 2U);
	EXPECT_EQ(batch.expr_indices[0], 5U);
	EXPECT_EQ(batch.device_exprs[0].output_n_values, 10U * vec_values);
	EXPECT_EQ(batch.work_items[0].vector_index, 0U);
	EXPECT_EQ(batch.work_items[0].output_vector_index, 0U);
	EXPECT_EQ(batch.work_items[1].vector_index, 4U);
	EXPECT_EQ(batch.work_items[1].output_vector_index, 4U);
	EXPECT_EQ(batch.scalar_tail_work_items[0].vector_index, 8U);
	EXPECT_EQ(batch.scalar_tail_work_items[0].output_vector_index, 8U);
	EXPECT_EQ(batch.scalar_tail_work_items[1].vector_index, 9U);
	EXPECT_EQ(batch.scalar_tail_work_items[1].output_vector_index, 9U);
	EXPECT_EQ(fastlanes::gpu::runtime::count_work_items(workset), 4U);
}

namespace {
fastlanes::gpu::execution::Rowgroup constant_group(size_t values, int16_t sentinel) {
	using namespace fastlanes::gpu;
	execution::Rowgroup group;
	group.n_vecs   = (values + 1023) / 1024;
	group.n_values = group.n_tuples = values;
	group.columns.resize(1);
	group.columns[0].host = codec::host::CONSTANTColumn<int16_t> {values, sentinel};
	return group;
}
} // namespace

TEST(DecodeContext, RejectsEmptySelectionsAndInconsistentPhysicalLengths) {
	using namespace fastlanes::gpu;
	auto                        first = constant_group(1024, -17);
	auto                        last  = constant_group(1024, 29);
	const std::vector<uint32_t> empty;
	const RowgroupRequest       head[] {{first, 0, {}, &empty}, {last, 1}};
	const RowgroupRequest       tail[] {{first}, {last, 1, {}, &empty}};
	DecodeContext               context;
	EXPECT_THROW((void)context.decode_async(head), std::invalid_argument);
	EXPECT_THROW((void)context.decode_async(tail), std::invalid_argument);
	EXPECT_THROW((void)context.decode_async(std::span(head, 1)), std::invalid_argument);

	auto                  malformed = constant_group(1025, 11);
	const RowgroupRequest requests[] {{malformed}, {last, 1}};
	EXPECT_THROW((void)context.decode_async(requests), std::invalid_argument);
	malformed.n_values = 2048; // The physical column still has only 1025 values.
	EXPECT_THROW((void)context.decode_async(requests), std::invalid_argument);
	malformed        = constant_group(2048, 11);
	malformed.n_vecs = 1;
	EXPECT_THROW((void)context.decode_async(requests), std::invalid_argument);
	malformed.n_vecs = 2;
	for (size_t count : {0U, 1024U, 2049U}) {
		malformed.n_tuples = count;
		EXPECT_THROW((void)context.decode_async(requests), std::invalid_argument);
	}
}

TEST(DecodeContext, PaddedTailAndSelectedChunksPreserveAdjacentOutputs) {
	using namespace fastlanes::gpu;
	if (int count = 0; cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
		GTEST_SKIP() << "CUDA device unavailable";
	}
	auto first                         = constant_group(2048, -17);
	first.n_tuples                     = 1025;
	auto                        middle = constant_group(5 * 1024, 11);
	auto                        last   = constant_group(5 * 1024, 29);
	const std::vector<uint32_t> selected {1};
	const RowgroupRequest       requests[] {{first}, {middle, 1, {}, &selected}, {last, 2}};
	DecodeContext               context;
	EXPECT_THROW((void)context.decode_async(requests, DecodeOptions {3}), std::invalid_argument);
	for (unsigned width : {1U, 2U, 4U}) {
		SCOPED_TRACE(width);
		auto       batch   = context.decode_async(requests, DecodeOptions {width});
		const auto columns = batch.i16();
		ASSERT_EQ(columns.size(), 3U);
		const size_t                        lengths[] {first.n_values, width * 1024U, last.n_values};
		const int16_t                       expected[] {-17, 11, 29};
		std::array<std::vector<int16_t>, 3> outputs;
		for (size_t i = 0; i < columns.size(); ++i) {
			EXPECT_EQ(columns[i].index, i);
			if (i > 0) {
				EXPECT_GE(reinterpret_cast<uintptr_t>(columns[i].data),
				          reinterpret_cast<uintptr_t>(columns[i - 1].data) + lengths[i - 1] * sizeof(int16_t));
			}
			outputs[i].resize(lengths[i]);
			ASSERT_EQ(cudaMemcpyAsync(outputs[i].data(),
			                          columns[i].data,
			                          lengths[i] * sizeof(int16_t),
			                          cudaMemcpyDeviceToHost,
			                          batch.stream()),
			          cudaSuccess);
		}
		ASSERT_EQ(cudaStreamSynchronize(batch.stream()), cudaSuccess);
		batch.release_after_wait();
		for (size_t i = 0; i < outputs.size(); ++i) {
			EXPECT_TRUE(std::all_of(outputs[i].begin(), outputs[i].end(), [&](int16_t v) { return v == expected[i]; }))
			    << "column " << i;
		}
	}
}

TEST(DecodeContext, BatchRetainsStreamAndBuffersUntilRelease) {
	using namespace fastlanes::gpu;
	if (int count = 0; cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
		GTEST_SKIP() << "CUDA device unavailable";
	}
	const auto          before = memory::device_pool_stats().in_use_bytes;
	execution::Rowgroup rowgroup;
	rowgroup.n_vecs   = 1;
	rowgroup.n_values = rowgroup.n_tuples = codec::consts::VALUES_PER_VECTOR;
	rowgroup.columns.resize(3);
	rowgroup.columns[0].host            = codec::host::CONSTANTColumn<int16_t> {rowgroup.n_values, -31};
	rowgroup.columns[1].host            = codec::host::CONSTANTColumn<int8_t> {rowgroup.n_values, 5};
	rowgroup.columns[2].alias_of        = 0;
	rowgroup.columns[2].skip_decompress = true;
	const std::array<uint8_t, 2> projected {2, 0};
	const RowgroupRequest        requests[] {{rowgroup, 7, projected}};

	auto context = std::make_unique<DecodeContext>();
	auto batch   = context->decode_async(requests);
	EXPECT_THROW((void)context->decode_async(requests), std::logic_error);
	ASSERT_EQ(batch.i16().size(), 1U);
	EXPECT_EQ(batch.i16().front().index, 7U);
	EXPECT_TRUE(batch.i8().empty());
	ASSERT_EQ(cudaStreamSynchronize(batch.stream()), cudaSuccess);
	batch.release_after_wait();

	auto second = context->decode_async(requests);
	context.reset();
	ASSERT_EQ(second.i16().size(), 1U);
	int16_t value = 0;
	ASSERT_EQ(
	    cudaMemcpyAsync(&value, second.i16().front().data, sizeof(value), cudaMemcpyDeviceToHost, second.stream()),
	    cudaSuccess);
	ASSERT_EQ(cudaStreamSynchronize(second.stream()), cudaSuccess);
	EXPECT_EQ(value, -31);
	second.release_after_wait();
	EXPECT_EQ(memory::device_pool_stats().in_use_bytes, before);
}

TEST(DecodeContext, DestructionJoinsAnUnclaimedBatchAndAllowsReuse) {
	using namespace fastlanes::gpu;
	if (int count = 0; cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
		GTEST_SKIP() << "CUDA device unavailable";
	}
	execution::Rowgroup rowgroup;
	rowgroup.n_vecs   = 1;
	rowgroup.n_values = rowgroup.n_tuples = codec::consts::VALUES_PER_VECTOR;
	rowgroup.columns.resize(1);
	rowgroup.columns[0].host = codec::host::CONSTANTColumn<int8_t> {rowgroup.n_values, 3};
	const RowgroupRequest requests[] {{rowgroup}};
	const auto            before = memory::device_pool_stats().in_use_bytes;
	{
		DecodeContext context;
		{
			auto batch = context.decode_async(requests);
			EXPECT_EQ(batch.i8().size(), 1U);
		}
		auto next = context.decode_async(requests);
		ASSERT_EQ(cudaStreamSynchronize(next.stream()), cudaSuccess);
		next.release_after_wait();
	}
	EXPECT_EQ(memory::device_pool_stats().in_use_bytes, before);
}
