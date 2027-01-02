// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/tests/codec_test.cu
// ────────────────────────────────────────────────────────
#include "alp_bindings.cuh"
#include "codecs/decode/alp.cuh"
#include "codecs/encodings/all.cuh"
#include "cuda/device_utils.cuh"
#include "cuda/launch/dispatch.cuh"
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <string>
#include <thrust/device_ptr.h>
#include <thrust/equal.h>
#include <type_traits>
#include <vector>

template <typename T>
bool check_if_device_buffers_are_equal(const T* a, const T* b, const size_t n_values) {
	// Convert to uint8_t as we don't want to compare floats (-nan == -nan =>
	// false)
	thrust::device_ptr<const uint8_t> d_a(reinterpret_cast<const uint8_t*>(a));
	thrust::device_ptr<const uint8_t> d_b(reinterpret_cast<const uint8_t*>(b));

	return thrust::equal(d_a, d_a + n_values * sizeof(T), d_b);
}

std::string cuda_unavailable_reason() {
	int        device_count = 0;
	const auto status       = cudaGetDeviceCount(&device_count);
	if (status != cudaSuccess) {
		return std::string("CUDA device not available for ALP test: ") + cudaGetErrorString(status);
	}
	if (device_count <= 0) {
		return "CUDA device not available for ALP test: device count is zero";
	}
	return {};
}

template <typename T, unsigned UNPACK_N_VECTORS>
using ALPDecompressor = typename fastlanes::gpu::codec::device::ALPDecompressor<
    T,
    UNPACK_N_VECTORS,
    fastlanes::gpu::codec::device::BitUnpackerStatefulBranchless<
        T,
        UNPACK_N_VECTORS,
        1,
        fastlanes::gpu::codec::device::ALPFunctor<T, UNPACK_N_VECTORS>>,
    fastlanes::gpu::codec::device::StatefulALPExceptionPatcher<T, UNPACK_N_VECTORS, 1>,
    fastlanes::gpu::codec::device::ALPColumn<T>>;

template <typename T, unsigned UNPACK_N_VECTORS>
using ALPExtendedDecompressor = typename fastlanes::gpu::codec::device::ALPDecompressor<
    T,
    UNPACK_N_VECTORS,
    fastlanes::gpu::codec::device::BitUnpackerStatefulBranchless<
        T,
        UNPACK_N_VECTORS,
        1,
        fastlanes::gpu::codec::device::ALPFunctor<T, UNPACK_N_VECTORS>>,
    fastlanes::gpu::codec::device::PrefetchAllALPExceptionPatcher<T, UNPACK_N_VECTORS, 1>,
    fastlanes::gpu::codec::device::ALPExtendedColumn<T>>;

template <typename T>
void test_alp(const std::vector<T>& data_vec) {

	fastlanes::gpu::codec::host::ALPColumn<T> column =
	    fastlanes::gpu::codec::alp::encode(data_vec.data(), data_vec.size());
	fastlanes::gpu::GPUArray<T> d_decompression_result(data_vec.size());
	constexpr int32_t           UNPACK_N_VECTORS = 1;
	const ThreadblockMapping<T> mapping(UNPACK_N_VECTORS, column.get_n_vecs());

	fastlanes::gpu::codec::device::ALPColumn<T> d_column = column.copy_to_device();
	fastlanes::gpu::kernels::device::decompress_column<T,
	                                                   UNPACK_N_VECTORS,
	                                                   1,
	                                                   ALPDecompressor<T, UNPACK_N_VECTORS>,
	                                                   fastlanes::gpu::codec::device::ALPColumn<T>>
	    <<<mapping.n_blocks, mapping.N_THREADS_PER_BLOCK>>>(d_column, d_decompression_result.get());

	CUDA_SAFE_CALL(cudaDeviceSynchronize());
	fastlanes::gpu::codec::host::free_column(d_column);

	fastlanes::gpu::GPUArray<T> d_input(data_vec.size(), data_vec.data());

	EXPECT_TRUE(
	    check_if_device_buffers_are_equal<T>(d_decompression_result.get(), d_input.get(), column.get_n_values()));

	fastlanes::gpu::codec::host::free_column(column);
}

template <typename T>
void test_extended_alp(const std::vector<T>& data_vec) {
	fastlanes::gpu::codec::host::ALPColumn<T> column =
	    fastlanes::gpu::codec::alp::encode(data_vec.data(), data_vec.size());
	fastlanes::gpu::codec::host::ALPExtendedColumn<T>   column_extended = column.create_extended_column();
	fastlanes::gpu::codec::device::ALPExtendedColumn<T> d_column        = column_extended.copy_to_device();
	fastlanes::gpu::GPUArray<T>                         d_decompression_result(data_vec.size());
	constexpr int32_t                                   UNPACK_N_VECTORS = 1;
	const ThreadblockMapping<T>                         mapping(UNPACK_N_VECTORS, column.get_n_vecs());
	fastlanes::gpu::kernels::device::decompress_column<T,
	                                                   UNPACK_N_VECTORS,
	                                                   1,
	                                                   ALPExtendedDecompressor<T, UNPACK_N_VECTORS>,
	                                                   fastlanes::gpu::codec::device::ALPExtendedColumn<T>>
	    <<<mapping.n_blocks, mapping.N_THREADS_PER_BLOCK>>>(d_column, d_decompression_result.get());

	CUDA_SAFE_CALL(cudaDeviceSynchronize());
	fastlanes::gpu::GPUArray<T> d_input(data_vec.size(), data_vec.data());
	EXPECT_TRUE(
	    check_if_device_buffers_are_equal<T>(d_decompression_result.get(), d_input.get(), column.get_n_values()));

	fastlanes::gpu::codec::host::free_column(column);
	fastlanes::gpu::codec::host::free_column(column_extended);
	fastlanes::gpu::codec::host::free_column(d_column);
}

TEST(DeviceUtils, ThreadblockMappingCoversTailVectors) {
	for (const size_t unpack_n_vecs : {1U, 2U, 4U, 8U}) {
		for (const size_t n_vecs : {1U, 3U, 7U, 9U, 33U}) {
			const ThreadblockMapping<int8_t> mapping(unpack_n_vecs, n_vecs);
			const size_t                     capacity =
			    unpack_n_vecs * static_cast<size_t>(ThreadblockMapping<int8_t>::N_CONCURRENT_VECTORS_PER_BLOCK);
			const size_t expected = std::max<size_t>(1, (n_vecs + capacity - 1U) / capacity);
			EXPECT_EQ(mapping.n_blocks, expected) << "unpack_n_vecs=" << unpack_n_vecs << " n_vecs=" << n_vecs;
			EXPECT_GE(static_cast<size_t>(mapping.n_blocks) * capacity, n_vecs)
			    << "unpack_n_vecs=" << unpack_n_vecs << " n_vecs=" << n_vecs;
		}
	}
}

TEST(DeviceUtils, MultiVectorTailSplitKeepsFullGroupsAligned) {
	for (const size_t n_vecs : {1U, 3U, 7U, 9U, 33U}) {
		const size_t full_n_vecs = fastlanes::gpu::kernels::detail::full_vector_count(n_vecs, 4);
		EXPECT_EQ(full_n_vecs % 4U, 0U);
		EXPECT_LE(full_n_vecs, n_vecs);
		EXPECT_LT(n_vecs - full_n_vecs, 4U);
	}
	EXPECT_EQ(fastlanes::gpu::kernels::detail::full_vector_count(8, 4), 8U);
	EXPECT_EQ(fastlanes::gpu::kernels::detail::full_vector_count(3, 4), 0U);
	EXPECT_EQ(fastlanes::gpu::kernels::detail::full_vector_count(33, 4), 32U);
}

TEST(DeviceUtils, DictSlpatchTailRebindUsesScalarPatchers) {
	using Stateful4  = fastlanes::gpu::codec::device::StatefulSLPATCHDictExceptionPatcher<uint32_t, uint16_t, 4, 1>;
	using Stateful1  = fastlanes::gpu::codec::device::StatefulSLPATCHDictExceptionPatcher<uint32_t, uint16_t, 1, 1>;
	using Stateless4 = fastlanes::gpu::codec::device::StatelessSLPATCHDictExceptionPatcher<uint32_t, uint16_t, 4, 1>;
	using Stateless1 = fastlanes::gpu::codec::device::StatelessSLPATCHDictExceptionPatcher<uint32_t, uint16_t, 1, 1>;

	static_assert(std::is_same_v<fastlanes::gpu::kernels::detail::ScalarTailDecompressorT<Stateful4>, Stateful1>);
	static_assert(std::is_same_v<fastlanes::gpu::kernels::detail::ScalarTailDecompressorT<Stateless4>, Stateless1>);
	SUCCEED();
}

TEST(ALP, RoundTripsDecimalValuesAndExceptions) {
	if (const auto reason = cuda_unavailable_reason(); !reason.empty()) {
		GTEST_SKIP() << reason;
	}

	std::mt19937       rng(42);
	std::vector<float> values(16 * fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);
	for (auto& value : values) {
		value = static_cast<float>(static_cast<int>(rng() % 20001) - 10000) / 100.0F;
	}
	values[17] = std::numeric_limits<float>::infinity();
	values[87] = -std::numeric_limits<float>::infinity();
	test_alp(values);
	test_extended_alp(values);
}

__global__ void decode_large_alp_scale(float* out) {
	// The encoded digits fit in int32_t, their products with 10^8 do not.
	const uint32_t                                      base     = static_cast<uint32_t>(-5000);
	const uint8_t                                       index    = 0;
	const int32_t                                       factor   = 100000000;
	const float                                         fraction = 1.0e-10F;
	fastlanes::gpu::codec::device::ALPFunctor<float, 1> decode(&base, &factor, &index, &fraction, &index);
	out[0] = decode(0U, 0);
	out[1] = decode(10000U, 0);
}

TEST(ALP, LargeScaleMatchesCpuDecoder) {
	if (const auto reason = cuda_unavailable_reason(); !reason.empty()) {
		GTEST_SKIP() << reason;
	}
	fastlanes::gpu::GPUArray<float> output(2);
	decode_large_alp_scale<<<1, 1>>>(output.get());
	float values[2];
	ASSERT_EQ(cudaMemcpy(values, output.get(), sizeof(values), cudaMemcpyDeviceToHost), cudaSuccess);
	EXPECT_EQ(values[0], alp::decoder<float>::decode_value(-5000, 8, 10));
	EXPECT_EQ(values[1], alp::decoder<float>::decode_value(5000, 8, 10));
}
