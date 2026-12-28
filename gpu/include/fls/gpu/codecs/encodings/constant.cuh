// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/include/fls/gpu/codecs/encodings/constant.cuh
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_COMPRESSION_COLUMNS_CONSTANT_CUH
#define FLS_GPU_COMPRESSION_COLUMNS_CONSTANT_CUH

#include "fls/gpu/codecs/encodings/base.cuh"
#include "fls/gpu/cuda/memory/device_arena.cuh"
#include <cstddef>
#include <cstdint>

namespace fastlanes::gpu::codec {
namespace device {

template <typename T>
struct CONSTANTColumn {
	size_t n_values;
	T      value;
};

} // namespace device

namespace host {

template <typename T>
struct CONSTANTColumn {
	using DeviceColumnT = typename device::CONSTANTColumn<T>;
	size_t n_values;
	T      value;

	size_t get_n_values() const {
		return n_values;
	}
	size_t get_n_vecs() const {
		return fastlanes::gpu::codec::utils::get_n_vecs_from_size(n_values);
	}

	device::CONSTANTColumn<T> copy_to_device() const {
		return device::CONSTANTColumn<T> {n_values, value};
	}

	void copy_to_device(fastlanes::gpu::memory::DeviceArena& /*arena*/, device::CONSTANTColumn<T>& out) const {
		out = copy_to_device();
	}
};

template <typename T>
void free_column(CONSTANTColumn<T>& column) {
	(void)column;
}

template <typename T>
void free_column(device::CONSTANTColumn<T> column) {
	(void)column;
}

} // namespace host
} // namespace fastlanes::gpu::codec

#endif // FLS_GPU_COMPRESSION_COLUMNS_CONSTANT_CUH
