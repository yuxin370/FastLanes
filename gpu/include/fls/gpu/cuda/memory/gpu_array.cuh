// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/include/fls/gpu/cuda/memory/gpu_array.cuh
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_MEMORY_GPU_ARRAY_CUH
#define FLS_GPU_MEMORY_GPU_ARRAY_CUH

#include "fls/gpu/cuda/cuda_macros.cuh"
#include "fls/gpu/memory.hpp"
#include <cstddef>
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>

namespace fastlanes::gpu {

template <typename T>
void free_device_pointer(T*& device_ptr) {
	if (device_ptr != nullptr) {
		fastlanes::gpu::memory::device_free(device_ptr);
	}
	device_ptr = nullptr;
}

template <typename T>
class GPUArray {
private:
	size_t allocation_size = 0;
	size_t memory_size     = 0;
	T*     device_ptr      = nullptr;

	static size_t checked_bytes(size_t count, size_t buffer = 0) {
		if (count > std::numeric_limits<size_t>::max() / sizeof(T) ||
		    buffer > std::numeric_limits<size_t>::max() / sizeof(T) - count) {
			throw std::overflow_error("GPUArray allocation size overflow");
		}
		return (count + buffer) * sizeof(T);
	}

	void allocate() {
		device_ptr = reinterpret_cast<T*>(fastlanes::gpu::memory::device_malloc(allocation_size));
	}
	void allocate(cudaStream_t stream) {
		device_ptr = reinterpret_cast<T*>(fastlanes::gpu::memory::device_malloc_on_stream(allocation_size, stream));
	}

	void copy_from_host(const T* host_p, cudaStream_t stream) {
		try {
			if (stream == nullptr) {
				fastlanes::gpu::memory::device_memcpy_h2d(device_ptr, host_p, memory_size);
			} else {
				fastlanes::gpu::memory::device_memcpy_h2d_async(device_ptr, host_p, memory_size, stream);
			}
		} catch (...) {
			// The pool alone owns DMA completion. A failed synchronization keeps
			// the allocation in-use (and staging memory in the tracker).
			try {
				free_device_pointer(device_ptr);
			} catch (const std::exception& error) {
				std::fprintf(stderr, "GPUArray constructor cleanup: %s\n", error.what());
			}
			throw;
		}
	}

public:
	GPUArray(const size_t count) {
		memory_size     = checked_bytes(count);
		allocation_size = memory_size;
		allocate();
	}

	GPUArray(const size_t count, cudaStream_t stream) {
		memory_size     = checked_bytes(count);
		allocation_size = memory_size;
		if (stream != nullptr) {
			allocate(stream);
		} else {
			allocate();
		}
	}

	GPUArray(const size_t count, const T* host_p) {
		memory_size     = checked_bytes(count);
		allocation_size = memory_size;
		allocate();
		copy_from_host(host_p, nullptr);
	}

	GPUArray(const size_t count, const T* host_p, cudaStream_t stream) {
		memory_size     = checked_bytes(count);
		allocation_size = memory_size;
		allocate(stream);
		copy_from_host(host_p, stream);
	}

	GPUArray(const size_t count, const size_t buffer, const T* host_p) {
		memory_size     = checked_bytes(count);
		allocation_size = checked_bytes(count, buffer);
		allocate();
		copy_from_host(host_p, nullptr);
	}

	GPUArray(const size_t count, const size_t buffer, const T* host_p, cudaStream_t stream) {
		memory_size     = checked_bytes(count);
		allocation_size = checked_bytes(count, buffer);
		allocate(stream);
		copy_from_host(host_p, stream);
	}

	GPUArray(const GPUArray&)            = delete;
	GPUArray& operator=(const GPUArray&) = delete;

	GPUArray(GPUArray&& other) noexcept
	    : allocation_size(other.allocation_size)
	    , memory_size(other.memory_size)
	    , device_ptr(other.device_ptr) {
		other.allocation_size = 0;
		other.memory_size     = 0;
		other.device_ptr      = nullptr;
	}

	GPUArray& operator=(GPUArray&& other) {
		if (this != &other) {
			free_device_pointer(device_ptr);
			allocation_size       = other.allocation_size;
			memory_size           = other.memory_size;
			device_ptr            = other.device_ptr;
			other.allocation_size = 0;
			other.memory_size     = 0;
			other.device_ptr      = nullptr;
		}
		return *this;
	}

	~GPUArray() {
		try {
			free_device_pointer(device_ptr);
		} catch (const std::exception& e) { std::fprintf(stderr, "GPUArray destructor: %s\n", e.what()); }
	}

	void copy_to_host(T* host_p) {
		CUDA_SAFE_CALL(cudaMemcpy(host_p, device_ptr, memory_size, cudaMemcpyDeviceToHost));
	}

	T* get() {
		return device_ptr;
	}

	T* release() {
		auto temp  = device_ptr;
		device_ptr = nullptr;
		return temp;
	}
};

} // namespace fastlanes::gpu

#endif // FLS_GPU_MEMORY_GPU_ARRAY_CUH
