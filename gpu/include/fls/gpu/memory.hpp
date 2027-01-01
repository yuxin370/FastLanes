// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/include/fls/gpu/memory.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_MEMORY_HPP
#define FLS_GPU_MEMORY_HPP

#include <cstddef>
#include <cuda_runtime_api.h>

namespace fastlanes::gpu::memory {

struct DevicePoolStats {
	size_t in_use_bytes          = 0;
	size_t peak_in_use_bytes     = 0;
	size_t cached_bytes          = 0; // includes non-reusable pending frees
	size_t allocation_requests   = 0;
	size_t cuda_allocation_count = 0;
	size_t cuda_allocation_bytes = 0;
};

struct PinnedHostPoolStats {
	size_t in_use_bytes          = 0;
	size_t peak_in_use_bytes     = 0;
	size_t cached_bytes          = 0; // includes non-reusable pending frees
	size_t allocation_requests   = 0;
	size_t cuda_allocation_count = 0;
	size_t cuda_allocation_bytes = 0;
};

// The GPU library owns both pools. Pair device_malloc* with device_free
// and alloc_pinned with release_pinned, including across shared libraries.
void*               device_malloc(size_t bytes);
void*               device_malloc_on_stream(size_t bytes, cudaStream_t stream);
void                device_free(void* ptr);
void                device_release_cached();
DevicePoolStats     device_pool_stats();
PinnedHostPoolStats pinned_host_pool_stats();
void                device_memcpy_h2d(void* dst, const void* src, size_t bytes);
void                device_memcpy_h2d_async(void* dst, const void* src, size_t bytes, cudaStream_t stream);
void  device_memcpy_pinned_h2d_async(void* dst, const void* pinned_src, size_t bytes, cudaStream_t stream);
void  sync_h2d();
void  sync_h2d(cudaStream_t source_stream);
void  complete_h2d(cudaStream_t source_stream);
void* alloc_pinned(size_t bytes);
void  release_pinned(void* ptr);

} // namespace fastlanes::gpu::memory

#endif // FLS_GPU_MEMORY_HPP
