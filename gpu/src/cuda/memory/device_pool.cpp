// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/cuda/memory/device_pool.cpp
// ────────────────────────────────────────────────────────
#include "cuda/memory/device_pool.cuh"

namespace fastlanes::gpu::memory {

DevicePool& DevicePool::instance() {
	static DevicePool pool;
	return pool;
}

void* device_malloc(size_t bytes) {
	return DevicePool::instance().alloc(bytes);
}

void* device_malloc_on_stream(size_t bytes, cudaStream_t stream) {
	return DevicePool::instance().alloc_on_stream(bytes, stream);
}

void device_free(void* ptr) {
	DevicePool::instance().free(ptr);
}

void device_release_cached() {
	DevicePool::instance().release_cached();
}

DevicePoolStats device_pool_stats() {
	return DevicePool::instance().stats();
}

PinnedHostPoolStats pinned_host_pool_stats() {
	return DevicePool::instance().pinned_stats();
}

void device_memcpy_h2d(void* dst, const void* src, size_t bytes) {
	DevicePool::instance().copy_h2d(dst, src, bytes);
}

void device_memcpy_h2d_async(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
	DevicePool::instance().copy_h2d_on_stream(dst, src, bytes, stream);
}

void device_memcpy_pinned_h2d_async(void* dst, const void* pinned_src, size_t bytes, cudaStream_t stream) {
	DevicePool::instance().copy_pinned_h2d_on_stream(dst, pinned_src, bytes, stream);
}

void sync_h2d() {
	DevicePool::instance().sync_h2d();
}

void sync_h2d(cudaStream_t source_stream) {
	DevicePool::instance().sync_h2d(source_stream);
}

void complete_h2d(cudaStream_t source_stream) {
	DevicePool::instance().complete_h2d(source_stream);
}

void* alloc_pinned(size_t bytes) {
	return DevicePool::instance().alloc_pinned(bytes);
}

void release_pinned(void* ptr) {
	DevicePool::instance().release_pinned(ptr);
}

} // namespace fastlanes::gpu::memory
