#ifndef FASTLENS_JPEG_DCT_CUDA_INTERNAL_CUH
#define FASTLENS_JPEG_DCT_CUDA_INTERNAL_CUH

#include "fls/gpu/cuda/memory/gpu_array.cuh"
#include "jpeg/jpeg_dct_device_runtime.hpp"
#include "jpeg/jpeg_dct_kernel_types.cuh"
#include "jpeg/jpeg_dct_policy.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace fastlanes::gpu::execution {
struct Rowgroup;
}

namespace fastlens::jpeg::detail {

struct JpegDctDeviceResolvedProjection {
	std::vector<JpegDctDeviceProjectionItem> items;
	std::vector<uint8_t>                     active_physical_coefficients;
};

size_t resolve_physical_coefficient_column(const fastlanes::gpu::execution::Rowgroup& rowgroup, size_t logical_coeff_idx);
JpegDctDeviceResolvedProjection
resolve_projection_physical_columns(const fastlanes::gpu::execution::Rowgroup&                rowgroup,
                                    const std::vector<JpegDctDeviceProjectionItem>& projection_items);

struct JpegDctDeviceDecodedRowgroupCacheKey {
	uint32_t shard_id       = 0;
	uint32_t rowgroup_index = 0;

	bool operator==(const JpegDctDeviceDecodedRowgroupCacheKey& other) const noexcept {
		return shard_id == other.shard_id && rowgroup_index == other.rowgroup_index;
	}
};

struct JpegDctDeviceDecodedRowgroupCacheKeyHash {
	size_t operator()(const JpegDctDeviceDecodedRowgroupCacheKey& key) const noexcept {
		uint64_t h = static_cast<uint64_t>(key.shard_id) * 0x9e3779b185ebca87ULL;
		h ^= static_cast<uint64_t>(key.rowgroup_index) + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
		return static_cast<size_t>(h);
	}
};

struct JpegDctDeviceDecodedRowgroupCacheEntry {
	uint32_t                         rows        = 0;
	size_t                           bytes       = 0;
	uint64_t                         last_access = 0;
	std::optional<fastlanes::gpu::GPUArray<int16_t>> blocks;
};

struct JpegDctDeviceDecodedRowgroupCache {
	void                 set_capacity(size_t bytes);
	void                 clear();
	void                 insert_ready_entry(const JpegDctDeviceDecodedRowgroupCacheKey&             key,
	                                        std::unique_ptr<JpegDctDeviceDecodedRowgroupCacheEntry> entry,
	                                        JpegDctDeviceCacheStats&                                batch_cache_stats);
	[[nodiscard]] size_t capacity_bytes() const noexcept;
	[[nodiscard]] size_t resident_bytes() const noexcept;
	[[nodiscard]] size_t resident_rowgroups() const noexcept;

	size_t   capacity = 0;
	size_t   resident = 0;
	uint64_t clock    = 0;
	std::unordered_map<JpegDctDeviceDecodedRowgroupCacheKey,
	                   std::unique_ptr<JpegDctDeviceDecodedRowgroupCacheEntry>,
	                   JpegDctDeviceDecodedRowgroupCacheKeyHash>
	    entries;
};

bool                              has_decoded_cache_entry(const JpegDctDeviceDecodedRowgroupCache*    cache,
                                                          const JpegDctDeviceDecodedRowgroupCacheKey& key);
JpegDctDeviceRowgroupPrefetchPlan plan_jpeg_dct_rowgroup_prefetch(const JpegDctDeviceShardPlan&              shard,
                                                                  const JpegDctDeviceDecodedRowgroupCache*   cache,
                                                                  const JpegDctDeviceRowgroupPrefetchConfig& config,
                                                                  size_t effective_decode_batch_rowgroups);

} // namespace fastlens::jpeg::detail

#endif // FASTLENS_JPEG_DCT_CUDA_INTERNAL_CUH
