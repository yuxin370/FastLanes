// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/engine/workset/model.cuh
// ────────────────────────────────────────────────────────
#ifndef ENGINE_RUNTIME_WORKSET_MODEL_CUH
#define ENGINE_RUNTIME_WORKSET_MODEL_CUH

#include "core/data/model.cuh"
#include "cuda/memory/cuda_raii.cuh"
#include "cuda/memory/upload_metrics.cuh"
#include "engine/config.cuh"
#include "engine/operators/batch.cuh"
#include "engine/operators/expr_ops.cuh"
#include <memory>
#include <optional>
#include <vector>

namespace fastlanes::gpu::runtime {

using fastlanes::gpu::execution::add_expression_to_batch;
using fastlanes::gpu::execution::ExecutionConfig;

struct DeviceScatterCopy {
	const std::byte* source      = nullptr;
	std::byte*       destination = nullptr;
	size_t           size        = 0;
};

struct PendingDeviceScatter {
	std::shared_ptr<const fastlanes::gpu::execution::PackedRowgroupDevicePayload> payload;
	std::byte*                                                                    device_packed  = nullptr;
	std::byte*                                                                    device_logical = nullptr;
	size_t                                                                        copy_begin     = 0;
};

struct WorksetBuffers {
	using HostBatches =
	    typename fastlanes::gpu::execution::BatchSetFromList<fastlanes::gpu::execution::SupportedTypes>::type;
	using DeviceBatches =
	    typename fastlanes::gpu::execution::DeviceBatchSetFromList<fastlanes::gpu::execution::SupportedTypes>::type;

	HostBatches                                          host_batches;
	DeviceBatches                                        device_batches;
	std::unique_ptr<fastlanes::gpu::memory::DeviceArena> chunk_arena;
	size_t                                               payload_arena_bytes = 0;
	std::vector<DeviceScatterCopy>                       device_scatter_copies;
	std::vector<PendingDeviceScatter>                    pending_device_scatters;
	DeviceScatterCopy*                                   d_device_scatter_copies = nullptr;
};

struct WorksetOutputs {
	std::optional<GPUArray<uint8_t>> arena;
	size_t                           capacity_bytes         = 0;
	size_t                           minimum_capacity_bytes = 0;
	size_t                           used_bytes             = 0;
	bool                             required               = false;
};

struct WorksetSlots {
	std::vector<fastlanes::gpu::execution::MixedWorkSlot>             mixed;
	std::vector<fastlanes::gpu::execution::MixedWorkSlot>             scalar_tail_mixed;
	std::optional<GPUArray<fastlanes::gpu::execution::MixedWorkSlot>> owned;
	std::optional<GPUArray<fastlanes::gpu::execution::MixedWorkSlot>> owned_scalar_tail;
	fastlanes::gpu::execution::MixedWorkSlot*                         d             = nullptr;
	fastlanes::gpu::execution::MixedWorkSlot*                         d_scalar_tail = nullptr;

	void reserve_host_slots(const size_t mixed_required, const size_t scalar_tail_required) {
		if (mixed_required > mixed.capacity()) {
			mixed.reserve(mixed_required);
		}
		if (scalar_tail_required > scalar_tail_mixed.capacity()) {
			scalar_tail_mixed.reserve(scalar_tail_required);
		}
	}
};

struct WorksetTransfer {
	fastlanes::gpu::memory::CudaStream h2d_stream;
	fastlanes::gpu::memory::CudaStream compute_stream;
	fastlanes::gpu::memory::CudaStream d2h_stream;
	fastlanes::gpu::memory::CudaEvent  h2d_ready_event;
	fastlanes::gpu::memory::CudaEvent  timing_queued_event;
	fastlanes::gpu::memory::CudaEvent  timing_start_event;
	fastlanes::gpu::memory::CudaEvent  timing_stop_event;
	// CUDA stream priorities are device-defined: numerically smaller values are
	// higher priority. Set before creating persistent workset streams.
	int stream_priority = 0;
};

struct ExecutionWorkset {
	// Destroy streams last. Retained arenas free their allocations on the
	// original stream when a reusable decode context goes out of scope.
	WorksetTransfer transfer;
	WorksetBuffers  buffers;
	WorksetOutputs  outputs;
	WorksetSlots    slots;
};

} // namespace fastlanes::gpu::runtime

#endif // ENGINE_RUNTIME_WORKSET_MODEL_CUH
