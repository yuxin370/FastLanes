// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/cuda/launch/launch.cuh
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_CUDA_LAUNCH_LAUNCH_CUH
#define FLS_GPU_CUDA_LAUNCH_LAUNCH_CUH

#include "engine/workset/model.cuh"
#include "engine/workset/streams.cuh"

namespace fastlanes::gpu::runtime {

using fastlanes::gpu::execution::ExecutionConfig;

struct AsyncWorksetRun {
	cudaStream_t                       stream                 = nullptr;
	fastlanes::gpu::memory::CudaEvent* queued                 = nullptr;
	fastlanes::gpu::memory::CudaEvent* start                  = nullptr;
	fastlanes::gpu::memory::CudaEvent* stop                   = nullptr;
	double                             elapsed_ms             = 0.0;
	double                             pre_kernel_event_ms    = 0.0;
	double                             event_sync_wall_ms     = 0.0;
	double                             timing_event_create_ms = 0.0;
	double                             warmup_wall_ms         = 0.0;
	bool                               active                 = false;
};

AsyncWorksetRun run_workset_async(ExecutionWorkset&      workset,
                                  const uint32_t         samples,
                                  const ExecutionConfig& cfg,
                                  size_t*                out_grid     = nullptr,
                                  size_t*                out_launches = nullptr,
                                  const bool             warmup       = false);
bool            workset_run_is_ready(const AsyncWorksetRun& handle);
void            wait_workset_async(AsyncWorksetRun& handle);
double          run_workset(ExecutionWorkset&      workset,
                            const uint32_t         samples,
                            const ExecutionConfig& cfg,
                            size_t*                out_grid     = nullptr,
                            size_t*                out_launches = nullptr,
                            const bool             warmup       = false);

} // namespace fastlanes::gpu::runtime

#endif // FLS_GPU_CUDA_LAUNCH_LAUNCH_CUH
