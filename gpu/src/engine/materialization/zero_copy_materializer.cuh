// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/engine/materialization/zero_copy_materializer.cuh
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_ENGINE_FORMAT_ZERO_COPY_MATERIALIZER_CUH
#define FLS_GPU_ENGINE_FORMAT_ZERO_COPY_MATERIALIZER_CUH

#include "format/rowgroup_io.cuh"

namespace fastlanes::gpu::format::detail {

void     release_transient_materialized_rowgroup(Rowgroup& rowgroup);
Rowgroup make_owning_rowgroup(Rowgroup rowgroup);
Rowgroup materialize_zero_copy_rowgroup(ZeroCopyRowgroup zero_copy);

} // namespace fastlanes::gpu::format::detail

#endif // FLS_GPU_ENGINE_FORMAT_ZERO_COPY_MATERIALIZER_CUH
