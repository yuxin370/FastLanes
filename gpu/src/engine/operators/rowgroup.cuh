// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/engine/operators/rowgroup.cuh
// ────────────────────────────────────────────────────────
#ifndef ENGINE_EXECUTION_ROWGROUP_CUH
#define ENGINE_EXECUTION_ROWGROUP_CUH

#include "codecs/encodings/all.cuh"
#include "core/data/model.cuh"
#include "core/expression.cuh"
#include "engine/config.cuh"
#include "format/reader.cuh"

namespace fastlanes::gpu::execution {

void free_rowgroup(Rowgroup& rowgroup);

RowgroupData decompress_rowgroup(std::vector<fastlanes::gpu::expression::Expression>& expressions,
                                 const ExecutionConfig&                               cfg = {});
RowgroupData decompress_rowgroup(const std::vector<fastlanes::gpu::expression::Expression>& expressions,
                                 const ExecutionConfig&                                     cfg = {});

} // namespace fastlanes::gpu::execution

#endif // ENGINE_EXECUTION_ROWGROUP_CUH
