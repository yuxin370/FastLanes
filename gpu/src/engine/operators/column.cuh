// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/engine/operators/column.cuh
// ────────────────────────────────────────────────────────
#ifndef ENGINE_EXECUTION_COLUMN_CUH
#define ENGINE_EXECUTION_COLUMN_CUH

#include "core/data/value_store.cuh"
#include "core/expression.cuh"
#include "engine/config.cuh"

namespace fastlanes::gpu::execution {

ValueStore decompress(const fastlanes::gpu::expression::Expression& expression, const ExecutionConfig& cfg = {});

} // namespace fastlanes::gpu::execution

#endif // ENGINE_EXECUTION_COLUMN_CUH
