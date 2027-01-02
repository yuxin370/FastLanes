// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/engine/materialization/selected_vector_compactor.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_ENGINE_MATERIALIZATION_SELECTED_VECTOR_COMPACTOR_HPP
#define FLS_GPU_ENGINE_MATERIALIZATION_SELECTED_VECTOR_COMPACTOR_HPP

#include "core/data/model.cuh"
#include <cstdint>
#include <vector>

namespace fastlanes::gpu::runtime {

void compact_selected_vectors(fastlanes::gpu::execution::Rowgroup& rowgroup,
                              const std::vector<uint32_t>&         selected_vectors);

} // namespace fastlanes::gpu::runtime

#endif
