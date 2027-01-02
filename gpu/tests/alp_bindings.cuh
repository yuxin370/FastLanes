// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/tests/alp_bindings.cuh
// ────────────────────────────────────────────────────────
#ifndef ALP_BINDINGS_CUH
#define ALP_BINDINGS_CUH

#include "alp.hpp"
#include "codecs/decode/alp.cuh"
#include <cstddef>
#include <cstdint>

namespace fastlanes::gpu::codec::alp {

template <typename T>
fastlanes::gpu::codec::host::ALPColumn<T> encode(const T* input_array, const size_t n_elements);

} // namespace fastlanes::gpu::codec::alp

#endif // ALP_BINDINGS_CUH
