// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/include/fls/gpu/sparse_vector_bundle.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_SPARSE_VECTOR_BUNDLE_HPP
#define FLS_GPU_SPARSE_VECTOR_BUNDLE_HPP

#include <filesystem>

namespace fastlanes::gpu::format {

std::filesystem::path sparse_vector_bundle_path(const std::filesystem::path& fls_path);
void write_sparse_vector_bundle(const std::filesystem::path& fls_path, const std::filesystem::path& bundle_path);

} // namespace fastlanes::gpu::format

#endif // FLS_GPU_SPARSE_VECTOR_BUNDLE_HPP
