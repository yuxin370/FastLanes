// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/io/csv_writer.cuh
// ────────────────────────────────────────────────────────
#ifndef ENGINE_IO_TO_CSV_CUH
#define ENGINE_IO_TO_CSV_CUH

#include "core/expression.cuh"
#include "engine/table/table.cuh"
#include <filesystem>
#include <optional>
#include <ostream>

namespace fastlanes::gpu::io {

void read_table_to_csv(const std::filesystem::path&                               fls_path,
                       std::ostream&                                              out,
                       bool                                                       write_header,
                       const fastlanes::gpu::execution::TableDecompressionConfig& table_cfg = {},
                       const std::optional<size_t>&                               rowgroup  = std::nullopt);

} // namespace fastlanes::gpu::io

#endif // ENGINE_IO_TO_CSV_CUH
