#ifndef FASTLENS_STABLE_HPP
#define FASTLENS_STABLE_HPP

// Canonical stable C++ umbrella. Direct-DCT's model-facing stable API is the
// fastlens.torch facade; raw native CUDA/device contracts require an explicit
// advanced or diagnostics include.
#define FASTLENS_STABLE_API 1

#include "fastlens/config.hpp"
#include "fls/gpu/errors.hpp"
#include "fls/gpu/reader.hpp"

namespace fastlens {
using fastlanes::gpu::AdvancedOptions;
using fastlanes::gpu::ColumnView;
using fastlanes::gpu::DataType;
using fastlanes::gpu::DecompressOptions;
using fastlanes::gpu::Reader;
using fastlanes::gpu::RowgroupView;
using fastlanes::gpu::Table;
using fastlanes::gpu::TableDecompressionScope;
using fastlanes::gpu::UnsupportedFormatError;
using fastlanes::gpu::decompress_table;
} // namespace fastlens

#endif // FASTLENS_STABLE_HPP
