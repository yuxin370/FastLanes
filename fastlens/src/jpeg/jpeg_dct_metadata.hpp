#ifndef FASTLENS_JPEG_DCT_METADATA_HPP
#define FASTLENS_JPEG_DCT_METADATA_HPP

#include "fastlens/jpeg_dct_format.hpp"
#include "fastlens/jpeg_dct_storage.hpp"
#include <filesystem>
#include <span>

namespace fastlens::jpeg::detail {

JpegDctDatasetMetadata read_jpeg_dct_metadata_bytes(std::vector<uint8_t> bytes);
std::vector<uint8_t>   serialize_jpeg_dct_metadata(const JpegDctDatasetMetadata&       metadata,
                                                   const JpegDctMetadataWriterOptions& options);
uint64_t               jpeg_dct_bytes_crc64(std::span<const uint8_t> bytes);

JpegDctDatasetMetadata read_jpeg_dct_metadata_file(const std::filesystem::path& path);
JpegDctShardManifest   read_jpeg_dct_shard_manifest_file(const std::filesystem::path& path);
uint64_t              jpeg_dct_file_crc64(const std::filesystem::path& path);

} // namespace fastlens::jpeg::detail

#endif // FASTLENS_JPEG_DCT_METADATA_HPP
