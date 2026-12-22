#pragma once
#include "fastlens/jpeg_dct_storage.hpp"
#include <array>
#include <span>

namespace fastlens::jpeg::detail {
inline constexpr char kImageManifestMagic[] = "FLXIMA01";
inline constexpr char kImageGeometryMagic[] = "FLXIMG01";

struct ContainerRegion {
	uint64_t offset;
	uint64_t size;
};
struct ContainerDirectory {
	uint64_t                       file_size;
	std::array<ContainerRegion, 4> sections; // DCT, block groups, JPEG, geometry
};
ContainerDirectory     read_container_directory(const std::filesystem::path& path);
std::vector<uint8_t>   read_container_region(const std::filesystem::path& path, ContainerRegion region);
JpegDctShardManifest   read_container_manifest(const std::filesystem::path& path);
JpegDctDatasetMetadata read_container_metadata(const std::filesystem::path& path, bool include_block_groups = true);
void                   append_partition_container(const std::filesystem::path&        path,
                                                  const JpegDctShardManifest&         manifest,
                                                  JpegDctShardManifestEntry&          entry,
                                                  const JpegDctDatasetMetadata&       metadata,
                                                  const JpegDctMetadataWriterOptions& options);
std::vector<uint8_t>   build_partition_geometry(const JpegDctShardManifest&      manifest,
                                                  const JpegDctShardManifestEntry& shard,
                                                  const JpegDctDatasetMetadata&    metadata);
} // namespace fastlens::jpeg::detail
