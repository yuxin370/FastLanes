#include "fastlens/jpeg_dct_block_major_access.hpp"
#include "jpeg/jpeg_dct_container.hpp"
#include "jpeg/jpeg_dct_metadata.hpp"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

void usage(const char* program) {
	std::cerr << "Usage: " << program << " --inspect MANIFEST\n"
	          << "       " << program << " --inspect-manifest MANIFEST\n"
	          << "       " << program << " --file-crc64 FILE\n";
}

// Use the same parsers and source-identity checks as the online reader. No
// coefficient decoding, CUDA initialization, or source JPEG access is needed.
void inspect_dataset(const std::filesystem::path& path) {
	using namespace fastlens::jpeg;
	const auto            manifest        = read_jpeg_dct_shard_manifest(path);
	const auto            root            = path.parent_path();
	uint64_t              container_bytes = 0, dct_bytes = 0, metadata_bytes = 0, geometry_bytes = 0, group_bytes = 0;
	std::vector<uint64_t> warning_images;
	for (const auto& shard : manifest.shards) {
		const auto member     = root / shard.fls_file_name;
		const auto directory  = detail::read_container_directory(member);
		const auto metadata   = detail::read_container_metadata(member);
		if (!manifest.is_image_major()) {
			auto descriptor = JpegDctBlockMajorAccessDescriptor::Open(member);
			descriptor.ValidateSource(path, shard, member, member);
			(void)descriptor.ValidateAgainstMetadata(metadata, false);
		}
		container_bytes += directory.file_size;
		dct_bytes += directory.sections[0].size;
		group_bytes += directory.sections[1].size;
		metadata_bytes += directory.sections[2].size;
		geometry_bytes += directory.sections[3].size;
		for (size_t local = 0; local < metadata.images.size(); ++local) {
			if (metadata.images[local].warning_count != 0)
				warning_images.push_back(shard.first_global_image_index + local);
		}
	}
	std::cout << "{\"schema_version\":1,\"manifest_version\":1,\"physical_layout\":\""
	          << (manifest.is_image_major() ? kImageMajorLayout : "spatial-major-image-minor") << "\""
	          << ",\"image_count\":" << manifest.image_count << ",\"shard_count\":" << manifest.shards.size()
	          << ",\"rowgroup_vectors\":" << manifest.rowgroup_vectors
	          << ",\"rowgroups_per_shard\":" << manifest.rowgroups_per_shard
	          << ",\"container_file_count\":" << manifest.shards.size() << ",\"container_bytes\":" << container_bytes
	          << ",\"coefficient_bytes\":" << dct_bytes << ",\"metadata_bytes\":" << metadata_bytes
	          << ",\"block_group_bytes\":" << group_bytes << ",\"manifest_bytes\":" << std::filesystem::file_size(path)
	          << ",\"index_bytes\":" << geometry_bytes
	          << ",\"index\":{\"present\":true,\"compatible\":true,\"version\":1},\"jpeg_warning_image_ids\":[";
	for (size_t i = 0; i < warning_images.size(); ++i) {
		if (i)
			std::cout << ',';
		std::cout << warning_images[i];
	}
	std::cout << "]}\n";
}

} // namespace

int main(const int argc, char** argv) try {
	if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
		usage(argv[0]);
		return 0;
	}
	if (argc == 3 && std::string_view(argv[1]) == "--file-crc64") {
		std::cout << std::hex << std::setfill('0') << std::setw(16)
		          << fastlens::jpeg::detail::jpeg_dct_file_crc64(argv[2]) << '\n';
		return 0;
	}
	if (argc == 3 && std::string_view(argv[1]) == "--inspect-manifest") {
		const auto manifest = fastlens::jpeg::read_jpeg_dct_shard_manifest(argv[2]);
		std::cout << "{\"image_count\":" << manifest.image_count << ",\"manifest_version\":" << manifest.version
		          << ",\"shard_count\":" << manifest.shards.size() << "}\n";
		return 0;
	}
	if (argc == 3 && std::string_view(argv[1]) == "--inspect") {
		inspect_dataset(argv[2]);
		return 0;
	}
	usage(argv[0]);
	return 2;
} catch (const std::exception& error) {
	std::cerr << "block-major access tool failed: " << error.what() << '\n';
	return 1;
}
