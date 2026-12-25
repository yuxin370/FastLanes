#include "fastlens/jpeg_dct_block_major_access.hpp"
#include "fastlens/jpeg_dct_block_major_plan.hpp"
#include "jpeg/jpeg_dct_container.hpp"
#include "jpeg/jpeg_dct_metadata.hpp"
#include <chrono>
#include <fstream>
#include <gtest/gtest.h>

using namespace fastlens::jpeg;
namespace {
const auto fixture   = std::filesystem::path(__FILE__).parent_path() / "fixtures/formats/release-v1";
const auto partition = fixture / "partitions/000000.container";

TEST(ContainerV1, MetadataAndSpatialIndexMatchSourceJpegs) {
	const auto manifest = read_jpeg_dct_shard_manifest(fixture / "manifest.bin");
	ASSERT_EQ(manifest.image_count, 4);
	ASSERT_EQ(manifest.shards.size(), 2);
	const auto source = std::filesystem::path(__FILE__).parent_path().parent_path() / "data/example-jpegs";
	for (const auto& entry : manifest.shards) {
		const auto path    = fixture / entry.fls_file_name;
		const auto decoded = detail::read_container_metadata(path);
		auto       index   = JpegDctBlockMajorAccessDescriptor::Open(path);
		index.ValidateSource(fixture / "manifest.bin", entry, path, path);
		EXPECT_EQ(index.ValidateAgainstMetadata(decoded, true).images_checked, entry.image_count);
		for (uint32_t local = 0; local < entry.image_count; ++local) {
			const auto  id       = entry.first_global_image_index + local;
			const auto  jpeg     = read_jpeg_dct_file(source / ("image_" + std::to_string(id) + ".jpg"));
			const auto& expected = jpeg.metadata.images.front();
			const auto& got      = decoded.images[local];
			EXPECT_EQ(got.image_width, expected.image_width);
			EXPECT_EQ(got.image_height, expected.image_height);
			ASSERT_EQ(got.quant_tables.size(), expected.quant_tables.size());
			for (size_t q = 0; q < got.quant_tables.size(); ++q)
				EXPECT_EQ(got.quant_tables[q].values, expected.quant_tables[q].values);
		}
	}
	JpegDctBlockMajorCompactPlanner planner(fixture / "manifest.bin", fixture);
	const auto plan = planner.Plan({{1U, {}, false, "one", "container"}, {3U, {}, false, "three", "container"}});
	EXPECT_FALSE(plan.rowgroups.empty());
	EXPECT_EQ(planner.loaded_descriptor_count(), 2);
}

TEST(ContainerV1, RejectsCorruptDirectoryGeometryAndMatrixReference) {
	const auto path = std::filesystem::temp_directory_path() /
	                  ("fastlens-container-" +
	                   std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".container");
	struct Cleanup {
		std::filesystem::path path;
		~Cleanup() {
			std::filesystem::remove(path);
		}
	} cleanup {path};
	const auto dir   = detail::read_container_directory(partition);
	auto       bytes = detail::read_container_region(partition, {0, dir.file_size});
	auto       write = [&] {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
	};
	bytes[8] ^= 0x40; // FLS version
	write();
	EXPECT_THROW(detail::read_container_directory(path), std::runtime_error);
	bytes[8] ^= 0x40;
	bytes[dir.file_size - 32] ^= 1;
	write();
	EXPECT_THROW(detail::read_container_directory(path), std::runtime_error);
	bytes[dir.file_size - 32] ^= 1;
	bytes[dir.sections[3].offset + 216] ^= 1;
	write();
	EXPECT_THROW(JpegDctBlockMajorAccessDescriptor::Open(path), std::runtime_error);
	bytes[dir.sections[3].offset + 216] ^= 1;
	size_t pos = dir.sections[2].offset + 38;
	auto   u64 = [&](size_t at) {
        uint64_t v = 0;
        for (size_t i = 0; i < 8; ++i)
            v |= uint64_t(bytes[at + i]) << (8 * i);
        return v;
	};
	while (bytes[pos] != 2)
		pos += 10 + u64(pos + 2);
	for (size_t i = 0; i < 4; ++i)
		bytes[pos + 10 + 4 + 16 + i] = 255;
	write();
	EXPECT_THROW(detail::read_container_metadata(path, false), std::runtime_error);
}
} // namespace
