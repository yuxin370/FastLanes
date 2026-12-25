#include "jpeg/jpeg_dct_container.hpp"
#include "format/compact_descriptor_v3.hpp"
#include "jpeg/container_table.hpp"
#include "jpeg/jpeg_dct_metadata.hpp"
#include "jpeg/jpeg_dct_order.hpp"
#include <algorithm>
#include <cstring>
#include <fls/connection.hpp>
#include <fls/file/file_header.hpp>
#include <fls/table/memory_table.hpp>
#include <fls/table/rowgroup.hpp>
#include <fstream>
#include <iomanip>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>

namespace fastlens::jpeg::detail {
namespace {
using Bytes = std::span<const uint8_t>;
Bytes slice(Bytes bytes, uint64_t offset, uint64_t length) {
	if (offset > bytes.size() || length > bytes.size() - offset)
		throw std::runtime_error("container: truncated field or section");
	return bytes.subspan(offset, length);
}
template <class T>
T get(Bytes bytes, size_t offset) {
	const auto field = slice(bytes, offset, sizeof(T));
	using U          = std::make_unsigned_t<T>;
	U value          = 0;
	for (size_t i = 0; i < sizeof(T); ++i)
		value |= static_cast<U>(field[i]) << (i * 8);
	return static_cast<T>(value);
}
template <class T>
void put(std::vector<uint8_t>& bytes, T value) {
	for (size_t i = 0; i < sizeof(T); ++i)
		bytes.push_back(static_cast<uint8_t>(value >> (i * 8)));
}
void append(std::vector<uint8_t>& out, Bytes bytes) {
	out.insert(out.end(), bytes.begin(), bytes.end());
}
bool magic(Bytes bytes, const char* expected) {
	return bytes.size() >= 8 && std::memcmp(bytes.data(), expected, 8) == 0;
}
} // namespace

std::vector<uint8_t> read_container_region(const std::filesystem::path& path, ContainerRegion region) {
	std::ifstream in(path, std::ios::binary | std::ios::ate);
	if (!in || in.tellg() < 0 || region.offset > uint64_t(in.tellg()) ||
	    region.size > uint64_t(in.tellg()) - region.offset)
		throw std::runtime_error("container: invalid file region: " + path.string());
	std::vector<uint8_t> out(region.size);
	in.seekg(region.offset);
	if (!in.read(reinterpret_cast<char*>(out.data()), out.size()))
		throw std::runtime_error("container: cannot read " + path.string());
	return out;
}

ContainerDirectory read_container_directory(const std::filesystem::path& path) {
	ContainerDirectory out {std::filesystem::file_size(path), {}};
	if (out.file_size < 144)
		throw std::runtime_error("container: short file");
	const auto directory = read_container_region(path, {out.file_size - 96, 96});
	if (!magic(Bytes(directory).subspan(64), "FLXDIR01"))
		throw std::runtime_error("container: unsupported directory");
	fastlanes::FileHeader header {};
	const auto bytes = read_container_region(path, {0, sizeof(header)});
	std::memcpy(&header, bytes.data(), sizeof(header));
	if (const auto status = header.Validate(); !status.success)
		throw std::runtime_error(std::string(fastlanes::Status::message_for(status.code)));
	uint64_t end = 0;
	for (size_t i = 0; i < 4; ++i) {
		auto& r = out.sections[i];
		r       = {get<uint64_t>(directory, i * 16), get<uint64_t>(directory, i * 16 + 8)};
		if (r.offset < end || r.offset > out.file_size - 96 || r.size > out.file_size - 96 - r.offset)
			throw std::runtime_error("container: section bounds");
		end = r.offset + r.size;
	}
	if (out.sections[0].offset != 0 || out.sections[0].size < 48 || out.sections[3].offset % 4096 ||
	    out.sections[3].size < 216 || end != out.file_size - 96)
		throw std::runtime_error("container: invalid DCT or geometry region");
	const auto footer = read_container_region(path, {out.sections[0].size - 24, 24});
	if (!std::equal(footer.begin(), footer.end(), directory.begin() + 72) ||
	    !magic(Bytes(footer).subspan(16), "FastLane"))
		throw std::runtime_error("container: inconsistent FLS footers");
	return out;
}

JpegDctShardManifest read_container_manifest(const std::filesystem::path& path) {
	const auto bytes = read_container_region(path, {0, std::filesystem::file_size(path)});
	const auto count = get<uint32_t>(bytes, 8);
	const bool image_major = magic(bytes, kImageManifestMagic);
	if (!count || (!image_major && !magic(bytes, "FLXMAN01")) || bytes.size() != 52ULL + count * 32ULL)
		throw std::runtime_error("container: manifest length or version");
	JpegDctShardManifest result;
	std::copy(bytes.begin() + 20, bytes.begin() + 52, result.source_order_sha256.begin());
	result.physical_layout     = image_major ? kImageMajorLayout : kBlockMajorLayout;
	result.image_count         = get<uint64_t>(bytes, 12);
	result.rowgroups_per_shard = 0;
	uint64_t first             = 0;
	for (uint32_t i = 0; i < count; ++i) {
		const auto                rec = slice(bytes, 52ULL + i * 32ULL, 32);
		JpegDctShardManifestEntry entry;
		entry.shard_id                 = get<uint32_t>(rec, 0);
		entry.first_global_image_index = get<uint64_t>(rec, 4);
		entry.image_count              = get<uint32_t>(rec, 12);
		entry.fls_file_size            = get<uint64_t>(rec, 16);
		entry.geometry_file_size       = get<uint64_t>(rec, 24);
		if (entry.shard_id != i || entry.first_global_image_index != first || !entry.image_count ||
		    first > result.image_count || entry.image_count > result.image_count - first)
			throw std::runtime_error("container: manifest image range");
		std::ostringstream name;
		name << "partitions/" << std::setw(6) << std::setfill('0') << i << ".container";
		entry.fls_file_name = entry.metadata_file_name = name.str();
		const auto member                              = path.parent_path() / entry.fls_file_name;
		const auto root                                = std::filesystem::weakly_canonical(path.parent_path());
		const auto relative = std::filesystem::weakly_canonical(member).lexically_relative(root);
		if (relative.empty() || *relative.begin() == "..")
			throw std::runtime_error("container: partition escapes dataset root");
		const auto dir  = read_container_directory(member);
		auto       head = read_container_region(member, {dir.sections[3].offset, 216});
		if (dir.file_size != entry.fls_file_size || dir.sections[3].size != entry.geometry_file_size ||
		    !magic(head, image_major ? kImageGeometryMagic : "GALPBMA\0") || get<uint16_t>(head, 8) != 1 ||
		    get<uint16_t>(head, 10) != 216 || get<uint64_t>(head, 16) != entry.geometry_file_size ||
		    get<uint64_t>(head, 80) != first || get<uint32_t>(head, 88) != i ||
		    get<uint32_t>(head, 92) != entry.image_count)
			throw std::runtime_error("container: manifest and geometry disagree");
		if (image_major) {
			const auto crc = get<uint64_t>(head, 24);
			std::fill(head.begin() + 24, head.begin() + 32, 0);
			if (head.size() != entry.geometry_file_size || jpeg_dct_bytes_crc64(head) != crc ||
			    get<uint32_t>(head, 12) != 3 || get<uint32_t>(head, 96) != 1 ||
			    get<uint32_t>(head, 100) != result.vector_size || get<uint32_t>(head, 112) != 0 ||
			    dir.sections[1].size || get<uint64_t>(head, 200) != 0)
				throw std::runtime_error("container: invalid image-major geometry header");
			entry.payload_crc64 = get<uint64_t>(head, 64);
		}
		entry.rowgroup_count        = get<uint32_t>(head, 104);
		entry.block_group_count     = get<uint32_t>(head, 112);
		entry.metadata_file_size    = dir.sections[2].size;
		entry.block_group_file_size = dir.sections[1].size;
		entry.real_row_count        = get<uint64_t>(head, 168);
		entry.physical_row_count    = get<uint64_t>(head, 176);
		if (entry.physical_row_count < entry.real_row_count)
			throw std::runtime_error("container: row counts");
		entry.padding_row_count = entry.physical_row_count - entry.real_row_count;
		entry.metadata_crc64    = get<uint64_t>(head, 184);
		entry.block_group_crc64 = get<uint64_t>(head, 200);
		if (!std::equal(result.source_order_sha256.begin(), result.source_order_sha256.end(), head.begin() + 32) ||
		    get<uint64_t>(head, 72) != dir.sections[0].size || get<uint64_t>(head, 192) != dir.sections[2].size ||
		    get<uint64_t>(head, 208) != dir.sections[1].size)
			throw std::runtime_error("container: region sizes or source-order binding");
		const auto vectors = get<uint32_t>(head, 96);
		if (i && vectors != result.rowgroup_vectors)
			throw std::runtime_error("container: inconsistent rowgroup capacity");
		result.rowgroup_vectors    = vectors;
		result.rowgroups_per_shard = std::max(result.rowgroups_per_shard, entry.rowgroup_count);
		first += entry.image_count;
		result.shards.push_back(std::move(entry));
	}
	if (first != result.image_count)
		throw std::runtime_error("container: manifest image count");
	return result;
}

static void read_image_groups(const std::filesystem::path& path, Bytes head, JpegDctDatasetMetadata& metadata) {
	const auto descriptor = format::CompactDescriptorV3::Open(path);
	if (descriptor.image_count() != metadata.images.size() || descriptor.image_count() != get<uint32_t>(head, 92) ||
	    descriptor.rowgroup_count() != get<uint32_t>(head, 104) ||
	    descriptor.payload_crc64() != get<uint64_t>(head, 64) || descriptor.vector_size() != fastlanes::CFG::VEC_SZ ||
	    descriptor.column_count() != 64 ||
	    descriptor.spatial_order() != static_cast<uint32_t>(JpegDctSpatialOrder::kTiledZ32))
		throw std::runtime_error("container: image-major DCT descriptor disagrees with geometry");

	metadata.image_group_index.reserve(metadata.images.size());
	uint64_t rows = 0;
	for (size_t i = 0; i < metadata.images.size(); ++i) {
		const auto image = descriptor.image(i);
		uint32_t   count = 0;
		for (const auto& c : metadata.images[i].components) {
			if (!c.present)
				continue;
			if (count >= image.component_count)
				throw std::runtime_error("container: missing image-major component");
			const auto grid = descriptor.component(image.first_component + count++);
			if (grid.semantic_slot_id != c.semantic_slot_id || grid.component_index != c.local_component_index ||
			    grid.width_in_blocks != c.width_in_blocks || grid.height_in_blocks != c.height_in_blocks)
				throw std::runtime_error("container: image-major component grid mismatch");
		}
		if (count != image.component_count ||
		    image.rowgroup_count != (image.real_row_count - 1) / descriptor.vector_size() + 1)
			throw std::runtime_error("container: inconsistent image-major vector count");
		metadata.image_group_index.push_back({image.first_physical_row, image.real_row_count, image.first_rowgroup});
		rows += image.real_row_count;
	}
	if (rows != get<uint64_t>(head, 168) || rows != get<uint64_t>(head, 176))
		throw std::runtime_error("container: image-major row totals");
}

JpegDctDatasetMetadata read_container_metadata(const std::filesystem::path& path, bool include_block_groups) {
	const auto dir  = read_container_directory(path);
	const auto jpeg = read_container_region(path, dir.sections[2]);
	const auto head = read_container_region(path, {dir.sections[3].offset, 216});
	if (get<uint64_t>(head, 184) != jpeg_dct_bytes_crc64(jpeg) || get<uint64_t>(head, 192) != jpeg.size())
		throw std::runtime_error("container: JPEG configuration CRC64 or size");
	auto metadata = read_jpeg_dct_metadata_bytes(jpeg);
	const bool image_major = metadata.row_ordering == JpegDctRowOrdering::kDatasetImageMajorComponentBlockMajor;
	if (!magic(head, image_major ? kImageGeometryMagic : "GALPBMA\0"))
		throw std::runtime_error("container: JPEG and geometry layouts disagree");
	if (image_major) {
		read_image_groups(path, head, metadata);
		return metadata;
	}
	if (!include_block_groups)
		return metadata;
	const auto groups = read_container_region(path, dir.sections[1]);
	if (get<uint64_t>(head, 200) != jpeg_dct_bytes_crc64(groups) || get<uint64_t>(head, 208) != groups.size())
		throw std::runtime_error("container: block-group CRC64 or size");
	fastlanes::Connection connection;
	FileTable             table(path, dir.sections[1].offset, dir.sections[1].size, connection);
	uint64_t              row = 0;
	std::map<uint32_t, std::pair<uint32_t, uint32_t>> dimensions;
	for (const auto& c : metadata.semantic_components)
		dimensions.emplace(c.semantic_slot_id, std::pair {c.width_in_blocks, c.height_in_blocks});
	const auto order = metadata.z_curve_block_order ? JpegDctSpatialOrder::kZOrder : JpegDctSpatialOrder::kRaster;
	for (size_t r = 0; r < table.rowgroup_count(); ++r) {
		const auto rg = table.get_rowgroup_reader(r)->materialize();
		if (rg->internal_rowgroup.size() != 6)
			throw std::runtime_error("container: block-group column count");
		std::array<std::vector<uint32_t>, 6> cols;
		for (size_t c = 0; c < 6; ++c) {
			std::visit(
			    [&](const auto& ptr) {
				    if constexpr (requires { ptr->data.data(); }) {
					    using V = typename std::remove_reference_t<decltype(ptr->data)>::value_type;
					    if constexpr (std::is_integral_v<V>) {
						    if (ptr->data.size() < rg->m_descriptor.m_n_tuples)
							    throw std::runtime_error("container: block-group column length");
						    cols[c].assign(ptr->data.begin(),
						                   ptr->data.begin() +
						                       static_cast<std::ptrdiff_t>(rg->m_descriptor.m_n_tuples));
						    return;
					    }
				    }
				    throw std::runtime_error("container: block-group column type");
			    },
			    rg->internal_rowgroup[c]);
		}
		for (size_t i = 0; i < rg->m_descriptor.m_n_tuples; ++i) {
			const auto [width, height] = dimensions.at(cols[0][i]);
			JpegDctBlockGroupIndex group;
			group.semantic_slot_id = cols[0][i];
			group.block_x          = cols[1][i];
			group.block_y          = cols[2][i];
			group.z_order_index =
			    static_cast<uint32_t>(block_order_rank(width, height, group.block_x, group.block_y, order));
			group.row_start             = row;
			group.row_count             = cols[3][i];
			group.fls_rowgroup_index    = cols[4][i];
			group.row_start_in_rowgroup = cols[5][i];
			metadata.block_group_index.push_back(group);
			row += group.row_count;
		}
	}
	if (metadata.block_group_index.size() != get<uint32_t>(head, 112) || row != get<uint64_t>(head, 168))
		throw std::runtime_error("container: block-group totals");
	return metadata;
}

static std::vector<uint8_t> encode_block_groups(const std::filesystem::path&  path,
                                                const JpegDctDatasetMetadata& metadata) {
	const auto group_path = std::filesystem::path(path.string() + ".groups.tmp");
	struct Cleanup {
		std::filesystem::path path;
		~Cleanup() {
			std::error_code ignored;
			std::filesystem::remove(path, ignored);
		}
	} cleanup {group_path};
	std::array<std::vector<uint32_t>, 6> cols;
	for (const auto& g : metadata.block_group_index) {
		cols[0].push_back(g.semantic_slot_id);
		cols[1].push_back(g.block_x);
		cols[2].push_back(g.block_y);
		cols[3].push_back(g.row_count);
		cols[4].push_back(g.fls_rowgroup_index);
		cols[5].push_back(g.row_start_in_rowgroup);
	}
	const std::array<std::string, 6> names {
	    "semantic_slot", "block_x", "block_y", "row_count", "fls_rowgroup", "row_start_in_rowgroup"};
	std::vector<fastlanes::MemoryColumn> columns;
	for (size_t i = 0; i < 6; ++i)
		columns.push_back({names[i], std::span<const uint32_t>(cols[i])});
	fastlanes::Connection connection;
	connection.inline_footer();
	connection.set_n_vectors_per_rowgroup(128).read_memory(columns).to_fls(group_path);
	return read_container_region(group_path, {0, std::filesystem::file_size(group_path)});
}

void append_partition_container(const std::filesystem::path&        path,
                                const JpegDctShardManifest&         manifest,
                                JpegDctShardManifestEntry&          entry,
                                const JpegDctDatasetMetadata&       metadata,
                                const JpegDctMetadataWriterOptions& options) {
	const uint64_t dct_size = std::filesystem::file_size(path);
	const auto     footer   = read_container_region(path, {dct_size - 24, 24});
	const auto     groups   = manifest.is_image_major() ? std::vector<uint8_t> {} : encode_block_groups(path, metadata);
	const auto jpeg                = serialize_jpeg_dct_metadata(metadata, options);
	entry.fls_file_size            = dct_size;
	entry.metadata_file_size       = jpeg.size();
	entry.metadata_crc64           = jpeg_dct_bytes_crc64(jpeg);
	entry.block_group_file_size    = groups.size();
	entry.block_group_crc64        = jpeg_dct_bytes_crc64(groups);
	const auto     geometry            = build_partition_geometry(manifest, entry, metadata);
	const uint64_t jpeg_offset     = dct_size + groups.size();
	const uint64_t geometry_offset = (jpeg_offset + jpeg.size() + 4095) / 4096 * 4096;
	std::ofstream  out(path, std::ios::binary | std::ios::app);
	out.exceptions(std::ios::badbit | std::ios::failbit);
	const auto write = [&](std::span<const uint8_t> bytes) {
		out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
	};
	write(groups);
	write(jpeg);
	write(std::vector<uint8_t>(geometry_offset - jpeg_offset - jpeg.size()));
	write(geometry);
	std::vector<uint8_t> directory;
	for (const auto value : std::array<uint64_t, 8> {
	         0, dct_size, dct_size, groups.size(), jpeg_offset, jpeg.size(), geometry_offset, geometry.size()})
		put(directory, value);
	append(directory, Bytes(reinterpret_cast<const uint8_t*>("FLXDIR01"), 8));
	write(directory);
	write(footer);
	out.close();
	entry.geometry_file_size = geometry.size();
	entry.fls_file_size      = std::filesystem::file_size(path);
}
} // namespace fastlens::jpeg::detail
