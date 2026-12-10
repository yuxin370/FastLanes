// Experiment-only CPU bridge. Binary stdin/out is an IPC buffer, not a dataset format.
#include "fastlens/jpeg_dct_block_major_access.hpp"
#include "fastlens/jpeg_dct_storage.hpp"
#include "fls/connection.hpp"
#include "fls/json/nlohmann/json.hpp"
#include "fls/table/memory_table.hpp"
#include "format/read_columns.hpp"
#include "format/write_fls.hpp"
#include "jpeg/jpeg_dct_container.hpp"
#include "jpeg/jpeg_dct_decode.hpp"
#include "jpeg/jpeg_dct_metadata.hpp"
#include "jpeg/jpeg_dct_order.hpp"
#include "jpeg/jpeg_dct_shard_reader.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sys/resource.h>
#include <unistd.h>
using namespace fastlens::jpeg;
namespace d = fastlens::jpeg::detail;
template <class T>
void get(T* p, size_t n) {
	if (!std::cin.read(reinterpret_cast<char*>(p), n * sizeof(T)))
		throw std::runtime_error("truncated IPC input");
}
template <class T>
void put(const T* p, size_t n) {
	std::cout.write(reinterpret_cast<const char*>(p), n * sizeof(T));
}
// Same spatial-major table builder and block-group-aligned 128-vector
// rowgroup contract as the native B6 writer; target component shapes are supplied by the input profile.
void encode_block_major(std::vector<d::DecodedImage> images,
                        const std::string&           base,
                        size_t                       threads,
                        uint32_t                     partition_id,
                        uint64_t                     first_image,
                        const std::string&           source_digest) {
	for (const auto& image : images)
		for (const auto& qt : image.metadata.quant_tables)
			if (!std::all_of(qt.values.begin(), qt.values.end(), [](auto value) { return value == 1; }))
				throw std::runtime_error("DCTNet Q100 block-major profile requires unit quantization tables");
	auto table = d::make_dataset_table(std::move(images), {}, nullptr, JpegDctPhysicalLayout::kSpatialMajorImageMinor);
	std::vector<uint64_t> groups;
	uint64_t              rows = 0;
	for (auto& group : table.metadata.block_group_index) {
		if (rows && rows + group.row_count > 128 * 1024) {
			groups.push_back(rows);
			rows = 0;
		}
		group.fls_rowgroup_index    = static_cast<uint32_t>(groups.size());
		group.row_start_in_rowgroup = static_cast<uint32_t>(rows);
		rows += group.row_count;
	}
	if (rows)
		groups.push_back(rows);
	std::array<fastlanes::MemoryColumn, 64> columns;
	for (size_t c = 0; c < 64; ++c) {
		columns[c].name = "dct_zz_" + (c < 10 ? std::string("0") : std::string()) + std::to_string(c);
		columns[c].data = std::span<const int16_t>(table.columns[c]);
	}
	fastlanes::Connection conn;

	fastlens::format::read_columns(conn, columns, 128, groups);
	conn.inline_footer();
	const auto start = std::chrono::steady_clock::now();
	fastlens::format::write_fls(conn, base + ".container", threads);
	const double encode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
	JpegDctShardManifest manifest;
	if (source_digest.size() != 64)
		throw std::runtime_error("source SHA-256 must be 64 hexadecimal characters");
	for (size_t i = 0; i < 32; ++i)
		manifest.source_order_sha256[i] = static_cast<uint8_t>(std::stoul(source_digest.substr(i * 2, 2), nullptr, 16));
	JpegDctShardManifestEntry entry;
	entry.shard_id                 = partition_id;
	entry.first_global_image_index = first_image;
	entry.image_count              = static_cast<uint32_t>(table.metadata.images.size());
	entry.real_row_count           = table.real_row_count;
	entry.physical_row_count       = table.row_count;
	entry.rowgroup_count           = static_cast<uint32_t>(groups.size());
	entry.block_group_count        = static_cast<uint32_t>(table.metadata.block_group_index.size());
	d::append_partition_container(base + ".container",
	                              manifest,
	                              entry,
	                              table.metadata,
	                              JpegDctMetadataWriterOptions {JpegMetadataProfile::kReconstructableJpeg});
	nlohmann::json result = {{"images", table.metadata.images.size()},
	                         {"rowgroups", groups.size()},
	                         {"physical_layout", "dct-major/spatial-major-image-minor"},
	                         {"rowgroup_vectors", 128},
	                         {"fls_bytes", std::filesystem::file_size(base + ".container")},
	                         {"encoding_seconds", encode_seconds},
	                         {"effective_encoding_threads", std::min(threads, groups.size())}};
	std::cout << result.dump() << '\n';
}
void read_image(const std::filesystem::path&  fls,
                const JpegDctDatasetMetadata& md,
                size_t                        index,
                d::JpegDctShardCpuReader&     reader) {
	size_t                                     idx  = index;
	auto&                                      im   = md.images.at(idx);
	auto                                       index_data = JpegDctBlockMajorAccessDescriptor::Open(fls);
	std::vector<d::JpegDctMaterializeBlockRef> refs;
	std::vector<uint32_t>                      rowgroups;
	for (const auto& component : im.components) {
		if (!component.present)
			continue;
		for (uint32_t y = 0; y < component.height_in_blocks; ++y)
			for (uint32_t x = 0; x < component.width_in_blocks; ++x) {
				const auto group = index_data.FindGroup(component.semantic_slot_id, x, y).value();
				const auto rank  = index_data.Rank(component.semantic_slot_id, x, y, static_cast<uint32_t>(idx));
				d::JpegDctMaterializeBlockRef ref;
				ref.semantic_slot_id          = component.semantic_slot_id;
				ref.block_x                   = x;
				ref.block_y                   = y;
				ref.row.present               = rank.present;
				ref.row.fls_rowgroup_index    = group.fls_rowgroup_index;
				ref.row.row_start_in_rowgroup = group.row_start_in_rowgroup + rank.rank;
				refs.push_back(ref);
				rowgroups.push_back(group.fls_rowgroup_index);
			}
	}
	std::sort(rowgroups.begin(), rowgroups.end());
	rowgroups.erase(std::unique(rowgroups.begin(), rowgroups.end()), rowgroups.end());
	auto     start   = std::chrono::steady_clock::now();
	auto     decoded = reader.MaterializeImage(fls, static_cast<uint32_t>(idx), refs);
	double   seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
	const auto payload = reader.RowgroupStorageBytes(index_data.shard_id(), fls, rowgroups);
	std::cerr << "{\"read_decode_seconds\":" << seconds << ",\"payload_read_bytes\":" << payload << "}\n";
	uint32_t count = static_cast<uint32_t>(im.components.size());
	put(&count, 1);
	size_t off = 0;
	for (auto& c : im.components) {
		uint32_t shape[3] = {static_cast<uint32_t>(c.local_component_index), c.height_in_blocks, c.width_in_blocks};
		put(shape, 3);
		auto qt = std::find_if(
		    im.quant_tables.begin(), im.quant_tables.end(), [&](auto& q) { return q.table_id == c.quant_tbl_no; });
		if (qt == im.quant_tables.end())
			throw std::runtime_error("missing quantization table");
		put(qt->values.data(), 64);
		size_t blocks = size_t(shape[1]) * shape[2];
		for (size_t b = 0; b < blocks; b++) {
			auto                    row = decoded.blocks.at(off++).coefficients;
			std::array<int16_t, 64> natural;
			for (size_t k = 0; k < 64; k++)
				natural[md.zigzag_columns ? d::kZigzagColumnToNaturalIndex[k] : k] = row[k];
			put(natural.data(), 64);
		}
	}
}
int main(int argc, char** argv) {
	try {
		if (argc < 2)
			throw std::runtime_error("encode OUTPUT_BASE COUNT THREADS | read FLS META LOCAL_INDEX");
		if (std::string(argv[1]) == "encode-block") {
			if (argc != 9)
				throw std::runtime_error(
				    "encode-block OUTPUT_BASE COUNT THREADS GRID_BLOCKS PARTITION_ID FIRST_IMAGE SOURCE_SHA256");
			const uint32_t grid = static_cast<uint32_t>(std::stoul(argv[5]));
			if (grid == 0)
				throw std::runtime_error("GRID_BLOCKS must be positive");
			size_t                       n = std::stoul(argv[3]);
			std::vector<d::DecodedImage> images(n);
			for (auto& im : images) {
				uint32_t len;
				get(&len, 1);
				std::string path(len, '\0');
				get(path.data(), len);
				im.metadata.source_path      = path;
				im.metadata.image_width      = grid * 8;
				im.metadata.image_height     = grid * 8;
				im.metadata.jpeg_color_space = 3;
				for (uint32_t c = 0; c < 3; c++) {
					JpegQuantTableMetadata q;
					q.table_id = static_cast<uint8_t>(c);
					get(q.values.data(), 64);
					im.metadata.quant_tables.push_back(q);
					d::DecodedComponent dc;
					auto&               m   = dc.metadata;
					m.component_index       = c;
					m.local_component_index = c;
					m.component_id          = c + 1;
					m.semantic_slot_id      = c;
					m.width_in_blocks = m.height_in_blocks = m.padded_width_in_blocks = m.padded_height_in_blocks =
					    grid;
					m.h_samp_factor = m.v_samp_factor = 1;
					m.quant_tbl_no                    = c;
					// Match FASTLENS's existing encoding-profile quantization-table key.
					m.quant_table_fingerprint = 1469598103934665603ULL;
					for (auto value : q.values) {
						m.quant_table_fingerprint ^= static_cast<uint64_t>(value & 0xffU);
						m.quant_table_fingerprint *= 1099511628211ULL;
						m.quant_table_fingerprint ^= static_cast<uint64_t>((value >> 8U) & 0xffU);
						m.quant_table_fingerprint *= 1099511628211ULL;
					}
					dc.blocks.resize(grid * grid);
					dc.coord_to_block_index.resize(grid * grid);
					std::iota(dc.coord_to_block_index.begin(), dc.coord_to_block_index.end(), 0);
					get(dc.blocks[0].data(),
					    grid * grid * 64); // Natural frequency order; convert explicitly to FASTLENS zigzag columns.
					for (auto& block : dc.blocks) {
						auto natural = block;
						for (size_t k = 0; k < 64; k++)
							block[k] = natural[d::kZigzagColumnToNaturalIndex[k]];
					}
					im.metadata.components.push_back(m);
					im.components.push_back(std::move(dc));
				}
			}
			encode_block_major(std::move(images),
			                   argv[2],
			                   std::stoul(argv[4]),
			                   static_cast<uint32_t>(std::stoul(argv[6])),
			                   std::stoull(argv[7]),
			                   argv[8]);
		} else if (std::string(argv[1]) == "read") {
			if (argc != 5)
				throw std::runtime_error("read FLS META LOCAL_INDEX");
			d::JpegDctShardCpuReader reader;
			auto                     md = d::read_jpeg_dct_metadata_file(argv[3]);
			read_image(argv[2], md, std::stoul(argv[4]), reader);
		} else if (std::string(argv[1]) == "read-manifest") {
			if (argc != 3)
				throw std::runtime_error("read-manifest MANIFEST (uint32 global IDs on stdin)");
			auto                     manifest = read_jpeg_dct_shard_manifest(argv[2]);
			auto                     root     = std::filesystem::path(argv[2]).parent_path();
			uint32_t                 id;
			d::JpegDctShardCpuReader reader;
			JpegDctDatasetMetadata   md;
			std::string              current_meta;
			while (std::cin.read(reinterpret_cast<char*>(&id), 4)) {
				auto it = std::find_if(manifest.shards.begin(), manifest.shards.end(), [&](auto& e) {
					return id >= e.first_global_image_index && id < e.first_global_image_index + e.image_count;
				});
				if (it == manifest.shards.end())
					throw std::runtime_error("image ordinal outside manifest");
				if (current_meta != it->metadata_file_name) {
					md           = d::read_jpeg_dct_metadata_file(root / it->metadata_file_name);
					current_meta = it->metadata_file_name;
				}
				read_image(root / it->fls_file_name, md, id - it->first_global_image_index, reader);
				std::cout.flush();
			}
		} else if (std::string(argv[1]) == "read-source-manifest") {
			if (argc != 3)
				throw std::runtime_error("read-source-manifest MANIFEST (uint32 global IDs on stdin)");
			const auto                manifest = read_jpeg_dct_shard_manifest(argv[2]);
			const auto                root     = std::filesystem::path(argv[2]).parent_path();
			JpegDctShardDatasetReader reader(argv[2]);
			JpegDctDatasetMetadata    md;
			std::string               current_meta;
			uint32_t                  id;
			while (std::cin.read(reinterpret_cast<char*>(&id), 4)) {
				auto shard = std::find_if(manifest.shards.begin(), manifest.shards.end(), [&](const auto& entry) {
					return id >= entry.first_global_image_index &&
					       id < entry.first_global_image_index + entry.image_count;
				});
				if (shard == manifest.shards.end())
					throw std::runtime_error("image ordinal outside manifest");
				if (current_meta != shard->metadata_file_name) {
					md           = d::read_jpeg_dct_metadata_file(root / shard->metadata_file_name);
					current_meta = shard->metadata_file_name;
				}
				const auto&    image   = md.images.at(id - shard->first_global_image_index);
				const auto     start   = std::chrono::steady_clock::now();
				const auto     decoded = reader.MaterializeImageDct(id);
				nlohmann::json semantics {{"width", image.image_width}, {"height", image.image_height}};
				semantics["components"] = nlohmann::json::array();
				int max_h = 0, max_v = 0;
				for (const auto& component : image.components) {
					max_h = std::max(max_h, component.h_samp_factor);
					max_v = std::max(max_v, component.v_samp_factor);
				}
				for (const auto& component : image.components) {
					semantics["components"].push_back(
					    {{"component_id", component.component_id},
					     {"sampling", {component.h_samp_factor, component.v_samp_factor}},
					     {"table_id", component.quant_tbl_no},
					     {"block_grid", {component.height_in_blocks, component.width_in_blocks}},
					     {"valid_pixels",
					      {(image.image_height * component.v_samp_factor + max_v - 1) / max_v,
					       (image.image_width * component.h_samp_factor + max_h - 1) / max_h}}});
				}
				std::vector<std::vector<JpegDctCoefficientRow>> grids;
				for (const auto& component : image.components)
					grids.emplace_back(size_t(component.height_in_blocks) * component.width_in_blocks);
				for (const auto& block : decoded.blocks) {
					const auto component =
					    std::find_if(image.components.begin(), image.components.end(), [&](const auto& c) {
						    return c.semantic_slot_id == block.semantic_slot_id;
					    });
					auto& row = grids.at(component - image.components.begin())
					                .at(size_t(block.block_y) * component->width_in_blocks + block.block_x);
					for (size_t k = 0; k < 64; ++k)
						row[md.zigzag_columns ? d::kZigzagColumnToNaturalIndex[k] : k] = block.coefficients[k];
				}
				const uint32_t count = static_cast<uint32_t>(image.components.size());
				put(&count, 1);
				for (size_t c = 0; c < image.components.size(); ++c) {
					const auto&    component = image.components[c];
					const uint32_t shape[3]  = {static_cast<uint32_t>(component.local_component_index),
					                            component.height_in_blocks,
					                            component.width_in_blocks};
					put(shape, 3);
					const auto qt =
					    std::find_if(image.quant_tables.begin(), image.quant_tables.end(), [&](const auto& table) {
						    return table.table_id == component.quant_tbl_no;
					    });
					if (qt == image.quant_tables.end())
						throw std::runtime_error("missing quantization table");
					put(qt->values.data(), 64);
					for (const auto& row : grids[c])
						put(row.data(), row.size());
				}
				const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
				std::cerr << nlohmann::json {{"read_decode_seconds", seconds},
				                             {"payload_read_bytes", nullptr},
				                             {"metadata", semantics}}
				                 .dump()
				          << '\n';
				std::cout.flush();
			}
		} else if (std::string(argv[1]) == "info-manifest") {
			if (argc != 3)
				throw std::runtime_error("info-manifest MANIFEST");
			const auto     manifest = read_jpeg_dct_shard_manifest(argv[2]);
			const auto     root     = std::filesystem::path(argv[2]).parent_path();
			nlohmann::json info;
			info["image_count"]         = manifest.image_count;
			info["version"]             = manifest.version;
			info["physical_layout"]     = manifest.physical_layout;
			info["shard_count"]         = manifest.shards.size();
			info["rowgroup_vectors"]    = manifest.rowgroup_vectors;
			info["rowgroups_per_shard"] = manifest.rowgroups_per_shard;
			info["source_paths_stored"] = false; // Existing FASTLENS metadata does not serialize source_path.
			info["shards"]              = nlohmann::json::array();
			for (const auto& entry : manifest.shards) {
				const auto     metadata = d::read_jpeg_dct_metadata_file(root / entry.metadata_file_name);
				nlohmann::json shard;
				shard["shard_id"]                 = entry.shard_id;
				shard["first_global_image_index"] = entry.first_global_image_index;
				shard["image_count"]              = entry.image_count;
				shard["metadata_image_count"]     = metadata.images.size();
				shard["fls_bytes"]                = std::filesystem::file_size(root / entry.fls_file_name);
				shard["metadata_bytes"]           = entry.metadata_file_size;
				shard["source_paths"]             = nlohmann::json::array();
				for (const auto& image : metadata.images)
					shard["source_paths"].push_back(image.source_path.string());
				info["shards"].push_back(std::move(shard));
			}
			std::cout << info.dump() << '\n';

		} else
			throw std::runtime_error("unknown command");
		return 0;
	} catch (const std::exception& e) {
		std::cerr << "dctnet_storage: " << e.what() << '\n';
		return 1;
	}
}
