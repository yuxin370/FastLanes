#include "jpeg/jpeg_dct_metadata.hpp"
#include "jpeg/jpeg_dct_container.hpp"
#include <algorithm>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>

namespace fastlens::jpeg {
namespace {
class BinaryWriter {
public:
	explicit BinaryWriter(std::ostream& output)
	    : output_(output) {
	}

	void u8(const uint8_t value) {
		output_.put(static_cast<char>(value));
	}
	void u16(const uint16_t value) {
		u8(static_cast<uint8_t>(value & 0xffU));
		u8(static_cast<uint8_t>((value >> 8U) & 0xffU));
	}
	void u32(const uint32_t value) {
		for (unsigned shift = 0; shift < 32; shift += 8) {
			u8(static_cast<uint8_t>((value >> shift) & 0xffU));
		}
	}
	void u64(const uint64_t value) {
		for (unsigned shift = 0; shift < 64; shift += 8) {
			u8(static_cast<uint8_t>((value >> shift) & 0xffU));
		}
	}
	void i32(const int32_t value) {
		u32(static_cast<uint32_t>(value));
	}
	void bytes(const uint8_t* data, const size_t size) {
		output_.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
	}
	void string(const std::string& value) {
		u32(static_cast<uint32_t>(value.size()));
		output_.write(value.data(), static_cast<std::streamsize>(value.size()));
	}
	[[nodiscard]] std::ostream& output() noexcept {
		return output_;
	}

private:
	std::ostream& output_;
};

class BinaryReader {
public:
	explicit BinaryReader(std::vector<uint8_t> input)
	    : data_(std::move(input)) {
	}

	[[nodiscard]] bool eof() const noexcept {
		return position_ == data_.size();
	}
	[[nodiscard]] size_t remaining() const noexcept {
		return data_.size() - position_;
	}
	uint8_t u8() {
		require(1);
		return data_[position_++];
	}
	uint16_t u16() {
		uint16_t value = 0;
		for (unsigned shift = 0; shift < 16; shift += 8) {
			value |= static_cast<uint16_t>(u8()) << shift;
		}
		return value;
	}
	uint32_t u32() {
		uint32_t value = 0;
		for (unsigned shift = 0; shift < 32; shift += 8) {
			value |= static_cast<uint32_t>(u8()) << shift;
		}
		return value;
	}
	uint64_t u64() {
		uint64_t value = 0;
		for (unsigned shift = 0; shift < 64; shift += 8) {
			value |= static_cast<uint64_t>(u8()) << shift;
		}
		return value;
	}
	int32_t i32() {
		return static_cast<int32_t>(u32());
	}
	std::vector<uint8_t> bytes(const size_t size) {
		require(size);
		std::vector<uint8_t> result(data_.begin() + static_cast<std::ptrdiff_t>(position_),
		                            data_.begin() + static_cast<std::ptrdiff_t>(position_ + size));
		position_ += size;
		return result;
	}
	std::string string() {
		const auto size = u32();
		require(size);
		std::string result(reinterpret_cast<const char*>(data_.data() + position_), size);
		position_ += size;
		return result;
	}

private:
	void require(const size_t size) const {
		if (size > remaining()) {
			throw std::runtime_error("truncated JPEG DCT binary metadata");
		}
	}

	std::vector<uint8_t> data_;
	size_t               position_ = 0;
};

template <class Function>
std::vector<uint8_t> build_bytes(Function function) {
	std::ostringstream out(std::ios::binary);
	BinaryWriter       writer(out);
	function(writer);
	const auto bytes = out.str();
	return {bytes.begin(), bytes.end()};
}
void section(BinaryWriter& writer, uint16_t id, const std::vector<uint8_t>& bytes) {
	writer.u16(id);
	writer.u64(bytes.size());
	writer.bytes(bytes.data(), bytes.size());
}
void write_binary_file(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
	std::ofstream out(path, std::ios::binary);
	out.exceptions(std::ios::failbit | std::ios::badbit);
	out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}
uint64_t fingerprint(const std::array<uint16_t, 64>& values) {
	uint64_t value = 1469598103934665603ULL;
	for (auto v : values)
		for (unsigned shift : {0U, 8U})
			value = (value ^ ((v >> shift) & 255U)) * 1099511628211ULL;
	return value;
}
} // namespace

std::vector<uint8_t> detail::serialize_jpeg_dct_metadata(const JpegDctDatasetMetadata&       metadata,
                                                         const JpegDctMetadataWriterOptions& options) {
	if ((metadata.row_ordering != JpegDctRowOrdering::kDatasetComponentMajorBlockMajorImageMinor &&
	     metadata.row_ordering != JpegDctRowOrdering::kDatasetImageMajorComponentBlockMajor) ||
	    metadata.images.size() != metadata.image_count || metadata.semantic_components.empty())
		throw std::runtime_error("release v1 requires complete JPEG configuration");
	const auto                                   slots = static_cast<uint32_t>(metadata.semantic_components.size());
	std::map<std::array<uint16_t, 64>, uint32_t> ids;
	std::vector<std::array<uint16_t, 64>>        matrices;
	std::vector<uint64_t>                        fingerprints;
	const auto                                   intern = [&](const auto& values, uint64_t hash) {
        auto [it, inserted] = ids.emplace(values, static_cast<uint32_t>(ids.size()));
        if (inserted) {
            matrices.push_back(values);
            fingerprints.push_back(hash);
        }
        return it->second;
	};
	std::vector<uint32_t> profile_matrices;
	for (const auto& profile : metadata.encoding_profiles)
		profile_matrices.push_back(intern(profile.quant_table_values, profile.quant_table_fingerprint));
	if (options.profile != JpegMetadataProfile::kDctDatasetOnly)
		for (const auto& image : metadata.images)
			for (const auto& table : image.quant_tables)
				intern(table.values, fingerprint(table.values));
	return build_bytes([&](BinaryWriter& writer) {
		writer.bytes(reinterpret_cast<const uint8_t*>("GJDCTMD1"), 8);
		writer.u16(1);
		writer.u16(static_cast<uint16_t>(options.profile));
		writer.u16(1);
		writer.u16(metadata.row_ordering == JpegDctRowOrdering::kDatasetImageMajorComponentBlockMajor ? 3 : 2);
		writer.u16(static_cast<uint16_t>((metadata.zigzag_columns ? 1 : 0) | (metadata.z_curve_block_order ? 2 : 0)));
		writer.u64(metadata.image_count);
		writer.u32(slots);
		writer.u32(static_cast<uint32_t>(metadata.encoding_profiles.size()));
		writer.u16(static_cast<uint16_t>(metadata.compression_partition_policy));
		writer.u16(static_cast<uint16_t>(metadata.coefficient_encoding));
		section(writer, 1, build_bytes([&](BinaryWriter& out) {
			        for (const auto& c : metadata.semantic_components) {
				        out.u32(c.semantic_slot_id);
				        out.u32(static_cast<uint32_t>(c.component_index));
				        out.i32(c.component_id);
				        out.u32(c.width_in_blocks);
				        out.u32(c.height_in_blocks);
				        out.u32(c.padded_width_in_blocks);
				        out.u32(c.padded_height_in_blocks);
			        }
		        }));
		section(writer, 2, build_bytes([&](BinaryWriter& out) {
			        out.u32(static_cast<uint32_t>(matrices.size()));
			        for (size_t i = 0; i < metadata.encoding_profiles.size(); ++i) {
				        const auto& p = metadata.encoding_profiles[i];
				        out.u32(p.profile_id);
				        out.i32(p.h_samp_factor);
				        out.i32(p.v_samp_factor);
				        out.i32(p.quant_tbl_no);
				        out.u32(profile_matrices[i]);
			        }
			        for (size_t i = 0; i < matrices.size(); ++i) {
				        out.u64(fingerprints[i]);
				        for (const auto value : matrices[i])
					        out.u16(value);
			        }
		        }));
		section(writer, 3, build_bytes([&](BinaryWriter& out) {
			        for (const auto& image : metadata.images) {
				        if (image.components.size() != slots)
					        throw std::runtime_error("JPEG semantic slot count");
				        out.u32(image.image_width);
				        out.u32(image.image_height);
				        out.u8(image.data_precision);
				        out.i32(image.jpeg_color_space);
				        out.u32(image.warning_count);
				        for (const auto& c : image.components) {
					        out.u8(c.present ? 1 : 0);
					        out.u32(c.semantic_slot_id);
					        out.u32(static_cast<uint32_t>(c.local_component_index));
					        out.i32(c.component_id);
					        out.u32(c.width_in_blocks);
					        out.u32(c.height_in_blocks);
					        out.u32(c.encoding_profile_id);
				        }
			        }
		        }));
		if (options.profile != JpegMetadataProfile::kDctDatasetOnly)
			section(writer, 4, build_bytes([&](BinaryWriter& out) {
				        out.u8(1);
				        out.u64(metadata.image_count);
				        for (const auto& image : metadata.images) {
					        out.u32(static_cast<uint32_t>(image.quant_tables.size()));
					        for (const auto& table : image.quant_tables) {
						        out.u8(table.table_id);
						        out.u32(ids.at(table.values));
					        }
				        }
			        }));
		if (options.profile == JpegMetadataProfile::kPreserveOriginalMarkers)
			section(writer, 5, build_bytes([&](BinaryWriter& out) {
				        out.u64(metadata.image_count);
				        for (const auto& image : metadata.images) {
					        out.u32(static_cast<uint32_t>(image.markers.size()));
					        for (const auto& marker : image.markers) {
						        out.u8(marker.marker);
						        out.u64(marker.payload.size());
						        out.bytes(marker.payload.data(), marker.payload.size());
					        }
				        }
			        }));
	});
}

void write_jpeg_dct_shard_manifest(const JpegDctShardManifest& manifest, const std::filesystem::path& path) {
	write_binary_file(path, build_bytes([&](BinaryWriter& writer) {
		                  writer.bytes(reinterpret_cast<const uint8_t*>(
		                                   manifest.is_image_major() ? detail::kImageManifestMagic : "FLXMAN01"),
		                               8);
		                  writer.u32(static_cast<uint32_t>(manifest.shards.size()));
		                  writer.u64(manifest.image_count);
		                  writer.bytes(manifest.source_order_sha256.data(), manifest.source_order_sha256.size());
		                  uint64_t next = 0;
		                  for (size_t i = 0; i < manifest.shards.size(); ++i) {
			                  const auto& entry = manifest.shards[i];
			                  if (entry.shard_id != i || entry.first_global_image_index != next || !entry.image_count)
				                  throw std::runtime_error("release v1 manifest image ranges");
			                  writer.u32(entry.shard_id);
			                  writer.u64(next);
			                  writer.u32(entry.image_count);
			                  writer.u64(entry.fls_file_size);
			                  writer.u64(entry.geometry_file_size);
			                  next += entry.image_count;
		                  }
		                  if (next != manifest.image_count || !next)
			                  throw std::runtime_error("release v1 manifest image count");
	                  }));
}

JpegDctShardManifest detail::read_jpeg_dct_shard_manifest_file(const std::filesystem::path& path) {
	return read_container_manifest(path);
}
JpegDctShardManifest read_jpeg_dct_shard_manifest(const std::filesystem::path& path) {
	return detail::read_container_manifest(path);
}
JpegDctDatasetMetadata detail::read_jpeg_dct_metadata_file(const std::filesystem::path& path) {
	return read_container_metadata(path);
}
JpegDctDatasetMetadata detail::read_jpeg_dct_metadata_bytes(std::vector<uint8_t> bytes) {
	BinaryReader reader(std::move(bytes));
	for (const char c : std::string("GJDCTMD1"))
		if (reader.u8() != static_cast<uint8_t>(c))
			throw std::runtime_error("unsupported JPEG configuration magic; release v1 required");
	if (reader.u16() != 1)
		throw std::runtime_error("unsupported JPEG configuration version");
	const auto profile = reader.u16();
	const auto policy_id = reader.u16();
	const auto ordering  = reader.u16();
	if (profile > 2 || policy_id != 1 || (ordering != 2 && ordering != 3))
		throw std::runtime_error("JPEG configuration contract");
	const auto flags = reader.u16();
	if (flags & ~3U)
		throw std::runtime_error("JPEG layout flags");
	JpegDctDatasetMetadata metadata;
	metadata.row_ordering        = ordering == 3 ? JpegDctRowOrdering::kDatasetImageMajorComponentBlockMajor
	                                             : JpegDctRowOrdering::kDatasetComponentMajorBlockMajorImageMinor;
	metadata.zigzag_columns      = flags & 1;
	metadata.z_curve_block_order = flags & 2;
	metadata.image_count         = reader.u64();
	const auto slots = reader.u32(), profiles = reader.u32();
	const auto policy = reader.u16(), encoding = reader.u16();
	if (policy > 1 || encoding > 4 || metadata.image_count > 65535 || slots > 16)
		throw std::runtime_error("JPEG configuration counts or encoding");
	metadata.compression_partition_policy = static_cast<JpegCompressionPartitionPolicy>(policy);
	metadata.coefficient_encoding         = static_cast<JpegDctCoefficientEncoding>(encoding);
	std::vector<JpegQuantTableMetadata> matrices;
	std::vector<uint64_t>               fingerprints;
	std::map<uint32_t, size_t>          profile_ids;
	uint16_t                            previous = 0;
	unsigned                            present  = 0;
	while (!reader.eof()) {
		const auto tag    = reader.u16();
		const auto length = reader.u64();
		if (tag <= previous || tag > 5 || !tag || length > reader.remaining())
			throw std::runtime_error("JPEG section directory");
		previous = tag;
		present |= 1U << tag;
		BinaryReader section(reader.bytes(static_cast<size_t>(length)));
		if (tag == 1) {
			if (length != uint64_t(slots) * 28)
				throw std::runtime_error("JPEG component grid size");
			for (uint32_t i = 0; i < slots; ++i) {
				JpegComponentMetadata c;
				c.semantic_slot_id        = section.u32();
				c.component_index         = section.u32();
				c.component_id            = section.i32();
				c.width_in_blocks         = section.u32();
				c.height_in_blocks        = section.u32();
				c.padded_width_in_blocks  = section.u32();
				c.padded_height_in_blocks = section.u32();
				metadata.semantic_components.push_back(c);
			}
		} else if (tag == 2) {
			const auto count = section.u32();
			if (length != 4ULL + uint64_t(profiles) * 20 + uint64_t(count) * 136)
				throw std::runtime_error("JPEG matrix dictionary size");
			std::vector<uint32_t> refs;
			for (uint32_t i = 0; i < profiles; ++i) {
				JpegEncodingProfileMetadata p;
				p.profile_id    = section.u32();
				p.h_samp_factor = section.i32();
				p.v_samp_factor = section.i32();
				p.quant_tbl_no  = section.i32();
				refs.push_back(section.u32());
				if (!profile_ids.emplace(p.profile_id, metadata.encoding_profiles.size()).second)
					throw std::runtime_error("duplicate JPEG profile ID");
				metadata.encoding_profiles.push_back(p);
			}
			for (uint32_t i = 0; i < count; ++i) {
				fingerprints.push_back(section.u64());
				JpegQuantTableMetadata q;
				for (auto& value : q.values)
					value = section.u16();
				matrices.push_back(q);
			}
			for (size_t i = 0; i < refs.size(); ++i) {
				if (refs[i] >= matrices.size())
					throw std::runtime_error("JPEG profile matrix reference");
				metadata.encoding_profiles[i].quant_table_values      = matrices[refs[i]].values;
				metadata.encoding_profiles[i].quant_table_fingerprint = fingerprints[refs[i]];
			}
		} else if (tag == 3) {
			if (length != metadata.image_count * (17ULL + uint64_t(slots) * 25))
				throw std::runtime_error("JPEG image grid size");
			for (uint64_t i = 0; i < metadata.image_count; ++i) {
				JpegImageMetadata image;
				image.image_width      = section.u32();
				image.image_height     = section.u32();
				image.data_precision   = section.u8();
				image.jpeg_color_space = section.i32();
				image.warning_count    = section.u32();
				for (uint32_t j = 0; j < slots; ++j) {
					JpegComponentMetadata c;
					c.present               = section.u8() != 0;
					c.semantic_slot_id      = section.u32();
					c.local_component_index = section.u32();
					c.component_id          = section.i32();
					c.width_in_blocks       = section.u32();
					c.height_in_blocks      = section.u32();
					c.encoding_profile_id   = section.u32();
					if (c.encoding_profile_id != UINT32_MAX) {
						const auto& p   = metadata.encoding_profiles.at(profile_ids.at(c.encoding_profile_id));
						c.h_samp_factor = p.h_samp_factor;
						c.v_samp_factor = p.v_samp_factor;
						c.quant_tbl_no  = p.quant_tbl_no;
						c.quant_table_fingerprint = p.quant_table_fingerprint;
					}
					image.components.push_back(c);
				}
				metadata.images.push_back(std::move(image));
			}
		} else if (tag == 4) {
			if (section.u8() != 1 || section.u64() != metadata.image_count ||
			    metadata.images.size() != metadata.image_count)
				throw std::runtime_error("JPEG reconstruction mode or image count");
			for (auto& image : metadata.images) {
				const auto count = section.u32();
				for (uint32_t i = 0; i < count; ++i) {
					const auto table = section.u8();
					const auto id    = section.u32();
					if (id >= matrices.size())
						throw std::runtime_error("JPEG reconstruction matrix reference");
					auto q     = matrices[id];
					q.table_id = table;
					image.quant_tables.push_back(q);
				}
			}
		} else {
			if (section.u64() != metadata.image_count || metadata.images.size() != metadata.image_count)
				throw std::runtime_error("JPEG marker image count");
			for (auto& image : metadata.images) {
				const auto count = section.u32();
				for (uint32_t i = 0; i < count; ++i) {
					JpegMarkerMetadata marker;
					marker.marker   = section.u8();
					const auto size = section.u64();
					if (size > section.remaining())
						throw std::runtime_error("JPEG marker length");
					marker.payload = section.bytes(static_cast<size_t>(size));
					image.markers.push_back(std::move(marker));
				}
			}
		}
		if (!section.eof())
			throw std::runtime_error("JPEG section trailing bytes");
	}
	if ((present & 14U) != 14U || (profile && !(present & 16U)) || (profile == 2 && !(present & 32U)))
		throw std::runtime_error("missing required JPEG configuration section");
	for (auto& image : metadata.images)
		for (const auto& c : image.components) {
			if (c.encoding_profile_id == UINT32_MAX || c.quant_tbl_no < 0 || c.quant_tbl_no > 255)
				continue;
			if (std::none_of(image.quant_tables.begin(), image.quant_tables.end(), [&](const auto& q) {
				    return q.table_id == c.quant_tbl_no;
			    })) {
				JpegQuantTableMetadata q;
				q.table_id = static_cast<uint8_t>(c.quant_tbl_no);
				q.values   = metadata.encoding_profiles.at(profile_ids.at(c.encoding_profile_id)).quant_table_values;
				image.quant_tables.push_back(q);
			}
		}
	return metadata;
}
} // namespace fastlens::jpeg
