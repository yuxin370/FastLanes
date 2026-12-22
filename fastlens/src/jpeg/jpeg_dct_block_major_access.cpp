#include "fastlens/jpeg_dct_block_major_access.hpp"

#if FASTLENS_WITH_JPEG_DCT

#include "fls/cfg/cfg.hpp"
#include "jpeg/jpeg_dct_container.hpp"
#include "jpeg/jpeg_dct_metadata.hpp"
#include "jpeg/jpeg_dct_order.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <tuple>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

namespace fastlens::jpeg {
namespace {

constexpr std::array<uint8_t, 8> kMagic {{'G', 'A', 'L', 'P', 'B', 'M', 'A', '\0'}};
constexpr uint16_t               kHeaderBytes             = 216U;
constexpr uint32_t kFlagLittleEndian        = 1U << 0U;
constexpr uint32_t kFlagCrc64Ecma           = 1U << 1U;
constexpr uint32_t kFlagSharedThresholdRank = 1U << 2U;
constexpr uint32_t kFlagTopologyCheckpoints = 1U << 3U;
constexpr uint32_t kKnownFlags =
    kFlagLittleEndian | kFlagCrc64Ecma | kFlagSharedThresholdRank | kFlagTopologyCheckpoints;
constexpr uint32_t kRequiredFlags = kKnownFlags;
constexpr uint64_t kCrc64Polynomial = UINT64_C(0x42f0e1eba9ea3693);

constexpr std::array<uint64_t, 256> make_crc64_table() {
	std::array<uint64_t, 256> table {};
	for (uint64_t byte = 0U; byte < table.size(); ++byte) {
		uint64_t crc = byte << 56U;
		for (unsigned bit = 0U; bit < 8U; ++bit) {
			crc = (crc & (UINT64_C(1) << 63U)) != 0U ? (crc << 1U) ^ kCrc64Polynomial : crc << 1U;
		}
		table[byte] = crc;
	}
	return table;
}

constexpr auto kCrc64Table = make_crc64_table();

constexpr size_t kDescriptorChecksumByte = 24U;
constexpr size_t kSlotRecordBytes         = 64U;
constexpr size_t kCellRecordBytes         = 8U;
constexpr size_t kTopologyRecordBytes     = 24U;

constexpr size_t kOffsetSlots      = 128U;
constexpr size_t kOffsetThresholds = 136U;
constexpr size_t kOffsetCells      = 144U;
constexpr size_t kOffsetPayload    = 152U;
constexpr size_t kOffsetTopology   = 160U;

[[noreturn]] void fail(const std::string& message) {
	throw std::runtime_error("JpegDctBlockMajorAccess: " + message);
}

template <typename T>
void append_le(std::vector<uint8_t>& output, const T value) {
	static_assert(std::is_integral_v<T>);
	using U = std::make_unsigned_t<T>;
	const auto unsigned_value = static_cast<U>(value);
	for (size_t byte = 0U; byte < sizeof(T); ++byte) {
		output.push_back(static_cast<uint8_t>((unsigned_value >> (byte * 8U)) & static_cast<U>(0xffU)));
	}
}

template <typename T>
void put_le(std::vector<uint8_t>& output, const size_t offset, const T value) {
	static_assert(std::is_integral_v<T>);
	if (offset > output.size() || sizeof(T) > output.size() - offset) {
		fail("internal serializer exceeded its output buffer");
	}
	using U = std::make_unsigned_t<T>;
	const auto unsigned_value = static_cast<U>(value);
	for (size_t byte = 0U; byte < sizeof(T); ++byte) {
		output[offset + byte] =
		    static_cast<uint8_t>((unsigned_value >> (byte * 8U)) & static_cast<U>(0xffU));
	}
}

template <typename T>
T read_le(const uint8_t* data, const size_t size, const size_t offset, const std::string_view label) {
	static_assert(std::is_integral_v<T>);
	if (offset > size || sizeof(T) > size - offset) {
		fail("truncated " + std::string(label));
	}
	using U = std::make_unsigned_t<T>;
	U value = 0U;
	for (size_t byte = 0U; byte < sizeof(T); ++byte) {
		value |= static_cast<U>(data[offset + byte]) << (byte * 8U);
	}
	return static_cast<T>(value);
}

void append_uleb128(std::vector<uint8_t>& output, uint32_t value) {
	do {
		uint8_t byte = static_cast<uint8_t>(value & 0x7fU);
		value >>= 7U;
		if (value != 0U) {
			byte |= 0x80U;
		}
		output.push_back(byte);
	} while (value != 0U);
}

uint32_t consume_uleb128(const uint8_t* data, const size_t size, size_t& cursor, const std::string_view label) {
	uint32_t value = 0U;
	for (unsigned shift = 0U; shift < 32U; shift += 7U) {
		if (cursor >= size) {
			fail("truncated ULEB128 " + std::string(label));
		}
		const auto byte = data[cursor++];
		if (shift == 28U && (byte & 0xf0U) != 0U) {
			fail("ULEB128 overflow in " + std::string(label));
		}
		value |= static_cast<uint32_t>(byte & 0x7fU) << shift;
		if ((byte & 0x80U) == 0U) {
			return value;
		}
	}
	fail("overlong ULEB128 in " + std::string(label));
}

uint64_t crc64_update(uint64_t crc, const uint8_t* data, const size_t size) {
	for (size_t index = 0U; index < size; ++index) {
		const auto table_index = static_cast<uint8_t>((crc >> 56U) ^ data[index]);
		crc = kCrc64Table[table_index] ^ (crc << 8U);
	}
	return crc;
}

uint64_t crc64_with_zeroed_field(const uint8_t* data, const size_t size, const size_t checksum_byte) {
	if (size < checksum_byte + sizeof(uint64_t)) {
		fail("descriptor is shorter than its checksum field");
	}
	uint64_t crc = crc64_update(0U, data, checksum_byte);
	const std::array<uint8_t, sizeof(uint64_t)> zeros {};
	crc = crc64_update(crc, zeros.data(), zeros.size());
	return crc64_update(crc,
	                    data + checksum_byte + sizeof(uint64_t),
	                    size - checksum_byte - sizeof(uint64_t));
}

uint64_t compute_descriptor_crc64(const uint8_t* data, const size_t size) {
	return crc64_with_zeroed_field(data, size, kDescriptorChecksumByte);
}

} // namespace

uint64_t detail::jpeg_dct_bytes_crc64(std::span<const uint8_t> bytes) {
	return crc64_update(0, bytes.data(), bytes.size());
}

uint64_t detail::jpeg_dct_file_crc64(const std::filesystem::path& path) {
	std::ifstream input(path, std::ios::binary);
	if (!input) {
		fail("cannot open source for CRC64: " + path.string());
	}
	std::array<uint8_t, 4U * 1024U * 1024U> buffer {};
	uint64_t crc = 0U;
	while (input) {
		input.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
		const auto count = input.gcount();
		if (count > 0) {
			crc = crc64_update(crc, buffer.data(), static_cast<size_t>(count));
		}
	}
	if (!input.eof()) {
		fail("failed while reading source for CRC64: " + path.string());
	}
	return crc;
}

namespace {

void align_to(std::vector<uint8_t>& output, const size_t alignment) {
	while (output.size() % alignment != 0U) {
		output.push_back(0U);
	}
}

uint64_t rectangle_intersection_count(const uint64_t width,
	                                  const uint64_t height,
	                                  const uint64_t origin_x,
	                                  const uint64_t origin_y,
	                                  const uint64_t size) {
	if (origin_x >= width || origin_y >= height) {
		return 0U;
	}
	return std::min(size, width - origin_x) * std::min(size, height - origin_y);
}

detail::MortonBlockCoord coordinate_at_rank(const uint32_t width,
	                                        const uint32_t height,
	                                        uint64_t       rank,
	                                        const bool     z_order) {
	if (width == 0U || height == 0U || rank >= static_cast<uint64_t>(width) * height) {
		fail("coordinate rank is outside its slot rectangle");
	}
	if (!z_order) {
		return {static_cast<uint32_t>(rank % width), static_cast<uint32_t>(rank / width), 0U};
	}
	uint64_t size = 1U;
	while (size < std::max<uint64_t>(width, height)) {
		size <<= 1U;
	}
	uint64_t origin_x = 0U;
	uint64_t origin_y = 0U;
	while (size > 1U) {
		const auto half = size >> 1U;
		bool found = false;
		for (uint32_t quadrant = 0U; quadrant < 4U; ++quadrant) {
			const auto child_x = origin_x + ((quadrant & 1U) != 0U ? half : 0U);
			const auto child_y = origin_y + ((quadrant & 2U) != 0U ? half : 0U);
			const auto count = rectangle_intersection_count(width, height, child_x, child_y, half);
			if (rank < count) {
				origin_x = child_x;
				origin_y = child_y;
				found = true;
				break;
			}
			rank -= count;
		}
		if (!found) {
			fail("failed to invert Morton coordinate rank");
		}
		size = half;
	}
	if (origin_x >= width || origin_y >= height) {
		fail("inverted Morton coordinate is outside its slot rectangle");
	}
	return {static_cast<uint32_t>(origin_x), static_cast<uint32_t>(origin_y), 0U};
}

struct CellBuild {
	uint16_t present_count = 0U;
	JpegDctBlockMajorPresenceEncoding encoding = JpegDctBlockMajorPresenceEncoding::kEmpty;
	uint32_t payload_offset = 0U;
};

struct TopologyBuild {
	uint32_t positive_before = 0U;
	uint64_t row_start       = 0U;
	uint32_t rowgroup        = 0U;
	uint32_t row_in_rowgroup = 0U;
};

struct SlotBuild {
	uint32_t semantic_slot_id = 0U;
	uint32_t max_width        = 0U;
	uint32_t max_height       = 0U;
	std::vector<uint16_t> widths;
	std::vector<uint16_t> heights;
	uint32_t first_threshold_width  = 0U;
	uint32_t first_threshold_height = 0U;
	uint32_t first_cell             = 0U;
	uint32_t coordinate_count       = 0U;
	uint32_t first_group            = 0U;
	uint32_t group_count            = 0U;
	uint32_t first_topology         = 0U;
	uint32_t topology_count         = 0U;
	bool     z_order                = false;
};

struct Shape {
	uint16_t width  = 0U;
	uint16_t height = 0U;
};

const JpegComponentMetadata* find_component(const JpegImageMetadata& image, const uint32_t semantic_slot_id) {
	const auto found = std::find_if(image.components.begin(), image.components.end(), [&](const auto& component) {
		return component.semantic_slot_id == semantic_slot_id;
	});
	return found == image.components.end() ? nullptr : &*found;
}

uint32_t threshold_cell_index(const SlotBuild& slot, const uint32_t x, const uint32_t y) {
	if (x >= slot.max_width || y >= slot.max_height) {
		fail("block coordinate is outside its semantic slot");
	}
	const auto width = std::lower_bound(slot.widths.begin(), slot.widths.end(), static_cast<uint32_t>(x + 1U));
	const auto height = std::lower_bound(slot.heights.begin(), slot.heights.end(), static_cast<uint32_t>(y + 1U));
	if (width == slot.widths.end() || height == slot.heights.end()) {
		fail("block coordinate cannot be mapped to a threshold cell");
	}
	return slot.first_cell + static_cast<uint32_t>(width - slot.widths.begin()) *
	                             static_cast<uint32_t>(slot.heights.size()) +
	       static_cast<uint32_t>(height - slot.heights.begin());
}

std::vector<uint8_t> encode_delta_ids(const std::vector<uint32_t>& ids) {
	std::vector<uint8_t> output;
	output.reserve(ids.size());
	uint32_t previous = 0U;
	for (size_t index = 0U; index < ids.size(); ++index) {
		const auto id = ids[index];
		if (index != 0U && id <= previous) {
			fail("internal presence list is not strictly increasing");
		}
		append_uleb128(output, index == 0U ? id : id - previous);
		previous = id;
	}
	return output;
}

std::vector<uint8_t> encode_bitmap(const std::vector<uint8_t>& bits,
	                               const uint32_t image_count,
	                               const uint16_t checkpoint_images) {
	std::vector<uint8_t> output = bits;
	uint32_t rank = 0U;
	for (uint32_t begin = 0U; begin < image_count; begin += checkpoint_images) {
		if (rank > std::numeric_limits<uint16_t>::max()) {
			fail("bitmap rank checkpoint exceeds uint16_t");
		}
		append_le<uint16_t>(output, static_cast<uint16_t>(rank));
		const auto end = std::min<uint32_t>(image_count, begin + checkpoint_images);
		for (uint32_t image = begin; image < end; ++image) {
			rank += (bits[image / 8U] >> (image % 8U)) & 1U;
		}
	}
	return output;
}

} // namespace

struct JpegDctBlockMajorAccessDescriptor::Impl {
	int      fd      = -1;
	uint8_t* mapping = nullptr;
	size_t   size    = 0U;
	std::vector<JpegDctBlockMajorAccessImageRecord>      config_images;
	std::vector<JpegDctBlockMajorAccessComponentRecord>  config_components;
	std::vector<JpegDctBlockMajorAccessQuantTableRecord> config_quants;

	uint64_t checksum                 = 0U;
	uint64_t fls_payload_crc           = 0U;
	uint64_t fls_size                 = 0U;
	uint64_t first_global_image_index = 0U;
	uint32_t shard_id                 = 0U;
	uint32_t image_count              = 0U;
	uint32_t rowgroup_vectors         = 0U;
	uint32_t vector_size              = 0U;
	uint32_t rowgroup_count           = 0U;
	uint32_t slot_count               = 0U;
	uint32_t component_count          = 0U;
	uint32_t quant_count              = 0U;
	uint32_t group_count              = 0U;
	uint32_t coordinate_count         = 0U;
	uint32_t cell_count               = 0U;
	uint32_t topology_count           = 0U;
	uint16_t rank_checkpoint_images   = 0U;
	uint16_t topology_stride          = 0U;

	uint64_t slots_offset      = 0U;
	uint64_t thresholds_offset = 0U;
	uint64_t cells_offset      = 0U;
	uint64_t payload_offset    = 0U;
	uint64_t topology_offset   = 0U;

	~Impl() {
		if (mapping != nullptr) {
			::munmap(mapping, size);
		}
		if (fd >= 0) {
			::close(fd);
		}
	}

	struct SlotView {
		uint32_t semantic_slot_id = 0U;
		uint32_t max_width        = 0U;
		uint32_t max_height       = 0U;
		uint16_t width_count      = 0U;
		uint16_t height_count     = 0U;
		uint32_t first_width      = 0U;
		uint32_t first_height     = 0U;
		uint32_t first_cell       = 0U;
		uint32_t cell_count       = 0U;
		uint32_t coordinate_count = 0U;
		uint32_t first_group      = 0U;
		uint32_t group_count      = 0U;
		uint32_t first_topology   = 0U;
		uint32_t topology_count   = 0U;
		bool     z_order          = false;
	};

	struct CellView {
		uint16_t present_count = 0U;
		JpegDctBlockMajorPresenceEncoding encoding = JpegDctBlockMajorPresenceEncoding::kEmpty;
		uint32_t payload_relative_offset = 0U;
	};

	[[nodiscard]] SlotView slot(const uint32_t index) const {
		if (index >= slot_count) {
			fail("semantic slot index is outside the descriptor");
		}
		const auto offset = slots_offset + static_cast<uint64_t>(index) * kSlotRecordBytes;
		SlotView result;
		result.semantic_slot_id = read_le<uint32_t>(mapping, size, offset, "slot semantic id");
		result.max_width        = read_le<uint32_t>(mapping, size, offset + 4U, "slot max width");
		result.max_height       = read_le<uint32_t>(mapping, size, offset + 8U, "slot max height");
		result.width_count      = read_le<uint16_t>(mapping, size, offset + 12U, "slot width count");
		result.height_count     = read_le<uint16_t>(mapping, size, offset + 14U, "slot height count");
		result.first_width      = read_le<uint32_t>(mapping, size, offset + 16U, "slot first width");
		result.first_height     = read_le<uint32_t>(mapping, size, offset + 20U, "slot first height");
		result.first_cell       = read_le<uint32_t>(mapping, size, offset + 24U, "slot first cell");
		result.cell_count       = read_le<uint32_t>(mapping, size, offset + 28U, "slot cell count");
		result.coordinate_count = read_le<uint32_t>(mapping, size, offset + 32U, "slot coordinate count");
		result.first_group      = read_le<uint32_t>(mapping, size, offset + 36U, "slot first group");
		result.group_count      = read_le<uint32_t>(mapping, size, offset + 40U, "slot group count");
		result.first_topology   = read_le<uint32_t>(mapping, size, offset + 44U, "slot first topology checkpoint");
		result.topology_count   = read_le<uint32_t>(mapping, size, offset + 48U, "slot topology checkpoint count");
		result.z_order          = (read_le<uint32_t>(mapping, size, offset + 52U, "slot flags") & 1U) != 0U;
		return result;
	}

	[[nodiscard]] std::optional<SlotView> find_slot(const uint32_t semantic_slot_id) const {
		for (uint32_t index = 0U; index < slot_count; ++index) {
			auto value = slot(index);
			if (value.semantic_slot_id == semantic_slot_id) {
				return value;
			}
		}
		return std::nullopt;
	}

	[[nodiscard]] uint16_t threshold(const uint32_t index) const {
		const auto threshold_count = (cells_offset - thresholds_offset) / sizeof(uint16_t);
		if (index >= threshold_count) {
			fail("threshold index is outside the descriptor");
		}
		return read_le<uint16_t>(mapping,
		                         size,
		                         thresholds_offset + static_cast<uint64_t>(index) * sizeof(uint16_t),
		                         "threshold value");
	}

	[[nodiscard]] uint32_t lower_bound_threshold(const uint32_t first,
	                                             const uint16_t count,
	                                             const uint32_t value) const {
		uint32_t begin = 0U;
		uint32_t end   = count;
		while (begin < end) {
			const auto middle = begin + (end - begin) / 2U;
			if (threshold(first + middle) < value) {
				begin = middle + 1U;
			} else {
				end = middle;
			}
		}
		return begin;
	}

	[[nodiscard]] uint32_t cell_id(const SlotView& slot_value, const uint32_t x, const uint32_t y) const {
		if (x >= slot_value.max_width || y >= slot_value.max_height) {
			fail("block coordinate is outside its semantic slot");
		}
		const auto width_index  = lower_bound_threshold(slot_value.first_width, slot_value.width_count, x + 1U);
		const auto height_index = lower_bound_threshold(slot_value.first_height, slot_value.height_count, y + 1U);
		if (width_index >= slot_value.width_count || height_index >= slot_value.height_count) {
			fail("block coordinate cannot be mapped to a threshold cell");
		}
		return slot_value.first_cell + width_index * slot_value.height_count + height_index;
	}

	[[nodiscard]] CellView cell(const uint32_t id) const {
		if (id >= cell_count) {
			fail("rank cell is outside the descriptor");
		}
		const auto offset = cells_offset + static_cast<uint64_t>(id) * kCellRecordBytes;
		CellView result;
		result.present_count = read_le<uint16_t>(mapping, size, offset, "cell present count");
		result.encoding = static_cast<JpegDctBlockMajorPresenceEncoding>(
		    read_le<uint8_t>(mapping, size, offset + 2U, "cell encoding"));
		result.payload_relative_offset = read_le<uint32_t>(mapping, size, offset + 4U, "cell payload offset");
		return result;
	}

	[[nodiscard]] const uint8_t* payload_data(const CellView& value) const {
		const auto payload_size = topology_offset - payload_offset;
		if (value.payload_relative_offset > payload_size) {
			fail("rank cell payload offset is outside the payload section");
		}
		return mapping + payload_offset + value.payload_relative_offset;
	}

	[[nodiscard]] size_t payload_remaining(const CellView& value) const {
		return static_cast<size_t>(topology_offset - payload_offset - value.payload_relative_offset);
	}
};

JpegDctBlockMajorAccessDescriptor::JpegDctBlockMajorAccessDescriptor(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {
}

JpegDctBlockMajorAccessDescriptor::JpegDctBlockMajorAccessDescriptor(
    JpegDctBlockMajorAccessDescriptor&&) noexcept = default;
JpegDctBlockMajorAccessDescriptor& JpegDctBlockMajorAccessDescriptor::operator=(
    JpegDctBlockMajorAccessDescriptor&&) noexcept = default;
JpegDctBlockMajorAccessDescriptor::~JpegDctBlockMajorAccessDescriptor() = default;

JpegDctBlockMajorAccessDescriptor JpegDctBlockMajorAccessDescriptor::Open(
    const std::filesystem::path& descriptor_path) {
	auto impl = std::make_unique<Impl>();
	impl->fd = ::open(descriptor_path.c_str(), O_RDONLY | O_CLOEXEC);
	if (impl->fd < 0) {
		fail("cannot open descriptor for mmap: " + descriptor_path.string() + ": " + std::strerror(errno));
	}
	struct stat status {};
	if (::fstat(impl->fd, &status) != 0) {
		fail("cannot stat descriptor: " + descriptor_path.string());
	}
	if (status.st_size < static_cast<off_t>(kHeaderBytes) ||
	    static_cast<uint64_t>(status.st_size) > std::numeric_limits<size_t>::max()) {
		fail("descriptor file size is invalid");
	}
	const auto region         = detail::read_container_directory(descriptor_path).sections[3];
	const auto mapping_offset = region.offset;
	impl->size                = region.size;
	void* mapping             = ::mmap(nullptr, impl->size, PROT_READ, MAP_SHARED, impl->fd, mapping_offset);
	if (mapping == MAP_FAILED) {
		fail("mmap failed for descriptor: " + descriptor_path.string());
	}
	impl->mapping = static_cast<uint8_t*>(mapping);
	if (!std::equal(kMagic.begin(), kMagic.end(), impl->mapping)) {
		fail("invalid descriptor magic");
	}
	if (read_le<uint16_t>(impl->mapping, impl->size, 8U, "format version") !=
	    kJpegDctBlockMajorAccessVersion) {
		fail("unsupported descriptor version");
	}
	if (read_le<uint16_t>(impl->mapping, impl->size, 10U, "header size") != kHeaderBytes) {
		fail("unsupported descriptor header size");
	}
	const auto flags = read_le<uint32_t>(impl->mapping, impl->size, 12U, "flags");
	if ((flags & kRequiredFlags) != kRequiredFlags || (flags & ~kKnownFlags) != 0U) {
		fail("descriptor flags are incompatible");
	}
	if (read_le<uint64_t>(impl->mapping, impl->size, 16U, "descriptor bytes") != impl->size) {
		fail("descriptor byte count disagrees with the mapped file");
	}
	impl->checksum = read_le<uint64_t>(impl->mapping, impl->size, 24U, "descriptor CRC64");
	if (compute_descriptor_crc64(impl->mapping, impl->size) != impl->checksum) {
		fail("descriptor CRC64 mismatch");
	}
	impl->fls_payload_crc           = read_le<uint64_t>(impl->mapping, impl->size, 64U, "FLS payload CRC64");
	impl->fls_size                 = read_le<uint64_t>(impl->mapping, impl->size, 72U, "FLS bytes");
	impl->first_global_image_index = read_le<uint64_t>(impl->mapping, impl->size, 80U, "first global image");
	impl->shard_id                 = read_le<uint32_t>(impl->mapping, impl->size, 88U, "shard id");
	impl->image_count              = read_le<uint32_t>(impl->mapping, impl->size, 92U, "image count");
	impl->rowgroup_vectors         = read_le<uint32_t>(impl->mapping, impl->size, 96U, "rowgroup vectors");
	impl->vector_size              = read_le<uint32_t>(impl->mapping, impl->size, 100U, "vector size");
	impl->rowgroup_count           = read_le<uint32_t>(impl->mapping, impl->size, 104U, "rowgroup count");
	impl->slot_count               = read_le<uint32_t>(impl->mapping, impl->size, 108U, "slot count");

	impl->group_count            = read_le<uint32_t>(impl->mapping, impl->size, 112, "groups");
	impl->cell_count             = read_le<uint32_t>(impl->mapping, impl->size, 116, "cells");
	impl->topology_count         = read_le<uint32_t>(impl->mapping, impl->size, 120, "topology count");
	impl->rank_checkpoint_images = read_le<uint16_t>(impl->mapping, impl->size, 124, "rank stride");
	impl->topology_stride        = read_le<uint16_t>(impl->mapping, impl->size, 126, "topology stride");
	const auto metadata          = detail::read_container_metadata(descriptor_path, false);
	if (metadata.images.size() != impl->image_count)
		fail("JPEG and geometry image counts disagree");
	std::map<uint32_t, uint16_t> profile_quants;
	for (const auto& profile : metadata.encoding_profiles) {
		auto found = std::find_if(impl->config_quants.begin(), impl->config_quants.end(), [&](const auto& q) {
			return q.values == profile.quant_table_values;
		});
		if (found == impl->config_quants.end()) {
			if (impl->config_quants.size() >= UINT16_MAX)
				fail("too many quantization matrices");
			impl->config_quants.push_back({static_cast<uint16_t>(impl->config_quants.size()),
			                               profile.quant_table_fingerprint,
			                               profile.quant_table_values});
			found = impl->config_quants.end() - 1;
		}
		profile_quants.emplace(profile.profile_id, found->dictionary_id);
	}
	for (const auto& source : metadata.images) {
		if (!std::in_range<int16_t>(source.jpeg_color_space))
			fail("JPEG color space exceeds index contract");
		JpegDctBlockMajorAccessImageRecord img;
		img.image_width      = source.image_width;
		img.image_height     = source.image_height;
		img.first_component  = static_cast<uint32_t>(impl->config_components.size());
		img.data_precision   = source.data_precision;
		img.jpeg_color_space = static_cast<int16_t>(source.jpeg_color_space);
		for (const auto& c : source.components) {
			if (!c.present)
				continue;
			if (c.semantic_slot_id >= 16 || c.local_component_index > UINT16_MAX || c.width_in_blocks > UINT16_MAX ||
			    c.height_in_blocks > UINT16_MAX || !std::in_range<uint8_t>(c.h_samp_factor) ||
			    !std::in_range<uint8_t>(c.v_samp_factor) || !std::in_range<int16_t>(c.component_id) ||
			    !std::in_range<int16_t>(c.quant_tbl_no))
				fail("JPEG component geometry exceeds spatial index contract");
			JpegDctBlockMajorAccessComponentRecord comp;
			comp.semantic_slot_id      = static_cast<uint16_t>(c.semantic_slot_id);
			comp.local_component_index = static_cast<uint16_t>(c.local_component_index);
			comp.width_in_blocks       = static_cast<uint16_t>(c.width_in_blocks);
			comp.height_in_blocks      = static_cast<uint16_t>(c.height_in_blocks);
			comp.h_samp_factor         = static_cast<uint8_t>(c.h_samp_factor);
			comp.v_samp_factor         = static_cast<uint8_t>(c.v_samp_factor);
			comp.encoding_profile_id   = c.encoding_profile_id;
			comp.quant_dictionary_id =
			    c.encoding_profile_id == UINT32_MAX ? UINT16_MAX : profile_quants.at(c.encoding_profile_id);
			comp.component_id       = static_cast<int16_t>(c.component_id);
			comp.quant_table_number = static_cast<int16_t>(c.quant_tbl_no);
			impl->config_components.push_back(comp);
			img.present_slot_mask |= 1U << c.semantic_slot_id;
			++img.component_count;
		}
		impl->config_images.push_back(img);
	}
	impl->component_count = static_cast<uint32_t>(impl->config_components.size());
	impl->quant_count     = static_cast<uint32_t>(impl->config_quants.size());

	if (impl->image_count == 0U || impl->image_count > std::numeric_limits<uint16_t>::max() ||
	    impl->rank_checkpoint_images == 0U || impl->topology_stride == 0U ||
	    impl->vector_size != fastlanes::CFG::VEC_SZ) {
		fail("descriptor geometry is unsupported");
	}

	impl->slots_offset      = read_le<uint64_t>(impl->mapping, impl->size, 128, "slots");
	impl->thresholds_offset = read_le<uint64_t>(impl->mapping, impl->size, 136, "thresholds");
	impl->cells_offset      = read_le<uint64_t>(impl->mapping, impl->size, 144, "cells");
	impl->payload_offset    = read_le<uint64_t>(impl->mapping, impl->size, 152, "rank payload");
	impl->topology_offset   = read_le<uint64_t>(impl->mapping, impl->size, 160, "topology");

	const std::array<uint64_t, 6> offsets {impl->slots_offset,
	                                       impl->thresholds_offset,
	                                       impl->cells_offset,
	                                       impl->payload_offset,
	                                       impl->topology_offset,
	                                       impl->size};
	if (offsets.front() < kHeaderBytes || !std::is_sorted(offsets.begin(), offsets.end())) {
		fail("descriptor section offsets are not monotonic");
	}
	const auto exact_section = [&](const uint64_t begin, const uint64_t end, const uint64_t count,
	                               const uint64_t record_bytes, const char* label) {
		if (count > std::numeric_limits<uint64_t>::max() / record_bytes || end - begin != count * record_bytes) {
			fail(std::string(label) + " section size disagrees with its count");
		}
	};
	exact_section(impl->slots_offset, impl->thresholds_offset, impl->slot_count, kSlotRecordBytes, "slot");
	exact_section(impl->cells_offset, impl->payload_offset, impl->cell_count, kCellRecordBytes, "cell");
	exact_section(impl->topology_offset, impl->size, impl->topology_count, kTopologyRecordBytes, "topology");

	for (uint32_t slot_index = 0U; slot_index < impl->slot_count; ++slot_index) {
		const auto slot = impl->slot(slot_index);
		if (slot.width_count == 0U || slot.height_count == 0U ||
		    slot.cell_count != static_cast<uint32_t>(slot.width_count) * slot.height_count ||
		    slot.first_cell > impl->cell_count || slot.cell_count > impl->cell_count - slot.first_cell ||
		    slot.first_group > impl->group_count || slot.group_count > impl->group_count - slot.first_group ||
		    slot.first_topology > impl->topology_count ||
		    slot.topology_count > impl->topology_count - slot.first_topology) {
			fail("semantic slot range is outside its descriptor section");
		}
		for (uint32_t index = 1U; index < slot.width_count; ++index) {
			if (impl->threshold(slot.first_width + index - 1U) >= impl->threshold(slot.first_width + index)) {
				fail("slot width thresholds are not strictly increasing");
			}
		}
		for (uint32_t index = 1U; index < slot.height_count; ++index) {
			if (impl->threshold(slot.first_height + index - 1U) >= impl->threshold(slot.first_height + index)) {
				fail("slot height thresholds are not strictly increasing");
			}
		}
	}
	for (uint32_t cell_id = 0U; cell_id < impl->cell_count; ++cell_id) {
		const auto cell = impl->cell(cell_id);
		if (cell.present_count > impl->image_count ||
		    static_cast<uint8_t>(cell.encoding) >
		        static_cast<uint8_t>(JpegDctBlockMajorPresenceEncoding::kBitmapRank)) {
			fail("rank cell has an invalid encoding or present count");
		}
		if ((cell.present_count == 0U) != (cell.encoding == JpegDctBlockMajorPresenceEncoding::kEmpty) ||
		    (cell.present_count == impl->image_count) !=
		        (cell.encoding == JpegDctBlockMajorPresenceEncoding::kAllPresent)) {
			fail("rank cell canonical encoding disagrees with its present count");
		}
		static_cast<void>(impl->payload_data(cell));
	}
	return JpegDctBlockMajorAccessDescriptor(std::move(impl));
}

uint32_t JpegDctBlockMajorAccessDescriptor::shard_id() const noexcept {
	return impl_->shard_id;
}

uint64_t JpegDctBlockMajorAccessDescriptor::first_global_image_index() const noexcept {
	return impl_->first_global_image_index;
}

uint32_t JpegDctBlockMajorAccessDescriptor::image_count() const noexcept {
	return impl_->image_count;
}

uint32_t JpegDctBlockMajorAccessDescriptor::group_count() const noexcept {
	return impl_->group_count;
}

uint32_t JpegDctBlockMajorAccessDescriptor::rank_cell_count() const noexcept {
	return impl_->cell_count;
}

uint32_t JpegDctBlockMajorAccessDescriptor::semantic_slot_count() const noexcept {
	return impl_->slot_count;
}

size_t JpegDctBlockMajorAccessDescriptor::descriptor_bytes() const noexcept {
	return impl_->size;
}

uint64_t JpegDctBlockMajorAccessDescriptor::descriptor_crc64() const noexcept {
	return impl_->checksum;
}

JpegDctBlockMajorAccessImageRecord JpegDctBlockMajorAccessDescriptor::image(const uint32_t local_image_index) const {
	return impl_->config_images.at(local_image_index);
}

JpegDctBlockMajorAccessComponentRecord
JpegDctBlockMajorAccessDescriptor::component(const uint32_t component_index) const {
	return impl_->config_components.at(component_index);
}

JpegDctBlockMajorAccessRankCellRecord
JpegDctBlockMajorAccessDescriptor::rank_cell(const uint32_t cell_id) const {
	const auto cell = impl_->cell(cell_id);
	JpegDctBlockMajorAccessRankCellRecord result;
	result.cell_id                = cell_id;
	result.image_count            = impl_->image_count;
	result.present_count          = cell.present_count;
	result.rank_checkpoint_images = impl_->rank_checkpoint_images;
	result.encoding               = cell.encoding;
	size_t payload_bytes = 0U;
	if (cell.encoding == JpegDctBlockMajorPresenceEncoding::kSparseList ||
	    cell.encoding == JpegDctBlockMajorPresenceEncoding::kMissingList) {
		const auto listed_count = cell.encoding == JpegDctBlockMajorPresenceEncoding::kSparseList
		                              ? cell.present_count
		                              : impl_->image_count - cell.present_count;
		const auto* data = impl_->payload_data(cell);
		const auto size  = impl_->payload_remaining(cell);
		for (uint32_t index = 0U; index < listed_count; ++index) {
			(void)consume_uleb128(data, size, payload_bytes, "exported rank-cell id");
		}
	} else if (cell.encoding == JpegDctBlockMajorPresenceEncoding::kBitmapRank) {
		const auto bit_bytes = (impl_->image_count + 7U) / 8U;
		const auto checkpoint_count =
		    (impl_->image_count + impl_->rank_checkpoint_images - 1U) / impl_->rank_checkpoint_images;
		const auto required = static_cast<uint64_t>(bit_bytes) +
		                      static_cast<uint64_t>(checkpoint_count) * sizeof(uint16_t);
		if (required > impl_->payload_remaining(cell) || required > std::numeric_limits<size_t>::max()) {
			fail("exported bitmap-rank payload is truncated");
		}
		payload_bytes = static_cast<size_t>(required);
	}
	if (payload_bytes != 0U) {
		const auto* data = impl_->payload_data(cell);
		result.payload.assign(data, data + payload_bytes);
	}
	return result;
}

JpegDctBlockMajorAccessQuantTableRecord
JpegDctBlockMajorAccessDescriptor::quant_table(const uint16_t dictionary_id) const {
	return impl_->config_quants.at(dictionary_id);
}

JpegDctBlockMajorAccessRank JpegDctBlockMajorAccessDescriptor::Rank(const uint32_t semantic_slot_id,
	                                                                const uint32_t block_x,
	                                                                const uint32_t block_y,
	                                                                const uint32_t local_image_index) const {
	if (local_image_index >= impl_->image_count) {
		fail("rank image index is outside the descriptor");
	}
	const auto slot = impl_->find_slot(semantic_slot_id);
	if (!slot || block_x >= slot->max_width || block_y >= slot->max_height) {
		return {};
	}
	JpegDctBlockMajorAccessRank result;
	result.cell_id = impl_->cell_id(*slot, block_x, block_y);
	const auto cell = impl_->cell(result.cell_id);
	switch (cell.encoding) {
	case JpegDctBlockMajorPresenceEncoding::kEmpty:
		return result;
	case JpegDctBlockMajorPresenceEncoding::kAllPresent:
		result.rank    = local_image_index;
		result.present = true;
		return result;
	case JpegDctBlockMajorPresenceEncoding::kSparseList:
	case JpegDctBlockMajorPresenceEncoding::kMissingList: {
		const auto listed_count = cell.encoding == JpegDctBlockMajorPresenceEncoding::kSparseList
		                              ? cell.present_count
		                              : impl_->image_count - cell.present_count;
		const auto* data = impl_->payload_data(cell);
		const auto size  = impl_->payload_remaining(cell);
		size_t cursor = 0U;
		uint32_t value = 0U;
		uint32_t listed_before = 0U;
		bool listed = false;
		for (uint32_t index = 0U; index < listed_count; ++index) {
			const auto delta = consume_uleb128(data, size, cursor, "presence id");
			if (index == 0U) {
				value = delta;
			} else {
				if (delta == 0U || value > std::numeric_limits<uint32_t>::max() - delta) {
					fail("presence list is not strictly increasing");
				}
				value += delta;
			}
			if (value >= impl_->image_count) {
				fail("presence list image id is outside the shard");
			}
			if (value < local_image_index) {
				++listed_before;
			} else {
				listed = value == local_image_index;
				break;
			}
		}
		if (cell.encoding == JpegDctBlockMajorPresenceEncoding::kSparseList) {
			result.rank    = listed_before;
			result.present = listed;
		} else {
			result.rank    = local_image_index - listed_before;
			result.present = !listed;
		}
		return result;
	}
	case JpegDctBlockMajorPresenceEncoding::kBitmapRank: {
		const auto bit_bytes = (impl_->image_count + 7U) / 8U;
		const auto checkpoint = local_image_index / impl_->rank_checkpoint_images;
		const auto* data = impl_->payload_data(cell);
		const auto required = static_cast<uint64_t>(bit_bytes) +
		                      static_cast<uint64_t>((impl_->image_count + impl_->rank_checkpoint_images - 1U) /
		                                            impl_->rank_checkpoint_images) *
		                          sizeof(uint16_t);
		if (required > impl_->payload_remaining(cell)) {
			fail("bitmap-rank payload is truncated");
		}
		result.rank = read_le<uint16_t>(data,
		                                static_cast<size_t>(required),
		                                bit_bytes + checkpoint * sizeof(uint16_t),
		                                "bitmap rank checkpoint");
		const auto begin = checkpoint * impl_->rank_checkpoint_images;
		for (uint32_t image = begin; image < local_image_index; ++image) {
			result.rank += (data[image / 8U] >> (image % 8U)) & 1U;
		}
		result.present = ((data[local_image_index / 8U] >> (local_image_index % 8U)) & 1U) != 0U;
		return result;
	}
	}
	fail("unknown presence encoding");
}

uint32_t JpegDctBlockMajorAccessDescriptor::RankBefore(const uint32_t semantic_slot_id,
	                                                    const uint32_t block_x,
	                                                    const uint32_t block_y,
	                                                    const uint32_t local_image_exclusive) const {
	if (local_image_exclusive > impl_->image_count) {
		fail("rank-exclusive image index is outside the descriptor");
	}
	const auto slot = impl_->find_slot(semantic_slot_id);
	if (!slot || block_x >= slot->max_width || block_y >= slot->max_height) {
		return 0U;
	}
	const auto cell_id = impl_->cell_id(*slot, block_x, block_y);
	return RankCellInterval(cell_id, 0U, local_image_exclusive).rank_end;
}

JpegDctBlockMajorAccessRankInterval JpegDctBlockMajorAccessDescriptor::RankCellInterval(
	const uint32_t cell_id, const uint32_t local_image_begin, const uint32_t local_image_end) const {
	if (local_image_begin > local_image_end || local_image_end > impl_->image_count) {
		fail("rank-cell interval is outside the descriptor");
	}
	const auto cell = impl_->cell(cell_id);
	JpegDctBlockMajorAccessRankInterval result;
	switch (cell.encoding) {
	case JpegDctBlockMajorPresenceEncoding::kEmpty:
		return result;
	case JpegDctBlockMajorPresenceEncoding::kAllPresent:
		return {local_image_begin, local_image_end};
	case JpegDctBlockMajorPresenceEncoding::kSparseList:
	case JpegDctBlockMajorPresenceEncoding::kMissingList: {
		const auto listed_count = cell.encoding == JpegDctBlockMajorPresenceEncoding::kSparseList
		                              ? cell.present_count
		                              : impl_->image_count - cell.present_count;
		const auto* data = impl_->payload_data(cell);
		const auto size  = impl_->payload_remaining(cell);
		size_t cursor = 0U;
		uint32_t value = 0U;
		uint32_t listed_before_begin = 0U;
		uint32_t listed_before_end   = 0U;
		for (uint32_t index = 0U; index < listed_count; ++index) {
			const auto delta = consume_uleb128(data, size, cursor, "rank-cell interval presence id");
			if (index == 0U) {
				value = delta;
			} else {
				if (delta == 0U || value > std::numeric_limits<uint32_t>::max() - delta) {
					fail("rank-cell interval presence list is not strictly increasing");
				}
				value += delta;
			}
			if (value >= impl_->image_count) {
				fail("rank-cell interval presence id is outside the shard");
			}
			listed_before_begin += value < local_image_begin ? 1U : 0U;
			listed_before_end += value < local_image_end ? 1U : 0U;
			if (value >= local_image_end) {
				break;
			}
		}
		if (cell.encoding == JpegDctBlockMajorPresenceEncoding::kSparseList) {
			return {listed_before_begin, listed_before_end};
		}
		return {local_image_begin - listed_before_begin, local_image_end - listed_before_end};
	}
	case JpegDctBlockMajorPresenceEncoding::kBitmapRank: {
		const auto bit_bytes = (impl_->image_count + 7U) / 8U;
		const auto checkpoint_count =
		    (impl_->image_count + impl_->rank_checkpoint_images - 1U) / impl_->rank_checkpoint_images;
		const auto required = static_cast<uint64_t>(bit_bytes) +
		                      static_cast<uint64_t>(checkpoint_count) * sizeof(uint16_t);
		if (required > impl_->payload_remaining(cell)) {
			fail("rank-cell interval bitmap payload is truncated");
		}
		const auto* data = impl_->payload_data(cell);
		const auto rank_before = [&](const uint32_t exclusive) {
			if (exclusive == impl_->image_count) {
				return static_cast<uint32_t>(cell.present_count);
			}
			const auto checkpoint = exclusive / impl_->rank_checkpoint_images;
			uint32_t rank = read_le<uint16_t>(data,
			                                       static_cast<size_t>(required),
			                                       bit_bytes + checkpoint * sizeof(uint16_t),
			                                       "rank-cell interval bitmap checkpoint");
			uint32_t image = checkpoint * impl_->rank_checkpoint_images;
			while (image < exclusive && (image & 7U) != 0U) {
				rank += (data[image / 8U] >> (image % 8U)) & 1U;
				++image;
			}
			while (image + 8U <= exclusive) {
				rank += static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned>(data[image / 8U])));
				image += 8U;
			}
			while (image < exclusive) {
				rank += (data[image / 8U] >> (image % 8U)) & 1U;
				++image;
			}
			return rank;
		};
		return {rank_before(local_image_begin), rank_before(local_image_end)};
	}
	}
	fail("unknown presence encoding");
}

std::optional<uint32_t> JpegDctBlockMajorAccessDescriptor::Select(const uint32_t semantic_slot_id,
	                                                               const uint32_t block_x,
	                                                               const uint32_t block_y,
	                                                               const uint32_t present_rank) const {
	const auto slot = impl_->find_slot(semantic_slot_id);
	if (!slot || block_x >= slot->max_width || block_y >= slot->max_height) {
		return std::nullopt;
	}
	return SelectCell(impl_->cell_id(*slot, block_x, block_y), present_rank);
}

std::optional<uint32_t> JpegDctBlockMajorAccessDescriptor::SelectCell(
	const uint32_t cell_id, const uint32_t present_rank) const {
	const auto cell = impl_->cell(cell_id);
	if (present_rank >= cell.present_count) {
		return std::nullopt;
	}
	if (cell.encoding == JpegDctBlockMajorPresenceEncoding::kAllPresent) {
		return present_rank;
	}
	if (cell.encoding == JpegDctBlockMajorPresenceEncoding::kSparseList) {
		const auto* data = impl_->payload_data(cell);
		const auto size  = impl_->payload_remaining(cell);
		size_t cursor = 0U;
		uint32_t value = 0U;
		for (uint32_t index = 0U; index <= present_rank; ++index) {
			const auto delta = consume_uleb128(data, size, cursor, "sparse select id");
			value = index == 0U ? delta : value + delta;
		}
		return value;
	}
	if (cell.encoding == JpegDctBlockMajorPresenceEncoding::kMissingList) {
		const auto missing_count = impl_->image_count - cell.present_count;
		const auto* data = impl_->payload_data(cell);
		const auto size  = impl_->payload_remaining(cell);
		size_t cursor = 0U;
		uint32_t candidate = present_rank;
		uint32_t missing_value = 0U;
		for (uint32_t missing_index = 0U; missing_index < missing_count; ++missing_index) {
			const auto delta = consume_uleb128(data, size, cursor, "missing select id");
			if (missing_index == 0U) {
				missing_value = delta;
			} else {
				if (delta == 0U || missing_value > std::numeric_limits<uint32_t>::max() - delta) {
					fail("missing list is not strictly increasing");
				}
				missing_value += delta;
			}
			if (missing_value > candidate) {
				break;
			}
			++candidate;
		}
		if (candidate >= impl_->image_count) {
			fail("missing-list select did not find a present image");
		}
		return candidate;
	}
	if (cell.encoding == JpegDctBlockMajorPresenceEncoding::kBitmapRank) {
		const auto* data = impl_->payload_data(cell);
		const auto bit_bytes = (impl_->image_count + 7U) / 8U;
		const auto checkpoint_count =
		    (impl_->image_count + impl_->rank_checkpoint_images - 1U) / impl_->rank_checkpoint_images;
		const auto required = static_cast<uint64_t>(bit_bytes) +
		                      static_cast<uint64_t>(checkpoint_count) * sizeof(uint16_t);
		if (required > impl_->payload_remaining(cell)) {
			fail("bitmap select payload is truncated");
		}
		uint32_t checkpoint = 0U;
		while (checkpoint + 1U < checkpoint_count &&
		       read_le<uint16_t>(data,
		                         static_cast<size_t>(required),
		                         bit_bytes + (checkpoint + 1U) * sizeof(uint16_t),
		                         "bitmap select checkpoint") <= present_rank) {
			++checkpoint;
		}
		uint32_t rank = read_le<uint16_t>(data,
		                                  static_cast<size_t>(required),
		                                  bit_bytes + checkpoint * sizeof(uint16_t),
		                                  "bitmap select checkpoint");
		uint32_t image = checkpoint * impl_->rank_checkpoint_images;
		while (image < impl_->image_count && (image & 7U) != 0U) {
			if (((data[image / 8U] >> (image % 8U)) & 1U) != 0U && rank++ == present_rank) {
				return image;
			}
			++image;
		}
		while (image + 8U <= impl_->image_count) {
			const auto byte = data[image / 8U];
			const auto count = static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned>(byte)));
			if (rank + count > present_rank) {
				for (uint32_t bit = 0U; bit < 8U; ++bit) {
					if (((byte >> bit) & 1U) != 0U && rank++ == present_rank) {
						return image + bit;
					}
				}
				fail("bitmap select byte rank is inconsistent");
			}
			rank += count;
			image += 8U;
		}
		while (image < impl_->image_count) {
			if (((data[image / 8U] >> (image % 8U)) & 1U) != 0U && rank++ == present_rank) {
				return image;
			}
			++image;
		}
		fail("bitmap select did not find a present image");
	}
	return std::nullopt;
}

std::optional<JpegDctBlockMajorAccessGroup>
JpegDctBlockMajorAccessDescriptor::FindGroup(const uint32_t semantic_slot_id,
	                                          const uint32_t block_x,
	                                          const uint32_t block_y) const {
	const auto slot = impl_->find_slot(semantic_slot_id);
	if (!slot || block_x >= slot->max_width || block_y >= slot->max_height) {
		return std::nullopt;
	}
	const auto position = static_cast<uint32_t>(detail::block_order_rank(slot->max_width,
	                                                                  slot->max_height,
	                                                                  block_x,
	                                                                  block_y,
	                                                                  slot->z_order
	                                                                      ? JpegDctSpatialOrder::kZOrder
	                                                                      : JpegDctSpatialOrder::kRaster));
	const auto checkpoint_relative = position / impl_->topology_stride;
	if (checkpoint_relative >= slot->topology_count) {
		fail("topology checkpoint is outside its slot");
	}
	const auto checkpoint_offset = impl_->topology_offset +
	                               static_cast<uint64_t>(slot->first_topology + checkpoint_relative) *
	                                   kTopologyRecordBytes;
	uint32_t positive_before =
	    read_le<uint32_t>(impl_->mapping, impl_->size, checkpoint_offset, "checkpoint positive rank");
	uint64_t row_start = read_le<uint64_t>(impl_->mapping, impl_->size, checkpoint_offset + 8U, "checkpoint row");
	uint32_t rowgroup =
	    read_le<uint32_t>(impl_->mapping, impl_->size, checkpoint_offset + 16U, "checkpoint rowgroup");
	uint32_t row_in_rowgroup =
	    read_le<uint32_t>(impl_->mapping, impl_->size, checkpoint_offset + 20U, "checkpoint row in rowgroup");
	const uint64_t rowgroup_capacity = static_cast<uint64_t>(impl_->rowgroup_vectors) * impl_->vector_size;
	const auto begin = checkpoint_relative * impl_->topology_stride;
	for (uint32_t current = begin; current <= position; ++current) {
		const auto coordinate = coordinate_at_rank(slot->max_width, slot->max_height, current, slot->z_order);
		const auto rank_cell_id = impl_->cell_id(*slot, coordinate.x, coordinate.y);
		const auto row_count = impl_->cell(rank_cell_id).present_count;
		if (row_count == 0U) {
			if (current == position) {
				return std::nullopt;
			}
			continue;
		}
		if (row_in_rowgroup != 0U && static_cast<uint64_t>(row_in_rowgroup) + row_count > rowgroup_capacity) {
			++rowgroup;
			row_in_rowgroup = 0U;
		}
		if (current == position) {
			return JpegDctBlockMajorAccessGroup {semantic_slot_id,
			                                          block_x,
			                                          block_y,
			                                          slot->first_group + positive_before,
			                                          rank_cell_id,
			                                          row_start,
			                                          row_count,
			                                          rowgroup,
			                                          row_in_rowgroup};
		}
		++positive_before;
		row_start += row_count;
		row_in_rowgroup += row_count;
	}
	fail("topology scan did not resolve the requested group");
}

std::vector<JpegDctBlockMajorAccessGroup> JpegDctBlockMajorAccessDescriptor::FindGroups(
	const uint32_t semantic_slot_id, const std::vector<std::array<uint32_t, 2>>& block_coordinates) const {
	std::vector<JpegDctBlockMajorAccessGroup> results(block_coordinates.size());
	const auto slot = impl_->find_slot(semantic_slot_id);
	if (!slot || block_coordinates.empty()) {
		return results;
	}
	struct Query {
		uint32_t position    = 0U;
		uint32_t input_index = 0U;
		uint32_t x           = 0U;
		uint32_t y           = 0U;
	};
	std::vector<Query> queries;
	queries.reserve(block_coordinates.size());
	for (uint32_t input_index = 0U; input_index < block_coordinates.size(); ++input_index) {
		const auto x = block_coordinates[input_index][0];
		const auto y = block_coordinates[input_index][1];
		if (x >= slot->max_width || y >= slot->max_height) {
			continue;
		}
		const auto position = detail::block_order_rank(slot->max_width,
		                                               slot->max_height,
		                                               x,
		                                               y,
		                                               slot->z_order ? JpegDctSpatialOrder::kZOrder
		                                                             : JpegDctSpatialOrder::kRaster);
		if (position > std::numeric_limits<uint32_t>::max()) {
			fail("coordinate position exceeds descriptor-v1 limits");
		}
		queries.push_back({static_cast<uint32_t>(position), input_index, x, y});
	}
	std::sort(queries.begin(), queries.end(), [](const auto& lhs, const auto& rhs) {
		return std::tie(lhs.position, lhs.input_index) < std::tie(rhs.position, rhs.input_index);
	});
	const uint64_t rowgroup_capacity = static_cast<uint64_t>(impl_->rowgroup_vectors) * impl_->vector_size;
	uint32_t current_position = 0U;
	uint32_t positive_before = 0U;
	uint64_t row_start = 0U;
	uint32_t rowgroup = 0U;
	uint32_t row_in_rowgroup = 0U;
	bool state_valid = false;
	size_t query_index = 0U;
	while (query_index < queries.size()) {
		const auto target = queries[query_index].position;
		if (!state_valid || target < current_position || target - current_position > impl_->topology_stride) {
			const auto checkpoint_relative = target / impl_->topology_stride;
			if (checkpoint_relative >= slot->topology_count) {
				fail("batch topology checkpoint is outside its slot");
			}
			const auto checkpoint_offset = impl_->topology_offset +
			                               static_cast<uint64_t>(slot->first_topology + checkpoint_relative) *
			                                   kTopologyRecordBytes;
			positive_before =
			    read_le<uint32_t>(impl_->mapping, impl_->size, checkpoint_offset, "batch checkpoint positive rank");
			row_start =
			    read_le<uint64_t>(impl_->mapping, impl_->size, checkpoint_offset + 8U, "batch checkpoint row");
			rowgroup = read_le<uint32_t>(
			    impl_->mapping, impl_->size, checkpoint_offset + 16U, "batch checkpoint rowgroup");
			row_in_rowgroup = read_le<uint32_t>(
			    impl_->mapping, impl_->size, checkpoint_offset + 20U, "batch checkpoint row in rowgroup");
			current_position = checkpoint_relative * impl_->topology_stride;
			state_valid = true;
		}
		while (current_position <= target) {
			const auto coordinate =
			    coordinate_at_rank(slot->max_width, slot->max_height, current_position, slot->z_order);
			const auto rank_cell_id = impl_->cell_id(*slot, coordinate.x, coordinate.y);
			const auto row_count = impl_->cell(rank_cell_id).present_count;
			if (row_count != 0U && row_in_rowgroup != 0U &&
			    static_cast<uint64_t>(row_in_rowgroup) + row_count > rowgroup_capacity) {
				++rowgroup;
				row_in_rowgroup = 0U;
			}
			if (current_position == target) {
				while (query_index < queries.size() && queries[query_index].position == target) {
					const auto& query = queries[query_index++];
					if (row_count != 0U) {
						results[query.input_index] = {semantic_slot_id,
						                              query.x,
						                              query.y,
						                              slot->first_group + positive_before,
						                              rank_cell_id,
						                              row_start,
						                              row_count,
						                              rowgroup,
						                              row_in_rowgroup};
					}
				}
			}
			if (row_count != 0U) {
				++positive_before;
				row_start += row_count;
				row_in_rowgroup += row_count;
			}
			++current_position;
		}
	}
	return results;
}

void JpegDctBlockMajorAccessDescriptor::ValidateSource(const std::filesystem::path& manifest_path,
	                                                    const JpegDctShardManifestEntry& manifest_entry,
	                                                    const std::filesystem::path& metadata_path,
	                                                    const std::filesystem::path& fls_path) const {
	const auto source_order = detail::read_container_region(manifest_path, {20, 32});
	const auto dir          = detail::read_container_directory(fls_path);
	if (metadata_path != fls_path || manifest_entry.shard_id != impl_->shard_id ||
	    manifest_entry.first_global_image_index != impl_->first_global_image_index ||
	    manifest_entry.image_count != impl_->image_count || manifest_entry.rowgroup_count != impl_->rowgroup_count ||
	    manifest_entry.block_group_count != impl_->group_count || dir.file_size != manifest_entry.fls_file_size ||
	    dir.sections[0].size != impl_->fls_size || dir.sections[3].size != manifest_entry.geometry_file_size ||
	    !std::equal(source_order.begin(), source_order.end(), impl_->mapping + 32))
		fail("container geometry/source identity mismatch");
}

JpegDctBlockMajorAccessValidationReport JpegDctBlockMajorAccessDescriptor::ValidateAgainstMetadata(
	const JpegDctDatasetMetadata& metadata, const bool exhaustive_rank_validation) const {
	if (metadata.row_ordering != JpegDctRowOrdering::kDatasetComponentMajorBlockMajorImageMinor ||
	    metadata.images.size() != impl_->image_count || metadata.block_group_index.size() != impl_->group_count) {
		fail("descriptor is incompatible with the supplied block-major metadata");
	}
	JpegDctBlockMajorAccessValidationReport report;
	uint32_t component_cursor = 0U;
	for (uint32_t image_index = 0U; image_index < impl_->image_count; ++image_index) {
		const auto& expected = metadata.images[image_index];
		const auto actual = image(image_index);
		uint16_t expected_mask = 0U;
		uint16_t expected_components = 0U;
		for (const auto& expected_component : expected.components) {
			if (!expected_component.present) {
				continue;
			}
			if (expected_component.semantic_slot_id >= 16U) {
				fail("metadata semantic slot cannot be represented in the image presence mask");
			}
			expected_mask |= static_cast<uint16_t>(1U << expected_component.semantic_slot_id);
			++expected_components;
			const auto actual_component = component(component_cursor++);
			if (actual_component.semantic_slot_id != expected_component.semantic_slot_id ||
			    actual_component.local_component_index != expected_component.local_component_index ||
			    actual_component.width_in_blocks != expected_component.width_in_blocks ||
			    actual_component.height_in_blocks != expected_component.height_in_blocks ||
			    actual_component.h_samp_factor != expected_component.h_samp_factor ||
			    actual_component.v_samp_factor != expected_component.v_samp_factor ||
			    actual_component.encoding_profile_id != expected_component.encoding_profile_id) {
				fail("descriptor component record disagrees with metadata");
			}
			++report.components_checked;
		}
		if (actual.image_width != expected.image_width || actual.image_height != expected.image_height ||
		    actual.first_component + actual.component_count != component_cursor ||
		    actual.component_count != expected_components || actual.present_slot_mask != expected_mask ||
		    actual.data_precision != expected.data_precision) {
			fail("descriptor image record disagrees with metadata");
		}
		++report.images_checked;
	}
	if (component_cursor != impl_->component_count) {
		fail("descriptor contains unreferenced component records");
	}
	uint32_t group_cursor = 0U;
	uint64_t row_cursor = 0U;
	uint32_t rowgroup_cursor = 0U;
	uint32_t row_in_rowgroup = 0U;
	const uint64_t rowgroup_capacity = static_cast<uint64_t>(impl_->rowgroup_vectors) * impl_->vector_size;
	for (uint32_t slot_index = 0U; slot_index < impl_->slot_count; ++slot_index) {
		const auto slot = impl_->slot(slot_index);
		uint32_t slot_positive = 0U;
		for (uint32_t position = 0U; position < slot.coordinate_count; ++position) {
			if (position % impl_->topology_stride == 0U) {
				const auto checkpoint_relative = position / impl_->topology_stride;
				if (checkpoint_relative >= slot.topology_count) {
					fail("descriptor topology checkpoint count is too small");
				}
				const auto offset = impl_->topology_offset +
				                    static_cast<uint64_t>(slot.first_topology + checkpoint_relative) *
				                        kTopologyRecordBytes;
				if (read_le<uint32_t>(impl_->mapping, impl_->size, offset, "checkpoint positive rank") !=
				        slot_positive ||
				    read_le<uint64_t>(impl_->mapping, impl_->size, offset + 8U, "checkpoint row") != row_cursor ||
				    read_le<uint32_t>(impl_->mapping, impl_->size, offset + 16U, "checkpoint rowgroup") !=
				        rowgroup_cursor ||
				    read_le<uint32_t>(impl_->mapping, impl_->size, offset + 20U, "checkpoint row in rowgroup") !=
				        row_in_rowgroup) {
					fail("descriptor topology checkpoint disagrees with sequential reconstruction");
				}
			}
			const auto coordinate = coordinate_at_rank(slot.max_width, slot.max_height, position, slot.z_order);
			const auto row_count = impl_->cell(impl_->cell_id(slot, coordinate.x, coordinate.y)).present_count;
			if (row_count == 0U) {
				continue;
			}
			if (row_in_rowgroup != 0U && static_cast<uint64_t>(row_in_rowgroup) + row_count > rowgroup_capacity) {
				++rowgroup_cursor;
				row_in_rowgroup = 0U;
			}
			if (group_cursor >= metadata.block_group_index.size()) {
				fail("descriptor topology has more groups than block-group table");
			}
			const auto& expected = metadata.block_group_index[group_cursor];
			if (expected.semantic_slot_id != slot.semantic_slot_id ||
			    expected.block_x != coordinate.x || expected.block_y != coordinate.y ||
			    expected.row_start != row_cursor || expected.row_count != row_count ||
			    expected.fls_rowgroup_index != rowgroup_cursor ||
			    expected.row_start_in_rowgroup != row_in_rowgroup) {
				fail("descriptor topology record disagrees with block-group table");
			}
			++group_cursor;
			++slot_positive;
			row_cursor += row_count;
			row_in_rowgroup += row_count;
			++report.groups_checked;
		}
		if (slot_positive != slot.group_count ||
		    slot.topology_count != (slot.coordinate_count + impl_->topology_stride - 1U) / impl_->topology_stride) {
			fail("descriptor semantic-slot topology totals are inconsistent");
		}
	}
	if (group_cursor != impl_->group_count) {
		fail("descriptor topology has fewer groups than block-group table");
	}
	if (exhaustive_rank_validation) {
		for (uint32_t slot_index = 0U; slot_index < impl_->slot_count; ++slot_index) {
			const auto slot = impl_->slot(slot_index);
			std::vector<Shape> shapes(impl_->image_count);
			for (uint32_t image_index = 0U; image_index < impl_->image_count; ++image_index) {
				const auto* expected_component = find_component(metadata.images[image_index], slot.semantic_slot_id);
				if (expected_component != nullptr && expected_component->present) {
					if (expected_component->width_in_blocks > std::numeric_limits<uint16_t>::max() ||
					    expected_component->height_in_blocks > std::numeric_limits<uint16_t>::max()) {
						fail("metadata component grid exceeds descriptor-v1 validation limits");
					}
					shapes[image_index] = {static_cast<uint16_t>(expected_component->width_in_blocks),
					                       static_cast<uint16_t>(expected_component->height_in_blocks)};
				}
			}
			std::vector<uint8_t> actual_presence(impl_->image_count, 0U);
			for (uint32_t width_index = 0U; width_index < slot.width_count; ++width_index) {
				for (uint32_t height_index = 0U; height_index < slot.height_count; ++height_index) {
					const auto x = static_cast<uint32_t>(impl_->threshold(slot.first_width + width_index) - 1U);
					const auto y = static_cast<uint32_t>(impl_->threshold(slot.first_height + height_index) - 1U);
					const auto cell = impl_->cell(slot.first_cell + width_index * slot.height_count + height_index);
					std::fill(actual_presence.begin(), actual_presence.end(), 0U);
					if (cell.encoding == JpegDctBlockMajorPresenceEncoding::kAllPresent) {
						std::fill(actual_presence.begin(), actual_presence.end(), 1U);
					} else if (cell.encoding == JpegDctBlockMajorPresenceEncoding::kSparseList ||
					           cell.encoding == JpegDctBlockMajorPresenceEncoding::kMissingList) {
						if (cell.encoding == JpegDctBlockMajorPresenceEncoding::kMissingList) {
							std::fill(actual_presence.begin(), actual_presence.end(), 1U);
						}
						const auto listed_count = cell.encoding == JpegDctBlockMajorPresenceEncoding::kSparseList
						                              ? cell.present_count
						                              : impl_->image_count - cell.present_count;
						const auto* data = impl_->payload_data(cell);
						const auto size = impl_->payload_remaining(cell);
						size_t cursor = 0U;
						uint32_t value = 0U;
						for (uint32_t listed_index = 0U; listed_index < listed_count; ++listed_index) {
							const auto delta = consume_uleb128(data, size, cursor, "validation presence id");
							if (listed_index == 0U) {
								value = delta;
							} else {
								if (delta == 0U || value > std::numeric_limits<uint32_t>::max() - delta) {
									fail("validation presence list is not strictly increasing");
								}
								value += delta;
							}
							if (value >= impl_->image_count) {
								fail("validation presence id is outside the shard");
							}
							actual_presence[value] =
							    cell.encoding == JpegDctBlockMajorPresenceEncoding::kSparseList ? 1U : 0U;
						}
					} else if (cell.encoding == JpegDctBlockMajorPresenceEncoding::kBitmapRank) {
						const auto* data = impl_->payload_data(cell);
						const auto bit_bytes = (impl_->image_count + 7U) / 8U;
						const auto checkpoint_count =
						    (impl_->image_count + impl_->rank_checkpoint_images - 1U) /
						    impl_->rank_checkpoint_images;
						const uint64_t required =
						    static_cast<uint64_t>(bit_bytes) + static_cast<uint64_t>(checkpoint_count) * sizeof(uint16_t);
						if (required > impl_->payload_remaining(cell)) {
							fail("validation bitmap-rank payload is truncated");
						}
						uint32_t actual_rank = 0U;
						for (uint32_t checkpoint = 0U; checkpoint < checkpoint_count; ++checkpoint) {
							if (read_le<uint16_t>(data,
							                      static_cast<size_t>(required),
							                      bit_bytes + checkpoint * sizeof(uint16_t),
							                      "validation bitmap checkpoint") != actual_rank) {
								fail("bitmap rank checkpoint disagrees with its bitmap");
							}
							const auto begin = checkpoint * impl_->rank_checkpoint_images;
							const auto end = std::min<uint32_t>(impl_->image_count, begin + impl_->rank_checkpoint_images);
							for (uint32_t image_index = begin; image_index < end; ++image_index) {
								actual_presence[image_index] =
								    static_cast<uint8_t>((data[image_index / 8U] >> (image_index % 8U)) & 1U);
								actual_rank += actual_presence[image_index];
							}
						}
					}
					uint32_t expected_rank = 0U;
					for (uint32_t image_index = 0U; image_index < impl_->image_count; ++image_index) {
						const bool expected_present = x < shapes[image_index].width && y < shapes[image_index].height;
						if ((actual_presence[image_index] != 0U) != expected_present) {
							fail("descriptor rank disagrees with image-minor presence");
						}
						if (expected_present) {
							++expected_rank;
							++report.select_queries_checked;
						}
						++report.rank_queries_checked;
					}
					if (expected_rank != cell.present_count) {
						fail("descriptor rank cell count disagrees with decoded presence");
					}
					++report.rank_cells_checked;
				}
			}
		}
	}
	return report;
}

static void write_geometry_header(std::vector<uint8_t>&            descriptor,
                                  const JpegDctShardManifest&      manifest,
                                  const JpegDctShardManifestEntry& shard) {
	if (manifest.is_image_major())
		std::copy_n(detail::kImageGeometryMagic, 8, descriptor.begin());
	else
		std::copy(kMagic.begin(), kMagic.end(), descriptor.begin());
	put_le<uint16_t>(descriptor, 8U, kJpegDctBlockMajorAccessVersion);
	put_le<uint16_t>(descriptor, 10U, kHeaderBytes);
	put_le<uint32_t>(descriptor, 12U, manifest.is_image_major() ? kFlagLittleEndian | kFlagCrc64Ecma : kKnownFlags);
	put_le<uint64_t>(descriptor, 16U, descriptor.size());
	std::copy(manifest.source_order_sha256.begin(), manifest.source_order_sha256.end(), descriptor.begin() + 32);
	put_le<uint64_t>(descriptor, 64U, shard.payload_crc64);
	put_le<uint64_t>(descriptor, 72U, shard.fls_file_size);
	put_le<uint64_t>(descriptor, 80U, shard.first_global_image_index);
	put_le<uint32_t>(descriptor, 88U, shard.shard_id);
	put_le<uint32_t>(descriptor, 92U, shard.image_count);
	put_le<uint32_t>(descriptor, 96U, manifest.rowgroup_vectors);
	put_le<uint32_t>(descriptor, 100U, fastlanes::CFG::VEC_SZ);
	put_le<uint32_t>(descriptor, 104U, shard.rowgroup_count);
	put_le<uint32_t>(descriptor, 112U, shard.block_group_count);
	put_le<uint64_t>(descriptor, 168U, shard.real_row_count);
	put_le<uint64_t>(descriptor, 176U, shard.physical_row_count);
	put_le<uint64_t>(descriptor, 184U, shard.metadata_crc64);
	put_le<uint64_t>(descriptor, 192U, shard.metadata_file_size);
	put_le<uint64_t>(descriptor, 200U, shard.block_group_crc64);
	put_le<uint64_t>(descriptor, 208U, shard.block_group_file_size);
	put_le<uint64_t>(
	    descriptor, kDescriptorChecksumByte, compute_descriptor_crc64(descriptor.data(), descriptor.size()));
}

std::vector<uint8_t> detail::build_partition_geometry(const JpegDctShardManifest&      manifest,
                                                      const JpegDctShardManifestEntry& shard,
                                                      const JpegDctDatasetMetadata&    metadata) {
	// Image-major keeps the image and component directories in the DCT descriptor.
	if (manifest.is_image_major()) {
		std::vector<uint8_t> header(kHeaderBytes, 0U);
		write_geometry_header(header, manifest, shard);
		return header;
	}
	const JpegDctBlockMajorAccessBuildOptions options;
	if (shard.image_count == 0 || shard.image_count > 65535 ||
	    metadata.row_ordering != JpegDctRowOrdering::kDatasetComponentMajorBlockMajorImageMinor ||
	    metadata.images.size() != shard.image_count || metadata.block_group_index.size() != shard.block_group_count) {
		fail("invalid release v1 block-major geometry input");
	}

	std::vector<uint32_t> slot_ids;
	for (const auto& image : metadata.images) {
		for (const auto& component : image.components) {
			if (component.present) {
				slot_ids.push_back(component.semantic_slot_id);
			}
		}
	}
	std::sort(slot_ids.begin(), slot_ids.end());
	slot_ids.erase(std::unique(slot_ids.begin(), slot_ids.end()), slot_ids.end());
	if (slot_ids.empty() || slot_ids.size() > 16U) {
		fail("builder requires between one and sixteen semantic slots");
	}

	std::vector<SlotBuild> slots;
	std::vector<CellBuild> cells;
	std::vector<uint8_t> presence_payload;
	std::vector<uint16_t> thresholds;

	for (const auto semantic_slot_id : slot_ids) {
		SlotBuild slot;
		slot.semantic_slot_id = semantic_slot_id;
		slot.z_order = metadata.z_curve_block_order;
		std::vector<Shape> shapes(metadata.images.size());
		for (size_t image_index = 0U; image_index < metadata.images.size(); ++image_index) {
			const auto* component = find_component(metadata.images[image_index], semantic_slot_id);
			if (component == nullptr || !component->present) {
				continue;
			}
			if (component->width_in_blocks == 0U || component->height_in_blocks == 0U ||
			    component->width_in_blocks > std::numeric_limits<uint16_t>::max() ||
			    component->height_in_blocks > std::numeric_limits<uint16_t>::max()) {
				fail("component block grid cannot be represented by descriptor-v1");
			}
			shapes[image_index] = {static_cast<uint16_t>(component->width_in_blocks),
			                       static_cast<uint16_t>(component->height_in_blocks)};
			slot.widths.push_back(shapes[image_index].width);
			slot.heights.push_back(shapes[image_index].height);
		}
		std::sort(slot.widths.begin(), slot.widths.end());
		slot.widths.erase(std::unique(slot.widths.begin(), slot.widths.end()), slot.widths.end());
		std::sort(slot.heights.begin(), slot.heights.end());
		slot.heights.erase(std::unique(slot.heights.begin(), slot.heights.end()), slot.heights.end());
		if (slot.widths.empty() || slot.heights.empty()) {
			fail("semantic slot has no present component grids");
		}
		slot.max_width  = slot.widths.back();
		slot.max_height = slot.heights.back();
		const uint64_t coordinate_count = static_cast<uint64_t>(slot.max_width) * slot.max_height;
		const uint64_t cell_count = static_cast<uint64_t>(slot.widths.size()) * slot.heights.size();
		if (coordinate_count > std::numeric_limits<uint32_t>::max() ||
		    cell_count > std::numeric_limits<uint32_t>::max() ||
		    cells.size() > std::numeric_limits<uint32_t>::max() - cell_count) {
			fail("semantic slot geometry exceeds descriptor-v1 limits");
		}
		slot.coordinate_count = static_cast<uint32_t>(coordinate_count);
		slot.first_threshold_width = static_cast<uint32_t>(thresholds.size());
		thresholds.insert(thresholds.end(), slot.widths.begin(), slot.widths.end());
		slot.first_threshold_height = static_cast<uint32_t>(thresholds.size());
		thresholds.insert(thresholds.end(), slot.heights.begin(), slot.heights.end());
		slot.first_cell = static_cast<uint32_t>(cells.size());

		std::map<uint16_t, uint32_t> width_indices;
		std::map<uint16_t, uint32_t> height_indices;
		for (uint32_t index = 0U; index < slot.widths.size(); ++index) {
			width_indices.emplace(slot.widths[index], index);
		}
		for (uint32_t index = 0U; index < slot.heights.size(); ++index) {
			height_indices.emplace(slot.heights[index], index);
		}
		std::vector<uint32_t> suffix(static_cast<size_t>(cell_count), 0U);
		for (const auto shape : shapes) {
			if (shape.width != 0U) {
				++suffix[width_indices.at(shape.width) * slot.heights.size() + height_indices.at(shape.height)];
			}
		}
		for (size_t wi = slot.widths.size(); wi-- > 0U;) {
			for (size_t hi = slot.heights.size(); hi-- > 0U;) {
				auto& value = suffix[wi * slot.heights.size() + hi];
				if (wi + 1U < slot.widths.size()) {
					value += suffix[(wi + 1U) * slot.heights.size() + hi];
				}
				if (hi + 1U < slot.heights.size()) {
					value += suffix[wi * slot.heights.size() + hi + 1U];
				}
				if (wi + 1U < slot.widths.size() && hi + 1U < slot.heights.size()) {
					value -= suffix[(wi + 1U) * slot.heights.size() + hi + 1U];
				}
			}
		}
		for (uint32_t wi = 0U; wi < slot.widths.size(); ++wi) {
			for (uint32_t hi = 0U; hi < slot.heights.size(); ++hi) {
				const auto present_count = suffix[wi * slot.heights.size() + hi];
				CellBuild cell;
				cell.present_count = static_cast<uint16_t>(present_count);
				cell.payload_offset = static_cast<uint32_t>(presence_payload.size());
				if (present_count == 0U) {
					cell.encoding = JpegDctBlockMajorPresenceEncoding::kEmpty;
					cells.push_back(cell);
					continue;
				}
				if (present_count == shard.image_count) {
					cell.encoding = JpegDctBlockMajorPresenceEncoding::kAllPresent;
					cells.push_back(cell);
					continue;
				}
				std::vector<uint32_t> present_ids;
				std::vector<uint32_t> missing_ids;
				present_ids.reserve(present_count);
				missing_ids.reserve(shard.image_count - present_count);
				std::vector<uint8_t> bits((shard.image_count + 7U) / 8U, 0U);
				for (uint32_t image_index = 0U; image_index < shard.image_count; ++image_index) {
					const bool present = shapes[image_index].width >= slot.widths[wi] &&
					                     shapes[image_index].height >= slot.heights[hi];
					if (present) {
						present_ids.push_back(image_index);
						bits[image_index / 8U] |= static_cast<uint8_t>(1U << (image_index % 8U));
					} else {
						missing_ids.push_back(image_index);
					}
				}
				if (present_ids.size() != present_count) {
					fail("internal threshold-cell suffix count mismatch");
				}
				auto sparse_payload = encode_delta_ids(present_ids);
				auto missing_payload = encode_delta_ids(missing_ids);
				auto bitmap_payload = encode_bitmap(bits, shard.image_count, options.rank_checkpoint_images);
				const std::vector<uint8_t>* selected = &sparse_payload;
				cell.encoding = JpegDctBlockMajorPresenceEncoding::kSparseList;
				if (missing_payload.size() < selected->size()) {
					selected = &missing_payload;
					cell.encoding = JpegDctBlockMajorPresenceEncoding::kMissingList;
				}
				if (bitmap_payload.size() < selected->size()) {
					selected = &bitmap_payload;
					cell.encoding = JpegDctBlockMajorPresenceEncoding::kBitmapRank;
				}
				if (presence_payload.size() > std::numeric_limits<uint32_t>::max() - selected->size()) {
					fail("presence payload exceeds descriptor-v1 limits");
				}
				presence_payload.insert(presence_payload.end(), selected->begin(), selected->end());
				cells.push_back(cell);
			}
		}
		slots.push_back(std::move(slot));
	}

	std::vector<TopologyBuild> topology;
	uint32_t global_group_cursor = 0U;
	uint64_t global_row_cursor   = 0U;
	uint32_t rowgroup_cursor     = 0U;
	uint32_t row_in_rowgroup     = 0U;
	const uint64_t rowgroup_capacity = static_cast<uint64_t>(manifest.rowgroup_vectors) * fastlanes::CFG::VEC_SZ;
	for (auto& slot : slots) {
		slot.first_group    = global_group_cursor;
		slot.first_topology = static_cast<uint32_t>(topology.size());
		for (uint32_t position = 0U; position < slot.coordinate_count; ++position) {
			if (position % options.topology_checkpoint_coordinates == 0U) {
				topology.push_back({global_group_cursor - slot.first_group,
				                    global_row_cursor,
				                    rowgroup_cursor,
				                    row_in_rowgroup});
			}
			const auto coordinate = coordinate_at_rank(slot.max_width, slot.max_height, position, slot.z_order);
			const auto cell_id = threshold_cell_index(slot, coordinate.x, coordinate.y);
			const auto row_count = cells.at(cell_id).present_count;
			if (row_count == 0U) {
				continue;
			}
			if (row_in_rowgroup != 0U && static_cast<uint64_t>(row_in_rowgroup) + row_count > rowgroup_capacity) {
				++rowgroup_cursor;
				row_in_rowgroup = 0U;
			}
			if (global_group_cursor >= metadata.block_group_index.size()) {
				fail("reconstructed topology contains more groups than block-group table");
			}
			const auto& expected = metadata.block_group_index[global_group_cursor];
			if (expected.semantic_slot_id != slot.semantic_slot_id ||
			    expected.block_x != coordinate.x || expected.block_y != coordinate.y ||
			    expected.row_start != global_row_cursor || expected.row_count != row_count ||
			    expected.fls_rowgroup_index != rowgroup_cursor || expected.row_start_in_rowgroup != row_in_rowgroup) {
				fail("reconstructed topology disagrees with block-group table");
			}
			++global_group_cursor;
			global_row_cursor += row_count;
			row_in_rowgroup += row_count;
		}
		slot.group_count    = global_group_cursor - slot.first_group;
		slot.topology_count = static_cast<uint32_t>(topology.size()) - slot.first_topology;
	}
	if (global_group_cursor != shard.block_group_count || global_row_cursor != shard.real_row_count ||
	    (shard.rowgroup_count != 0U && rowgroup_cursor + 1U != shard.rowgroup_count)) {
		fail("reconstructed topology totals disagree with the manifest");
	}

	std::vector<uint8_t> descriptor(kHeaderBytes, 0U);
	align_to(descriptor, 8U);
	put_le<uint64_t>(descriptor, kOffsetSlots, descriptor.size());
	for (const auto& slot : slots) {
		const auto begin = descriptor.size();
		append_le<uint32_t>(descriptor, slot.semantic_slot_id);
		append_le<uint32_t>(descriptor, slot.max_width);
		append_le<uint32_t>(descriptor, slot.max_height);
		append_le<uint16_t>(descriptor, static_cast<uint16_t>(slot.widths.size()));
		append_le<uint16_t>(descriptor, static_cast<uint16_t>(slot.heights.size()));
		append_le<uint32_t>(descriptor, slot.first_threshold_width);
		append_le<uint32_t>(descriptor, slot.first_threshold_height);
		append_le<uint32_t>(descriptor, slot.first_cell);
		append_le<uint32_t>(descriptor, static_cast<uint32_t>(slot.widths.size() * slot.heights.size()));
		append_le<uint32_t>(descriptor, slot.coordinate_count);
		append_le<uint32_t>(descriptor, slot.first_group);
		append_le<uint32_t>(descriptor, slot.group_count);
		append_le<uint32_t>(descriptor, slot.first_topology);
		append_le<uint32_t>(descriptor, slot.topology_count);
		append_le<uint32_t>(descriptor, slot.z_order ? 1U : 0U);
		descriptor.resize(begin + kSlotRecordBytes, 0U);
	}
	put_le<uint64_t>(descriptor, kOffsetThresholds, descriptor.size());
	for (const auto value : thresholds) {
		append_le<uint16_t>(descriptor, value);
	}
	align_to(descriptor, 8U);
	put_le<uint64_t>(descriptor, kOffsetCells, descriptor.size());
	for (const auto& cell : cells) {
		append_le<uint16_t>(descriptor, cell.present_count);
		append_le<uint8_t>(descriptor, static_cast<uint8_t>(cell.encoding));
		append_le<uint8_t>(descriptor, 0U);
		append_le<uint32_t>(descriptor, cell.payload_offset);
	}
	put_le<uint64_t>(descriptor, kOffsetPayload, descriptor.size());
	descriptor.insert(descriptor.end(), presence_payload.begin(), presence_payload.end());
	align_to(descriptor, 8U);
	put_le<uint64_t>(descriptor, kOffsetTopology, descriptor.size());
	for (const auto& checkpoint : topology) {
		append_le<uint32_t>(descriptor, checkpoint.positive_before);
		append_le<uint32_t>(descriptor, 0U);
		append_le<uint64_t>(descriptor, checkpoint.row_start);
		append_le<uint32_t>(descriptor, checkpoint.rowgroup);
		append_le<uint32_t>(descriptor, checkpoint.row_in_rowgroup);
	}

	put_le<uint32_t>(descriptor, 108U, static_cast<uint32_t>(slots.size()));
	put_le<uint32_t>(descriptor, 116U, static_cast<uint32_t>(cells.size()));
	put_le<uint32_t>(descriptor, 120U, static_cast<uint32_t>(topology.size()));
	put_le<uint16_t>(descriptor, 124U, options.rank_checkpoint_images);
	put_le<uint16_t>(descriptor, 126U, options.topology_checkpoint_coordinates);
	write_geometry_header(descriptor, manifest, shard);

	return descriptor;
}

} // namespace fastlens::jpeg

#endif // FASTLENS_WITH_JPEG_DCT
