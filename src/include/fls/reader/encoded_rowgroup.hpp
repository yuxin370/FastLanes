// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/include/fls/reader/encoded_rowgroup.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_READER_ENCODED_ROWGROUP_HPP
#define FLS_READER_ENCODED_ROWGROUP_HPP

#include "fls/common/alias.hpp"
#include "fls/footer/rowgroup_descriptor_generated.h"
#include "fls/std/vector.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace fastlanes {

inline constexpr size_t kBatchRowgroupAlignment = 256U;
inline size_t           align_batch_offset(const size_t offset) {
	          constexpr size_t alignment = kBatchRowgroupAlignment;
	          static_assert(alignment != 0U && (alignment & (alignment - 1U)) == 0U);
	          if (offset > std::numeric_limits<size_t>::max() - (alignment - 1U)) {
		          throw std::overflow_error("batch backing alignment overflow");
    }
	          return (offset + alignment - 1U) & ~(alignment - 1U);
}

struct EncodedPayloadRange {
	uint64_t payload_offset;
	uint32_t payload_size;
	uint32_t real_row_count;
};

struct EncodedColumnRange {
	uint32_t offset;
	uint32_t size;
};

// Payload offsets are absolute file offsets. Column and segment offsets are
// relative to the rowgroup backing, including holes in projected reads.
struct EncodedSegment {
	uint64_t                  entrypoint_offset = 0U;
	uint64_t                  entrypoint_size   = 0U;
	uint64_t                  data_offset       = 0U;
	uint64_t                  data_size         = 0U;
	fastlanes::EntryPointType entry_point_type  = fastlanes::EntryPointType::UINT8;
};

struct EncodedColumn {
	const fastlanes::ColumnDescriptor* schema         = nullptr;
	uint32_t                           segment_begin  = 0U;
	uint32_t                           segment_count  = 0U;
	uint32_t                           maximum_offset = 0U;
	uint32_t                           maximum_size   = 0U;
};

struct EncodedRowgroup {
	EncodedPayloadRange    payload;
	vector<EncodedColumn>  columns;
	vector<EncodedSegment> segments;
	vector<uint8_t>        maximum_bytes;
};

// One independently addressable vector per rowgroup. A source is immutable
// and may be accessed by parallel prefetch workers. ZeroCopyRowgroup retains
// the source (borrowed schema pointers), decoded geometry and payload backing
// separately so that none depends on the lifetime of the file reader.
class EncodedVectorSource {
public:
	virtual ~EncodedVectorSource()                                                        = default;
	virtual size_t                     rowgroup_count() const noexcept                    = 0;
	virtual size_t                     column_count() const noexcept                      = 0;
	virtual size_t                     descriptor_bytes() const noexcept                  = 0;
	virtual void                       release_resident_pages() const noexcept            = 0;
	virtual EncodedPayloadRange        payload(size_t index) const                        = 0;
	virtual vector<EncodedColumnRange> column_ranges(size_t index) const                  = 0;
	virtual bool                       supports_direct_rowgroup_geometry() const noexcept = 0;
	virtual EncodedRowgroup            decode_direct_rowgroup(size_t index) const         = 0;
	// First-rowgroup schema planning and sources without direct geometry.
	virtual up<RowgroupDescriptorT> unpack_rowgroup(size_t index) const = 0;
};

} // namespace fastlanes

#endif // FLS_READER_ENCODED_ROWGROUP_HPP
