// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/include/fls/reader/segment.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_READER_SEGMENT_HPP
#define FLS_READER_SEGMENT_HPP

#include "fls/api/api.hpp"
#include "fls/common/common.hpp"
#include "fls/cor/lyt/buf.hpp"
#include "fls/std/span.hpp"
#include "fls/std/variant.hpp"
#include "fls/std/vector.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace fastlanes {
/*--------------------------------------------------------------------------------------------------------------------*/
enum class EntryPointType : uint8_t;
struct SegmentDescriptor;
struct SegmentDescriptorT;

/*--------------------------------------------------------------------------------------------------------------------*/

/*--------------------------------------------------------------------------------------------------------------------*\
 * EntryPointView
\*--------------------------------------------------------------------------------------------------------------------*/
template <typename PT>
class FLS_API EntryPointView {
public:
	explicit EntryPointView(span<const std::byte> bytes);

	[[nodiscard]] n_t size() const {
		return m_bytes.size() / sizeof(PT);
	}

	[[nodiscard]] PT operator[](n_t index) const {
		// A packed entry-point table can start at any byte offset.
		PT value;
		std::memcpy(&value, m_bytes.data() + index * sizeof(PT), sizeof(PT));
		return value;
	}

private:
	span<const std::byte> m_bytes;
};

using entry_point_view_t =
    variant<std::monostate, EntryPointView<uint8_t>, EntryPointView<uint16_t>, EntryPointView<uint32_t>>;

FLS_API n_t get_offset(const entry_point_view_t& entry_point_view, n_t vex_idx);

FLS_API n_t get_size(const entry_point_view_t& entry_point_view);

/*--------------------------------------------------------------------------------------------------------------------*\
* SegmentView
\*--------------------------------------------------------------------------------------------------------------------*/
class FLS_API SegmentView {
public:
	explicit SegmentView(entry_point_view_t entry_point_view, span<std::byte> data_span);

public:
	void              PointTo(n_t vec_idx);
	[[nodiscard]] n_t Size() const;

public:
	entry_point_view_t entry_point_view;
	span<std::byte>    data_span;
	std::byte*         data;
	n_t                vec_idx;
};

/*--------------------------------------------------------------------------------------------------------------------*\
 * make_segment_view
\*--------------------------------------------------------------------------------------------------------------------*/
FLS_API SegmentView make_segment_view(EntryPointType type, span<const std::byte> points, span<std::byte> data);
FLS_API SegmentView make_segment_view(span<std::byte> column_span, const SegmentDescriptor& segment_descriptor);

/*--------------------------------------------------------------------------------------------------------------------*\
 * Segment
\*--------------------------------------------------------------------------------------------------------------------*/
class FLS_API Segment {
public:
	explicit Segment();

	~Segment();
	Segment(const Segment&)            = delete;
	Segment& operator=(const Segment&) = delete;
	Segment(Segment&&) noexcept;
	Segment& operator=(Segment&&) noexcept;

public:
	void Flush(const void* pointer, n_t size);
	//
	template <typename PT>
	PT* GetFixedSizeArray(n_t length);
	//
	void MakeTemporary();
	//
	up<SegmentDescriptorT> Dump(Buf& external_buf, n_t& current_offset, uint8_t* entry_point_buffer) const;
	//
	void MakeBlockBased();
	//
	bool IsBlockBased();

private:
	entry_point_t next_entrypoint(n_t size) const;

public:
	bool                  persistent;
	up<Buf>               buf;
	vector<entry_point_t> entry_points;

private:
	bool is_block_based;
};

} // namespace fastlanes

#endif // FLS_READER_SEGMENT_HPP
