// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/expression/decoding_operator.cpp
// ────────────────────────────────────────────────────────
#include "fls/expression/decoding_operator.hpp"
#include "fls/cfg/cfg.hpp"
#include "fls/common/alias.hpp"
#include "fls/common/assert.hpp"
#include "fls/expression/data_type.hpp"
#include "fls/expression/interpreter.hpp"
#include "fls/expression/physical_expression.hpp"
#include "fls/reader/column_view.hpp"
#include "fls/std/span.hpp"
#include "fls/table/rowgroup.hpp"
#include "fls/unffor.hpp"
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace fastlanes {
/*--------------------------------------------------------------------------------------------------------------------*\
 * dec_unffor_opr
\*--------------------------------------------------------------------------------------------------------------------*/
template <typename PT>
dec_unffor_opr<PT>::dec_unffor_opr(const ColumnView& column_view, InterpreterState& state)
    : bitpacked_segment_view(
          column_view.GetSegment((*column_view.column_descriptor.encoding_rpn()
                                       ->operand_tokens())[static_cast<uint32_t>(state.cur_operand - 2)]))
    , bw_segment_view(column_view.GetSegment((*column_view.column_descriptor.encoding_rpn()
                                                   ->operand_tokens())[static_cast<uint32_t>(state.cur_operand - 1)]))
    , base_segment_view(
          column_view.GetSegment((*column_view.column_descriptor.encoding_rpn()
                                       ->operand_tokens())[static_cast<uint32_t>(state.cur_operand - 0)])) {
	state.cur_operand -= 3;
}

template <typename PT>
void dec_unffor_opr<PT>::PointTo(n_t vec_idx) {
	bitpacked_segment_view.PointTo(vec_idx);
	base_segment_view.PointTo(vec_idx);
	bw_segment_view.PointTo(vec_idx);
}

template <typename PT>
void dec_unffor_opr<PT>::Unffor(n_t vec_idx) {
	PointTo(vec_idx);

	uint8_t     bw     = *reinterpret_cast<const bw_t*>(bw_segment_view.data);
	const auto* base_p = reinterpret_cast<const PT*>(base_segment_view.data);
	const auto* in_p   = reinterpret_cast<const PT*>(bitpacked_segment_view.data);

	generated::unffor::fallback::scalar::unffor(in_p, unffored_data, bw, base_p);
}

template <typename PT>
const PT* dec_unffor_opr<PT>::Data() {
	return unffored_data;
}

template struct dec_unffor_opr<u64_pt>;
template struct dec_unffor_opr<u32_pt>;
template struct dec_unffor_opr<u16_pt>;
template struct dec_unffor_opr<u08_pt>;

/*--------------------------------------------------------------------------------------------------------------------*\
 * dec_uncompressed_opr
\*--------------------------------------------------------------------------------------------------------------------*/
template <typename PT>
dec_uncompressed_opr<PT>::dec_uncompressed_opr(const ColumnView& column_view, const n_t segment_idx)
    : data_segment(column_view.GetSegment(segment_idx)) {
}

template <typename PT>
void dec_uncompressed_opr<PT>::PointTo(const n_t vec_n) {
	data_segment.PointTo(vec_n);
}

template <typename PT>
void dec_uncompressed_opr<PT>::Decode(span<PT, CFG::VEC_SZ> output) const {
	// Packed entry points can leave the following vector unaligned for PT.
	std::memcpy(output.data(), data_segment.data, output.size_bytes());
}

template struct dec_uncompressed_opr<i64_pt>;
template struct dec_uncompressed_opr<i32_pt>;
template struct dec_uncompressed_opr<i16_pt>;
template struct dec_uncompressed_opr<i08_pt>;
template struct dec_uncompressed_opr<u64_pt>;
template struct dec_uncompressed_opr<u32_pt>;
template struct dec_uncompressed_opr<u16_pt>;
template struct dec_uncompressed_opr<u08_pt>;
template struct dec_uncompressed_opr<dbl_pt>;
template struct dec_uncompressed_opr<flt_pt>;

/*--------------------------------------------------------------------------------------------------------------------*\
 * dec_constant_opr
\*--------------------------------------------------------------------------------------------------------------------*/
template <typename PT>
dec_constant_opr<PT>::dec_constant_opr(const ColumnView& column_view) {
	const auto* max  = column_view.column_descriptor.max();
	const auto* data = max ? max->binary_data() : nullptr;
	if (!data || data->size() != sizeof(PT)) {
		throw std::runtime_error("Missing or invalid fixed-width constant payload");
	}
	std::memcpy(&value, data->data(), sizeof(PT));
}

dec_constant_str_opr::dec_constant_str_opr(const ColumnView& column_view) {
	// FlatBuffers omits empty vectors when packing native descriptors.
	if (const auto* data = column_view.column_descriptor.max()->binary_data()) {
		bytes.assign(data->begin(), data->end());
	}
};

template struct dec_constant_opr<i64_pt>;
template struct dec_constant_opr<i32_pt>;
template struct dec_constant_opr<i16_pt>;
template struct dec_constant_opr<i08_pt>;
template struct dec_constant_opr<u64_pt>;
template struct dec_constant_opr<u32_pt>;
template struct dec_constant_opr<u16_pt>;
template struct dec_constant_opr<u08_pt>;
template struct dec_constant_opr<dbl_pt>;
template struct dec_constant_opr<flt_pt>;
/*--------------------------------------------------------------------------------------------------------------------*\
 * dec_fls_str_uncompressed_opr
\*--------------------------------------------------------------------------------------------------------------------*/
dec_fls_str_uncompressed_opr::dec_fls_str_uncompressed_opr(const ColumnView& column_view, const RPN& rpn)
    : byte_arr_segment(column_view.GetSegment((*rpn.operand_tokens())[0]))
    , length_segment(column_view.GetSegment((*rpn.operand_tokens())[1])) {
	FLS_ASSERT_EQUALITY(rpn.operand_tokens()->size(), 2);
}

void dec_fls_str_uncompressed_opr::PointTo(n_t vec_idx) {
	byte_arr_segment.PointTo(vec_idx);
	length_segment.PointTo(vec_idx);
}

void dec_fls_str_uncompressed_opr::Decode(byte_arr_t& bytes, length_arr_t& lengths) const {
	// Packed strings can leave the length vector unaligned for len_t.
	const auto length_offset = lengths.size();
	lengths.resize(length_offset + CFG::VEC_SZ);
	std::memcpy(lengths.data() + length_offset, length_segment.data, FlsStrColumnView::GetSizeOfOneVector());

	const auto byte_count = byte_arr_segment.Size();
	if (byte_count != 0) {
		const auto byte_offset = bytes.size();
		bytes.resize(byte_offset + byte_count);
		std::memcpy(bytes.data() + byte_offset, byte_arr_segment.data, byte_count);
	}
}

/*--------------------------------------------------------------------------------------------------------------------*\
 * dec_struct_opr
\*--------------------------------------------------------------------------------------------------------------------*/
dec_struct_opr::dec_struct_opr(const ColumnDescriptor& column_descriptor,
                               const ColumnView&       column_view,
                               InterpreterState&,
                               RowgroupReader& reader) {
	auto& children = *column_descriptor.children();

	for (n_t children_idx {0}; children_idx < children.size(); ++children_idx) {
		auto& child_column_descriptor = *children[static_cast<uint32_t>(children_idx)];

		InterpreterState state;
		auto             child_physical_expr =
		    make_decoding_expression(child_column_descriptor, column_view.children[children_idx], reader, state);

		internal_exprs.push_back(child_physical_expr);
	}

	//
};
} // namespace fastlanes
