// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/core/expression.cuh
// ────────────────────────────────────────────────────────
#ifndef ENGINE_EXPRESSION_CUH
#define ENGINE_EXPRESSION_CUH

#include "codecs/encodings/all.cuh"
#include "core/data/model.cuh"
#include "fls/gpu/operator_capabilities.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace fastlanes::gpu::expression {

struct Expression {
	fastlanes::gpu::execution::Column* column; // non-owning
};

std::vector<Expression> assemble(fastlanes::gpu::execution::Rowgroup& rowgroup);

} // namespace fastlanes::gpu::expression

namespace fastlanes::gpu::execution {

struct WorkItemAny {
	uint32_t expr_index;
	uint32_t vector_index;
	TypeTag  type;
	uint32_t output_vector_index;
};

inline constexpr uint32_t kInvalidExprIndex = std::numeric_limits<uint32_t>::max();

struct MixedWorkSlot {
	WorkItemAny first;
	WorkItemAny second;
};

__host__ __device__ constexpr inline WorkItemAny invalid_work_item() {
	return WorkItemAny {kInvalidExprIndex, 0, TypeTag::I8, 0};
}

__host__ __device__ constexpr inline bool is_valid_work_item(const WorkItemAny& work) {
	return work.expr_index != kInvalidExprIndex;
}

template <typename T>
constexpr TypeTag type_tag_for();

template <>
__host__ __device__ constexpr TypeTag type_tag_for<int8_t>() {
	return TypeTag::I8;
}

template <>
__host__ __device__ constexpr TypeTag type_tag_for<int16_t>() {
	return TypeTag::I16;
}

template <typename T>
struct DeviceExpression {
	PlanKind plan;
	size_t   n_values;
	size_t   output_n_values   = 0;
	bool     freq_use_extended = false;
	T*       out;
	union {
		fastlanes::gpu::codec::device::BPColumn<T>                    bp;
		fastlanes::gpu::codec::device::CONSTANTColumn<T>              constant;
		fastlanes::gpu::codec::device::DELTAColumn<T>                 delta;
		fastlanes::gpu::codec::device::FFORColumn<T>                  ffor;
		fastlanes::gpu::codec::device::SLPATCHColumn<T>               slpatch;
		fastlanes::gpu::codec::device::DICTFFORColumn<T, uint16_t>    dictffor_u16;
		fastlanes::gpu::codec::device::DICTFFORColumn<T, uint8_t>     dictffor_u8;
		fastlanes::gpu::codec::device::DICTSLPATCHColumn<T, uint16_t> dictslpatch_u16;
		fastlanes::gpu::codec::device::DICTSLPATCHColumn<T, uint8_t>  dictslpatch_u8;
		fastlanes::gpu::codec::device::FREQColumn<T>                  freq;
		fastlanes::gpu::codec::device::FREQExtendedColumn<T>          freq_extended;
		fastlanes::gpu::codec::device::CROSSRLEColumn<T>              crossrle;
		fastlanes::gpu::codec::device::RLEColumn<T, uint8_t>          rle_u8;
		fastlanes::gpu::codec::device::RLEColumn<T, uint16_t>         rle_u16;
		fastlanes::gpu::codec::device::RLESLPATCHColumn<T, uint16_t>  rle_slpatch_u16;
	} col;
};

} // namespace fastlanes::gpu::execution

#endif // ENGINE_EXPRESSION_CUH
