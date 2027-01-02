// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/include/fls/gpu/operator_capabilities.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_OPERATOR_CAPABILITIES_HPP
#define FLS_GPU_OPERATOR_CAPABILITIES_HPP

#include "fls/footer/operator_token_generated.h"
#include <array>
#include <cstdint>

namespace fastlanes::gpu::execution {

enum class PlanKind : uint8_t {
	UNCOMPRESSED,
	CONSTANT,
	DELTA,
	UNFFOR,
	UNFFOR_SLPATCH,
	RLE_U8,
	RLE_U16,
	RLE_SLPATCH_U16,
	FREQUENCY,
	CROSS_RLE,
	DICT_FFOR_U8,
	DICT_FFOR_U16,
	DICT_FFOR_SLPATCH_U8,
	DICT_FFOR_SLPATCH_U16,
};

enum class TypeTag : uint8_t {
	I8,
	I16,
};

} // namespace fastlanes::gpu::execution

namespace fastlanes::gpu::expression {

// Single source of truth for every I8/I16 token that the FastLanes wizard can
// emit for GPU columns. This header deliberately has no CUDA dependencies so
// writer validation and audit tools consume the exact same table as dispatch.
struct OperatorCapability {
	fastlanes::OperatorToken            token;
	bool                                gpu_supported;
	bool                                wizard_candidate;
	bool                                has_static_type;
	fastlanes::gpu::execution::TypeTag  type;
	bool                                has_static_plan;
	fastlanes::gpu::execution::PlanKind plan;
	// Sparse range reads use the same per-vector segment entrypoints as GPU
	// materialization.  Keep the capability explicit so a future operator can
	// remain GPU-decodable while requiring a full-rowgroup storage fallback.
	bool sparse_read_supported = gpu_supported;
};

inline constexpr auto kOperatorCapabilities = [] {
	using enum fastlanes::OperatorToken;
	using execution::PlanKind;
	using execution::TypeTag;
	constexpr auto fixed = [](OperatorToken token, TypeTag type, PlanKind plan) {
		return OperatorCapability {token, true, true, true, type, true, plan, true};
	};

	return std::array {
	    fixed(EXP_UNCOMPRESSED_I08, TypeTag::I8, PlanKind::UNCOMPRESSED),
	    fixed(EXP_UNCOMPRESSED_I16, TypeTag::I16, PlanKind::UNCOMPRESSED),
	    fixed(EXP_CONSTANT_I08, TypeTag::I8, PlanKind::CONSTANT),
	    fixed(EXP_CONSTANT_I16, TypeTag::I16, PlanKind::CONSTANT),
	    fixed(EXP_FFOR_I08, TypeTag::I8, PlanKind::UNFFOR),
	    fixed(EXP_FFOR_I16, TypeTag::I16, PlanKind::UNFFOR),
	    fixed(EXP_FFOR_SLPATCH_I08, TypeTag::I8, PlanKind::UNFFOR_SLPATCH),
	    fixed(EXP_FFOR_SLPATCH_I16, TypeTag::I16, PlanKind::UNFFOR_SLPATCH),
	    fixed(EXP_DELTA_I08, TypeTag::I8, PlanKind::DELTA),
	    fixed(EXP_DELTA_I16, TypeTag::I16, PlanKind::DELTA),
	    fixed(EXP_FREQUENCY_I08, TypeTag::I8, PlanKind::FREQUENCY),
	    fixed(EXP_FREQUENCY_I16, TypeTag::I16, PlanKind::FREQUENCY),
	    fixed(EXP_CROSS_RLE_I08, TypeTag::I8, PlanKind::CROSS_RLE),
	    fixed(EXP_CROSS_RLE_I16, TypeTag::I16, PlanKind::CROSS_RLE),
	    fixed(EXP_RLE_I08_U16, TypeTag::I8, PlanKind::RLE_U16),
	    fixed(EXP_RLE_I16_U16, TypeTag::I16, PlanKind::RLE_U16),
	    fixed(EXP_RLE_I08_SLPATCH_U16, TypeTag::I8, PlanKind::RLE_SLPATCH_U16),
	    fixed(EXP_RLE_I16_SLPATCH_U16, TypeTag::I16, PlanKind::RLE_SLPATCH_U16),
	    // Equality inherits both the type and plan from its operand.
	    OperatorCapability {EXP_EQUAL, true, true, false, TypeTag::I8, false, PlanKind::UNCOMPRESSED, true},
	    // The CPU wizard can select this token for nullable I16 columns.
	    OperatorCapability {EXP_NULL_I16, false, true, true, TypeTag::I16, false, PlanKind::UNCOMPRESSED, false},
	    fixed(EXP_DICT_I08_FFOR_SLPATCH_U08, TypeTag::I8, PlanKind::DICT_FFOR_SLPATCH_U8),
	    fixed(EXP_DICT_I16_FFOR_SLPATCH_U08, TypeTag::I16, PlanKind::DICT_FFOR_SLPATCH_U8),
	    fixed(EXP_DICT_I16_FFOR_SLPATCH_U16, TypeTag::I16, PlanKind::DICT_FFOR_SLPATCH_U16),
	    fixed(EXP_DICT_I08_FFOR_U08, TypeTag::I8, PlanKind::DICT_FFOR_U8),
	    fixed(EXP_DICT_I16_FFOR_U08, TypeTag::I16, PlanKind::DICT_FFOR_U8),
	    fixed(EXP_DICT_I16_FFOR_U16, TypeTag::I16, PlanKind::DICT_FFOR_U16),
	    // External references inherit the dictionary plan from another column.
	    OperatorCapability {EXP_DICT_I16_U08, true, true, true, TypeTag::I16, false, PlanKind::DICT_FFOR_U8, true},
	    OperatorCapability {EXP_DICT_I16_U16, true, true, true, TypeTag::I16, false, PlanKind::DICT_FFOR_U16, true},
	    OperatorCapability {EXP_DICT_I08_U08, true, true, true, TypeTag::I8, false, PlanKind::DICT_FFOR_U8, true},
	};
}();

constexpr const OperatorCapability* capability_for_token(const fastlanes::OperatorToken token) {
	for (const auto& capability : kOperatorCapabilities) {
		if (capability.token == token) {
			return &capability;
		}
	}
	return nullptr;
}

constexpr bool is_supported_token(const fastlanes::OperatorToken token) {
	const auto* capability = capability_for_token(token);
	return capability != nullptr && capability->gpu_supported;
}

constexpr bool is_sparse_read_supported_token(const fastlanes::OperatorToken token) {
	const auto* capability = capability_for_token(token);
	return capability != nullptr && capability->sparse_read_supported;
}

} // namespace fastlanes::gpu::expression

#endif // FLS_GPU_OPERATOR_CAPABILITIES_HPP
