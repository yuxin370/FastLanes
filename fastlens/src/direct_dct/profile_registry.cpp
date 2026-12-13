#include "direct_dct/profile_registry.hpp"
#include "fastlens/profiles/rgb.hpp"
#include <stdexcept>
#include <string>
#include <utility>

namespace fastlens::direct_dct {
namespace {

jpeg::JpegDctGridTransformSpec rgbnomore_transform() {
	jpeg::JpegDctGridTransformSpec spec;
	spec.y_output_width_blocks              = 28U;
	spec.y_output_height_blocks             = 28U;
	spec.cbcr_output_width_blocks           = 14U;
	spec.cbcr_output_height_blocks          = 14U;
	spec.crop_reference_width_blocks        = 32U;
	spec.crop_reference_height_blocks       = 32U;
	spec.crop_origin_alignment_blocks       = 2U;
	spec.chroma_crop_scale_x                = 2U;
	spec.chroma_crop_scale_y                = 2U;
	spec.clamp_min                          = -1024;
	spec.clamp_max                          = 1016;
	spec.dequantize                         = true;
	spec.require_all_coefficients           = false;
	spec.allow_grayscale                    = true;
	spec.preferred_small_crop_width_blocks  = {2U, 4U, 14U, 28U};
	spec.preferred_small_crop_height_blocks = {2U, 4U, 14U, 28U};
	spec.allowed_chroma_sampling_ratios     = {
        jpeg::JpegDctSamplingRatio {1U, 1U, 1U, 1U},
        jpeg::JpegDctSamplingRatio {1U, 2U, 1U, 2U},
        jpeg::JpegDctSamplingRatio {1U, 2U, 1U, 1U},
        jpeg::JpegDctSamplingRatio {1U, 1U, 1U, 2U},
        jpeg::JpegDctSamplingRatio {1U, 4U, 1U, 1U},
    };
	return spec;
}

jpeg::JpegDctGridTransformSpec rgbnomore_validation_transform() {
	auto spec             = rgbnomore_transform();
	spec.output_data_type = jpeg::JpegDctGridOutputDataType::kFloat32;
	spec.output_add       = 1024.0F;
	spec.output_divide    = 2040.0F;
	spec.output_scale     = 2.0F;
	spec.output_shift     = -1.0F;
	return spec;
}

} // namespace

SemanticProfileRegistry::SemanticProfile SemanticProfileRegistry::resolve(const std::string_view profile_id) {
	if (profile_id == kProfileIds[0]) {
		return SemanticProfile {
		    kProfileIds[0],
		    jpeg::JpegDctDeviceLayout::kTransformedDctGrid,
		    rgbnomore_validation_transform(),
		    {},
		};
	}
	if (profile_id == kProfileIds[1]) {
		return SemanticProfile {
		    kProfileIds[1],
		    jpeg::JpegDctDeviceLayout::kTransformedDctGrid,
		    rgbnomore_validation_transform(),
		    {},
		};
	}
	if (profile_id == kProfileIds[2] || profile_id == kProfileIds[4]) {
		auto spec                               = rgbnomore_validation_transform();
		spec.y_output_width_blocks              = 32U;
		spec.y_output_height_blocks             = 32U;
		spec.cbcr_output_width_blocks           = 16U;
		spec.cbcr_output_height_blocks          = 16U;
		spec.preferred_small_crop_width_blocks  = {2U, 4U, 16U, 32U};
		spec.preferred_small_crop_height_blocks = {2U, 4U, 16U, 32U};
		return SemanticProfile {
		    profile_id,
		    jpeg::JpegDctDeviceLayout::kTransformedDctGrid,
		    std::move(spec),
		    {},
		};
	}
	if (profile_id == kProfileIds[3]) {
		return SemanticProfile {
		    kProfileIds[3],
		    jpeg::JpegDctDeviceLayout::kTransformedDctGrid,
		    rgbnomore_transform(),
		    {},
		};
	}
	if (const auto id = profiles::find_rgb_profile_id(profile_id); !id.empty()) {
		return {id, jpeg::JpegDctDeviceLayout::kTransformedDctGrid, profiles::rgb_transform(id), {}};
	}
	throw std::invalid_argument("unknown shadow Direct-DCT semantic profile '" + std::string(profile_id) + "'");
}

} // namespace fastlens::direct_dct
