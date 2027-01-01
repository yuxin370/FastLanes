#ifndef FASTLENS_PROFILES_RGB_HPP
#define FASTLENS_PROFILES_RGB_HPP

#include "fastlens/profiles/direct_dct.hpp"

namespace fastlens::profiles {

inline constexpr std::string_view kRgbImageNet224ProfileId        = "rgb-imagenet-224-v1";
inline constexpr std::string_view kRgbImageNet224BicubicProfileId = "rgb-imagenet-224-bicubic-v1";
inline constexpr std::string_view kRgbNoMoreRgb224ProfileId       = "rgb-rgbnomore-224-v1";
inline constexpr std::string_view kRgbNoMoreRgb256ProfileId       = "rgb-rgbnomore-256-v1";

// Return a view backed by the registered ID, even when the caller passes a temporary string.
inline std::string_view find_rgb_profile_id(std::string_view id) {
	for (auto name : {kRgbImageNet224ProfileId,
	                  kRgbImageNet224BicubicProfileId,
	                  kRgbNoMoreRgb224ProfileId,
	                  kRgbNoMoreRgb256ProfileId}) {
		if (name == id)
			return name;
	}
	return {};
}

inline jpeg::JpegDctGridTransformSpec rgb_transform(std::string_view id) {
	using Rgb = jpeg::JpegDctRgbOutput;
	Rgb rgb {{0.485F, 0.456F, 0.406F}, {0.229F, 0.224F, 0.225F}};
	if (id == kRgbImageNet224BicubicProfileId) {
		rgb.resize = Rgb::Resize::kBicubic224;
	} else if (id == kRgbNoMoreRgb224ProfileId || id == kRgbNoMoreRgb256ProfileId) {
		rgb = Rgb {{0.5F, 0.5F, 0.5F},
		           {0.5F, 0.5F, 0.5F},
		           id == kRgbNoMoreRgb256ProfileId ? Rgb::Resize::kBilinear256 : Rgb::Resize::kBilinear224};
	}
	jpeg::JpegDctGridTransformSpec spec;
	// Identity grids keep the original quantized blocks intact until IDCT.
	spec.y_output_width_blocks = spec.y_output_height_blocks = rgb.grid().y_blocks;
	spec.cbcr_output_width_blocks = spec.cbcr_output_height_blocks = rgb.grid().c_blocks;
	spec.crop_reference_width_blocks = spec.crop_reference_height_blocks = Rgb::kSourceSide / 8;
	spec.chroma_crop_scale_x = spec.chroma_crop_scale_y = 2;
	spec.allowed_chroma_sampling_ratios                 = {{1, 2, 1, 2}};
	spec.output_data_type                               = jpeg::JpegDctGridOutputDataType::kFloat32;
	spec.rgb                                            = rgb;
	return spec;
}

inline RegisteredDirectDctProfile rgb_profile(std::string_view id) {
	auto runtime = block_major_dynamic_crop_bounded_runtime_policy();
	runtime.id   = id == kRgbNoMoreRgb256ProfileId ? "block-major-rgb-256-v1" : "block-major-rgb-224-v1";
	runtime.transform_blocks_per_launch = 32768;
	return {id, {id, jpeg::JpegDctDeviceLayout::kTransformedDctGrid, rgb_transform(id)}, runtime};
}

} // namespace fastlens::profiles

#endif // FASTLENS_PROFILES_RGB_HPP
