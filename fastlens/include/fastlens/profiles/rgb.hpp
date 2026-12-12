#pragma once

#include "fastlens/profiles/direct_dct.hpp"

namespace fastlens::profiles {

inline constexpr std::string_view kRgbImageNet224ProfileId = "rgb-imagenet-224-v1";

inline jpeg::JpegDctGridTransformSpec rgb_imagenet_224_transform() {
	using Rgb = jpeg::JpegDctRgbOutput;
	jpeg::JpegDctGridTransformSpec spec;
	// Identity grids keep the original quantized blocks intact until IDCT.
	spec.y_output_width_blocks = spec.y_output_height_blocks = Rgb::kYBlocks;
	spec.cbcr_output_width_blocks = spec.cbcr_output_height_blocks = Rgb::kCBlocks;
	spec.crop_reference_width_blocks = spec.crop_reference_height_blocks = Rgb::kSourceSide / 8;
	spec.chroma_crop_scale_x = spec.chroma_crop_scale_y = 2;
	spec.allowed_chroma_sampling_ratios                 = {{1, 2, 1, 2}};
	spec.output_data_type                               = jpeg::JpegDctGridOutputDataType::kFloat32;
	spec.rgb                                            = Rgb {{0.485F, 0.456F, 0.406F}, {0.229F, 0.224F, 0.225F}};
	return spec;
}

inline RegisteredDirectDctProfile rgb_imagenet_224_profile() {
	auto runtime                        = block_major_dynamic_crop_bounded_runtime_policy();
	runtime.id                          = "block-major-rgb-224-v1";
	runtime.transform_blocks_per_launch = 32768;
	return {kRgbImageNet224ProfileId,
	        {kRgbImageNet224ProfileId, jpeg::JpegDctDeviceLayout::kTransformedDctGrid, rgb_imagenet_224_transform()},
	        runtime};
}

} // namespace fastlens::profiles
