#include "direct_dct/logical_types.hpp"
#include "fastlens/profiles/registry.hpp"
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using fastlens::direct_dct::LogicalBatchRequest;

std::vector<fastlens::jpeg::JpegDctImageCropRequest> crop_requests(const size_t count) {
	std::vector<fastlens::jpeg::JpegDctImageCropRequest> requests;
	requests.reserve(count);
	for (size_t index = 0U; index < count; ++index) {
		fastlens::jpeg::JpegDctImageCropRequest request;
		request.global_image_index = static_cast<uint32_t>(10U + index);
		requests.push_back(std::move(request));
	}
	return requests;
}

TEST(DirectDctProfile, SwinV2ValidationHasExplicitModelSemantics) {
	constexpr auto id      = "rgbnomore-swinv2-validation-v1";
	const auto     profile = fastlens::profiles::resolve_direct_dct_profile(id);
	ASSERT_TRUE(profile.output.grid_transform.has_value());
	const auto& spec = *profile.output.grid_transform;
	EXPECT_EQ(spec.y_output_width_blocks, 32U);
	EXPECT_EQ(spec.y_output_height_blocks, 32U);
	EXPECT_EQ(spec.cbcr_output_width_blocks, 16U);
	EXPECT_EQ(spec.cbcr_output_height_blocks, 16U);
	EXPECT_EQ(spec.output_data_type, fastlens::jpeg::JpegDctGridOutputDataType::kFloat32);
	EXPECT_FLOAT_EQ(spec.output_add, 1024.0F);
	EXPECT_FLOAT_EQ(spec.output_divide, 2040.0F);
	EXPECT_FLOAT_EQ(spec.output_scale, 2.0F);
	EXPECT_FLOAT_EQ(spec.output_shift, -1.0F);
	EXPECT_EQ(profile.runtime.id, "block-major-planless-limited-o512-c512-v1");
}

TEST(LogicalBatchRequestContract, PartialTailIsAcceptedWithinBatchBoundary) {
	LogicalBatchRequest request {100U, 3U, "rgbnomore-validation-v1", 4U, crop_requests(2U)};
	EXPECT_NO_THROW(fastlens::direct_dct::validate_logical_batch_request(request));
	request.logical_batch_size = 1U;
	EXPECT_THROW(fastlens::direct_dct::validate_logical_batch_request(request), std::invalid_argument);
}

TEST(LogicalBatchRequestContract, InvalidSemanticCropIsRejected) {
	LogicalBatchRequest request {100U, 3U, "rgbnomore-validation-v1", 1U, crop_requests(1U)};
	request.samples[0].source_crop = {8U, 16U, 0U, 224U};
	EXPECT_THROW(fastlens::direct_dct::validate_logical_batch_request(request), std::invalid_argument);
	request.samples[0].source_crop = {UINT32_MAX, 0U, 1U, 1U};
	EXPECT_THROW(fastlens::direct_dct::validate_logical_batch_request(request), std::invalid_argument);
}

static_assert(std::is_trivially_copyable_v<fastlens::direct_dct::PipelineTraceEvent>);

TEST(DirectDctProfile, UnknownProfileIsRejected) {
	EXPECT_THROW(fastlens::profiles::resolve_direct_dct_profile("unknown"), std::invalid_argument);
}

} // namespace
