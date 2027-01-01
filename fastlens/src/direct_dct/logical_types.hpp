#ifndef FASTLENS_DIRECT_DCT_LOGICAL_TYPES_HPP
#define FASTLENS_DIRECT_DCT_LOGICAL_TYPES_HPP

#include "fastlens/jpeg_dct_device.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fastlens::direct_dct {

// Logical batch boundary and per-sample transforms, independent of physical execution.
struct LogicalBatchRequest final {
	uint64_t                                   request_identity = 0U;
	uint64_t                                   batch_ordinal    = 0U;
	std::string                                semantic_profile_id;
	size_t                                     logical_batch_size = 0U;
	std::vector<jpeg::JpegDctImageCropRequest> samples;
};

inline void validate_logical_batch_request(const LogicalBatchRequest& request) {
	if (request.semantic_profile_id.empty()) {
		throw std::invalid_argument("LogicalBatchRequest semantic_profile_id must not be empty");
	}
	if (request.logical_batch_size == 0U) {
		throw std::invalid_argument("LogicalBatchRequest logical_batch_size must be positive");
	}
	if (request.samples.empty()) {
		throw std::invalid_argument("LogicalBatchRequest samples must not be empty");
	}
	if (request.samples.size() > request.logical_batch_size) {
		throw std::invalid_argument("LogicalBatchRequest exceeds its logical batch boundary");
	}

	for (const auto& sample : request.samples) {
		const auto& crop = sample.source_crop;
		if (crop.x == 0U && crop.y == 0U && crop.width == 0U && crop.height == 0U) {
			continue;
		}
		if (crop.width == 0U || crop.height == 0U) {
			throw std::invalid_argument("LogicalBatchRequest crop width and height must be positive");
		}
		const auto crop_right  = static_cast<uint64_t>(crop.x) + crop.width;
		const auto crop_bottom = static_cast<uint64_t>(crop.y) + crop.height;
		if (crop_right > std::numeric_limits<uint32_t>::max() || crop_bottom > std::numeric_limits<uint32_t>::max()) {
			throw std::invalid_argument("LogicalBatchRequest crop coordinates overflow uint32");
		}
	}
}

// Diagnostic events emitted when a pipeline has an explicit trace buffer.
struct PipelineTraceEvent final {
	enum class Stage : uint8_t {
		kRequestAccepted,
		kPreparing,
		kPlanReady,
		kStaged,
		kAwaitingPredecessor,
		kAwaitingOutputSlot,
		kOutputSlotAcquired,
		kReadStarted,
		kSubmitted,
		kCompleted,
		kCancelled,
		kFailed,
		kClosed,
	};

	uint64_t request_identity   = 0U;
	uint64_t request_ordinal    = 0U;
	uint64_t batch_ordinal      = 0U;
	Stage    stage              = Stage::kRequestAccepted;
	uint64_t plan_identity_hash = 0U;
	uint64_t io_identity_hash   = 0U;
	uint64_t prepare_ordinal    = 0U;
	uint64_t stage_ordinal      = 0U;
	uint64_t read_ordinal       = 0U;
	uint64_t submission_ordinal = 0U;
	uint64_t completion_ordinal = 0U;
};

// Lifetime boundary: the Torch adapter wraps Tensor/Storage and forwards the
// declared ATen consumer stream. NativeBatchCompletion/NativeBatchLease own
// dependency completion and backing-storage reclamation. CUDA work submitted
// after the final related Tensor/Storage release is outside this contract.

} // namespace fastlens::direct_dct

#endif // FASTLENS_DIRECT_DCT_LOGICAL_TYPES_HPP
