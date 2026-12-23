#include "jpeg/jpeg_dct_device_bridge.hpp"
#include "fastlens/jpeg_dct_storage.hpp"
#include "jpeg/jpeg_dct_device_runtime.hpp"
#include "jpeg/jpeg_dct_policy.hpp"
#include "jpeg/jpeg_dct_prepared_plan.hpp"
#include <chrono>
#include <mutex>
#include <utility>

namespace fastlens::jpeg::detail {

struct JpegDctDeviceHostBridge::Impl {
	void AttachRuntimeResources(JpegDctDeviceBatchPlan& plan, const JpegDctDeviceBatchOptions& options) {
		if (!scratch) {
			scratch = make_jpeg_dct_device_scratch();
		}
		plan.scratch = scratch.get();

		// The compact transformed path has no decoded-rowgroup cache branch.
		// Retire the decoded-rowgroup cache when the requested plan cannot consume it.
		const bool cache_compatible = !plan.uses_planless_fixed_transform &&
		                              (options.layout == JpegDctDeviceLayout::kImageMajorComponentBlockCoeff ||
		                               options.layout == JpegDctDeviceLayout::kTransformedDctGrid) &&
		                              selects_all_coefficients(plan.selected_coefficients);
		plan.cache_enabled = options.cache_capacity_bytes > 0 && cache_compatible;
		if (plan.cache_enabled) {
			if (!cache) {
				cache = make_jpeg_dct_device_cache();
			}
			set_jpeg_dct_device_cache_capacity(*cache, options.cache_capacity_bytes);
			plan.cache = cache.get();
		} else if (cache) {
			set_jpeg_dct_device_cache_capacity(*cache, 0);
			plan.cache = nullptr;
		}
	}

	JpegDctDeviceDecodedRowgroupCachePtr cache;
	JpegDctDeviceScratchPtr              scratch;
	JpegDctDeviceExecutionFencePtr       execution_fence;
	JpegDctHostIoContextPtr              host_io_context = make_jpeg_dct_host_io_context();
	// The lock covers joining the previous asynchronous tail, rebinding all
	// shared cache/scratch state, and submitting the next execution.
	std::mutex execution_mutex;
};

void JpegDctDeviceHostBridge::CompileIoPlan(JpegDctDeviceBatchPlan& plan) {
	// First use may come from concurrent prefetch workers. CPU readers never
	// create a GPU bridge implementation or reference the CUDA library.
	std::call_once(init_, [this] { impl_ = std::make_shared<Impl>(); });
	compile_jpeg_dct_device_batch_io(plan, *impl_->host_io_context);
}

void JpegDctDeviceHostBridge::StageIo(JpegDctDeviceBatchPlan& plan) {
	stage_jpeg_dct_device_batch_io(plan, *impl_->host_io_context);
}

JpegDctDeviceBatch JpegDctDeviceHostBridge::Execute(JpegDctDeviceBatchPlan           plan,
                                                    const JpegDctDeviceBatchOptions& options) {
	std::lock_guard<std::mutex> execution_guard(impl_->execution_mutex);
	if (!impl_->execution_fence) {
		impl_->execution_fence = make_jpeg_dct_device_execution_fence();
	}
	wait_jpeg_dct_device_execution_fence(*impl_->execution_fence);
	if (impl_->scratch) {
		prepare_jpeg_dct_device_scratch_for_reuse(*impl_->scratch);
	}
	impl_->AttachRuntimeResources(plan, options);
	auto batch = execute_jpeg_dct_device_batch_plan(std::move(plan), impl_->execution_fence.get());
	return batch;
}

} // namespace fastlens::jpeg::detail

namespace fastlens::jpeg {

JpegDctDeviceBatchPreparedPlan
JpegDctShardDatasetReader::PrepareDeviceDctBatch(const std::vector<JpegDctImageCropRequest>& requests,
                                                 const JpegDctDeviceBatchOptions&            options) {
	const auto start         = std::chrono::steady_clock::now();
	auto       prepared      = prepare_host_plan(requests, options);
	const auto compile_start = std::chrono::steady_clock::now();
	auto&      plan          = prepared.impl_->plan;
	device_bridge(prepared).CompileIoPlan(plan);
	const auto end          = std::chrono::steady_clock::now();
	plan.compile_io_plan_ms = std::chrono::duration<double, std::milli>(end - compile_start).count();
	plan.planning_ms        = std::chrono::duration<double, std::milli>(end - start).count();
	return prepared;
}

void JpegDctShardDatasetReader::StagePreparedDeviceDctBatchIo(JpegDctDeviceBatchPreparedPlan& plan) {
	device_bridge(plan).StageIo(plan.impl_->plan);
}

JpegDctDeviceBatch JpegDctShardDatasetReader::ReadPreparedDeviceDctBatch(JpegDctDeviceBatchPreparedPlan plan) {
	auto& bridge = device_bridge(plan);
	bridge.StageIo(plan.impl_->plan);
	auto       detail_plan         = std::move(plan.impl_->plan);
	const auto requested_selection = detail::normalize_coefficient_selection(plan.impl_->options.coefficient_selection);
	if (requested_selection != detail_plan.selected_coefficients) {
		throw std::runtime_error("JPEG DCT prepared device batch coefficient selection was modified");
	}
	auto options = plan.impl_->options;
	plan.impl_.reset();
	auto batch = bridge.Execute(std::move(detail_plan), options);
	return batch;
}

JpegDctDeviceBatch JpegDctShardDatasetReader::ReadDeviceDctBatch(const std::vector<JpegDctImageCropRequest>& requests,
                                                                 const JpegDctDeviceBatchOptions&            options) {
	return ReadPreparedDeviceDctBatch(PrepareDeviceDctBatch(requests, options));
}

} // namespace fastlens::jpeg
