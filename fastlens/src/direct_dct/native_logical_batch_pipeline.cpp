#include "direct_dct/native_logical_batch_pipeline.hpp"
#include "direct_dct/native_logical_batch_pipeline_detail.hpp"
#include "fastlens/profiles/registry.hpp"
#include <array>
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace fastlens::direct_dct {
namespace {

class StableFingerprint final {
public:
	template <typename T>
	void integral(const T value) {
		static_assert(std::is_integral_v<T>);
		if constexpr (std::is_same_v<T, bool>) {
			byte(value ? uint8_t {1U} : uint8_t {0U});
		} else {
			using Unsigned = std::make_unsigned_t<T>;
			auto bits      = static_cast<Unsigned>(value);
			for (size_t index = 0U; index < sizeof(Unsigned); ++index) {
				byte(static_cast<uint8_t>((bits >> (index * 8U)) & static_cast<Unsigned>(0xffU)));
			}
		}
	}

	template <typename Enum>
	void enumeration(const Enum value) {
		static_assert(std::is_enum_v<Enum>);
		integral(static_cast<std::underlying_type_t<Enum>>(value));
	}

	void floating(const float value) {
		integral(std::bit_cast<uint32_t>(value));
	}

	void floating(const double value) {
		integral(std::bit_cast<uint64_t>(value));
	}

	void string(const std::string_view value) {
		integral(value.size());
		for (const char character : value) {
			byte(static_cast<uint8_t>(character));
		}
	}

	[[nodiscard]] uint64_t value() const noexcept {
		return value_;
	}

private:
	void byte(const uint8_t value) noexcept {
		value_ ^= value;
		value_ *= 1099511628211ULL;
	}

	uint64_t value_ = 14695981039346656037ULL;
};

void hash_crop(StableFingerprint& hash, const jpeg::JpegDctCropBox& crop) {
	hash.integral(crop.x);
	hash.integral(crop.y);
	hash.integral(crop.width);
	hash.integral(crop.height);
}

void hash_requests(StableFingerprint& hash, const std::vector<jpeg::JpegDctImageCropRequest>& requests) {
	hash.integral(requests.size());
	for (const auto& request : requests) {
		hash.integral(request.global_image_index);
		hash_crop(hash, request.source_crop);
		hash.integral(request.horizontal_flip);
		hash.string(request.logical_sample_id);
		hash.string(request.augmentation_key);
	}
}

void hash_transform(StableFingerprint& hash, const jpeg::JpegDctGridTransformSpec& transform) {
	hash.integral(transform.y_output_width_blocks);
	hash.integral(transform.y_output_height_blocks);
	hash.integral(transform.cbcr_output_width_blocks);
	hash.integral(transform.cbcr_output_height_blocks);
	hash.integral(transform.crop_reference_width_blocks);
	hash.integral(transform.crop_reference_height_blocks);
	hash.integral(transform.crop_origin_alignment_blocks);
	hash.integral(transform.chroma_crop_scale_x);
	hash.integral(transform.chroma_crop_scale_y);
	hash.integral(transform.clamp_min);
	hash.integral(transform.clamp_max);
	hash.enumeration(transform.output_data_type);
	hash.floating(transform.output_add);
	hash.floating(transform.output_scale);
	hash.floating(transform.output_divide);
	hash.floating(transform.output_shift);
	hash.integral(transform.dequantize);
	hash.integral(transform.require_all_coefficients);
	hash.integral(transform.allow_grayscale);
	if (transform.rgb) {
		hash.enumeration(transform.rgb->resize);
		for (size_t c = 0; c < 3; ++c) {
			hash.floating(transform.rgb->mean[c]);
			hash.floating(transform.rgb->stddev[c]);
		}
	}
	hash.integral(transform.preferred_small_crop_width_blocks.size());
	for (const auto value : transform.preferred_small_crop_width_blocks) {
		hash.integral(value);
	}
	hash.integral(transform.preferred_small_crop_height_blocks.size());
	for (const auto value : transform.preferred_small_crop_height_blocks) {
		hash.integral(value);
	}
	hash.integral(transform.allowed_chroma_sampling_ratios.size());
	for (const auto& ratio : transform.allowed_chroma_sampling_ratios) {
		hash.integral(ratio.horizontal_numerator);
		hash.integral(ratio.horizontal_denominator);
		hash.integral(ratio.vertical_numerator);
		hash.integral(ratio.vertical_denominator);
	}
}

void hash_options(StableFingerprint& hash, const jpeg::JpegDctDeviceBatchOptions& options) {
	hash.enumeration(options.layout);
	hash.integral(options.grid_transform.has_value());
	if (options.grid_transform.has_value()) {
		hash_transform(hash, *options.grid_transform);
	}
	hash.integral(options.cache_capacity_bytes);
	hash.integral(options.decode_batch_rowgroups);
	hash.integral(options.plan_cache_capacity);
	hash.integral(options.output_batch_images);
	hash.integral(options.enable_rowgroup_prefetch);
	hash.integral(options.rowgroup_prefetch_depth);
	hash.integral(options.rowgroup_prefetch_workers);
	hash.integral(options.rowgroup_prefetch_min_decode_batches);
	hash.integral(options.coefficient_selection.coefficients.size());
	for (const auto coefficient : options.coefficient_selection.coefficients) {
		hash.integral(coefficient);
	}
	hash.integral(options.enable_planless_execution);
	hash.enumeration(options.scheduling_policy);
	hash.integral(options.transform_blocks_per_launch);
	hash.integral(options.transform_ctas_per_launch);
	hash.integral(options.use_low_priority_streams);
	hash.integral(options.async_planless_completion);
	hash.integral(options.transform_submission_gate != nullptr);
	hash.enumeration(options.block_major_double_buffer_policy);
	hash.enumeration(options.crop_execution_mode);
	hash.integral(options.decode_workset_capacity_bytes);
	hash.integral(options.bounded_read_amplification_ppm);
	hash.integral(options.bounded_read_local_amplification_ppm);
	hash.integral(options.bounded_read_max_run_bytes);
}

void hash_rowgroup(StableFingerprint& hash, const jpeg::JpegDctDeviceRowgroupMetadata& rowgroup) {
	hash.integral(rowgroup.shard_id);
	hash.integral(rowgroup.rowgroup_index);
}

void hash_io_semantics(StableFingerprint& hash, const jpeg::JpegDctDeviceBatchPlanPreview& preview) {
	hash.integral(preview.rowgroups.size());
	for (const auto& rowgroup : preview.rowgroups) {
		hash_rowgroup(hash, rowgroup);
	}
	hash.integral(preview.rowgroup_vector_plans.size());
	for (const auto& vector_plan : preview.rowgroup_vector_plans) {
		hash_rowgroup(hash, vector_plan.rowgroup);
		hash.integral(vector_plan.full_vector_count);
		hash.integral(vector_plan.selected_vectors.size());
		for (const auto selected : vector_plan.selected_vectors) {
			hash.integral(selected);
		}
	}
	hash.integral(preview.decode_workset_capacity_bytes);
	hash.integral(preview.estimated_max_decode_workset_bytes);
	hash.integral(preview.estimated_oversized_decode_rowgroups);
}

void hash_plan_semantics(StableFingerprint& hash, const jpeg::JpegDctDeviceBatchPlanPreview& preview) {
	// Deliberately exclude wall-clock timings and cache hit/miss counters: they
	// describe observation history, not the deterministic physical plan.
	hash.enumeration(preview.layout);
	hash.integral(preview.image_layouts.size());
	for (const auto& layout : preview.image_layouts) {
		hash.integral(layout.global_image_index);
		hash.integral(layout.block_offset);
		hash.integral(layout.block_count);
	}
	hash.integral(preview.block_metadata.size());
	for (const auto& block : preview.block_metadata) {
		hash.integral(block.request_index);
		hash.integral(block.global_image_index);
		hash.integral(block.semantic_slot_id);
		hash.integral(block.block_x);
		hash.integral(block.block_y);
	}
	hash_io_semantics(hash, preview);
	hash.integral(preview.planned_selected_vector_count);
	hash.integral(preview.estimated_selected_vector_count);
	hash.integral(preview.full_vector_count);
	hash.integral(preview.planned_saved_vector_count);
	hash.integral(preview.estimated_saved_vector_count);
	hash.integral(preview.selected_coefficients.size());
	for (const auto coefficient : preview.selected_coefficients) {
		hash.integral(coefficient);
	}
	hash.integral(preview.coefficients_per_block);
	hash.floating(preview.planned_selected_vector_ratio);
	hash.floating(preview.estimated_selected_vector_ratio);
	for (const auto dimension : preview.ycbcr_dct_grid_shape.y) {
		hash.integral(dimension);
	}
	for (const auto dimension : preview.ycbcr_dct_grid_shape.cbcr) {
		hash.integral(dimension);
	}
	hash.integral(preview.uses_planless_fixed_transform);
	hash.integral(preview.compact_image_descriptor_count);
	hash.integral(preview.fixed_transform_component_count);
	hash.integral(preview.fixed_transform_source_block_count);
	hash.integral(preview.fixed_transform_output_block_count);
	hash.integral(preview.host_expanded_transform_items_created);
	hash.integral(preview.host_output_block_source_lists_created);
	hash.integral(preview.host_global_transform_sort_items);
	hash.integral(preview.planless_axis_program_count);
	hash.integral(preview.planless_axis_phase_matrix_count);
	hash.integral(preview.planless_axis_program_bytes);
	hash.integral(preview.compact_plan_bytes);
	hash.integral(preview.compact_plan_peak_bytes);
	hash.integral(preview.coordinate_group_lookup_count);
	hash.integral(preview.coordinate_group_index_entries);
	hash.integral(preview.coordinate_group_index_populated);
	hash.integral(preview.coordinate_group_index_holes);
	hash.integral(preview.coordinate_group_index_bytes);
	hash.floating(preview.coordinate_group_index_density);
	hash.integral(preview.exact_batch_plan_cache_enabled);
	hash.integral(preview.compact_reader_image_locator_bytes);
	hash.integral(preview.compact_reader_shard_index_bytes);
	hash.integral(preview.compact_reader_layout_dictionary_bytes);
	hash.integral(preview.compact_reader_quant_table_dictionary_bytes);
	hash.integral(preview.compact_reader_total_bytes);
	hash.integral(preview.compact_reader_shard_descriptor_bytes);
	hash.integral(preview.compact_reader_shard_index_derived);
	hash.integral(preview.decode_workset_capacity_bytes);
	hash.integral(preview.estimated_max_decode_workset_bytes);
	hash.integral(preview.estimated_oversized_decode_rowgroups);
	hash.integral(preview.planless_axis_program_capacity_contract_bytes);
	hash.integral(preview.planless_axis_program_capacity_contract_complete);
}

void check_cuda(const cudaError_t status, const char* operation) {
	if (status != cudaSuccess) {
		throw std::runtime_error(std::string(operation) + " failed: " + cudaGetErrorString(status));
	}
}

class DirectDctRuntimeAdapter final {
public:
	using PreparedBatch = jpeg::DirectDctPreparedBatch;
	using Batch         = jpeg::DirectDctBatch;

	explicit DirectDctRuntimeAdapter(const std::filesystem::path& manifest_path)
	    : runtime_(std::make_shared<jpeg::DirectDctRuntime>(manifest_path)) {
	}

	explicit DirectDctRuntimeAdapter(std::shared_ptr<jpeg::DirectDctRuntime> runtime)
	    : runtime_(std::move(runtime)) {
		if (!runtime_) {
			throw std::invalid_argument("NativeLogicalBatchPipeline runtime must not be null");
		}
	}

	DirectDctRuntimeAdapter(const DirectDctRuntimeAdapter&)                = delete;
	DirectDctRuntimeAdapter& operator=(const DirectDctRuntimeAdapter&)     = delete;
	DirectDctRuntimeAdapter(DirectDctRuntimeAdapter&&) noexcept            = default;
	DirectDctRuntimeAdapter& operator=(DirectDctRuntimeAdapter&&) noexcept = default;

	[[nodiscard]] int capture_device() const {
		int device_index = 0;
		check_cuda(cudaGetDevice(&device_index), "cudaGetDevice");
		return device_index;
	}

	void activate_device(const int device_index) {
		check_cuda(cudaSetDevice(device_index), "cudaSetDevice");
	}

	[[nodiscard]] detail::NativePlanTraceIdentity
	trace_identity(const std::vector<jpeg::JpegDctImageCropRequest>& requests,
	               const jpeg::JpegDctDeviceBatchOptions&            options) {
		const auto        preview = runtime_->PlanBatch(requests, options);
		StableFingerprint plan;
		hash_requests(plan, requests);
		hash_options(plan, options);
		hash_plan_semantics(plan, preview);
		StableFingerprint io;
		hash_options(io, options);
		hash_io_semantics(io, preview);
		return {plan.value(), io.value()};
	}

	[[nodiscard]] PreparedBatch prepare(const std::vector<jpeg::JpegDctImageCropRequest>& requests,
	                                    const jpeg::JpegDctDeviceBatchOptions&            options) {
		return runtime_->PrepareBatch(requests, options);
	}

	void stage(PreparedBatch& prepared) {
		runtime_->StageBatchIo(prepared);
	}

	[[nodiscard]] Batch read(PreparedBatch prepared) {
		// ReadPreparedBatch also calls StageBatchIo; prepared I/O can be reused.
		return runtime_->ReadPreparedBatch(std::move(prepared));
	}

	[[nodiscard]] size_t materialized_output_bytes(const Batch& batch) const {
		if (batch.device_batch().projected_shape()[1] != 0) {
			return batch.projected_tensor_async().element_count() * sizeof(float);
		}
		const auto layout = batch.device_batch().layout();
		if (layout != jpeg::JpegDctDeviceLayout::kYcbcrDctGrid &&
		    layout != jpeg::JpegDctDeviceLayout::kTransformedDctGrid) {
			return batch.coefficient_bytes();
		}
		const auto y = batch.y_tensor_async();
		const auto cbcr = batch.cbcr_tensor_async();
		const auto element_bytes = y.dtype == jpeg::DirectDctTensorDataType::kFloat32
		                               ? sizeof(float)
		                               : sizeof(int16_t);
		return (y.element_count() + cbcr.element_count()) * element_bytes;
	}

private:
	std::shared_ptr<jpeg::DirectDctRuntime> runtime_;
};

std::optional<PhysicalLayoutPlanner> block_major_planner(const std::filesystem::path& manifest_path,
                                                         const std::string_view       profile) {
	if (profile != profiles::kRgbNoMoreSwinV2BlockMajorValidationProfileId &&
	    profile != profiles::kRgbNoMoreValidationCenterCrop512ProfileId) {
		return std::nullopt;
	}
#ifdef FASTLENS_BUILD_TESTS
	const auto* value = std::getenv("FASTLENS_PHASE6_NATIVE_PHYSICAL");
	if (value != nullptr && std::string_view(value) == "0") {
		return std::nullopt;
	}
#endif
	PhysicalLayoutPlanner planner(manifest_path);
	if (planner.manifest().is_image_major()) {
		return std::nullopt;
	}
	return planner;
}

size_t materialized_output_slot_capacity() {
	// Two output slots let input N+1 overlap model N. The internal override
	// selects a single slot for memory-constrained runs and comparisons.
	const auto* value = std::getenv("FASTLENS_DIRECT_DCT_OUTPUT_SLOT_CAPACITY");
	if (value == nullptr || std::string_view(value) == "2") {
		return 2U;
	}
	if (std::string_view(value) == "1") {
		return 1U;
	}
	throw std::invalid_argument("FASTLENS_DIRECT_DCT_OUTPUT_SLOT_CAPACITY must be 1 or 2");
}

std::vector<LogicalBatchRequest> shard_requests(std::vector<LogicalBatchRequest>&            requests,
                                                const std::vector<LogicalBatchPhysicalPlan>& plans) {
	std::vector<LogicalBatchRequest> shards;
	for (size_t index = 0U; index < requests.size(); ++index) {
		auto& request = requests[index];
		if (request.semantic_profile_id != requests.front().semantic_profile_id ||
		    request.samples.size() > request.logical_batch_size) {
			throw std::invalid_argument("inconsistent logical batch profile or size");
		}
		for (const auto& segment : plans[index].segments) {
			if (segment.shard_offset == 0U) {
				shards.push_back({uint64_t {segment.shard_id} + 1U,
				                  shards.size(),
				                  request.semantic_profile_id,
				                  segment.shard_image_count,
				                  {}});
				shards.back().samples.reserve(segment.shard_image_count);
			}
			auto  first   = request.samples.begin() + segment.logical_output_offset;
			auto& samples = shards.back().samples;
			std::move(first, first + segment.image_count, std::back_inserter(samples));
		}
	}
	return shards;
}

void add_prefetch_metrics(NativePipelinePrefetchMetrics&       destination,
                          const NativePipelinePrefetchMetrics& source) noexcept {
	destination.producer_active_nanoseconds += source.producer_active_nanoseconds;
	destination.planning_nanoseconds += source.planning_nanoseconds;
	destination.io_staging_nanoseconds += source.io_staging_nanoseconds;
	destination.ordered_submission_nanoseconds += source.ordered_submission_nanoseconds;
	destination.submit_to_ready_nanoseconds += source.submit_to_ready_nanoseconds;
}

} // namespace

struct NativeLogicalBatchPipeline::Impl final {
	Impl(const std::filesystem::path& manifest_path,
	     const std::string_view       semantic_profile_id,
	     NativePipelineTraceBuffer*   trace)
	    : planner(block_major_planner(manifest_path, semantic_profile_id)),
	      core(DirectDctRuntimeAdapter(manifest_path),
	           std::string(semantic_profile_id),
	           profiles::materialize_direct_dct_options(profiles::resolve_direct_dct_profile(semantic_profile_id)),
	           trace,
	           materialized_output_slot_capacity()) {
	}

	Impl(std::shared_ptr<jpeg::DirectDctRuntime> runtime,
	     const std::string_view                  semantic_profile_id,
	     jpeg::JpegDctDeviceBatchOptions         options,
	     NativePipelineTraceBuffer*              trace)
	    : core(DirectDctRuntimeAdapter(std::move(runtime)),
	           std::string(semantic_profile_id),
	           std::move(options),
	           trace,
	           materialized_output_slot_capacity()) {
	}

	Impl(std::shared_ptr<jpeg::DirectDctRuntime> runtime,
	     const std::filesystem::path&             manifest_path,
	     const std::string_view                   semantic_profile_id,
	     jpeg::JpegDctDeviceBatchOptions          options,
	     NativePipelineTraceBuffer*               trace)
	    : planner(block_major_planner(manifest_path, semantic_profile_id)),
	      core(DirectDctRuntimeAdapter(std::move(runtime)),
	           std::string(semantic_profile_id),
	           std::move(options),
	           trace,
	           materialized_output_slot_capacity()) {
	}

	std::optional<PhysicalLayoutPlanner> planner;
	std::vector<LogicalBatchPhysicalPlan> physical_plans;
	std::shared_ptr<jpeg::DirectDctBatch> active_shard;
	size_t next_logical_batch = 0U;
	NativePipelineState logical_state;
	NativePipelinePrefetchMetrics last_logical_prefetch_metrics;
	detail::NativeLogicalBatchPipelineCore<DirectDctRuntimeAdapter> core;
};

NativeLogicalBatchPipeline::NativeLogicalBatchPipeline(const std::filesystem::path& manifest_path,
                                                       const std::string_view       semantic_profile_id,
                                                       NativePipelineTraceBuffer*   trace)
    : impl_(std::make_unique<Impl>(manifest_path, semantic_profile_id, trace)) {
}

NativeLogicalBatchPipeline::NativeLogicalBatchPipeline(std::shared_ptr<jpeg::DirectDctRuntime> runtime,
                                                       const std::string_view semantic_profile_id,
                                                       jpeg::JpegDctDeviceBatchOptions options,
                                                       NativePipelineTraceBuffer* trace)
    : impl_(std::make_unique<Impl>(
          std::move(runtime), semantic_profile_id, std::move(options), trace)) {
}

NativeLogicalBatchPipeline::NativeLogicalBatchPipeline(std::shared_ptr<jpeg::DirectDctRuntime> runtime,
                                                       const std::filesystem::path& manifest_path,
                                                       const std::string_view semantic_profile_id,
                                                       jpeg::JpegDctDeviceBatchOptions options,
                                                       NativePipelineTraceBuffer* trace)
    : impl_(std::make_unique<Impl>(
          std::move(runtime), manifest_path, semantic_profile_id, std::move(options), trace)) {
}

NativeLogicalBatchPipeline::~NativeLogicalBatchPipeline() = default;

void NativeLogicalBatchPipeline::reset(std::vector<LogicalBatchRequest> requests) {
	impl_->active_shard.reset();
	impl_->physical_plans.clear();
	if (impl_->planner && impl_->core.state().output_slot_capacity == 2U) {
		auto plans = impl_->planner->plan(requests);
		if (can_reuse_shards(plans)) {
			impl_->physical_plans = std::move(plans);
		}
	}
	if (impl_->physical_plans.empty()) {
		impl_->core.reset(std::move(requests));
		return;
	}
	impl_->next_logical_batch              = 0U;
	impl_->last_logical_prefetch_metrics   = {};
	impl_->logical_state                   = {};
	impl_->logical_state.lifecycle         = NativePipelineState::Lifecycle::kRunning;
	impl_->logical_state.request_count     = requests.size();
	impl_->logical_state.next_request      = requests.size();
	impl_->logical_state.pending_count     = std::min<size_t>(2U, requests.size());
	impl_->logical_state.max_pending_count = impl_->logical_state.pending_count;
	impl_->logical_state.closed            = false;
	impl_->core.reset(shard_requests(requests, impl_->physical_plans));
}

jpeg::DirectDctBatch NativeLogicalBatchPipeline::next() {
	if (impl_->physical_plans.empty()) {
		auto batch = impl_->core.next();
		attach_materialized_output_slot(batch, impl_->core.take_delivered_output_slot_owner());
		return batch;
	}
	if (impl_->logical_state.closed || impl_->next_logical_batch >= impl_->physical_plans.size()) {
		throw std::out_of_range("NativeLogicalBatchPipeline is closed or exhausted");
	}
	impl_->last_logical_prefetch_metrics                        = {};
	const auto&                                            plan = impl_->physical_plans[impl_->next_logical_batch];
	std::vector<jpeg::DirectDctBatch::LogicalSegmentInput> segments;
	segments.reserve(plan.segments.size());
	std::shared_ptr<jpeg::DirectDctBatch>      stats_source;
	std::vector<uint32_t>                      image_ids;
	std::vector<jpeg::JpegDctImageCropRequest> transforms;
	image_ids.reserve(plan.logical_image_count);
	transforms.reserve(plan.logical_image_count);
	for (const auto& segment : plan.segments) {
		if (segment.shard_offset == 0U) {
			auto batch = impl_->core.next();
			attach_materialized_output_slot(batch, impl_->core.take_delivered_output_slot_owner());
			impl_->active_shard = std::make_shared<jpeg::DirectDctBatch>(std::move(batch));
			add_prefetch_metrics(impl_->last_logical_prefetch_metrics, impl_->core.prefetch_metrics());
			stats_source = impl_->active_shard;
		}
		const auto& source = impl_->active_shard;
		segments.push_back({source, segment.shard_offset, segment.image_count, segment.logical_output_offset});
		const auto ids   = source->global_image_ids().begin() + segment.shard_offset;
		const auto crops = source->transform_requests().begin() + segment.shard_offset;
		image_ids.insert(image_ids.end(), ids, ids + segment.image_count);
		transforms.insert(transforms.end(), crops, crops + segment.image_count);
		if (segment.shard_offset + segment.image_count == segment.shard_image_count) {
			impl_->active_shard.reset();
		}
	}
	auto result = jpeg::DirectDctBatch::MakeLogicalGridBatch(
	    std::move(segments), std::move(image_ids), std::move(transforms), std::move(stats_source));
	++impl_->next_logical_batch;
	++impl_->logical_state.completed_request_count;
	impl_->logical_state.pending_count = std::min<size_t>(2U, impl_->physical_plans.size() - impl_->next_logical_batch);
	if (impl_->next_logical_batch == impl_->physical_plans.size()) {
		impl_->logical_state.lifecycle = NativePipelineState::Lifecycle::kDrained;
	}
	return result;
}

void NativeLogicalBatchPipeline::attach_materialized_output_slot(jpeg::DirectDctBatch& batch,
                                                                 std::shared_ptr<void> output_slot_owner) noexcept {
	batch.materialized_output_slot_owner_ = std::move(output_slot_owner);
}

bool NativeLogicalBatchPipeline::ready() const {
	if (impl_->active_shard && impl_->physical_plans[impl_->next_logical_batch].segments.size() == 1U) {
		return true;
	}
	return impl_->core.ready();
}

bool NativeLogicalBatchPipeline::started() const noexcept {
	return impl_->core.started();
}

size_t NativeLogicalBatchPipeline::prefetched_batch_count() const noexcept {
	return !impl_->physical_plans.empty() ? impl_->logical_state.next_request : impl_->core.prefetched_batch_count();
}

NativePipelineState NativeLogicalBatchPipeline::state() const noexcept {
	if (impl_->physical_plans.empty()) {
		return impl_->core.state();
	}
	auto state = impl_->logical_state;
	const auto physical = impl_->core.state();
	state.output_slot_capacity      = physical.output_slot_capacity;
	state.live_output_slots         = physical.live_output_slots;
	state.peak_live_output_slots    = physical.peak_live_output_slots;
	state.output_slot_waiters       = physical.output_slot_waiters;
	state.live_output_bytes         = physical.live_output_bytes;
	state.peak_output_bytes         = physical.peak_output_bytes;
	state.maximum_output_slot_bytes = physical.maximum_output_slot_bytes;
	return state;
}

NativePipelinePrefetchMetrics NativeLogicalBatchPipeline::prefetch_metrics() const noexcept {
	return !impl_->physical_plans.empty() ? impl_->last_logical_prefetch_metrics : impl_->core.prefetch_metrics();
}

const std::vector<LogicalBatchPhysicalPlan>& NativeLogicalBatchPipeline::physical_plans() const noexcept {
	return impl_->physical_plans;
}

size_t NativeLogicalBatchPipeline::close() noexcept {
	const auto cancelled = impl_->core.close();
	if (!impl_->physical_plans.empty()) {
		impl_->active_shard.reset();
		impl_->logical_state.request_count = 0U;
		impl_->logical_state.next_request = 0U;
		impl_->logical_state.pending_count = 0U;
		impl_->logical_state.cancelled_request_count = cancelled;
		impl_->logical_state.closed = true;
		impl_->logical_state.lifecycle = NativePipelineState::Lifecycle::kClosed;
	}
	return cancelled;
}

} // namespace fastlens::direct_dct
