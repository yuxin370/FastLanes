#include "codecs/consts.cuh"
#include "cuda/cuda_macros.cuh"
#include "cuda/launch/launch.cuh"
#include "cuda/memory/cuda_raii.cuh"
#include "cuda/memory/device_pool.cuh"
#include "cuda/memory/gpu_array.cuh"
#include "engine/materialization/metadata.cuh"
#include "engine/materialization/selected_vector_compactor.hpp"
#include "engine/operators/rowgroup.cuh"
#include "engine/pipeline/rowgroup_prefetch_queue.cuh"
#include "engine/workset/append.cuh"
#include "engine/workset/upload.cuh"
#include "format/compact_descriptor_v3.hpp"
#include "format/reader.cuh"
#include "fls/cfg/cfg.hpp"
#include "fastlens/jpeg_dct_diagnostics.hpp"
#include "jpeg/jpeg_dct_active_output_schedule.hpp"
#include "jpeg/jpeg_dct_cuda_internal.cuh"
#include "jpeg/jpeg_dct_kernel_launch.cuh"
#include "jpeg/jpeg_dct_order.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace fastlens::jpeg {

struct JpegDctDeviceBatch::Impl {
	size_t                                     output_batch_images = 0;
	std::vector<fastlens::memory::CudaEvent>       output_ready_events;
	JpegDctDeviceLayout                        layout = JpegDctDeviceLayout::kImageMajorComponentBlockCoeff;
	int                                        cuda_device = -1;
	std::optional<GPUArray<int16_t>>           coefficients;
	std::optional<GPUArray<int16_t>>           y_coefficients;
	std::optional<GPUArray<int16_t>>           cbcr_coefficients;
	std::optional<GPUArray<float>>             y_accum;
	std::optional<GPUArray<float>>             cbcr_accum;
	size_t                                     coefficient_count      = 0;
	size_t                                     y_coefficient_count    = 0;
	size_t                                     cbcr_coefficient_count = 0;
	size_t                                     coefficients_per_block = 64;
	JpegDctGridOutputDataType                  grid_output_data_type  = JpegDctGridOutputDataType::kInt16;
	JpegDctYcbcrDctGridShape            ycbcr_dct_grid_shape {};
	std::array<size_t, 6>                      projected_shape {};
	std::vector<JpegDctDeviceImageLayout>      image_layouts;
	std::vector<JpegDctDeviceBlockMetadata>    block_metadata;
	std::vector<JpegDctDeviceRowgroupMetadata> rowgroups;
	std::vector<uint8_t>                       selected_coefficients;
	JpegDctDeviceCacheStats                    cache_stats;
	JpegDctDeviceExecutionStats                execution_stats;
	fastlens::memory::CudaEvent                    decode_start_event;
	fastlens::memory::CudaEvent                    decode_done_event;
	fastlens::memory::CudaEvent                    planless_transform_start_event;
	fastlens::memory::CudaEvent                    planless_transform_done_event;
	fastlens::memory::CudaEvent                    fixed_grid_round_start_event;
	fastlens::memory::CudaEvent                    completion_event;
	bool                                       completion_synchronized           = false;
	bool                                       decode_timing_finalized           = false;
	bool                                       planless_transform_timing_finalized = false;
	bool                                       fixed_grid_round_timing_finalized = false;
	std::exception_ptr                         completion_error;
	bool                                       completion_error_observed = false;
	bool                                       completion_error_reported = false;

	void finalize_decode_timing() {
		if (decode_timing_finalized || !decode_start_event || !decode_done_event) {
			return;
		}
		execution_stats.decode_ms +=
		    static_cast<double>(decode_done_event.elapsed_since(decode_start_event));
		decode_timing_finalized = true;
	}

	void finalize_planless_transform_timing() {
		if (planless_transform_timing_finalized || !planless_transform_start_event ||
		    !planless_transform_done_event) {
			return;
		}
		const auto elapsed_ms =
		    static_cast<double>(planless_transform_done_event.elapsed_since(planless_transform_start_event));
		execution_stats.planless_transform_gpu_kernel_ms += elapsed_ms;
		execution_stats.fixed_transform_ms += elapsed_ms;
		planless_transform_timing_finalized = true;
	}

	void finalize_fixed_grid_round_timing() {
		if (fixed_grid_round_timing_finalized || !fixed_grid_round_start_event || !completion_event) {
			return;
		}
		execution_stats.fixed_grid_round_ms +=
		    static_cast<double>(completion_event.elapsed_since(fixed_grid_round_start_event));
		fixed_grid_round_timing_finalized = true;
	}

	bool try_finalize_completion() {
		if (completion_error) {
			completion_error_observed = true;
			std::rethrow_exception(completion_error);
		}
		if (completion_event && !completion_synchronized) {
			const auto status = cudaEventQuery(completion_event.get());
			if (status == cudaErrorNotReady) {
				return false;
			}
			CUDA_SAFE_CALL(status);
			// Readiness was observed without issuing cudaEventSynchronize.
			completion_synchronized = true;
		}
		finalize_decode_timing();
		finalize_planless_transform_timing();
		finalize_fixed_grid_round_timing();
		return true;
	}

	void synchronize_completion() {
		if (completion_error) {
			completion_error_observed = true;
			std::rethrow_exception(completion_error);
		}
		try {
			if (completion_event && !completion_synchronized) {
				completion_event.synchronize();
				completion_synchronized = true;
			}
			finalize_decode_timing();
			finalize_planless_transform_timing();
			finalize_fixed_grid_round_timing();
		} catch (...) {
			completion_error = std::current_exception();
			completion_error_observed = true;
			throw;
		}
	}

	void synchronize_completion_noexcept() noexcept {
		if (completion_error_reported || completion_error_observed) {
			return;
		}
		try {
			synchronize_completion();
		} catch (const std::exception& e) {
			std::fprintf(stderr, "JpegDctDeviceBatch completion wait failed: %s\n", e.what());
			completion_error_reported = true;
		} catch (...) {
			std::fprintf(stderr, "JpegDctDeviceBatch completion wait failed with an unknown exception\n");
			completion_error_reported = true;
		}
	}
};

JpegDctDeviceBatch detail::make_failed_device_batch_for_testing(std::string message) {
	auto impl              = std::make_unique<JpegDctDeviceBatch::Impl>();
	impl->completion_error = std::make_exception_ptr(std::runtime_error(std::move(message)));
	return JpegDctDeviceBatch(std::move(impl));
}

JpegDctDeviceBatch::JpegDctDeviceBatch() noexcept = default;

JpegDctDeviceBatch::JpegDctDeviceBatch(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {
}

JpegDctDeviceBatch::~JpegDctDeviceBatch() {
	if (impl_) {
		impl_->synchronize_completion_noexcept();
	}
}

JpegDctDeviceBatch::JpegDctDeviceBatch(JpegDctDeviceBatch&&) noexcept = default;

JpegDctDeviceBatch& JpegDctDeviceBatch::operator=(JpegDctDeviceBatch&& other) noexcept {
	if (this != &other) {
		if (impl_) {
			impl_->synchronize_completion_noexcept();
		}
		impl_ = std::move(other.impl_);
	}
	return *this;
}

const int16_t* JpegDctDeviceBatch::device_coefficients() const {
	if (impl_) {
		impl_->synchronize_completion();
	}
	return impl_ && impl_->coefficients.has_value() ? const_cast<GPUArray<int16_t>&>(*impl_->coefficients).get()
	                                                : nullptr;
}

const int16_t* JpegDctDeviceBatch::y_coefficients() const {
	if (impl_) {
		impl_->synchronize_completion();
	}
	return impl_ && impl_->y_coefficients.has_value() ? const_cast<GPUArray<int16_t>&>(*impl_->y_coefficients).get()
	                                                  : nullptr;
}

const int16_t* JpegDctDeviceBatch::cbcr_coefficients() const {
	if (impl_) {
		impl_->synchronize_completion();
	}
	return impl_ && impl_->cbcr_coefficients.has_value()
	           ? const_cast<GPUArray<int16_t>&>(*impl_->cbcr_coefficients).get()
	                                                     : nullptr;
}

const int16_t* JpegDctDeviceBatch::device_coefficients_async() const noexcept {
	return impl_ && impl_->coefficients.has_value() ? const_cast<GPUArray<int16_t>&>(*impl_->coefficients).get()
	                                                : nullptr;
}

std::array<float*, 2> JpegDctDeviceBatch::transform_workspace_async() const noexcept {
	return {impl_->y_accum->get(), impl_->cbcr_accum->get()};
}

const int16_t* JpegDctDeviceBatch::y_coefficients_async() const noexcept {
	return impl_ && impl_->y_coefficients.has_value() ? const_cast<GPUArray<int16_t>&>(*impl_->y_coefficients).get()
	                                                  : nullptr;
}

const int16_t* JpegDctDeviceBatch::cbcr_coefficients_async() const noexcept {
	return impl_ && impl_->cbcr_coefficients.has_value()
	           ? const_cast<GPUArray<int16_t>&>(*impl_->cbcr_coefficients).get()
	                                                     : nullptr;
}

const float* JpegDctDeviceBatch::y_float_coefficients() const {
	if (impl_) {
		impl_->synchronize_completion();
	}
	return impl_ && impl_->grid_output_data_type == JpegDctGridOutputDataType::kFloat32 && impl_->y_accum.has_value()
	           ? const_cast<GPUArray<float>&>(*impl_->y_accum).get()
	           : nullptr;
}

const float* JpegDctDeviceBatch::cbcr_float_coefficients() const {
	if (impl_) {
		impl_->synchronize_completion();
	}
	return impl_ && impl_->grid_output_data_type == JpegDctGridOutputDataType::kFloat32 && impl_->cbcr_accum.has_value()
	           ? const_cast<GPUArray<float>&>(*impl_->cbcr_accum).get()
	           : nullptr;
}

const float* JpegDctDeviceBatch::y_float_coefficients_async() const noexcept {
	return impl_ && impl_->grid_output_data_type == JpegDctGridOutputDataType::kFloat32 && impl_->y_accum.has_value()
	           ? const_cast<GPUArray<float>&>(*impl_->y_accum).get()
	           : nullptr;
}

const float* JpegDctDeviceBatch::cbcr_float_coefficients_async() const noexcept {
	return impl_ && impl_->grid_output_data_type == JpegDctGridOutputDataType::kFloat32 && impl_->cbcr_accum.has_value()
	           ? const_cast<GPUArray<float>&>(*impl_->cbcr_accum).get()
	           : nullptr;
}

JpegDctGridOutputDataType JpegDctDeviceBatch::grid_output_data_type() const noexcept {
	return impl_ ? impl_->grid_output_data_type : JpegDctGridOutputDataType::kInt16;
}

void JpegDctDeviceBatch::synchronize() const {
	if (impl_) {
		impl_->synchronize_completion();
	}
}

size_t JpegDctDeviceBatch::coefficient_count() const noexcept {
	return impl_ ? impl_->coefficient_count : 0;
}

size_t JpegDctDeviceBatch::coefficient_bytes() const noexcept {
	return coefficient_count() * sizeof(int16_t);
}

size_t JpegDctDeviceBatch::y_coefficient_count() const noexcept {
	return impl_ ? impl_->y_coefficient_count : 0;
}

size_t JpegDctDeviceBatch::cbcr_coefficient_count() const noexcept {
	return impl_ ? impl_->cbcr_coefficient_count : 0;
}

size_t JpegDctDeviceBatch::coefficients_per_block() const noexcept {
	return impl_ ? impl_->coefficients_per_block : 64;
}

size_t JpegDctDeviceBatch::block_count() const noexcept {
	if (!impl_) {
		return 0;
	}
	if (!impl_->block_metadata.empty() || impl_->image_layouts.empty()) {
		return impl_->block_metadata.size();
	}
	const auto& last = impl_->image_layouts.back();
	return static_cast<size_t>(last.block_offset) + last.block_count;
}

size_t JpegDctDeviceBatch::image_count() const noexcept {
	return impl_ ? impl_->image_layouts.size() : 0;
}

size_t JpegDctDeviceBatch::rowgroup_count() const noexcept {
	return impl_ ? impl_->rowgroups.size() : 0;
}

int JpegDctDeviceBatch::cuda_device() const noexcept {
	return impl_ ? impl_->cuda_device : -1;
}

JpegDctDeviceCacheStats JpegDctDeviceBatch::cache_stats() const noexcept {
	return cache_stats_ref();
}

JpegDctDeviceExecutionStats JpegDctDeviceBatch::execution_stats() const {
	if (impl_) {
		// GPU stage durations are only available once their timing events complete.
		// Keep submission asynchronous and pay this wait only when callers request
		// the complete statistics snapshot.
		impl_->synchronize_completion();
	}
	return execution_stats_ref();
}

bool JpegDctDeviceBatch::try_finalize_execution_stats() const {
	return !impl_ || impl_->try_finalize_completion();
}

const JpegDctDeviceCacheStats& JpegDctDeviceBatch::cache_stats_ref() const noexcept {
	static const JpegDctDeviceCacheStats empty;
	return impl_ ? impl_->cache_stats : empty;
}

const JpegDctDeviceExecutionStats& JpegDctDeviceBatch::execution_stats_ref() const noexcept {
	static const JpegDctDeviceExecutionStats empty;
	return impl_ ? impl_->execution_stats : empty;
}

JpegDctDeviceLayout JpegDctDeviceBatch::layout() const noexcept {
	return impl_ ? impl_->layout : JpegDctDeviceLayout::kImageMajorComponentBlockCoeff;
}

void* JpegDctDeviceBatch::cuda_completion_event() const noexcept {
	return impl_ && impl_->completion_event ? impl_->completion_event.get() : nullptr;
}

void* JpegDctDeviceBatch::cuda_image_completion_event(const size_t image_index) const {
	if (image_index >= image_count())
		throw std::out_of_range("output image index exceeds batch size");
	if (impl_->output_ready_events.empty())
		return cuda_completion_event();
	return impl_->output_ready_events[image_index / impl_->output_batch_images].get();
}

const std::vector<JpegDctDeviceImageLayout>& JpegDctDeviceBatch::image_layouts() const noexcept {
	static const std::vector<JpegDctDeviceImageLayout> empty;
	return impl_ ? impl_->image_layouts : empty;
}

const std::vector<JpegDctDeviceBlockMetadata>& JpegDctDeviceBatch::block_metadata() const noexcept {
	static const std::vector<JpegDctDeviceBlockMetadata> empty;
	return impl_ ? impl_->block_metadata : empty;
}

const std::vector<JpegDctDeviceRowgroupMetadata>& JpegDctDeviceBatch::rowgroups() const noexcept {
	static const std::vector<JpegDctDeviceRowgroupMetadata> empty;
	return impl_ ? impl_->rowgroups : empty;
}

const std::vector<uint8_t>& JpegDctDeviceBatch::selected_coefficients() const noexcept {
	static const std::vector<uint8_t> empty;
	return impl_ ? impl_->selected_coefficients : empty;
}

std::array<size_t, 6> JpegDctDeviceBatch::projected_shape() const noexcept {
	return impl_ ? impl_->projected_shape : std::array<size_t, 6> {};
}

JpegDctYcbcrDctGridShape JpegDctDeviceBatch::ycbcr_dct_grid_shape() const noexcept {
	return impl_ ? impl_->ycbcr_dct_grid_shape : JpegDctYcbcrDctGridShape {};
}

} // namespace fastlens::jpeg

namespace fastlens::jpeg::detail {

struct JpegDctStagedRowgroupRead {
	fastlens::format::Rowgroup          rowgroup;
	fastlens::format::ZeroCopyReadTiming io_timing;
	std::shared_ptr<fastlens::format::FlsReader> reader;
	std::atomic<bool>                consumed {false};
};

class JpegDctHostIoWorkerPool {
public:
	JpegDctHostIoWorkerPool() = default;
	JpegDctHostIoWorkerPool(const JpegDctHostIoWorkerPool&)            = delete;
	JpegDctHostIoWorkerPool& operator=(const JpegDctHostIoWorkerPool&) = delete;

	~JpegDctHostIoWorkerPool() {
		{
			std::lock_guard lock(mutex_);
			stopping_ = true;
		}
		work_ready_.notify_all();
		for (auto& worker : workers_) {
			if (worker.joinable()) {
				worker.join();
			}
		}
	}

	template <typename Function>
	auto submit(Function body) {
		using Result = std::invoke_result_t<Function>;
		auto task    = std::make_shared<std::packaged_task<Result()>>(std::move(body));
		auto future  = task->get_future();
		ensure_worker_count(1U);
		{
			std::lock_guard lock(mutex_);
			jobs_.emplace_back([task] { (*task)(); });
		}
		work_ready_.notify_one();
		return future;
	}

	void run(const size_t worker_count, std::function<void()> worker_body) {
		if (worker_count == 0U) {
			return;
		}
		ensure_worker_count(worker_count);

		struct Completion {
			std::mutex              mutex;
			std::condition_variable ready;
			size_t                  pending = 0U;
			std::exception_ptr      error;
		};
		auto completion = std::make_shared<Completion>();
		std::exception_ptr submit_error;
		{
			std::lock_guard lock(mutex_);
			try {
				for (size_t worker = 0; worker < worker_count; ++worker) {
					jobs_.emplace_back([completion, worker_body]() mutable {
						try {
							worker_body();
						} catch (...) {
							std::lock_guard completion_lock(completion->mutex);
							if (!completion->error) {
								completion->error = std::current_exception();
							}
						}
						{
							std::lock_guard completion_lock(completion->mutex);
							--completion->pending;
						}
						completion->ready.notify_one();
					});
					++completion->pending;
				}
			} catch (...) { submit_error = std::current_exception(); }
		}
		work_ready_.notify_all();
		{
			std::unique_lock completion_lock(completion->mutex);
			completion->ready.wait(completion_lock, [&] { return completion->pending == 0U; });
		}
		if (submit_error) {
			std::rethrow_exception(submit_error);
		}
		if (completion->error) {
			std::rethrow_exception(completion->error);
		}
	}

private:
	void ensure_worker_count(const size_t count) {
		std::lock_guard lock(mutex_);
		while (workers_.size() < count) {
			workers_.emplace_back([this] { worker_loop(); });
		}
	}

	void worker_loop() noexcept {
		for (;;) {
			std::function<void()> job;
			{
				std::unique_lock lock(mutex_);
				work_ready_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
				if (stopping_ && jobs_.empty()) {
					return;
				}
				job = std::move(jobs_.front());
				jobs_.pop_front();
			}
			try {
				job();
			} catch (...) {
				// Every submitted job records its exception in its completion.
				// Keep the persistent worker alive if that wrapper ever regresses.
			}
		}
	}

	std::mutex                       mutex_;
	std::condition_variable          work_ready_;
	std::deque<std::function<void()>> jobs_;
	std::vector<std::thread>          workers_;
	bool                              stopping_ = false;
};

struct JpegDctHostIoContext {
	using LookupClock = std::chrono::steady_clock;
	static double lookup_elapsed_ms(const LookupClock::time_point begin, const LookupClock::time_point end) {
		return std::chrono::duration<double, std::milli>(end - begin).count();
	}
	struct ReaderLookupTelemetry {
		double lookup_ms                  = 0.0;
		double descriptor_open_ms         = 0.0;
		double schema_plan_build_ms       = 0.0;
		double static_metadata_wait_ms    = 0.0;
		size_t active_hit_count           = 0U;
		size_t active_miss_count          = 0U;
		size_t active_eviction_count      = 0U;
		size_t static_metadata_hit_count  = 0U;
		size_t static_metadata_miss_count = 0U;
		size_t descriptor_map_count       = 0U;
		size_t static_metadata_wait_count = 0U;
	};
	struct CacheSnapshot {
		size_t active_reader_count        = 0U;
		size_t active_reader_peak_count   = 0U;
		size_t static_metadata_count      = 0U;
		size_t static_metadata_peak_count = 0U;
		size_t static_metadata_bytes      = 0U;
		size_t static_metadata_peak_bytes = 0U;
	};
	struct StaticPrewarmResult {
		bool   performed                           = false;
		double wall_ms                             = 0.0;
		size_t shards                              = 0U;
		size_t workers                             = 0U;
		bool   compact_pool_prewarm_performed       = false;
		bool   compact_pool_capacity_contract_complete = false;
		size_t compact_pool_capacity_contract_images   = 0U;
		size_t compact_pool_capacity_contract_groups   = 0U;
		size_t compact_pool_capacity_contract_batches  = 0U;
		size_t compact_pool_capacity_contract_bytes    = 0U;
	};
	struct CachedReader {
		std::shared_ptr<fastlens::format::FlsReader> reader;
		std::list<std::string>::iterator         lru_position;
	};
	struct StaticMetadataSlot {
		std::condition_variable                                      ready;
		std::shared_ptr<const fastlens::format::FlsReaderStaticMetadata> metadata;
		std::exception_ptr                                           error;
		bool                                                         loading = true;
	};
	struct SparsePlanKey {
		std::string           path;
		const fastlens::format::FlsReader* reader_identity = nullptr;
		size_t                rowgroup_index = 0U;
		bool                  packed_device_scatter = false;
		bool                  envelope_policy = false;
		std::vector<uint32_t> physical_vectors;

		bool operator==(const SparsePlanKey& other) const noexcept {
			return reader_identity == other.reader_identity && rowgroup_index == other.rowgroup_index &&
			       packed_device_scatter == other.packed_device_scatter && envelope_policy == other.envelope_policy &&
			       path == other.path && physical_vectors == other.physical_vectors;
		}
	};
	struct SparsePlanKeyHash {
		size_t operator()(const SparsePlanKey& key) const noexcept {
			size_t hash = std::hash<std::string> {}(key.path);
			const auto combine = [&hash](const size_t value) {
				hash ^= value + size_t {0x9e3779b9U} + (hash << 6U) + (hash >> 2U);
			};
			combine(std::hash<const fastlens::format::FlsReader*> {}(key.reader_identity));
			combine(std::hash<size_t> {}(key.rowgroup_index));
			combine(std::hash<bool> {}(key.packed_device_scatter));
			combine(std::hash<bool> {}(key.envelope_policy));
			for (const auto vector : key.physical_vectors) {
				combine(std::hash<uint32_t> {}(vector));
			}
			return hash;
		}
	};
	struct CachedSparsePlan {
		std::shared_ptr<const fastlens::format::SparseVectorReadPlan> plan;
		std::shared_ptr<fastlens::format::FlsReader>    reader;
		std::list<SparsePlanKey>::iterator          lru_position;
	};
	std::shared_ptr<fastlens::format::FlsReader> reader(
	    const std::filesystem::path& path,
	    const bool enable_sparse_vector_reads = true,
	    ReaderLookupTelemetry* telemetry = nullptr) {
		const auto lookup_begin = LookupClock::now();
		const auto key =
		    path.lexically_normal().string() + (enable_sparse_vector_reads ? "#sparse-vector" : "#rowgroup-only");
		std::shared_ptr<const fastlens::format::FlsReaderStaticMetadata> static_metadata;
		std::shared_ptr<StaticMetadataSlot> metadata_slot;
		bool load_static_metadata = false;
		{
			std::unique_lock<std::mutex> lock(mutex);
			const auto found = readers.find(key);
			if (found != readers.end()) {
				lru.splice(lru.begin(), lru, found->second.lru_position);
				if (telemetry != nullptr) {
					telemetry->active_hit_count = 1U;
					telemetry->lookup_ms = lookup_elapsed_ms(lookup_begin, LookupClock::now());
				}
				return found->second.reader;
			}
			if (telemetry != nullptr) {
				telemetry->active_miss_count = 1U;
			}
			const auto [metadata, inserted] = static_metadata_cache.emplace(key, nullptr);
			if (inserted) {
				metadata_slot    = std::make_shared<StaticMetadataSlot>();
				metadata->second = metadata_slot;
				load_static_metadata = true;
				if (telemetry != nullptr) {
					telemetry->static_metadata_miss_count = 1U;
				}
			} else {
				metadata_slot = metadata->second;
				if (telemetry != nullptr) {
					telemetry->static_metadata_hit_count = 1U;
				}
				if (metadata_slot->loading) {
					const auto wait_begin = LookupClock::now();
					if (telemetry != nullptr) {
						telemetry->static_metadata_wait_count = 1U;
					}
					metadata_slot->ready.wait(lock, [&] { return !metadata_slot->loading; });
					if (telemetry != nullptr) {
						telemetry->static_metadata_wait_ms = lookup_elapsed_ms(wait_begin, LookupClock::now());
					}
				}
				if (metadata_slot->error) {
					std::rethrow_exception(metadata_slot->error);
				}
				static_metadata = metadata_slot->metadata;
			}
		}

		fastlens::format::FlsReaderOptions reader_options;
		reader_options.open_vector_source = fastlens::format::open_compact_vector_source;
		reader_options.load_column_names = false;
		reader_options.enable_sparse_vector_reads = enable_sparse_vector_reads;
		reader_options.build_shared_zero_copy_schema_plan = enable_sparse_vector_reads;
		const auto descriptor_begin = LookupClock::now();
		std::shared_ptr<fastlens::format::FlsReader> opened;
		try {
			opened = load_static_metadata
			             ? std::make_shared<fastlens::format::FlsReader>(path, reader_options)
			             : std::make_shared<fastlens::format::FlsReader>(path, reader_options, static_metadata);
		} catch (...) {
			if (load_static_metadata) {
				std::lock_guard<std::mutex> lock(mutex);
				metadata_slot->error   = std::current_exception();
				metadata_slot->loading = false;
				metadata_slot->ready.notify_all();
			}
			throw;
		}
		const auto descriptor_end = LookupClock::now();
		if (telemetry != nullptr && load_static_metadata) {
			telemetry->descriptor_open_ms = lookup_elapsed_ms(descriptor_begin, descriptor_end);
			telemetry->schema_plan_build_ms =
			    opened->sparse_initialization_stats().zero_copy_schema_plan_build_ms;
			telemetry->descriptor_map_count = opened->vector_source() ? 1U : 0U;
		}
		std::lock_guard<std::mutex> lock(mutex);
		if (load_static_metadata) {
			auto retained           = opened->share_static_metadata();
			metadata_slot->metadata = retained;
			metadata_slot->loading  = false;
			// Cross-eviction retention is intentionally a Compact-v3 training
			// optimization.  A source descriptor may be much larger and keeps its
			// historical active-reader lifetime; concurrent first-open waiters may
			// still share this slot until they have rebound their readers.
			if (opened->vector_source()) {
				static_metadata_bytes += retained == nullptr ? 0U : retained->retained_bytes();
				static_metadata_peak_bytes = std::max(static_metadata_peak_bytes, static_metadata_bytes);
				static_metadata_peak_count = std::max(static_metadata_peak_count, static_metadata_cache.size());
			} else {
				static_metadata_cache.erase(key);
			}
			metadata_slot->ready.notify_all();
		}
		if (const auto concurrent = readers.find(key); concurrent != readers.end()) {
			lru.splice(lru.begin(), lru, concurrent->second.lru_position);
			if (telemetry != nullptr) {
				telemetry->lookup_ms = lookup_elapsed_ms(lookup_begin, LookupClock::now());
			}
			return concurrent->second.reader;
		}
		while (readers.size() >= kCapacity && !lru.empty()) {
			readers.erase(lru.back());
			lru.pop_back();
			if (telemetry != nullptr) {
				++telemetry->active_eviction_count;
			}
		}
		if (opened->vector_source()) {
			size_t compact_count = std::count_if(
			    readers.begin(), readers.end(), [](const auto& entry) { return entry.second.reader->vector_source(); });
			while (compact_count >= kCompactCapacity) {
				bool evicted = false;
				auto victim  = lru.end();
				while (victim != lru.begin()) {
					--victim;
					const auto found = readers.find(*victim);
					if (found != readers.end() && found->second.reader->vector_source()) {
						readers.erase(found);
						lru.erase(victim);
						--compact_count;
						evicted = true;
						break;
					}
				}
				if (!evicted) {
					throw std::runtime_error("JPEG DCT compact reader LRU accounting is inconsistent");
				}
			}
		}
		lru.push_front(key);
		readers.emplace(key, CachedReader {opened, lru.begin()});
		active_reader_peak_count = std::max(active_reader_peak_count, readers.size());
		if (telemetry != nullptr) {
			telemetry->lookup_ms = lookup_elapsed_ms(lookup_begin, LookupClock::now());
		}
		return opened;
	}

	CacheSnapshot cache_snapshot() {
		std::lock_guard<std::mutex> lock(mutex);
		return {readers.size(),
		        active_reader_peak_count,
		        static_metadata_cache.size(),
		        static_metadata_peak_count,
		        static_metadata_bytes,
		        static_metadata_peak_bytes};
	}

	StaticPrewarmResult prewarm_static_metadata(const std::vector<std::filesystem::path>& paths,
	                                           const size_t requested_workers,
	                                           const size_t batch_image_count) {
		{
			std::unique_lock<std::mutex> lock(static_prewarm_mutex);
			if (static_prewarm_complete) {
				if (static_prewarm_error) {
					std::rethrow_exception(static_prewarm_error);
				}
				return {false,
				        static_prewarm_wall_ms,
				        static_prewarm_shards,
				        static_prewarm_workers,
				        false,
				        compact_batch_pool_capacity_contract_complete &&
				            batch_image_count <= compact_batch_pool_capacity_contract_images,
				        compact_batch_pool_capacity_contract_images,
				        compact_batch_pool_capacity_contract_groups,
				        compact_batch_pool_capacity_contract_batches,
				        compact_batch_pool_capacity_contract_bytes};
			}
			if (static_prewarm_in_progress) {
				static_prewarm_ready.wait(lock, [&] { return static_prewarm_complete; });
				if (static_prewarm_error) {
					std::rethrow_exception(static_prewarm_error);
				}
				return {false,
				        static_prewarm_wall_ms,
				        static_prewarm_shards,
				        static_prewarm_workers,
				        false,
				        compact_batch_pool_capacity_contract_complete &&
				            batch_image_count <= compact_batch_pool_capacity_contract_images,
				        compact_batch_pool_capacity_contract_images,
				        compact_batch_pool_capacity_contract_groups,
				        compact_batch_pool_capacity_contract_batches,
				        compact_batch_pool_capacity_contract_bytes};
			}
			static_prewarm_in_progress = true;
		}

		const auto begin = LookupClock::now();
		const size_t workers = paths.empty()
		                           ? 0U
		                           : std::min(paths.size(), std::max<size_t>(1U, requested_workers));
		std::mutex          image_sizes_mutex;
		std::vector<size_t> largest_image_backing_bytes;
		largest_image_backing_bytes.reserve(batch_image_count);
		try {
			std::atomic<size_t> next {0U};
			worker_pool.run(workers, [&] {
				for (;;) {
					const auto index = next.fetch_add(1U, std::memory_order_relaxed);
					if (index >= paths.size()) {
						return;
					}
					auto opened = reader(paths[index], /*enable_sparse_vector_reads=*/false);
					if (opened->vector_source() && batch_image_count != 0U) {
						const auto& descriptor =
						    dynamic_cast<const fastlens::format::CompactDescriptorV3&>(*opened->vector_source());
						auto local = descriptor.largest_image_backing_bytes(batch_image_count);
						std::lock_guard<std::mutex> lock(image_sizes_mutex);
						largest_image_backing_bytes.insert(
						    largest_image_backing_bytes.end(), local.begin(), local.end());
						std::sort(largest_image_backing_bytes.begin(),
						          largest_image_backing_bytes.end(),
						          std::greater<size_t> {});
						if (largest_image_backing_bytes.size() > batch_image_count) {
							largest_image_backing_bytes.resize(batch_image_count);
						}
					}
				}
			});

			if (!largest_image_backing_bytes.empty()) {
				size_t batch_backing_upper_bound = 0U;
				for (const size_t bytes : largest_image_backing_bytes) {
					if (bytes > std::numeric_limits<size_t>::max() - batch_backing_upper_bound) {
						throw std::overflow_error("compact batch pinned capacity contract overflow");
					}
					batch_backing_upper_bound += bytes;
				}
				const size_t group_count = std::min(batch_image_count, kCompactBatchPinnedPoolGroupsPerBatch);
				std::vector<size_t> capacities;
				capacities.reserve(group_count * kCompactBatchPinnedPoolConcurrentContracts);
				for (size_t batch = 0U; batch < kCompactBatchPinnedPoolConcurrentContracts; ++batch) {
					for (size_t rank = 1U; rank <= group_count; ++rank) {
						// For sorted group demands d[rank], rank*d[rank] cannot
						// exceed the dataset-derived whole-batch byte bound.
						capacities.push_back(
						    batch_backing_upper_bound / rank + (batch_backing_upper_bound % rank != 0U));
					}
				}
				std::lock_guard<std::mutex> lock(compact_batch_pool_prewarm_mutex);
				compact_batch_pool_capacity_contract_profile = std::move(capacities);
				compact_batch_pool_capacity_contract_profile_complete =
				    batch_image_count <= kCompactBatchPinnedPoolGroupsPerBatch &&
				    compact_batch_pool_capacity_contract_profile.size() == kCompactBatchPinnedPoolSlots;
				compact_batch_pool_capacity_contract_images     = batch_image_count;
				compact_batch_pool_capacity_contract_groups     = group_count;
				compact_batch_pool_capacity_contract_batches    =
				    kCompactBatchPinnedPoolConcurrentContracts;
				// The static scan only derives the capacity profile.  CUDA-backed
				// storage is installed by the first StageBatchIo call so prepare-only
				// audits remain device-free; that install records the requested bytes.
				compact_batch_pool_capacity_contract_bytes      = 0U;
			}
		} catch (...) {
			std::lock_guard<std::mutex> lock(static_prewarm_mutex);
			static_prewarm_error       = std::current_exception();
			static_prewarm_complete    = true;
			static_prewarm_in_progress = false;
			static_prewarm_ready.notify_all();
			throw;
		}
		const double wall_ms = lookup_elapsed_ms(begin, LookupClock::now());
		{
			std::lock_guard<std::mutex> lock(static_prewarm_mutex);
			static_prewarm_wall_ms     = wall_ms;
			static_prewarm_shards      = paths.size();
			static_prewarm_workers     = workers;
			static_prewarm_complete    = true;
			static_prewarm_in_progress = false;
			static_prewarm_ready.notify_all();
		}
		return {true,
		        wall_ms,
		        paths.size(),
		        workers,
		        compact_batch_pool_prewarmed,
		        compact_batch_pool_capacity_contract_complete,
		        compact_batch_pool_capacity_contract_images,
		        compact_batch_pool_capacity_contract_groups,
		        compact_batch_pool_capacity_contract_batches,
		        compact_batch_pool_capacity_contract_bytes};
	}

	std::shared_ptr<const fastlens::format::SparseVectorReadPlan>
	sparse_plan(const std::filesystem::path&                    path,
	    const std::shared_ptr<fastlens::format::FlsReader>& reader,
	    const size_t rowgroup_index,
	    std::vector<uint32_t> physical_vectors,
	    const bool packed_device_scatter) {
		const char* const policy = std::getenv("FASTLENS_VECTOR_BUNDLE_READ_POLICY");
		SparsePlanKey key {path.lexically_normal().string(),
		                   reader.get(),
		                   rowgroup_index,
		                   packed_device_scatter,
                           !packed_device_scatter && policy != nullptr && std::strcmp(policy, "envelope") == 0,
		                   std::move(physical_vectors)};
		{
			std::lock_guard<std::mutex> lock(mutex);
			if (const auto found = sparse_plans.find(key); found != sparse_plans.end()) {
				sparse_plan_lru.splice(sparse_plan_lru.begin(), sparse_plan_lru, found->second.lru_position);
				return found->second.plan;
			}
		}

		auto compiled = std::make_shared<const fastlens::format::SparseVectorReadPlan>(
		    reader->compile_sparse_vector_read_plan(rowgroup_index, key.physical_vectors, packed_device_scatter));
		std::lock_guard<std::mutex> lock(mutex);
		if (const auto concurrent = sparse_plans.find(key); concurrent != sparse_plans.end()) {
			sparse_plan_lru.splice(sparse_plan_lru.begin(), sparse_plan_lru, concurrent->second.lru_position);
			return concurrent->second.plan;
		}
		while (sparse_plans.size() >= kSparsePlanCapacity && !sparse_plan_lru.empty()) {
			sparse_plans.erase(sparse_plan_lru.back());
			sparse_plan_lru.pop_back();
		}
		sparse_plan_lru.push_front(std::move(key));
		auto [inserted, unused] =
		    sparse_plans.emplace(sparse_plan_lru.front(), CachedSparsePlan {compiled, reader, sparse_plan_lru.begin()});
		(void)unused;
		return inserted->second.plan;
	}

	static constexpr size_t kCapacity = 256U;
	// Compact-v3 reader construction parses/maps a shard descriptor and is far
	// too expensive to churn. Random image batches can touch dozens of shards
	// (the 50K validation set has 37), so an eight-entry compact-only sub-cap
	// caused every PrepareBatch to reopen nearly the whole working set. Keep the
	// existing total LRU bound, but do not impose a smaller bound on compact
	// readers.
	static constexpr size_t kCompactCapacity = kCapacity;
	// A batch contains at most one physical compact group per touched shard;
	// the usual batch=64 workload therefore needs at most 64 simultaneous
	// leases. Keep additional slots for bounded lookahead batches. Slots are
	// allocation-lazy, so the larger ownership table does not pin memory by
	// itself. A single batch beyond this bound uses the reader's pageable
	// fallback for excess groups rather than waiting on leases it owns itself.
	static constexpr size_t kCompactBatchPinnedPoolSlots = 256U;
	static constexpr size_t kCompactBatchPinnedPoolGroupsPerBatch = 64U;
	static constexpr size_t kCompactBatchPinnedPoolConcurrentContracts =
	    kCompactBatchPinnedPoolSlots / kCompactBatchPinnedPoolGroupsPerBatch;
	static constexpr size_t kSparsePlanCapacity = 65536U;
	std::mutex mutex;
	std::list<std::string> lru;
	std::unordered_map<std::string, CachedReader> readers;
	std::unordered_map<std::string, std::shared_ptr<StaticMetadataSlot>> static_metadata_cache;
	size_t active_reader_peak_count   = 0U;
	size_t static_metadata_peak_count = 0U;
	size_t static_metadata_bytes      = 0U;
	size_t static_metadata_peak_bytes = 0U;
	std::list<SparsePlanKey> sparse_plan_lru;
	std::unordered_map<SparsePlanKey, CachedSparsePlan, SparsePlanKeyHash> sparse_plans;
	std::shared_ptr<fastlens::runtime::PinnedRowgroupBufferPool> compact_batch_pinned_pool =
	    fastlens::runtime::PinnedRowgroupBufferPool::create(kCompactBatchPinnedPoolSlots);
	std::atomic<size_t> compact_batch_pinned_high_water_bytes {0U};
	std::mutex              static_prewarm_mutex;
	std::condition_variable static_prewarm_ready;
	bool                    static_prewarm_in_progress = false;
	bool                    static_prewarm_complete    = false;
	std::exception_ptr      static_prewarm_error;
	double                  static_prewarm_wall_ms = 0.0;
	size_t                  static_prewarm_shards  = 0U;
	size_t                  static_prewarm_workers = 0U;
	std::mutex          compact_batch_pool_prewarm_mutex;
	bool                compact_batch_pool_prewarmed       = false;
	size_t              compact_batch_pool_prewarmed_slots = 0U;
	size_t              compact_batch_pool_prewarmed_bytes = 0U;
	size_t              compact_batch_pool_largest_class   = 0U;
	bool                compact_batch_pool_capacity_contract_complete = false;
	bool                compact_batch_pool_capacity_contract_profile_complete = false;
	std::vector<size_t> compact_batch_pool_capacity_contract_profile;
	size_t              compact_batch_pool_capacity_contract_images  = 0U;
	size_t              compact_batch_pool_capacity_contract_groups  = 0U;
	size_t              compact_batch_pool_capacity_contract_batches = 0U;
	size_t              compact_batch_pool_capacity_contract_bytes   = 0U;
	// Declared last so workers stop before reader/plan caches are destroyed.
	JpegDctHostIoWorkerPool worker_pool;
};

using Clock                                       = std::chrono::steady_clock;
// A 64-image batch can expose slightly more than 2K quant-table entries even
// when the first few random warmup batches do not.  Starting at 4K keeps the
// reusable scratch family inside one capacity bucket across the acceptance
// sample order and costs only a small, bounded amount of persistent memory.
constexpr size_t kMinJpegDctScratchBufferCapacity = 4096;

double elapsed_ms(const Clock::time_point start, const Clock::time_point end) {
	return std::chrono::duration<double, std::milli>(end - start).count();
}

size_t resolve_physical_coefficient_column(const fastlens::execution::Rowgroup& rowgroup, const size_t logical_coeff_idx) {
	if (logical_coeff_idx >= kJpegDctCoefficientCount || logical_coeff_idx >= rowgroup.columns.size()) {
		throw std::out_of_range("JPEG DCT selected coefficient is outside the rowgroup column range");
	}

	std::array<bool, kJpegDctCoefficientCount> visited {};
	size_t                                     current = logical_coeff_idx;
	for (;;) {
		if (current >= kJpegDctCoefficientCount || current >= rowgroup.columns.size()) {
			throw std::out_of_range("JPEG DCT coefficient alias target is outside the rowgroup column range");
		}
		if (visited[current]) {
			throw std::runtime_error("JPEG DCT coefficient alias cycle detected");
		}
		visited[current] = true;
		const auto& column = rowgroup.columns[current];
		if (column.alias_of.has_value()) {
			current = *column.alias_of;
			continue;
		}
		if (column.skip_decompress) {
			throw std::runtime_error("JPEG DCT coefficient is marked skip_decompress without an alias source");
		}
		return current;
	}
}

JpegDctDeviceResolvedProjection
resolve_projection_physical_columns(const fastlens::execution::Rowgroup&               rowgroup,
                                    const std::vector<JpegDctDeviceProjectionItem>& projection_items) {
	JpegDctDeviceResolvedProjection resolved;
	resolved.items.reserve(projection_items.size());
	std::array<bool, kJpegDctCoefficientCount> active {};
	for (auto item : projection_items) {
		const auto physical = resolve_physical_coefficient_column(rowgroup, item.logical_coefficient_id);
		item.physical_coefficient_column_id = static_cast<uint8_t>(physical);
		active[physical]                    = true;
		resolved.items.push_back(item);
	}
	for (size_t coeff_idx = 0; coeff_idx < active.size(); ++coeff_idx) {
		if (active[coeff_idx]) {
			resolved.active_physical_coefficients.push_back(static_cast<uint8_t>(coeff_idx));
		}
	}
	return resolved;
}

 struct BoundCoeffColumns {
	std::array<const int8_t*, 64>     columns_i8 {};
	std::array<const int16_t*, 64>    columns_i16 {};
	std::array<DeviceCoeffSource, 64> column_sources {};
};

   struct DecodedRowgroupWork {
	uint32_t                                                 shard_id       = 0;
	uint32_t                                                 rowgroup_index = 0;
	fastlens::execution::Rowgroup                                rowgroup {};
	std::vector<uint32_t>                                    owned_selected_vectors;
	const std::vector<uint32_t>*                             selected_vectors = nullptr;
	std::vector<uint32_t>                                    owned_decode_vectors;
	const std::vector<uint32_t>*                             decode_vectors = nullptr;
	std::vector<JpegDctDeviceGatherItem>                     owned_gather_items;
	const std::vector<JpegDctDeviceGatherItem>*              gather_items = nullptr;
	std::vector<JpegDctDeviceProjectionItem>                 owned_projection_items;
	const std::vector<JpegDctDeviceProjectionItem>*          projection_items = nullptr;
	std::vector<JpegDctDeviceFixedTransformItem>             owned_fixed_transform_items;
	const std::vector<JpegDctDeviceFixedTransformItem>*      fixed_transform_items = nullptr;
	const std::vector<JpegDctDevicePlanlessImageDescriptor>* planless_images       = nullptr;
	std::shared_ptr<const JpegDctDeviceBlockMajorPlanlessPlan> block_major_planless;
	std::vector<uint8_t>                                     active_physical_coefficients;
	size_t                                                   expr_index_base         = 0;
	size_t                                                   logical_rowgroup_n_vecs = 0;
	uint32_t                                                 decode_unpack_n_vectors = kJpegDctDeviceUnpackNVectors;
	bool                                                     decodes_full_rowgroup   = false;
	bool                                                     owns_rowgroup           = false;
	JpegDctDeviceDecodedRowgroupCacheKey                     cache_key {};
	std::unique_ptr<JpegDctDeviceDecodedRowgroupCacheEntry>  cache_entry;

	DecodedRowgroupWork()                                      = default;
	DecodedRowgroupWork(const DecodedRowgroupWork&)            = delete;
	DecodedRowgroupWork& operator=(const DecodedRowgroupWork&) = delete;

	DecodedRowgroupWork(DecodedRowgroupWork&& other) noexcept
	    : shard_id(other.shard_id)
	    , rowgroup_index(other.rowgroup_index)
	    , rowgroup(std::move(other.rowgroup))
	    , owned_selected_vectors(std::move(other.owned_selected_vectors))
	    , selected_vectors(other.selected_vectors == &other.owned_selected_vectors ? &owned_selected_vectors
	                                                                               : other.selected_vectors)
	    , owned_decode_vectors(std::move(other.owned_decode_vectors))
	    , decode_vectors(other.decode_vectors == &other.owned_decode_vectors ? &owned_decode_vectors
	                                                                         : other.decode_vectors)
	    , owned_gather_items(std::move(other.owned_gather_items))
	    , gather_items(other.gather_items == &other.owned_gather_items ? &owned_gather_items : other.gather_items)
	    , owned_projection_items(std::move(other.owned_projection_items))
	    , projection_items(other.projection_items == &other.owned_projection_items ? &owned_projection_items
	                                                                               : other.projection_items)
	    , owned_fixed_transform_items(std::move(other.owned_fixed_transform_items))
	    , fixed_transform_items(other.fixed_transform_items == &other.owned_fixed_transform_items
	                                ? &owned_fixed_transform_items
	                                : other.fixed_transform_items)
	    , planless_images(other.planless_images)
	    , block_major_planless(std::move(other.block_major_planless))
	    , active_physical_coefficients(std::move(other.active_physical_coefficients))
	    , expr_index_base(other.expr_index_base)
	    , logical_rowgroup_n_vecs(other.logical_rowgroup_n_vecs)
	    , decode_unpack_n_vectors(other.decode_unpack_n_vectors)
	    , decodes_full_rowgroup(other.decodes_full_rowgroup)
	    , owns_rowgroup(std::exchange(other.owns_rowgroup, false))
	    , cache_key(other.cache_key)
	    , cache_entry(std::move(other.cache_entry)) {
	}

	DecodedRowgroupWork& operator=(DecodedRowgroupWork&& other) noexcept = delete;

	~DecodedRowgroupWork() {
		reset();
	}

	void reset() {
		if (owns_rowgroup) {
			fastlens::execution::free_rowgroup(rowgroup);
			owns_rowgroup = false;
		}
	}
};

template <typename T>
struct JpegDctDeviceScratchBuffer {
	T*     data                    = nullptr;
	size_t capacity                = 0;
	T*     pinned_staging          = nullptr;
	size_t pinned_staging_capacity = 0;

	JpegDctDeviceScratchBuffer()                                             = default;
	JpegDctDeviceScratchBuffer(const JpegDctDeviceScratchBuffer&)            = delete;
	JpegDctDeviceScratchBuffer& operator=(const JpegDctDeviceScratchBuffer&) = delete;

	~JpegDctDeviceScratchBuffer() {
		release();
	}

	void release() noexcept {
		try {
			if (data != nullptr) {
				auto* const released = std::exchange(data, nullptr);
				capacity = 0;
				fastlens::memory::device_free(released);
			}
		} catch (const std::exception& e) {
			std::fprintf(stderr, "JpegDctDeviceScratchBuffer destructor: %s\n", e.what());
		}
		try {
			if (pinned_staging != nullptr) {
				auto* const released      = std::exchange(pinned_staging, nullptr);
				pinned_staging_capacity   = 0;
				fastlens::memory::DevicePool::instance().release_pinned(released);
			}
		} catch (const std::exception& e) {
			std::fprintf(stderr, "JpegDctDeviceScratchBuffer pinned destructor: %s\n", e.what());
		}
	}

	static size_t growth_capacity(const size_t count) {
		size_t next = kMinJpegDctScratchBufferCapacity;
		while (next < count) {
			if (next > std::numeric_limits<size_t>::max() / 2U) {
				return count;
			}
			next *= 2U;
		}
		return next;
	}

	[[nodiscard]] bool needs_reallocation(const size_t count) const noexcept {
		return count > capacity;
	}

	void ensure_capacity(const size_t count, cudaStream_t stream, JpegDctDeviceExecutionStats& stats) {
		if (count > capacity) {
			if (data != nullptr) {
				auto* const released = std::exchange(data, nullptr);
				capacity = 0;
				fastlens::memory::device_free(released);
			}
			const size_t alloc_count = growth_capacity(count);
			if (alloc_count > std::numeric_limits<size_t>::max() / sizeof(T)) {
				throw std::overflow_error("JPEG DCT scratch buffer allocation size overflow");
			}
			data     = stream != nullptr
			               ? reinterpret_cast<T*>(fastlens::memory::device_malloc_on_stream(alloc_count * sizeof(T), stream))
			               : reinterpret_cast<T*>(fastlens::memory::device_malloc(alloc_count * sizeof(T)));
			capacity = alloc_count;
			++stats.scratch_allocation_count;
		}
	}

	void upload(const T* host, const size_t count, cudaStream_t stream, JpegDctDeviceExecutionStats& stats) {
		if (count == 0) {
			return;
		}
		ensure_capacity(count, stream, stats);
		fastlens::memory::device_memcpy_h2d_async(data, host, count * sizeof(T), stream);
		++stats.scratch_upload_count;
	}

	void upload_with_persistent_pinned_staging(const T* host,
	                                           const size_t count,
	                                           cudaStream_t stream,
	                                           JpegDctDeviceExecutionStats& stats,
	                                           const size_t capacity_hint = 0U) {
		if (count == 0U && capacity_hint == 0U) {
			return;
		}
		if (count != 0U && host == nullptr) {
			throw std::invalid_argument("JPEG DCT persistent scratch upload source is null");
		}
		const size_t required_capacity = std::max(count, capacity_hint);
		ensure_capacity(required_capacity, stream, stats);
		if (required_capacity > pinned_staging_capacity) {
			if (pinned_staging != nullptr) {
				auto* const released    = std::exchange(pinned_staging, nullptr);
				pinned_staging_capacity = 0;
				fastlens::memory::DevicePool::instance().release_pinned(released);
			}
			const size_t alloc_count = growth_capacity(required_capacity);
			if (alloc_count > std::numeric_limits<size_t>::max() / sizeof(T)) {
				throw std::overflow_error("JPEG DCT pinned scratch buffer allocation size overflow");
			}
			pinned_staging = reinterpret_cast<T*>(
			    fastlens::memory::DevicePool::instance().alloc_pinned(alloc_count * sizeof(T)));
			if (pinned_staging == nullptr) {
				throw std::runtime_error("JPEG DCT persistent pinned scratch allocation returned null");
			}
			pinned_staging_capacity = alloc_count;
		}
		if (count != 0U) {
			std::memcpy(pinned_staging, host, count * sizeof(T));
			fastlens::memory::device_memcpy_pinned_h2d_async(data, pinned_staging, count * sizeof(T), stream);
			++stats.scratch_upload_count;
		}
	}
};

struct JpegDctDeviceScratch {
	bool                                                                   finalize_projection_on_store = false;
	JpegDctDeviceScratchBuffer<JpegDctOutputProjection>                    output_projection;
	fastlens::memory::CudaStream                                               cache_hit_stream;
	fastlens::memory::CudaEvent                                                cached_gather_start;
	fastlens::memory::CudaEvent                                                cached_gather_done;
	fastlens::memory::CudaEvent                                                decoded_batch_gather_done;
	fastlens::memory::CudaStream                                               fixed_grid_round_stream;
	fastlens::memory::CudaStream                                               transform_stream;
	fastlens::memory::CudaEvent                                                decode_to_transform_event;
	// Batch-scoped dependency from output initialization to every stream that
	// may write or finalize the grid.  The streams are non-blocking, so the
	// legacy default-stream ordering rules cannot provide this dependency.
	fastlens::memory::CudaEvent                                                output_initialized_event;
	fastlens::memory::CudaEvent                                                fixed_constants_ready_event;
	fastlens::memory::CudaEvent                                                async_decode_start_event;
	fastlens::memory::CudaEvent                                                async_decode_done_event;
	fastlens::memory::CudaEvent                                                planless_transform_start_event;
	fastlens::memory::CudaEvent                                                planless_transform_done_event;
	fastlens::runtime::ExecutionWorkset                                        decode_workset;
	size_t                                                                 decode_workset_capacity_plan_image_count = 0U;
	size_t                                                                 decode_workset_output_arena_capacity_plan_bytes = 0U;
	size_t                                                                 decode_workset_chunk_arena_capacity_plan_bytes = 0U;
	JpegDctDeviceScratchBuffer<DeviceCoeffBinding>                         column_bindings;
	JpegDctDeviceScratchBuffer<JpegDctDeviceProjectionBatchItem>           batch_projection_items;
	JpegDctDeviceScratchBuffer<JpegDctDeviceFixedTransformBatchItem>       batch_fixed_transform_items;
	JpegDctDeviceScratchBuffer<JpegDctDevicePlanlessImageDescriptor>       planless_image_descriptors;
	JpegDctDeviceScratchBuffer<uint32_t>                                   planless_vector_remap;
	JpegDctDeviceScratchBuffer<uint32_t>                                   planless_image_vector_bindings;
	JpegDctDeviceScratchBuffer<uint32_t>                                   planless_active_output_blocks;
	std::optional<GPUArray<uint8_t>>                                        rgb_samples;
	JpegDctDeviceScratchBuffer<JpegDctSplitDown2Block>                      split_down2_blocks;
	JpegDctDeviceScratchBuffer<float>                                       split_down2_source;
	JpegDctSplitDown2Plan                                                   host_split_down2;
	JpegDctDeviceScratchBuffer<uint32_t>                                    planless_active_image_indices;
	JpegDctDeviceScratchBuffer<JpegDctDeviceActiveOutputGroup>              planless_output_groups;
	JpegDctDeviceScratchBuffer<JpegDctDeviceSparseTransformPlan>            planless_sparse_transform_plans;
	JpegDctDeviceScratchBuffer<JpegDctDeviceBlockMajorGroupBinding>        block_major_groups;
	JpegDctDeviceScratchBuffer<JpegDctDeviceBlockMajorRankCell>            block_major_rank_cells;
	JpegDctDeviceScratchBuffer<uint8_t>                                    block_major_rank_payload;
	JpegDctDeviceScratchBuffer<uint32_t>                                   fixed_transform_group_offsets;
	JpegDctDeviceScratchBuffer<uint16_t>                                   fixed_quant_tables;
	JpegDctDeviceScratchBuffer<float>                                      fixed_resize_weight_matrices;
	JpegDctDeviceScratchBuffer<JpegDctDeviceMaterializeBatchItem>          batch_materialize_items;
	JpegDctDeviceScratchBuffer<JpegDctDeviceCachedGatherBatchItem>         cached_gather_items;
	JpegDctDeviceScratchBuffer<JpegDctDeviceCachedFixedTransformBatchItem> cached_fixed_transform_items;
	JpegDctDeviceScratchBuffer<JpegDctDeviceDecodedGatherBatchItem>        decoded_gather_items;
	std::vector<DeviceCoeffBinding>                                        host_column_bindings;
	std::vector<BoundCoeffColumns>                                         host_bound_sources;
	std::vector<JpegDctDeviceProjectionBatchItem>                          host_projection_items;
	std::vector<JpegDctDeviceFixedTransformBatchItem>                      host_fixed_transform_items;
	std::vector<JpegDctDeviceFixedTransformBatchItem>                      host_ordered_fixed_transform_items;
	std::vector<JpegDctDevicePlanlessImageDescriptor>                      host_planless_image_descriptors;
	std::vector<uint32_t>                                                  host_planless_vector_remap;
	std::vector<uint32_t>                                                  host_planless_image_vector_bindings;
	std::vector<uint32_t>                                                  host_planless_active_output_blocks;
	std::vector<uint64_t>                                                  host_planless_active_output_offsets;
	uint32_t                                                              host_planless_repeated_image_count = 1U;
	bool                                                                    planless_integer_upsample          = false;
	const void*                                                             resource_kernel = nullptr;
	std::vector<uint64_t>                                                   host_planless_output_block_counts;
	std::vector<JpegDctDeviceActiveOutputGroup>                             host_planless_output_groups;
	std::vector<uint64_t>                                                   host_planless_group_offsets;
	std::vector<uint32_t>                                                   host_planless_image_indices;
	std::shared_ptr<const void>                                            host_planless_active_output_schedule_mapping;
	size_t                                                                 host_planless_active_output_workset = 0U;
	size_t                                                                 output_batch_images                 = 0;
	size_t                                                                 output_image_count                  = 0;
	std::vector<fastlens::memory::CudaEvent>*                                  output_ready_events = nullptr;
	std::vector<bool>                                                      output_ready_recorded;
	std::vector<std::vector<JpegDctOutputReadyPoint>>                      output_ready_points;
	std::vector<std::vector<JpegDctTransformWorkRun>>                      transform_work_runs;
	bool                                                                   planless_active_output_schedule_uploaded = false;
	uint64_t                                                               uploaded_sparse_transform_plan_mask = 0U;
	bool                                                                   sparse_transform_plan_uploaded = false;
	std::vector<JpegDctDeviceBlockMajorGroupBinding>                       host_block_major_groups;
	// Identity is meaningful only while the shared plan is alive.  A weak
	// reference prevents both dangling-address reuse and persistent retention of
	// a batch-sized host plan after a zero-capacity plan-cache execution.
	std::weak_ptr<const JpegDctDeviceBlockMajorPlanlessPlan>                uploaded_block_major_plan;
	std::vector<uint32_t>                                                  host_workset_fixed_transform_item_order;
	std::vector<uint32_t>                                                  host_workset_fixed_transform_group_offsets;
	std::vector<uint32_t>                                                  host_workset_fixed_transform_item_groups;
	std::vector<uint32_t>                                                  host_workset_fixed_transform_group_cursors;
	std::unordered_map<size_t, uint32_t>                                   host_workset_fixed_transform_group_lookup;
	std::vector<JpegDctDeviceMaterializeBatchItem>                         host_materialize_items;
	std::vector<JpegDctDeviceDecodedGatherBatchItem>                       host_decoded_gather_items;
	std::vector<JpegDctDeviceCachedGatherBatchItem>                        host_cached_gather_items;
	std::vector<JpegDctDeviceCachedFixedTransformBatchItem>                host_cached_fixed_transform_items;
	std::deque<std::vector<JpegDctDeviceCachedGatherBatchItem>>            host_cached_gather_uploads;
	std::deque<std::vector<JpegDctDeviceCachedFixedTransformBatchItem>>    host_cached_fixed_transform_uploads;
	std::vector<DecodedRowgroupWork>                                       host_pending_works;
	JpegDctHostIoWorkerPool                                               bounded_read_workers;
	std::shared_ptr<fastlens::runtime::PinnedRowgroupBufferPool>               rowgroup_prefetch_pinned_pool;
	size_t                                                                 rowgroup_prefetch_pinned_pool_slots = 0;
	std::shared_ptr<fastlens::runtime::PinnedRowgroupBufferPool>               compact_batch_pinned_pool;
	size_t                                                                 compact_batch_pinned_pool_slots = 0;
	size_t                                                                 compact_batch_pinned_high_water_bytes = 0;
	bool                                                                   cached_gather_in_flight             = false;
	bool                                                                   cached_fixed_transform_in_flight    = false;
	int                                                                    direct_dct_stream_priority          = 0;
	int                                                                    cuda_least_stream_priority          = 0;
	int                                                                    cuda_greatest_stream_priority       = 0;
	bool                                                                   direct_dct_low_priority_streams     = false;
	bool                                                                   output_initialization_pending       = false;
	bool                                                                   decoded_batch_cleanup_pending       = false;
	std::function<void()>                                                  decoded_batch_transient_cleanup;
	std::shared_ptr<JpegDctDeviceTransformSubmissionGate>                  transform_submission_gate;
	size_t                                                                 transform_blocks_per_launch         = 0;
	size_t                                                                 transform_ctas_per_launch           = 0;
	bool                                                                   planless_transform_timing_in_flight = false;
	size_t                                                                 planless_transform_registers_per_thread = 0;
	size_t                                                                 planless_transform_static_shared_bytes_per_cta = 0;
	size_t                                                                 planless_transform_local_bytes_per_thread = 0;
	size_t                                                                 planless_transform_max_active_ctas_per_sm = 0;
	size_t                                                                 cuda_max_threads_per_sm             = 0;
	size_t                                                                 cuda_warp_size                      = 0;
	std::list<std::string>                                                 fls_reader_lru;
	struct CachedFlsReaderEntry {
		std::shared_ptr<fastlens::format::FlsReader> reader;
		std::list<std::string>::iterator         lru_position;
	};
	std::unordered_map<std::string, CachedFlsReaderEntry> fls_readers;

	std::shared_ptr<fastlens::format::FlsReader> fls_reader(const std::filesystem::path& path,
	                                                    const bool enable_sparse_vector_reads = true) {
		const auto key =
		    path.lexically_normal().string() + (enable_sparse_vector_reads ? "#sparse-vector" : "#rowgroup-only");
		const auto found = fls_readers.find(key);
		if (found != fls_readers.end()) {
			fls_reader_lru.splice(fls_reader_lru.begin(), fls_reader_lru, found->second.lru_position);
			return found->second.reader;
		}

		fastlens::format::FlsReaderOptions reader_options;
		reader_options.open_vector_source = fastlens::format::open_compact_vector_source;
		reader_options.load_column_names = false;
		reader_options.enable_sparse_vector_reads = enable_sparse_vector_reads;
		reader_options.build_shared_zero_copy_schema_plan = enable_sparse_vector_reads;
		auto reader = std::make_shared<fastlens::format::FlsReader>(path, reader_options);
		constexpr size_t kFlsReaderCacheCapacity = 64U;
		// Match the enclosing cache bound: a smaller Compact-v3-only cap makes
		// random cross-shard batches repeatedly rebuild otherwise reusable readers.
		constexpr size_t kCompactFlsReaderCacheCapacity = kFlsReaderCacheCapacity;
		if (fls_readers.size() >= kFlsReaderCacheCapacity) {
			fls_readers.erase(fls_reader_lru.back());
			fls_reader_lru.pop_back();
		}
		if (reader->vector_source()) {
			size_t compact_count = std::count_if(fls_readers.begin(), fls_readers.end(), [](const auto& entry) {
				return entry.second.reader->vector_source();
			});
			while (compact_count >= kCompactFlsReaderCacheCapacity) {
				bool evicted = false;
				auto victim  = fls_reader_lru.end();
				while (victim != fls_reader_lru.begin()) {
					--victim;
					const auto found = fls_readers.find(*victim);
					if (found != fls_readers.end() && found->second.reader->vector_source()) {
						fls_readers.erase(found);
						fls_reader_lru.erase(victim);
						--compact_count;
						evicted = true;
						break;
					}
				}
				if (!evicted) {
					throw std::runtime_error("JPEG DCT scratch compact reader LRU accounting is inconsistent");
				}
			}
		}
		fls_reader_lru.push_front(key);
		fls_readers.emplace(key, CachedFlsReaderEntry {reader, fls_reader_lru.begin()});
		return reader;
	}

	~JpegDctDeviceScratch() {
		try {
			// Persistent pinned constant staging is reused only after the reader's
			// execution fence has joined the prior batch. Drain any exceptional
			// tail before returning those buffers to the pinned pool.
			if (transform_stream) {
				fastlens::memory::sync_h2d(transform_stream.get());
			}
			if (cached_gather_in_flight) {
				cached_gather_done.synchronize();
				if (cache_hit_stream) {
					fastlens::memory::complete_h2d(cache_hit_stream.get());
				}
				cached_gather_in_flight = false;
			}
			// Free device scratch buffers while their allocation streams are still alive.
			// The workset release below may destroy the stream these were allocated on;
			// freeing after that would pass a stale stream to cudaFreeAsync.
			column_bindings.release();
			batch_projection_items.release();
			batch_fixed_transform_items.release();
			planless_image_descriptors.release();
			output_projection.release();
			planless_vector_remap.release();
			planless_image_vector_bindings.release();
			planless_active_output_blocks.release();
			planless_active_image_indices.release();
			planless_output_groups.release();
			planless_sparse_transform_plans.release();
			block_major_groups.release();
			block_major_rank_cells.release();
			block_major_rank_payload.release();
			fixed_transform_group_offsets.release();
			fixed_quant_tables.release();
			fixed_resize_weight_matrices.release();
			batch_materialize_items.release();
			cached_gather_items.release();
			cached_fixed_transform_items.release();
			decoded_gather_items.release();
			fastlens::runtime::release_workset(
			    decode_workset, /*preserve_resources=*/false, /*h2d_already_complete=*/false);
		} catch (const std::exception& e) { std::fprintf(stderr, "JpegDctDeviceScratch cleanup: %s\n", e.what()); }
		host_pending_works.clear();
		host_bound_sources.clear();
		finish_decoded_batch_transient_tracking();
	}

	void finish_decoded_batch_transient_tracking() noexcept {
		if (decoded_batch_transient_cleanup) {
			decoded_batch_transient_cleanup();
			decoded_batch_transient_cleanup = {};
		}
	}

	cudaStream_t stream_for_cache_hit() {
		if (!cache_hit_stream) {
			cache_hit_stream.create_with_priority(cudaStreamNonBlocking, direct_dct_stream_priority);
		}
		return cache_hit_stream.get();
	}

	cudaStream_t stream_for_fixed_grid_rounding() {
		if (!fixed_grid_round_stream) {
			fixed_grid_round_stream.create_with_priority(cudaStreamNonBlocking, direct_dct_stream_priority);
		}
		return fixed_grid_round_stream.get();
	}

	cudaStream_t stream_for_transform() {
		if (!transform_stream) {
			transform_stream.create_with_priority(cudaStreamNonBlocking, direct_dct_stream_priority);
		}
		return transform_stream.get();
	}

	void reset_output_initialization() noexcept {
		output_initialization_pending = false;
	}

	void begin_batch() noexcept {
		output_ready_events = nullptr;
		output_ready_recorded.clear();
		output_ready_points.clear();
		transform_work_runs.clear();
		reset_output_initialization();
		// Block-major image/rank descriptors are execution inputs, not a
		// reader-lifetime cache.  A new plan may share a long-lived host plan
		// object while changing the device buffers used by intervening work.
		// Invalidate the upload identity at the batch boundary so the first
		// workset always establishes this batch's immutable device state; later
		// worksets in the same batch may still reuse that upload.
		uploaded_block_major_plan.reset();
	}

	void record_output_initialization(const cudaStream_t stream) {
		output_initialized_event.create_with_flags(cudaEventDisableTiming);
		output_initialized_event.record(stream);
		output_initialization_pending = true;
	}

	void make_stream_wait_for_output_initialization(const cudaStream_t stream) const {
		if (output_initialization_pending) {
			CUDA_SAFE_CALL(cudaStreamWaitEvent(stream, output_initialized_event.get(), 0));
		}
	}

	void configure_scheduling(const bool   use_low_priority,
	                          const size_t blocks_per_launch,
	                          const size_t ctas_per_launch) {
		CUDA_SAFE_CALL(cudaDeviceGetStreamPriorityRange(&cuda_least_stream_priority, &cuda_greatest_stream_priority));
		direct_dct_low_priority_streams       = use_low_priority;
		direct_dct_stream_priority            = use_low_priority ? cuda_least_stream_priority : 0;
		transform_blocks_per_launch           = blocks_per_launch;
		transform_ctas_per_launch             = ctas_per_launch;
		decode_workset.transfer.stream_priority = direct_dct_stream_priority;
	}

	int actual_stream_priority(const cudaStream_t stream) const {
		if (stream == nullptr) {
			return std::numeric_limits<int>::max();
		}
		int actual_priority = 0;
		CUDA_SAFE_CALL(cudaStreamGetPriority(stream, &actual_priority));
		return actual_priority;
	}

	void ensure_cached_gather_events() {
		cached_gather_start.create();
		cached_gather_done.create();
	}

	void ensure_decoded_batch_events() {
		decoded_batch_gather_done.create();
	}

	void ensure_planless_transform_timing_events() {
		planless_transform_start_event.create();
		planless_transform_done_event.create();
	}
};

// Reader-owned tail fence for the shared scratch/cache execution context. It
// is separate from the batch's public completion event so a later submission
// can safely reuse the context even when the earlier batch remains alive and
// the caller never invokes a synchronous accessor.
struct JpegDctDeviceExecutionFence {
	fastlens::memory::CudaEvent completion_event;
	std::exception_ptr      completion_error;
	bool                    pending = false;

	void wait_before_reuse() {
		if (completion_error) {
			std::rethrow_exception(completion_error);
		}
		if (!pending) {
			return;
		}
		try {
			completion_event.synchronize();
			pending = false;
		} catch (...) {
			completion_error = std::current_exception();
			throw;
		}
	}

	void record(const cudaStream_t stream) {
		completion_event.create_with_flags(cudaEventDisableTiming);
		completion_event.record(stream);
		pending = true;
	}

	void mark_complete() noexcept {
		pending = false;
	}

	void mark_failed(std::exception_ptr error) noexcept {
		completion_error = std::move(error);
		pending          = false;
	}
};

void JpegDctDeviceScratchDeleter::operator()(JpegDctDeviceScratch* scratch) const noexcept {
	delete scratch;
}

JpegDctDeviceScratchPtr make_jpeg_dct_device_scratch() {
	return JpegDctDeviceScratchPtr(new JpegDctDeviceScratch());
}

void prepare_jpeg_dct_device_scratch_for_reuse(JpegDctDeviceScratch& scratch) {
	if (!scratch.decoded_batch_cleanup_pending) {
		return;
	}
	if (scratch.decode_workset.transfer.compute_stream) {
		fastlens::memory::complete_h2d(scratch.decode_workset.transfer.compute_stream.get());
	}
	if (scratch.transform_stream) {
		fastlens::memory::complete_h2d(scratch.transform_stream.get());
	}
	fastlens::runtime::release_workset(
	    scratch.decode_workset, /*preserve_resources=*/true, /*h2d_already_complete=*/true);
	scratch.host_pending_works.clear();
	scratch.host_bound_sources.clear();
	scratch.finish_decoded_batch_transient_tracking();
	scratch.planless_transform_timing_in_flight = false;
	scratch.decoded_batch_cleanup_pending = false;
}

void JpegDctHostIoContextDeleter::operator()(JpegDctHostIoContext* context) const noexcept {
	delete context;
}

JpegDctHostIoContextPtr make_jpeg_dct_host_io_context() {
	return JpegDctHostIoContextPtr(new JpegDctHostIoContext());
}

void JpegDctDeviceExecutionFenceDeleter::operator()(JpegDctDeviceExecutionFence* fence) const noexcept {
	delete fence;
}

JpegDctDeviceExecutionFencePtr make_jpeg_dct_device_execution_fence() {
	return JpegDctDeviceExecutionFencePtr(new JpegDctDeviceExecutionFence());
}

void wait_jpeg_dct_device_execution_fence(JpegDctDeviceExecutionFence& fence) {
	fence.wait_before_reuse();
}

void JpegDctDeviceDecodedRowgroupCacheDeleter::operator()(JpegDctDeviceDecodedRowgroupCache* cache) const noexcept {
	delete cache;
}

JpegDctDeviceDecodedRowgroupCachePtr make_jpeg_dct_device_cache() {
	return JpegDctDeviceDecodedRowgroupCachePtr(new JpegDctDeviceDecodedRowgroupCache());
}

void set_jpeg_dct_device_cache_capacity(JpegDctDeviceDecodedRowgroupCache& cache, const size_t bytes) {
	cache.set_capacity(bytes);
}

namespace {

constexpr unsigned kPlanlessTransformThreadsPerCta        = 64U;
constexpr unsigned kLimitedPlanlessTransformCtasPerLaunch = 64U;
constexpr size_t   kDecodeArenaCapacityBytesPerLogicalImage = size_t {2U} * 1024U * 1024U;

size_t decode_arena_capacity_plan_bytes(const size_t logical_image_count,
	                                      const size_t decode_workset_capacity_bytes) {
	if (logical_image_count == 0U) {
		return 0U;
	}
	const size_t capacity_limit = decode_workset_capacity_bytes == 0U
	                                  ? kDefaultJpegDctDeviceDecodeWorksetCapacityBytes
	                                  : decode_workset_capacity_bytes;
	if (logical_image_count >= capacity_limit / kDecodeArenaCapacityBytesPerLogicalImage) {
		return capacity_limit;
	}
	return logical_image_count * kDecodeArenaCapacityBytesPerLogicalImage;
}

template <typename Callback>
void parallel_for_jpeg_dct_items(const size_t count, const size_t requested_workers, Callback&& callback) {
	const size_t worker_count = std::min(count, std::max<size_t>(1U, requested_workers));
	if (worker_count <= 1U) {
		for (size_t index = 0U; index < count; ++index) {
			callback(index);
		}
		return;
	}
	std::atomic<size_t>              next {0U};
	std::vector<std::thread>         workers;
	std::vector<std::exception_ptr> errors(worker_count);
	workers.reserve(worker_count);
	for (size_t worker = 0U; worker < worker_count; ++worker) {
		workers.emplace_back([&, worker]() {
			try {
				while (true) {
					const auto index = next.fetch_add(1U, std::memory_order_relaxed);
					if (index >= count) {
						return;
					}
					callback(index);
				}
			} catch (...) { errors[worker] = std::current_exception(); }
		});
	}
	for (auto& worker : workers) {
		worker.join();
	}
	for (const auto& error : errors) {
		if (error) {
			std::rethrow_exception(error);
		}
	}
}

void merge_decoded_rowgroup_preparation_stats(JpegDctDeviceExecutionStats&       destination,
	                                           const JpegDctDeviceExecutionStats& source) {
	destination.selected_vector_count += source.selected_vector_count;
	destination.runtime_policy_selected_rowgroups += source.runtime_policy_selected_rowgroups;
	destination.runtime_policy_full_rowgroups += source.runtime_policy_full_rowgroups;
	destination.runtime_policy_tail_full_rowgroups += source.runtime_policy_tail_full_rowgroups;
	destination.runtime_policy_ratio_full_rowgroups += source.runtime_policy_ratio_full_rowgroups;
	destination.runtime_policy_low_saving_full_rowgroups += source.runtime_policy_low_saving_full_rowgroups;
	destination.runtime_policy_forced_full_rowgroups += source.runtime_policy_forced_full_rowgroups;
	destination.runtime_policy_forced_selected_rowgroups += source.runtime_policy_forced_selected_rowgroups;
}

struct FixedTransformPlanView {
	const std::vector<uint32_t>* item_order    = nullptr;
	const std::vector<uint32_t>* group_offsets = nullptr;
};

size_t fixed_transform_item_count(const std::vector<DecodedRowgroupWork>& works) {
	size_t count = 0;
	for (const auto& work : works) {
		if (work.fixed_transform_items != nullptr) {
			count += work.fixed_transform_items->size();
		}
	}
	return count;
}

FixedTransformPlanView fixed_transform_plan_for_workset(const std::vector<uint32_t>* fixed_transform_item_order,
    const std::vector<uint32_t>* fixed_transform_group_offsets,
    const size_t                 source_item_offset,
    const size_t                 source_item_count,
    JpegDctDeviceScratch&        scratch) {
	if (fixed_transform_item_order == nullptr && fixed_transform_group_offsets == nullptr) {
		return {};
	}
	if (fixed_transform_item_order == nullptr || fixed_transform_group_offsets == nullptr) {
		throw std::runtime_error("JPEG DCT deterministic fixed-transform plan is incomplete");
	}
	const auto& plan_order   = *fixed_transform_item_order;
	const auto& plan_offsets = *fixed_transform_group_offsets;
	if (plan_order.empty()) {
		if (!plan_offsets.empty() || source_item_offset != 0U || source_item_count != 0U) {
			throw std::runtime_error("JPEG DCT deterministic fixed-transform plan is inconsistent");
		}
		return {};
	}
	if (plan_offsets.size() < 2U || plan_offsets.front() != 0U || plan_offsets.back() != plan_order.size() ||
	    !std::is_sorted(plan_offsets.begin(), plan_offsets.end())) {
		throw std::runtime_error("JPEG DCT deterministic fixed-transform group offsets are invalid");
	}
	if (source_item_offset > plan_order.size() || source_item_count > plan_order.size() - source_item_offset) {
		throw std::runtime_error("JPEG DCT deterministic fixed-transform workset exceeds the plan");
	}
	if (source_item_count == 0U) {
		return {};
	}
	if (source_item_offset == 0U && source_item_count == plan_order.size()) {
		return {fixed_transform_item_order, fixed_transform_group_offsets};
	}
	if (source_item_count > std::numeric_limits<uint32_t>::max()) {
		throw std::runtime_error("JPEG DCT fixed-transform workset exceeds deterministic index range");
	}

	// The prepared permutation maps plan-wide source order to plan-wide groups.
	// A workset is a contiguous source slice, but its global grouped indices need
	// not be contiguous when request order differs from shard/rowgroup order.
	// Repack represented groups in first-source order while retaining source order
	// within each group (the global stable sort uses that same within-group order).
	auto& workset_order         = scratch.host_workset_fixed_transform_item_order;
	auto& workset_offsets       = scratch.host_workset_fixed_transform_group_offsets;
	auto& workset_item_groups   = scratch.host_workset_fixed_transform_item_groups;
	auto& workset_group_cursors = scratch.host_workset_fixed_transform_group_cursors;
	auto& workset_group_lookup  = scratch.host_workset_fixed_transform_group_lookup;
	workset_order.resize(source_item_count);
	workset_item_groups.resize(source_item_count);
	workset_offsets.clear();
	workset_offsets.push_back(0U);
	workset_group_lookup.clear();
	workset_group_lookup.reserve(std::min(source_item_count, plan_offsets.size() - 1U));
	for (size_t source_index = 0; source_index < source_item_count; ++source_index) {
		const auto global_ordered_index = plan_order[source_item_offset + source_index];
		if (global_ordered_index >= plan_order.size()) {
			throw std::runtime_error("JPEG DCT deterministic fixed-transform permutation is invalid");
		}
		const auto upper = std::upper_bound(plan_offsets.begin(), plan_offsets.end(), global_ordered_index);
		if (upper == plan_offsets.begin() || upper == plan_offsets.end()) {
			throw std::runtime_error("JPEG DCT deterministic fixed-transform group lookup failed");
		}
		const auto global_group = static_cast<size_t>(std::distance(plan_offsets.begin(), upper) - 1);
		auto [group_it, inserted] =
		    workset_group_lookup.emplace(global_group, static_cast<uint32_t>(workset_group_lookup.size()));
		if (inserted) {
			workset_offsets.push_back(0U);
		}
		const auto local_group            = group_it->second;
		workset_item_groups[source_index] = local_group;
		++workset_offsets[static_cast<size_t>(local_group) + 1U];
	}
	for (size_t group = 1; group < workset_offsets.size(); ++group) {
		workset_offsets[group] += workset_offsets[group - 1U];
	}
	workset_group_cursors.assign(workset_offsets.begin(), workset_offsets.end() - 1);
	for (size_t source_index = 0; source_index < source_item_count; ++source_index) {
		workset_order[source_index] = workset_group_cursors[workset_item_groups[source_index]]++;
	}
	return {&workset_order, &workset_offsets};
}

 void record_planless_transform_resources(JpegDctDeviceScratch& scratch, JpegDctDeviceExecutionStats& stats) {
	 const auto  threads_per_cta = scratch.rgb_samples                 ? 256U
	                               : scratch.planless_integer_upsample ? 128U
	                                                                   : kPlanlessTransformThreadsPerCta;
	 const auto* kernel          = scratch.rgb_samples ? reinterpret_cast<const void*>(rgb_idct_kernel)
	                               : scratch.planless_integer_upsample
	                                   ? reinterpret_cast<const void*>(transformed_dct_grid_integer_upsample_kernel)
	                                   : reinterpret_cast<const void*>(transformed_dct_grid_planless_kernel);
	 if (scratch.resource_kernel != kernel) {
		 cudaFuncAttributes attributes {};
		 CUDA_SAFE_CALL(cudaFuncGetAttributes(&attributes, kernel));
		 int max_active_ctas_per_sm = 0;
		 CUDA_SAFE_CALL(
		     cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_active_ctas_per_sm, kernel, threads_per_cta, 0));
		 int device             = 0;
		 int max_threads_per_sm = 0;
		 int warp_size          = 0;
		 CUDA_SAFE_CALL(cudaGetDevice(&device));
		 CUDA_SAFE_CALL(cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device));
		 CUDA_SAFE_CALL(cudaDeviceGetAttribute(&warp_size, cudaDevAttrWarpSize, device));
		 if (attributes.numRegs <= 0 || max_active_ctas_per_sm <= 0 || max_threads_per_sm <= 0 || warp_size <= 0) {
			 throw std::runtime_error("invalid CUDA planless transform kernel resource attributes");
		 }
		 scratch.planless_transform_registers_per_thread        = static_cast<size_t>(attributes.numRegs);
		 scratch.planless_transform_static_shared_bytes_per_cta = attributes.sharedSizeBytes;
		 scratch.planless_transform_local_bytes_per_thread      = attributes.localSizeBytes;
		 scratch.planless_transform_max_active_ctas_per_sm      = static_cast<size_t>(max_active_ctas_per_sm);
		 scratch.cuda_max_threads_per_sm                        = static_cast<size_t>(max_threads_per_sm);
		 scratch.cuda_warp_size                                 = static_cast<size_t>(warp_size);
		 scratch.resource_kernel                                = kernel;
	 }
	stats.planless_transform_registers_per_thread = scratch.planless_transform_registers_per_thread;
	stats.planless_transform_static_shared_bytes_per_cta = scratch.planless_transform_static_shared_bytes_per_cta;
	stats.planless_transform_local_bytes_per_thread = scratch.planless_transform_local_bytes_per_thread;
	stats.planless_transform_threads_per_cta             = threads_per_cta;
	stats.planless_transform_max_active_ctas_per_sm = scratch.planless_transform_max_active_ctas_per_sm;
	stats.cuda_max_threads_per_sm = scratch.cuda_max_threads_per_sm;
	stats.cuda_warp_size = scratch.cuda_warp_size;
}

 template <typename Fn>
void for_each_selected_coefficient(const std::vector<uint8_t>&             selected_coefficients,
                                   const JpegDctCoefficientSelectionShape& selection_shape,
                                   Fn&&                                    fn) {
	if (selection_shape.is_contiguous_prefix()) {
		for (size_t coeff_idx = 0; coeff_idx < selection_shape.count; ++coeff_idx) {
			fn(coeff_idx);
		}
		return;
	}
	for (const auto coeff_idx : selected_coefficients) {
		fn(static_cast<size_t>(coeff_idx));
	}
}

void resolve_bound_coeff_columns(const fastlens::execution::Rowgroup&        rowgroup,
                                 BoundCoeffColumns&                      bound,
                                 const std::vector<uint8_t>&             coefficients_to_bind,
                                 const JpegDctCoefficientSelectionShape& binding_selection_shape) {
	if (rowgroup.columns.size() < 64) {
		throw std::runtime_error("JPEG DCT device batch requires at least 64 logical coefficient columns");
	}

	const auto resolve_column = [&](const auto& self, const size_t coeff_idx) -> DeviceCoeffSource {
		if (coeff_idx >= bound.column_sources.size()) {
			throw std::runtime_error("JPEG DCT device batch coefficient alias index is outside 64-column DCT block");
		}
		if (bound.column_sources[coeff_idx] != DeviceCoeffSource::kMissing) {
			return bound.column_sources[coeff_idx];
		}
		const auto& column = rowgroup.columns[coeff_idx];
		if (column.alias_of.has_value()) {
			const auto source               = self(self, *column.alias_of);
			bound.column_sources[coeff_idx] = source;
			if (source == DeviceCoeffSource::kI8) {
				bound.columns_i8[coeff_idx] = bound.columns_i8[*column.alias_of];
			} else if (source == DeviceCoeffSource::kI16) {
				bound.columns_i16[coeff_idx] = bound.columns_i16[*column.alias_of];
			}
			return source;
		}
		throw std::runtime_error("JPEG DCT device batch could not bind a coefficient column to device output");
	};
	for_each_selected_coefficient(coefficients_to_bind, binding_selection_shape, [&](const size_t coeff_idx) {
		(void)resolve_column(resolve_column, coeff_idx);
	});
}

void bind_coeff_columns_batch(const std::vector<DecodedRowgroupWork>&       works,
                              const fastlens::runtime::ExecutionWorkset&        workset,
                              const std::vector<uint8_t>&                   selected_coefficients,
                              const JpegDctCoefficientSelectionShape&       selection_shape,
                              const bool                                    use_dense_bindings,
                              std::vector<BoundCoeffColumns>&               sources,
                              JpegDctDeviceExecutionStats&                  execution_stats) {
	const auto binding_start = Clock::now();
	sources.clear();
	sources.resize(works.size());

	const auto bind_i8 = [&](const size_t materialize_idx, const int8_t* const output) {
		const auto source_idx = materialize_idx / kJpegDctCoefficientCount;
		const auto logical_idx = materialize_idx % kJpegDctCoefficientCount;
		if (source_idx >= works.size() || works[source_idx].expr_index_base != source_idx * kJpegDctCoefficientCount) {
			throw std::runtime_error("JPEG DCT batch expression index is outside the rowgroup binding table");
		}
		sources[source_idx].columns_i8[logical_idx]     = output;
		sources[source_idx].column_sources[logical_idx] = DeviceCoeffSource::kI8;
	};
	const auto bind_i16 = [&](const size_t materialize_idx, const int16_t* const output) {
		const auto source_idx = materialize_idx / kJpegDctCoefficientCount;
		const auto logical_idx = materialize_idx % kJpegDctCoefficientCount;
		if (source_idx >= works.size() || works[source_idx].expr_index_base != source_idx * kJpegDctCoefficientCount) {
			throw std::runtime_error("JPEG DCT batch expression index is outside the rowgroup binding table");
		}
		sources[source_idx].columns_i16[logical_idx]    = output;
		sources[source_idx].column_sources[logical_idx] = DeviceCoeffSource::kI16;
	};

	const auto& i8_batch = workset.buffers.host_batches.template get<int8_t>();
	for (size_t expr_idx = 0; expr_idx < i8_batch.device_exprs.size(); ++expr_idx) {
		bind_i8(i8_batch.expr_indices[expr_idx], i8_batch.device_exprs[expr_idx].out);
	}
	const auto& i16_batch = workset.buffers.host_batches.template get<int16_t>();
	for (size_t expr_idx = 0; expr_idx < i16_batch.device_exprs.size(); ++expr_idx) {
		bind_i16(i16_batch.expr_indices[expr_idx], i16_batch.device_exprs[expr_idx].out);
	}

	for (size_t source_idx = 0; source_idx < works.size(); ++source_idx) {
		const auto& work = works[source_idx];
		if (use_dense_bindings) {
			resolve_bound_coeff_columns(
			    work.rowgroup, sources[source_idx], selected_coefficients, selection_shape);
		} else {
			const auto physical_selection_shape = classify_coefficient_selection(work.active_physical_coefficients);
			resolve_bound_coeff_columns(work.rowgroup,
			                            sources[source_idx],
			                            work.active_physical_coefficients,
			                            physical_selection_shape);
		}
	}
	execution_stats.column_binding_ms += elapsed_ms(binding_start, Clock::now());
	execution_stats.column_binding_expression_scan_count +=
	    i8_batch.device_exprs.size() + i16_batch.device_exprs.size();
	execution_stats.column_binding_rowgroup_count += works.size();
}

void append_compact_column_bindings(const BoundCoeffColumns&       source,
                                    const std::vector<uint8_t>&    active_physical_coefficients,
                                    std::vector<DeviceCoeffBinding>& column_bindings,
                                    std::array<uint32_t, kJpegDctCoefficientCount>& binding_index_by_physical) {
	binding_index_by_physical.fill(std::numeric_limits<uint32_t>::max());
	for (const auto physical_coeff : active_physical_coefficients) {
		const auto coeff_idx = static_cast<size_t>(physical_coeff);
		if (coeff_idx >= source.column_sources.size()) {
			throw std::runtime_error("JPEG DCT physical coefficient column is outside binding range");
		}
		if (source.column_sources[coeff_idx] == DeviceCoeffSource::kMissing) {
			throw std::runtime_error("JPEG DCT projection references an unbound physical coefficient column");
		}
		const auto binding_index                 = static_cast<uint32_t>(column_bindings.size());
		binding_index_by_physical[coeff_idx]     = binding_index;
		column_bindings.push_back(DeviceCoeffBinding {
		    source.columns_i8[coeff_idx], source.columns_i16[coeff_idx], source.column_sources[coeff_idx]});
	}
}

void append_dense_column_bindings(const BoundCoeffColumns&                        source,
                                  std::vector<DeviceCoeffBinding>&                column_bindings,
                                  std::array<uint32_t, kJpegDctCoefficientCount>& binding_index_by_physical) {
	binding_index_by_physical.fill(std::numeric_limits<uint32_t>::max());
	const auto binding_base = static_cast<uint32_t>(column_bindings.size());
	for (size_t coeff_idx = 0; coeff_idx < kJpegDctCoefficientCount; ++coeff_idx) {
		binding_index_by_physical[coeff_idx] = binding_base + static_cast<uint32_t>(coeff_idx);
		column_bindings.push_back(DeviceCoeffBinding {
		    source.columns_i8[coeff_idx], source.columns_i16[coeff_idx], source.column_sources[coeff_idx]});
	}
}

uint64_t coefficient_selection_mask(const std::vector<uint8_t>& coefficients) {
	if (coefficients.empty() || coefficients.size() > kJpegDctCoefficientCount) {
		throw std::invalid_argument("JPEG DCT planless transform coefficient selection is empty or oversized");
	}
	uint64_t mask = 0U;
	for (const auto coefficient : coefficients) {
		if (coefficient >= kJpegDctCoefficientCount) {
			throw std::out_of_range("JPEG DCT planless transform coefficient is outside [0, 64)");
		}
		const uint64_t bit = uint64_t {1} << coefficient;
		if ((mask & bit) != 0U) {
			throw std::invalid_argument("JPEG DCT planless transform coefficient selection contains a duplicate");
		}
		mask |= bit;
	}
	return mask;
}

std::vector<uint8_t> coefficients_in_physical_mask_order(const uint64_t mask) {
	std::vector<uint8_t> coefficients;
	coefficients.reserve(kJpegDctCoefficientCount);
	for (uint8_t physical = 0U; physical < kJpegDctCoefficientCount; ++physical) {
		if ((mask & (uint64_t {1} << physical)) != 0U) {
			coefficients.push_back(physical);
		}
	}
	return coefficients;
}

JpegDctDeviceSparseTransformPlan build_sparse_transform_plan(const uint64_t physical_mask,
	                                                          const bool     zigzag_columns) {
	JpegDctDeviceSparseTransformPlan plan;
	plan.natural_to_compact_binding.fill(JpegDctDeviceSparseTransformPlan::kMissingBinding);
	uint8_t compact_binding = 0U;
	for (uint8_t physical = 0U; physical < kJpegDctCoefficientCount; ++physical) {
		if ((physical_mask & (uint64_t {1} << physical)) == 0U) {
			continue;
		}
		const auto natural = zigzag_columns ? kZigzagColumnToNaturalIndex[physical] : physical;
		plan.natural_to_compact_binding[natural] = compact_binding++;
	}
	plan.selected_coefficient_count = compact_binding;
	for (uint8_t x = 0U; x < 8U; ++x) {
		for (uint8_t y = 0U; y < 8U; ++y) {
			const auto natural = static_cast<uint8_t>(y * 8U + x);
			if (plan.natural_to_compact_binding[natural] != JpegDctDeviceSparseTransformPlan::kMissingBinding) {
				plan.selected_y_by_x[x * 8U + plan.selected_y_count_by_x[x]++] = y;
			}
		}
		if (plan.selected_y_count_by_x[x] != 0U) {
			plan.active_x[plan.active_x_count++] = x;
		}
	}
	for (uint8_t y = 0U; y < 8U; ++y) {
		for (uint8_t x = 0U; x < 8U; ++x) {
			const auto natural = static_cast<uint8_t>(y * 8U + x);
			if (plan.natural_to_compact_binding[natural] != JpegDctDeviceSparseTransformPlan::kMissingBinding) {
				plan.selected_x_by_y[y * 8U + plan.selected_x_count_by_y[y]++] = x;
			}
		}
		if (plan.selected_x_count_by_y[y] != 0U) {
			plan.active_y[plan.active_y_count++] = y;
		}
	}
	return plan;
}

// All planless block-major transforms use the same transform stream. A point
// scheduled after a batch's last contributing task therefore includes every
// earlier workset writer, including rational resizes with partial sums.
void finish_projected_output_batch(const size_t                    batch,
                                   float*                          output,
                                   JpegDctDeviceScratch&           scratch,
                                   const JpegDctGridTransformSpec& transform,
                                   JpegDctDeviceExecutionStats&    stats,
                                   cudaStream_t                    stream) {
	const size_t first        = batch * scratch.output_batch_images;
	const size_t images       = std::min(scratch.output_batch_images, scratch.output_image_count - first);
	const size_t plane        = size_t(transform.y_output_width_blocks) * transform.y_output_height_blocks;
	const size_t image_values = plane * transform.output_channels.size();
	if (!scratch.finalize_projection_on_store) {
		const size_t count = images * image_values;
		finalize_projected_dct_kernel<<<static_cast<unsigned>((count + 255U) / 256U), 256, 0, stream>>>(
		    output + first * image_values,
		    count,
		    plane,
		    scratch.output_projection.data,
		    transform.output_add,
		    transform.output_scale,
		    transform.output_divide,
		    transform.output_shift,
		    false);
		CUDA_SAFE_CALL(cudaGetLastError());
		++stats.materialize_kernel_launch_count;
		++stats.fixed_grid_finalize_kernel_launch_count;
	}
	(*scratch.output_ready_events)[batch].record(stream);
	scratch.output_ready_recorded[batch] = true;
}

void project_planless_transformed_dct_grid_batch(const std::vector<BoundCoeffColumns>&   sources,
                                                 const std::vector<DecodedRowgroupWork>& works,
	                                             const JpegDctDeviceImageMajorPlanlessPlan* image_major_plan,
                                                 const uint16_t*                         quant_tables,
                                                 const float*                            phase_matrices,
                                                 const JpegDctGridTransformSpec&         transform,
                                                 float*                                  y_accum,
                                                 float*                                  cbcr_accum,
                                                 JpegDctDeviceScratch&                   scratch,
                                                 JpegDctDeviceExecutionStats&            stats,
                                                 const size_t                            transform_blocks_per_launch,
                                                 const size_t                            transform_ctas_per_launch,
                                                 cudaStream_t                            stream) {
	if (sources.empty() || works.empty()) {
		return;
	}
	if (quant_tables == nullptr || sources.size() != works.size()) {
		throw std::runtime_error("JPEG DCT planless transform has invalid sources or quantization tables");
	}
	auto& column_bindings = scratch.host_column_bindings;
	auto& images          = scratch.host_planless_image_descriptors;
	auto& vector_remap    = scratch.host_planless_vector_remap;
	auto& image_vector_bindings = scratch.host_planless_image_vector_bindings;
	auto& block_groups    = scratch.host_block_major_groups;
	const auto selected_physical_mask = coefficient_selection_mask(works.front().active_physical_coefficients);
	for (const auto& work : works) {
		if (coefficient_selection_mask(work.active_physical_coefficients) != selected_physical_mask) {
			throw std::runtime_error("JPEG DCT planless workset mixed coefficient selections");
		}
	}
	const auto selected_physical_coefficients = coefficients_in_physical_mask_order(selected_physical_mask);
	const bool sparse_transform = selected_physical_coefficients.size() < kJpegDctCoefficientCount;
	column_bindings.clear();
	images.clear();
	vector_remap.clear();
	image_vector_bindings.clear();
	block_groups.clear();
	column_bindings.reserve(works.size() * selected_physical_coefficients.size());
	std::shared_ptr<const JpegDctDeviceBlockMajorPlanlessPlan> block_major_plan;
	size_t image_count = 0;
	for (const auto& work : works) {
		if (image_major_plan != nullptr && (work.planless_images != nullptr || work.block_major_planless)) {
			throw std::runtime_error("JPEG DCT work mixed image-major planless descriptor forms");
		}
		if (work.block_major_planless) {
			if (work.planless_images != nullptr || image_major_plan != nullptr) {
				throw std::runtime_error("JPEG DCT work mixed image-major and block-major planless descriptors");
			}
			if (block_major_plan && block_major_plan.get() != work.block_major_planless.get()) {
				throw std::runtime_error("JPEG DCT workset contains multiple block-major compact plans");
			}
			block_major_plan = work.block_major_planless;
		}
		if (work.planless_images != nullptr) {
			image_count += work.planless_images->size();
		}
	}
	if (image_major_plan) {
		if (image_major_plan->worksets.empty()) {
			images = image_major_plan->images;
		} else {
			const auto& part = image_major_plan->worksets.at(scratch.host_planless_active_output_workset);
			images.reserve(part.images.size());
			for (auto index : part.images)
				images.push_back(image_major_plan->images[index]);
		}
		image_count = images.size();
	}
	if (block_major_plan) {
		image_count = block_major_plan->images.size();
		images      = block_major_plan->images;
	}
	images.reserve(image_count);
	std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> rowgroup_bindings;
	rowgroup_bindings.reserve(works.size());
	for (size_t source_idx = 0; source_idx < works.size(); ++source_idx) {
		const auto                                     binding_base = static_cast<uint32_t>(column_bindings.size());
		std::array<uint32_t, kJpegDctCoefficientCount> binding_index_by_physical {};
		if (sparse_transform) {
			append_compact_column_bindings(sources[source_idx],
			                               selected_physical_coefficients,
			                               column_bindings,
			                               binding_index_by_physical);
		} else if (transform.rgb) {
			// Reorder 64 pointers once per rowgroup, instead of mapping zigzag
			// frequencies independently in millions of IDCT blocks.
			const auto& source = sources[source_idx];
			const auto  image  = std::find_if(images.begin(), images.end(), [&](const auto& descriptor) {
                return descriptor.shard_id == works[source_idx].shard_id;
            });
			column_bindings.resize(binding_base + kJpegDctCoefficientCount);
			for (size_t i = 0; i < kJpegDctCoefficientCount; ++i) {
				const auto natural                      = image->zigzag_columns ? kZigzagColumnToNaturalIndex[i] : i;
				column_bindings[binding_base + natural] = {
				    source.columns_i8[i], source.columns_i16[i], source.column_sources[i]};
			}
		} else {
			append_dense_column_bindings(sources[source_idx], column_bindings, binding_index_by_physical);
		}
		uint32_t remap_base = std::numeric_limits<uint32_t>::max();
		if (!works[source_idx].decodes_full_rowgroup) {
			if (works[source_idx].selected_vectors == nullptr || works[source_idx].selected_vectors->empty()) {
				throw std::runtime_error("JPEG DCT planless selected decode is missing its vector remap");
			}
			const size_t logical_n_vecs = works[source_idx].logical_rowgroup_n_vecs;
			if (logical_n_vecs == 0U || vector_remap.size() > std::numeric_limits<uint32_t>::max() ||
			    logical_n_vecs > std::numeric_limits<uint32_t>::max() - vector_remap.size()) {
				throw std::runtime_error("JPEG DCT planless vector remap exceeds uint32 range");
			}
			remap_base = static_cast<uint32_t>(vector_remap.size());
			auto source_remap = build_logical_to_compact_vector_remap(
			    *works[source_idx].selected_vectors, logical_n_vecs, works[source_idx].decode_unpack_n_vectors);
			vector_remap.insert(vector_remap.end(), source_remap.begin(), source_remap.end());
		}
		if (block_major_plan || image_major_plan) {
			const auto key = (static_cast<uint64_t>(works[source_idx].shard_id) << 32U) |
			                 works[source_idx].rowgroup_index;
			if (!rowgroup_bindings.emplace(key, std::make_pair(binding_base, remap_base)).second) {
				throw std::runtime_error("JPEG DCT planless workset contains a duplicate physical rowgroup");
			}
		} else if (const auto* source_images = works[source_idx].planless_images; source_images != nullptr) {
			for (auto image : *source_images) {
				image.binding_base      = binding_base;
				image.vector_remap_base = remap_base;
				images.push_back(image);
			}
		}
	}
	if (image_major_plan) {
		image_vector_bindings.reserve(image_major_plan->vector_sources.size());
		for (auto& image : images) {
			const auto source_base = static_cast<size_t>(image.vector_binding_base);
			if (source_base > image_major_plan->vector_sources.size() ||
			    image.vector_binding_count > image_major_plan->vector_sources.size() - source_base ||
			    image_vector_bindings.size() > std::numeric_limits<uint32_t>::max()) {
				throw std::runtime_error("JPEG DCT compact image vector binding range is invalid");
			}
			image.vector_binding_base = static_cast<uint32_t>(image_vector_bindings.size());
			for (size_t vector = 0U; vector < image.vector_binding_count; ++vector) {
				const auto& source = image_major_plan->vector_sources[source_base + vector];
				const auto key = (static_cast<uint64_t>(source.shard_id) << 32U) | source.rowgroup_index;
				const auto found = rowgroup_bindings.find(key);
				image_vector_bindings.push_back(found == rowgroup_bindings.end()
				                                    ? std::numeric_limits<uint32_t>::max()
				                                    : found->second.first);
			}
		}
	}
	if (block_major_plan) {
		block_groups.reserve(block_major_plan->groups.size());
		for (const auto& source_group : block_major_plan->groups) {
			auto group = source_group;
			const auto key = (static_cast<uint64_t>(group.shard_id) << 32U) | group.rowgroup_index;
			const auto found = rowgroup_bindings.find(key);
			if (found == rowgroup_bindings.end()) {
				continue;
			}
			group.coefficient_binding_base = found->second.first;
			group.vector_remap_base        = found->second.second;
			block_groups.push_back(group);
		}
	}
	if (images.empty()) {
		return;
	}
	stats.planless_transform_selected_coefficient_count =
	    std::max(stats.planless_transform_selected_coefficient_count, selected_physical_coefficients.size());
	stats.planless_transform_dense_binding_equivalent_count += works.size() * kJpegDctCoefficientCount;
	if (sparse_transform) {
		stats.planless_transform_compact_binding_count += column_bindings.size();
	}
	record_planless_transform_resources(scratch, stats);
	const uint64_t blocks_per_image =
	    static_cast<uint64_t>(transform.y_output_width_blocks) * transform.y_output_height_blocks +
	    2U * static_cast<uint64_t>(transform.cbcr_output_width_blocks) * transform.cbcr_output_height_blocks;
	const uint64_t full_output_blocks = blocks_per_image * images.size();
	if (full_output_blocks > std::numeric_limits<unsigned>::max()) {
		throw std::runtime_error("JPEG DCT planless transform grid exceeds CUDA launch range");
	}
	uint64_t output_blocks = full_output_blocks;
	const uint32_t* active_output_blocks = nullptr;
	uint64_t active_output_blocks_per_image = 0U;
	uint64_t active_output_begin = 0U;
	if (block_major_plan) {
		if (scratch.host_planless_active_output_workset + 1U >=
		    scratch.host_planless_active_output_offsets.size()) {
			throw std::runtime_error("JPEG DCT block-major workset has no precomputed active-output slice");
		}
		active_output_begin = scratch.host_planless_active_output_offsets[
		    scratch.host_planless_active_output_workset];
		const auto active_output_end = scratch.host_planless_active_output_offsets[
		    scratch.host_planless_active_output_workset + 1U];
		if (active_output_begin > active_output_end ||
		    active_output_end > scratch.host_planless_active_output_blocks.size()) {
			throw std::runtime_error("JPEG DCT block-major active-output offsets are out of bounds");
		}
		output_blocks = active_output_end - active_output_begin;
		if (scratch.host_planless_repeated_image_count > 1U) {
			active_output_blocks_per_image = output_blocks;
			output_blocks *= scratch.host_planless_repeated_image_count;
		}
	}
	// Compact-v3 commonly contributes ~30K one-vector column bindings. Generic
	// pageable-to-device staging allocates an exact-size pinned buffer, so a
	// measured batch that is only a few rowgroups larger than warmup can cross a
	// power-of-two boundary and trigger fresh device and pinned allocations. The
	// workset is synchronized before this scratch is reused. Base the reserve on
	// the stable logical image count rather than the fluctuating current rowgroup
	// count: 16 rowgroups per image covers the compact-v3 training envelope while
	// retaining ordinary geometric growth for larger, unusual batches.
	if (image_major_plan != nullptr) {
		constexpr size_t kBindingReservePerImage = 16U * kJpegDctCoefficientCount;
		size_t           capacity_hint          = column_bindings.size();
		if (images.size() <= std::numeric_limits<size_t>::max() / kBindingReservePerImage) {
			capacity_hint = std::max(capacity_hint, images.size() * kBindingReservePerImage);
		}
		scratch.column_bindings.upload_with_persistent_pinned_staging(
		    column_bindings.data(), column_bindings.size(), stream, stats, capacity_hint);
	} else {
		scratch.column_bindings.upload(column_bindings.data(), column_bindings.size(), stream, stats);
	}
	if (!vector_remap.empty()) {
		scratch.planless_vector_remap.upload(vector_remap.data(), vector_remap.size(), stream, stats);
	}
	if (!image_vector_bindings.empty()) {
		scratch.planless_image_vector_bindings.upload(
		    image_vector_bindings.data(), image_vector_bindings.size(), stream, stats);
	}
	const bool upload_block_major_immutable =
	    block_major_plan &&
	    (scratch.uploaded_block_major_plan.lock().get() != block_major_plan.get() ||
	     scratch.planless_image_descriptors.needs_reallocation(images.size()) ||
	     scratch.block_major_rank_cells.needs_reallocation(block_major_plan->rank_cells.size()) ||
	     scratch.block_major_rank_payload.needs_reallocation(block_major_plan->rank_payload.size()));
	if (!block_major_plan || upload_block_major_immutable) {
		scratch.planless_image_descriptors.upload(images.data(), images.size(), stream, stats);
	}
	if (block_major_plan) {
		if (block_groups.empty() || block_major_plan->rank_cells.empty()) {
			throw std::runtime_error("JPEG DCT block-major planless descriptor is incomplete");
		}
		scratch.block_major_groups.upload(block_groups.data(), block_groups.size(), stream, stats);
		if (upload_block_major_immutable) {
			scratch.block_major_rank_cells.upload(
			    block_major_plan->rank_cells.data(), block_major_plan->rank_cells.size(), stream, stats);
			if (!block_major_plan->rank_payload.empty()) {
				scratch.block_major_rank_payload.upload(
				    block_major_plan->rank_payload.data(), block_major_plan->rank_payload.size(), stream, stats);
			}
			scratch.uploaded_block_major_plan = block_major_plan;
		}
		if (!scratch.planless_active_output_schedule_uploaded &&
		    !scratch.host_planless_active_output_blocks.empty()) {
			if (!scratch.host_split_down2.blocks.empty()) {
				scratch.split_down2_blocks.upload(
				    scratch.host_split_down2.blocks.data(), scratch.host_split_down2.blocks.size(), stream, stats);
				scratch.split_down2_source.ensure_capacity(scratch.host_split_down2.source_value_count, stream, stats);
				CUDA_SAFE_CALL(cudaMemsetAsync(scratch.split_down2_source.data,
				                               0,
				                               scratch.host_split_down2.source_value_count * sizeof(float),
				                               stream));
			}
			scratch.planless_active_output_blocks.upload(scratch.host_planless_active_output_blocks.data(),
			                                               scratch.host_planless_active_output_blocks.size(),
			                                               stream,
			                                               stats);
			if (!scratch.host_planless_image_indices.empty())
				scratch.planless_active_image_indices.upload(scratch.host_planless_image_indices.data(),
				                                             scratch.host_planless_image_indices.size(),
				                                             stream,
				                                             stats);
			if (!scratch.host_planless_output_groups.empty())
				scratch.planless_output_groups.upload(scratch.host_planless_output_groups.data(),
				                                      scratch.host_planless_output_groups.size(),
				                                      stream,
				                                      stats);
			scratch.planless_active_output_schedule_uploaded = true;
		}
		if (!scratch.host_planless_active_output_blocks.empty()) {
			active_output_blocks = scratch.planless_active_output_blocks.data + active_output_begin;
		}
	} else {
		scratch.uploaded_block_major_plan.reset();
	}
	if (output_blocks == 0U) {
		return;
	}
	if (sparse_transform &&
	    (!scratch.sparse_transform_plan_uploaded ||
	     scratch.uploaded_sparse_transform_plan_mask != selected_physical_mask ||
	     scratch.planless_sparse_transform_plans.needs_reallocation(2U))) {
		const std::array<JpegDctDeviceSparseTransformPlan, 2> plans {
		    build_sparse_transform_plan(selected_physical_mask, false),
		    build_sparse_transform_plan(selected_physical_mask, true),
		};
		scratch.planless_sparse_transform_plans.upload(plans.data(), plans.size(), stream, stats);
		scratch.uploaded_sparse_transform_plan_mask = selected_physical_mask;
		scratch.sparse_transform_plan_uploaded       = true;
	}
	if (scratch.transform_submission_gate) {
		auto gate = std::move(scratch.transform_submission_gate);
		gate->wait();
	}
	const bool identity_projection =
	    !transform.output_channels.empty() && std::all_of(images.begin(), images.end(), [](const auto& image) {
		    return std::all_of(std::begin(image.components), std::end(image.components), [](const auto& c) {
			    return c.present != 0 && c.x_up_factor == 1 && c.y_up_factor == 1 && c.x_down_factor == 1 &&
			           c.y_down_factor == 1;
		    });
	    });
	scratch.ensure_planless_transform_timing_events();
	scratch.planless_transform_start_event.record(stream);
	scratch.planless_transform_timing_in_flight = true;
	const uint32_t*                       active_image_indices      = nullptr;
	const JpegDctDeviceActiveOutputGroup* active_output_groups      = nullptr;
	size_t                                active_output_group_count = 0;
	if (!scratch.host_planless_output_groups.empty()) {
		const auto w              = scratch.host_planless_active_output_workset;
		const auto begin          = scratch.host_planless_group_offsets[w];
		const auto end            = scratch.host_planless_group_offsets[w + 1];
		active_output_group_count = end - begin;
		active_output_groups      = scratch.planless_output_groups.data + begin;
		active_image_indices      = scratch.planless_active_image_indices.data;
		active_output_blocks      = scratch.planless_active_output_blocks.data;
		const auto& last          = scratch.host_planless_output_groups[end - 1];
		output_blocks             = last.task_begin + uint64_t(last.block_count) * std::max(last.image_count, 1U);
	}
	const uint64_t launch_output_limit = transform_blocks_per_launch == 0
	                                         ? output_blocks
	                                         : std::min<uint64_t>(output_blocks, transform_blocks_per_launch);
	const auto*    ready_points        = block_major_plan && !scratch.output_ready_points.empty()
	                                         ? &scratch.output_ready_points[scratch.host_planless_active_output_workset]
	                                         : nullptr;
	size_t         ready_point         = 0;
	for (uint64_t offset = 0; offset < output_blocks;) {
		const auto task_limit =
		    ready_points && ready_point < ready_points->size() ? (*ready_points)[ready_point].task_end : output_blocks;
		auto     launch_output_blocks   = std::min<uint64_t>(launch_output_limit, task_limit - offset);
		uint64_t launch_logical_outputs = launch_output_blocks;
		if (scratch.planless_integer_upsample) {
			const auto launch =
			    plan_transform_launch(scratch.transform_work_runs[scratch.host_planless_active_output_workset],
			                          offset,
			                          task_limit,
			                          transform_blocks_per_launch);
			launch_output_blocks   = launch.first;
			launch_logical_outputs = launch.second;
		}
		const auto limited_cta_limit = transform_ctas_per_launch == 0
		                                   ? static_cast<uint64_t>(kLimitedPlanlessTransformCtasPerLaunch)
		                                   : static_cast<uint64_t>(transform_ctas_per_launch);
		const auto launch_ctas       = static_cast<unsigned>(
            transform_blocks_per_launch == 0 ? launch_output_blocks
                                             : std::min<uint64_t>(launch_output_blocks, limited_cta_limit));
		const auto identity_ctas = static_cast<unsigned>((launch_output_blocks + 255U) / 256U);
		const auto rgb_ctas      = static_cast<unsigned>((launch_output_blocks + 31U) / 32U);
		const auto actual_launch_ctas =
		    transform.rgb ? std::min(rgb_ctas, launch_ctas)
		    : identity_projection
		        ? (transform_blocks_per_launch == 0 ? identity_ctas
		                                            : std::min(identity_ctas, static_cast<unsigned>(limited_cta_limit)))
		        : launch_ctas;
		if (transform.rgb) {
			rgb_idct_kernel<<<actual_launch_ctas, 256, 0, stream>>>(
			    scratch.column_bindings.data,
			    scratch.planless_image_descriptors.data,
			    vector_remap.empty() ? nullptr : scratch.planless_vector_remap.data,
			    active_output_blocks,
			    active_output_blocks_per_image != 0,
			    active_image_indices,
			    active_output_groups,
			    active_output_group_count,
			    scratch.block_major_groups.data,
			    block_groups.size(),
			    scratch.block_major_rank_cells.data,
			    block_major_plan->rank_cells.size(),
			    scratch.block_major_rank_payload.data,
			    block_major_plan->rank_payload.size(),
			    images.size(),
			    offset,
			    launch_output_blocks,
			    quant_tables,
			    transform.rgb->resize == JpegDctRgbOutput::Resize::kBilinear256,
			    scratch.rgb_samples->get());
		} else if (scratch.planless_integer_upsample) {
			transformed_dct_grid_integer_upsample_kernel<<<dim3(actual_launch_ctas), dim3(128U), 0, stream>>>(
			    scratch.column_bindings.data,
			    scratch.planless_image_descriptors.data,
			    vector_remap.empty() ? nullptr : scratch.planless_vector_remap.data,
			    image_vector_bindings.empty() ? nullptr : scratch.planless_image_vector_bindings.data,
			    active_output_blocks,
			    active_output_blocks_per_image,
			    active_image_indices,
			    active_output_groups,
			    active_output_group_count,
			    block_major_plan ? scratch.block_major_groups.data : nullptr,
			    block_major_plan ? block_groups.size() : 0U,
			    block_major_plan ? scratch.block_major_rank_cells.data : nullptr,
			    block_major_plan ? block_major_plan->rank_cells.size() : 0U,
			    block_major_plan && !block_major_plan->rank_payload.empty() ? scratch.block_major_rank_payload.data
			                                                                : nullptr,
			    block_major_plan ? block_major_plan->rank_payload.size() : 0U,
			    selected_physical_mask,
			    sparse_transform ? scratch.planless_sparse_transform_plans.data : nullptr,
			    images.size(),
			    offset,
			    launch_output_blocks,
			    quant_tables,
			    phase_matrices,
			    transform.y_output_width_blocks,
			    transform.y_output_height_blocks,
			    transform.cbcr_output_width_blocks,
			    transform.cbcr_output_height_blocks,
			    transform.clamp_min,
			    transform.clamp_max,
			    y_accum,
			    cbcr_accum,
			    transform.output_channels.empty() ? nullptr : scratch.output_projection.data,
			    identity_projection);
		} else {
			transformed_dct_grid_planless_kernel<<<dim3(actual_launch_ctas),
			                                       dim3(identity_projection ? 256U : kPlanlessTransformThreadsPerCta),
			                                       0,
			                                       stream>>>(
			    scratch.column_bindings.data,
			    scratch.planless_image_descriptors.data,
			    vector_remap.empty() ? nullptr : scratch.planless_vector_remap.data,
			    image_vector_bindings.empty() ? nullptr : scratch.planless_image_vector_bindings.data,
			    active_output_blocks,
			    active_output_blocks_per_image,
			    active_image_indices,
			    active_output_groups,
			    active_output_group_count,
			    block_major_plan ? scratch.block_major_groups.data : nullptr,
			    block_major_plan ? block_groups.size() : 0U,
			    block_major_plan ? scratch.block_major_rank_cells.data : nullptr,
			    block_major_plan ? block_major_plan->rank_cells.size() : 0U,
			    block_major_plan && !block_major_plan->rank_payload.empty() ? scratch.block_major_rank_payload.data
			                                                                : nullptr,
			    block_major_plan ? block_major_plan->rank_payload.size() : 0U,
			    selected_physical_mask,
			    sparse_transform ? scratch.planless_sparse_transform_plans.data : nullptr,
			    images.size(),
			    offset,
			    launch_output_blocks,
			    quant_tables,
			    phase_matrices,
			    transform.y_output_width_blocks,
			    transform.y_output_height_blocks,
			    transform.cbcr_output_width_blocks,
			    transform.cbcr_output_height_blocks,
			    transform.clamp_min,
			    transform.clamp_max,
			    y_accum,
			    cbcr_accum,
			    transform.output_channels.empty() ? nullptr : scratch.output_projection.data,
			    identity_projection,
			    block_major_plan && !scratch.host_split_down2.blocks.empty() ? scratch.split_down2_blocks.data
			                                                                 : nullptr,
			    scratch.split_down2_source.data,
			    static_cast<uint32_t>(scratch.host_planless_active_output_workset));
		}

		CUDA_SAFE_CALL(cudaGetLastError());
		++stats.materialize_kernel_launch_count;
		++stats.planless_transform_kernel_launch_count;
		if (sparse_transform) {
			++stats.planless_transform_sparse_kernel_launch_count;
		} else {
			++stats.planless_transform_dense_kernel_launch_count;
		}
		stats.planless_transform_max_blocks_per_launch =
		    std::max(stats.planless_transform_max_blocks_per_launch, static_cast<size_t>(actual_launch_ctas));

		stats.planless_transform_max_output_blocks_per_launch = std::max(
		    stats.planless_transform_max_output_blocks_per_launch, static_cast<size_t>(launch_logical_outputs));
		offset += launch_output_blocks;
		while (ready_points && ready_point < ready_points->size() && (*ready_points)[ready_point].task_end == offset) {
			finish_projected_output_batch(
			    (*ready_points)[ready_point].output_batch, y_accum, scratch, transform, stats, stream);
			++ready_point;
		}
	}

	scratch.planless_transform_done_event.record(stream);
	// Image-major worksets own disjoint image descriptors, so their logical
	// batch cardinality is the sum across worksets. Every block-major workset
	// references the same compact batch descriptor table and only changes its
	// resident rowgroup bindings; summing here would count the same descriptors
	// once per bounded workset and falsely make the logical plan look larger.
	if (block_major_plan) {
		stats.planless_image_descriptor_count = std::max(stats.planless_image_descriptor_count, images.size());
	} else {
		stats.planless_image_descriptor_count += images.size();
	}
	const auto logical_output_blocks =
	    block_major_plan ? scratch.host_planless_output_block_counts[scratch.host_planless_active_output_workset]
	                     : output_blocks;
	stats.planless_transform_output_block_count += logical_output_blocks;
	if (sparse_transform)
		stats.planless_transform_sparse_output_block_count += logical_output_blocks;
	else
		stats.planless_transform_dense_output_block_count += logical_output_blocks;
	stats.device_mapping_fused = true;
}

void project_transformed_dct_grid_batch(const std::vector<BoundCoeffColumns>&   sources,
                                        const std::vector<DecodedRowgroupWork>& works,
                                        const std::vector<uint32_t>*            fixed_transform_item_order,
                                        const std::vector<uint32_t>*            fixed_transform_group_offsets,
                                        const uint16_t*                         quant_tables,
                                        const float*                            resize_weight_matrices,
                                        const JpegDctGridTransformSpec&         transform,
                                        float*                                  y_accum,
                                        float*                                  cbcr_accum,
                                        JpegDctDeviceScratch&                   scratch,
                                        JpegDctDeviceExecutionStats&            stats,
                                        cudaStream_t                            stream) {
	if (sources.empty() || works.empty()) {
		return;
	}
	if (quant_tables == nullptr || resize_weight_matrices == nullptr) {
		throw std::runtime_error("JPEG DCT fixed transform requires uploaded quantization tables and resize weights");
	}
	if (sources.size() != works.size()) {
		throw std::runtime_error("JPEG DCT fixed transform source/work count mismatch");
	}
	auto& column_bindings       = scratch.host_column_bindings;
	auto& source_order_items    = scratch.host_fixed_transform_items;
	auto& ordered_items         = scratch.host_ordered_fixed_transform_items;
	column_bindings.clear();
	source_order_items.clear();
	ordered_items.clear();

	size_t total_items = 0;
	for (const auto& work : works) {
		if (work.fixed_transform_items != nullptr) {
			total_items += work.fixed_transform_items->size();
		}
	}
	const bool deterministic = fixed_transform_item_order != nullptr && fixed_transform_group_offsets != nullptr &&
	                           !fixed_transform_item_order->empty();
	if (deterministic &&
	    (fixed_transform_item_order->size() != total_items || fixed_transform_group_offsets->size() < 2U ||
	     fixed_transform_group_offsets->front() != 0U || fixed_transform_group_offsets->back() != total_items)) {
		throw std::runtime_error("JPEG DCT deterministic fixed-transform plan does not match decoded items");
	}
	auto& transform_items = deterministic ? ordered_items : source_order_items;
	column_bindings.reserve(works.size() * kJpegDctCoefficientCount);
	if (deterministic) {
		transform_items.resize(total_items);
	} else {
		transform_items.reserve(total_items);
	}
	size_t flat_item_index = 0;
	for (size_t source_idx = 0; source_idx < works.size(); ++source_idx) {
		const auto& source = sources[source_idx];
		const auto& work   = works[source_idx];
		std::array<uint32_t, kJpegDctCoefficientCount> binding_index_by_physical {};
		const auto binding_base = static_cast<uint32_t>(column_bindings.size());
		append_dense_column_bindings(source, column_bindings, binding_index_by_physical);
		if (work.fixed_transform_items == nullptr) {
			continue;
		}
		for (const auto& item : *work.fixed_transform_items) {
			const auto device_item =
			    JpegDctDeviceFixedTransformBatchItem {binding_base,
			                                          item.row_in_rowgroup,
				                                          item.output_block_index,
				                                          item.component,
				                                          static_cast<uint8_t>(item.zigzag_columns ? 1U : 0U),
				                                          static_cast<uint8_t>(item.horizontal_flip ? 1U : 0U),
				                                          item.x_factor,
			                                          item.y_factor,
			                                          item.x_subblock,
			                                          item.y_subblock,
			                                          static_cast<uint8_t>(item.x_upsample ? 1U : 0U),
			                                          static_cast<uint8_t>(item.y_upsample ? 1U : 0U),
			                                          item.x_up_factor,
			                                          item.y_up_factor,
			                                          item.x_down_factor,
			                                          item.y_down_factor,
			                                          item.quant_table_index,
			                                          item.x_weight_matrix_index,
			                                          item.y_weight_matrix_index};
			if (deterministic) {
				const auto ordered_index = (*fixed_transform_item_order)[flat_item_index];
				if (ordered_index >= transform_items.size()) {
					throw std::runtime_error("JPEG DCT deterministic fixed-transform permutation is out of range");
				}
				transform_items[ordered_index] = device_item;
			} else {
				transform_items.push_back(device_item);
			}
			++flat_item_index;
		}
	}
	if (transform_items.empty()) {
		return;
	}
	// The deterministic grouped kernel uses one thread per coefficient in a
	// composed factor-2 16x16 source block. Its generic fallback keeps only the
	// first 64 lanes active while all lanes participate in barriers.
	constexpr unsigned kGroupedThreads = 256;
	constexpr unsigned kSourceThreads  = 64;
	scratch.column_bindings.upload(column_bindings.data(), column_bindings.size(), stream, stats);
	scratch.batch_fixed_transform_items.upload(transform_items.data(), transform_items.size(), stream, stats);
	const dim3 block(deterministic ? kGroupedThreads : kSourceThreads);
	if (deterministic) {
		scratch.fixed_transform_group_offsets.upload(
		    fixed_transform_group_offsets->data(), fixed_transform_group_offsets->size(), stream, stats);
		const size_t group_count = fixed_transform_group_offsets->size() - 1U;
		const dim3   grid(static_cast<unsigned>(group_count));
		transformed_dct_grid_grouped_kernel<<<grid, block, 0, stream>>>(scratch.column_bindings.data,
		                                                                scratch.batch_fixed_transform_items.data,
		                                                                scratch.fixed_transform_group_offsets.data,
		                                                                group_count,
		                                                                quant_tables,
		                                                                resize_weight_matrices,
		                                                                transform.clamp_min,
		                                                                transform.clamp_max,
		                                                                y_accum,
		                                                                cbcr_accum);
	} else {
		const dim3 grid(static_cast<unsigned>(transform_items.size()));
		transformed_dct_grid_sources_kernel<<<grid, block, 0, stream>>>(scratch.column_bindings.data,
		                                                                scratch.batch_fixed_transform_items.data,
		                                                                transform_items.size(),
		                                                                quant_tables,
		                                                                resize_weight_matrices,
		                                                                transform.clamp_min,
		                                                                transform.clamp_max,
		                                                                y_accum,
		                                                                cbcr_accum);
	}
	CUDA_SAFE_CALL(cudaGetLastError());
	++stats.materialize_kernel_launch_count;
	stats.fixed_transform_item_count += transform_items.size();
}

    void gather_cached_rowgroups_batch(const std::vector<JpegDctDeviceCachedGatherBatchItem>& items,
	                                   int16_t*                                               output,
	                                   JpegDctDeviceScratch&                                  scratch,
	                                   JpegDctDeviceExecutionStats&                           stats,
	                                   cudaStream_t                                           stream) {
	if (items.empty()) {
		return;
	}

	scratch.cached_gather_items.upload(items.data(), items.size(), stream, stats);
	constexpr unsigned kThreads = 256;
	const size_t       total    = items.size() * 64U;
	const dim3         block(kThreads);
	const dim3         grid(static_cast<unsigned>((total + kThreads - 1U) / kThreads));
	gather_cached_dct_blocks_batch_kernel<<<grid, block, 0, stream>>>(
	    scratch.cached_gather_items.data, items.size(), output);
	CUDA_SAFE_CALL(cudaGetLastError());
		++stats.gather_kernel_launch_count;
		++stats.cached_gather_kernel_launch_count;
	}

void gather_decoded_rowgroup_batch(const std::vector<BoundCoeffColumns>&   sources,
                                   const std::vector<DecodedRowgroupWork>& works,
                                   const std::vector<uint8_t>&             selected_coefficients,
                                   int16_t*                                output,
                                   JpegDctDeviceScratch&                   scratch,
                                   JpegDctDeviceExecutionStats&            stats,
                                   cudaStream_t                            stream) {
	if (sources.empty() || works.empty()) {
		return;
	}
	if (sources.size() != works.size()) {
		throw std::runtime_error("JPEG DCT decoded gather source/work count mismatch");
	}

	auto& column_bindings = scratch.host_column_bindings;
	auto& gather_items    = scratch.host_decoded_gather_items;
	column_bindings.clear();
	gather_items.clear();

	size_t total_gather_items = 0;
	for (const auto& work : works) {
		if (work.gather_items != nullptr) {
			total_gather_items += work.gather_items->size();
		}
	}
	const size_t coefficients_per_block = selected_coefficients.size();
	column_bindings.reserve(works.size() * coefficients_per_block);
	gather_items.reserve(total_gather_items);

	for (size_t source_idx = 0; source_idx < works.size(); ++source_idx) {
		const auto&                                    source = sources[source_idx];
		const auto&                                    work   = works[source_idx];
		std::array<uint32_t, kJpegDctCoefficientCount> binding_index_by_physical {};
		append_compact_column_bindings(source, selected_coefficients, column_bindings, binding_index_by_physical);
		if (work.gather_items == nullptr) {
			continue;
		}
		if (source_idx > std::numeric_limits<uint32_t>::max()) {
			throw std::runtime_error("JPEG DCT decoded gather source index overflow");
		}
		for (const auto& item : *work.gather_items) {
			gather_items.push_back(JpegDctDeviceDecodedGatherBatchItem {
			    static_cast<uint32_t>(source_idx), item.row_in_rowgroup, item.output_block_index});
		}
	}
	if (gather_items.empty()) {
		return;
	}

	constexpr unsigned kThreads = 256;
	scratch.column_bindings.upload(column_bindings.data(), column_bindings.size(), stream, stats);
	scratch.decoded_gather_items.upload(gather_items.data(), gather_items.size(), stream, stats);
	const size_t total = gather_items.size() * coefficients_per_block;
	const dim3   block(kThreads);
	const dim3   grid(static_cast<unsigned>((total + kThreads - 1U) / kThreads));
	gather_decoded_dct_blocks_batch_kernel<<<grid, block, 0, stream>>>(scratch.column_bindings.data,
	                                                                   scratch.decoded_gather_items.data,
	                                                                   gather_items.size(),
	                                                                   coefficients_per_block,
	                                                                   output);
	CUDA_SAFE_CALL(cudaGetLastError());
	++stats.gather_kernel_launch_count;
	stats.gather_item_count += gather_items.size();
	stats.decoded_gather_item_count += gather_items.size();
}

void project_decoded_ycbcr_grid_batch(const std::vector<BoundCoeffColumns>&   sources,
                                      const std::vector<DecodedRowgroupWork>& works,
                                      const bool                              use_dense_bindings,
                                      int16_t*                                y_output,
                                      int16_t*                                cbcr_output,
                                      float*                                  y_accum,
                                      float*                                  cbcr_accum,
                                      JpegDctDeviceScratch&                   scratch,
                                      JpegDctDeviceExecutionStats&            stats,
                                      cudaStream_t                            stream) {
	if (sources.empty() || works.empty()) {
		return;
	}
	if (sources.size() != works.size()) {
		throw std::runtime_error("JPEG DCT YCbCr-grid projection source/work count mismatch");
	}

	auto& column_bindings  = scratch.host_column_bindings;
	auto& projection_items = scratch.host_projection_items;
	column_bindings.clear();
	projection_items.clear();
	const auto build_start = Clock::now();

	size_t total_projection_items = 0;
	size_t total_active_columns   = 0;
	for (const auto& work : works) {
		if (work.projection_items != nullptr) {
			total_projection_items += work.projection_items->size();
		}
		total_active_columns +=
		    use_dense_bindings ? kJpegDctCoefficientCount : work.active_physical_coefficients.size();
	}
	column_bindings.reserve(total_active_columns);
	projection_items.reserve(total_projection_items);

	for (size_t source_idx = 0; source_idx < works.size(); ++source_idx) {
		const auto& source = sources[source_idx];
		const auto& work   = works[source_idx];
		std::array<uint32_t, kJpegDctCoefficientCount> binding_index_by_physical {};
		if (use_dense_bindings) {
			append_dense_column_bindings(source, column_bindings, binding_index_by_physical);
		} else {
			append_compact_column_bindings(
			    source, work.active_physical_coefficients, column_bindings, binding_index_by_physical);
		}
		if (work.projection_items == nullptr) {
			continue;
		}
		for (const auto& item : *work.projection_items) {
			const auto physical_coeff = static_cast<size_t>(item.physical_coefficient_column_id);
			if (physical_coeff >= binding_index_by_physical.size() ||
			    binding_index_by_physical[physical_coeff] == std::numeric_limits<uint32_t>::max()) {
				throw std::runtime_error("JPEG DCT YCbCr-grid projection references an unbound physical column");
			}
			projection_items.push_back(JpegDctDeviceProjectionBatchItem {binding_index_by_physical[physical_coeff],
			    item.row_in_rowgroup,
			    item.output_block_index,
			    item.selected_coefficient_slot,
			    item.logical_coefficient_id,
			    item.physical_coefficient_column_id,
			    item.output_coefficient_id,
			    item.output_grid_tensor,
			    item.weight});
		}
	}
	if (projection_items.empty()) {
		stats.projection_item_build_ms += elapsed_ms(build_start, Clock::now());
		return;
	}
	stats.projection_item_build_ms += elapsed_ms(build_start, Clock::now());

	constexpr unsigned kThreads = 256;
	scratch.column_bindings.upload(column_bindings.data(), column_bindings.size(), stream, stats);
	scratch.batch_projection_items.upload(projection_items.data(), projection_items.size(), stream, stats);
	const dim3 block(kThreads);
	const dim3 grid(static_cast<unsigned>((projection_items.size() + kThreads - 1U) / kThreads));
	project_dct_ycbcr_grid_batch_kernel<<<grid, block, 0, stream>>>(scratch.column_bindings.data,
	    scratch.batch_projection_items.data,
	    projection_items.size(),
	    y_output,
	    cbcr_output,
	    y_accum,
	    cbcr_accum);
	CUDA_SAFE_CALL(cudaGetLastError());
	++stats.materialize_kernel_launch_count;
	++stats.project_decoded_ycbcr_grid_launch_count;
	stats.projection_item_count += projection_items.size();
	stats.decoded_projection_item_count += projection_items.size();
	stats.jpeg_dct_projection_items_materialized += projection_items.size();
}

void materialize_dense_rowgroup_batch(const std::vector<JpegDctDeviceMaterializeBatchItem>& items,
                                      JpegDctDeviceScratch&                                 scratch,
                                      JpegDctDeviceExecutionStats&                          stats,
                                      cudaStream_t                                          stream) {
	if (items.empty()) {
		return;
	}
	// Reuses the column pointer/source scratch uploaded for the preceding batch projection on this stream.
	constexpr unsigned kThreads = 256;
	scratch.batch_materialize_items.upload(items.data(), items.size(), stream, stats);
	uint32_t max_rows = 0;
	for (const auto& item : items) {
		max_rows = std::max(max_rows, item.row_count);
	}
	if (max_rows == 0) {
		return;
	}
	const size_t total = static_cast<size_t>(max_rows) * 64U;
	const dim3   block(kThreads);
	const dim3   grid(static_cast<unsigned>((total + kThreads - 1U) / kThreads), static_cast<unsigned>(items.size()));
	materialize_dense_dct_rowgroup_batch_kernel<<<grid, block, 0, stream>>>(
	    scratch.column_bindings.data, scratch.batch_materialize_items.data, items.size());
	CUDA_SAFE_CALL(cudaGetLastError());
	++stats.materialize_kernel_launch_count;
}

void round_fixed_ycbcr_grid_outputs(float*                          y_accum,
                                    float*                          cbcr_accum,
                                    int16_t*                        y_output,
                                    int16_t*                        cbcr_output,
                                    const size_t                    y_count,
                                    const size_t                    cbcr_count,
                                    JpegDctDeviceScratch&           scratch,
                                    JpegDctDeviceExecutionStats&    stats,
                                    fastlens::memory::CudaEvent&        timing_start_event,
                                    fastlens::memory::CudaEvent&        completion_event,
                                    const JpegDctGridTransformSpec& transform) {
	constexpr unsigned kThreads     = 256;
	const bool         float_output = transform.output_data_type == JpegDctGridOutputDataType::kFloat32;
	const bool         launch_y     = y_accum != nullptr && y_count != 0 && (float_output || y_output != nullptr);
	const bool launch_cbcr = cbcr_accum != nullptr && cbcr_count != 0 && (float_output || cbcr_output != nullptr);
	if (!launch_y && !launch_cbcr) {
		return;
	}
	const size_t       active_y_count    = launch_y ? y_count : 0U;
	const size_t       active_cbcr_count = launch_cbcr ? cbcr_count : 0U;
	const size_t       total_count       = active_y_count + active_cbcr_count;
	const cudaStream_t stream            = scratch.stream_for_fixed_grid_rounding();
	scratch.make_stream_wait_for_output_initialization(stream);
	if (scratch.decoded_batch_cleanup_pending) {
		CUDA_SAFE_CALL(cudaStreamWaitEvent(stream, scratch.decoded_batch_gather_done.get(), 0));
	}
	timing_start_event.create();
	completion_event.create();
	timing_start_event.record(stream);
	const dim3 block(kThreads);
	const dim3 grid(static_cast<unsigned>((total_count + kThreads - 1U) / kThreads));
	if (transform.rgb) {
		launch_rgb_output(scratch.rgb_samples->get(),
		                  scratch.planless_image_descriptors.data,
		                  *transform.rgb,
		                  y_accum,
		                  scratch.host_planless_image_descriptors.size(),
		                  stream);
	} else if (scratch.output_ready_events != nullptr) {
		for (size_t batch = 0; batch < scratch.output_ready_recorded.size(); ++batch)
			if (!scratch.output_ready_recorded[batch])
				finish_projected_output_batch(batch, y_accum, scratch, transform, stats, stream);
	} else if (!transform.output_channels.empty() && !scratch.finalize_projection_on_store) {
		finalize_projected_dct_kernel<<<grid, block, 0, stream>>>(y_accum,
		                                                          active_y_count,
		                                                          static_cast<size_t>(transform.y_output_width_blocks) *
		                                                              transform.y_output_height_blocks,
		                                                          scratch.output_projection.data,
		                                                          transform.output_add,
		                                                          transform.output_scale,
		                                                          transform.output_divide,
		                                                          transform.output_shift,
		                                                          false);
	} else if (transform.output_channels.empty() && float_output) {
		round_affine_dct_grid_accum_pair_kernel<<<grid, block, 0, stream>>>(y_accum,
		                                                                    active_y_count,
		                                                                    cbcr_accum,
		                                                                    active_cbcr_count,
		                                                                    transform.output_add,
		                                                                    transform.output_scale,
		                                                                    transform.output_divide,
		                                                                    transform.output_shift);
	} else if (transform.output_channels.empty()) {
		round_dct_grid_accum_pair_kernel<<<grid, block, 0, stream>>>(
		    y_accum, active_y_count, cbcr_accum, active_cbcr_count, y_output, cbcr_output);
	}
	CUDA_SAFE_CALL(cudaGetLastError());
	if (!scratch.finalize_projection_on_store && scratch.output_ready_events == nullptr) {
		++stats.materialize_kernel_launch_count;
		++stats.fixed_grid_finalize_kernel_launch_count;
	}
	completion_event.record(stream);
	++stats.fixed_grid_round_event_handoff_count;
}

size_t decoded_rowgroup_bytes(const size_t rows) {
	return rows * 64U * sizeof(int16_t);
}

void refresh_runtime_policy_summary(JpegDctDeviceExecutionStats& stats) {
	if (stats.runtime_policy_selected_rowgroups == 0 && stats.runtime_policy_full_rowgroups == 0) {
		stats.runtime_policy_decision = "none";
	} else if (stats.runtime_policy_selected_rowgroups != 0 && stats.runtime_policy_full_rowgroups != 0) {
		stats.runtime_policy_decision = "mixed";
	} else if (stats.runtime_policy_selected_rowgroups != 0) {
		stats.runtime_policy_decision = "selected-vector";
	} else {
		stats.runtime_policy_decision = "full-rowgroup";
	}
	stats.runtime_policy_reason = "selected=" + std::to_string(stats.runtime_policy_selected_rowgroups) +
	                              ",full=" + std::to_string(stats.runtime_policy_full_rowgroups) +
	                              ",tail_full=" + std::to_string(stats.runtime_policy_tail_full_rowgroups) +
	                              ",ratio_full=" + std::to_string(stats.runtime_policy_ratio_full_rowgroups) +
	                              ",low_saving_full=" + std::to_string(stats.runtime_policy_low_saving_full_rowgroups) +
	                              ",forced_full=" + std::to_string(stats.runtime_policy_forced_full_rowgroups) +
	                              ",forced_selected=" + std::to_string(stats.runtime_policy_forced_selected_rowgroups) +
	                              ",max_selected_ratio=" + std::to_string(kMaxSelectedVectorRatioForPushdown) +
	                              ",min_saved_vectors=" + std::to_string(kMinSavedVectorsForPushdown);
}

void record_runtime_policy(const JpegDctRuntimePolicyResult policy, JpegDctDeviceExecutionStats& stats) {
	if (policy.decision == JpegDctRuntimePolicyDecision::kSelectedVectors) {
		++stats.runtime_policy_selected_rowgroups;
	} else {
		++stats.runtime_policy_full_rowgroups;
	}
	switch (policy.reason) {
	case JpegDctRuntimePolicyReason::kCropSavesEnoughVectors:
		break;
	case JpegDctRuntimePolicyReason::kTailChunkWouldOverrun:
		++stats.runtime_policy_tail_full_rowgroups;
		break;
	case JpegDctRuntimePolicyReason::kSelectedCoversMostVectors:
		++stats.runtime_policy_ratio_full_rowgroups;
		break;
	case JpegDctRuntimePolicyReason::kSavingsTooSmall:
		++stats.runtime_policy_low_saving_full_rowgroups;
		break;
	case JpegDctRuntimePolicyReason::kForcedFullRowgroup:
		++stats.runtime_policy_forced_full_rowgroups;
		break;
	case JpegDctRuntimePolicyReason::kForcedSelectedVectors:
		++stats.runtime_policy_forced_selected_rowgroups;
		break;
	}
}

DecodedRowgroupWork
prepare_decoded_rowgroup_work_from_materialized(fastlens::execution::Rowgroup               rowgroup,
                                                uint32_t                                shard_id,
                                                const JpegDctDeviceRowgroupPlan&        rowgroup_plan,
                                                const std::vector<uint8_t>&             selected_coefficients,
                                                const JpegDctCoefficientSelectionShape& selection_shape,
                                                bool                                    force_projection,
                                                unsigned                                decode_unpack_n_vectors,
                                                JpegDctDeviceDecodedRowgroupCache*      cache,
                                                JpegDctDeviceExecutionStats&            execution_stats);

struct DecodedRowgroupReadResult {
	fastlens::execution::Rowgroup         rowgroup {};
	fastlens::format::ZeroCopyReadTiming io_timing {};
};

class ActualTransientMemoryTracker final : public std::enable_shared_from_this<ActualTransientMemoryTracker> {
public:
	struct Snapshot {
		size_t current_chunk_compressed_peak_bytes = 0U;
		size_t next_chunk_compressed_peak_bytes = 0U;
		size_t compressed_backing_live_peak_bytes = 0U;
		size_t decoded_arena_used_peak_bytes = 0U;
		size_t decoded_arena_capacity_peak_bytes = 0U;
		size_t split_source_used_peak_bytes         = 0U;
		size_t split_source_capacity_peak_bytes     = 0U;
		size_t split_metadata_used_peak_bytes       = 0U;
		size_t split_metadata_capacity_peak_bytes   = 0U;
		size_t ring_fixed_buffer_peak_bytes = 0U;
		size_t active_schedule_peak_bytes = 0U;
		size_t kernel_referenced_backing_peak_bytes = 0U;
		size_t total_used_high_water_bytes = 0U;
		size_t total_allocated_high_water_bytes = 0U;
	};

	std::shared_ptr<void> acquire_compressed_backing(const size_t bytes) {
		if (bytes == 0U) {
			return {};
		}
		{
			std::lock_guard<std::mutex> guard(mutex_);
			compressed_live_bytes_ = checked_add(compressed_live_bytes_, bytes, "compressed backing");
			metrics_.compressed_backing_live_peak_bytes =
			    std::max(metrics_.compressed_backing_live_peak_bytes, compressed_live_bytes_);
			update_high_water_locked();
		}
		struct Lease {
			std::shared_ptr<ActualTransientMemoryTracker> tracker;
			size_t bytes = 0U;
			Lease(std::shared_ptr<ActualTransientMemoryTracker> tracker_in, const size_t bytes_in)
			    : tracker(std::move(tracker_in)), bytes(bytes_in) {}
			Lease(const Lease&) = delete;
			Lease& operator=(const Lease&) = delete;
			~Lease() { tracker->release_compressed_backing(bytes); }
		};
		return std::shared_ptr<void>(new Lease(shared_from_this(), bytes));
	}

	void record_chunk_bytes(const size_t bytes, const bool was_prefetched_as_next) {
		std::lock_guard<std::mutex> guard(mutex_);
		metrics_.current_chunk_compressed_peak_bytes =
		    std::max(metrics_.current_chunk_compressed_peak_bytes, bytes);
		if (was_prefetched_as_next) {
			metrics_.next_chunk_compressed_peak_bytes =
			    std::max(metrics_.next_chunk_compressed_peak_bytes, bytes);
		}
	}

	void set_decode_arena(const size_t used_bytes, const size_t capacity_bytes) {
		std::lock_guard<std::mutex> guard(mutex_);
		decoded_arena_used_bytes_ = used_bytes;
		decoded_arena_capacity_bytes_ = std::max(decoded_arena_capacity_bytes_, capacity_bytes);
		metrics_.decoded_arena_used_peak_bytes =
		    std::max(metrics_.decoded_arena_used_peak_bytes, decoded_arena_used_bytes_);
		metrics_.decoded_arena_capacity_peak_bytes =
		    std::max(metrics_.decoded_arena_capacity_peak_bytes, decoded_arena_capacity_bytes_);
		update_high_water_locked();
	}

	void set_split_buffers(const size_t source_used,
	                       const size_t source_capacity,
	                       const size_t metadata_used,
	                       const size_t metadata_capacity) {
		std::lock_guard<std::mutex> guard(mutex_);
		split_used_bytes_                     = checked_add(source_used, metadata_used, "split used");
		split_capacity_bytes_                 = checked_add(source_capacity, metadata_capacity, "split capacity");
		metrics_.split_source_used_peak_bytes = std::max(metrics_.split_source_used_peak_bytes, source_used);
		metrics_.split_source_capacity_peak_bytes =
		    std::max(metrics_.split_source_capacity_peak_bytes, source_capacity);
		metrics_.split_metadata_used_peak_bytes = std::max(metrics_.split_metadata_used_peak_bytes, metadata_used);
		metrics_.split_metadata_capacity_peak_bytes =
		    std::max(metrics_.split_metadata_capacity_peak_bytes, metadata_capacity);
		update_high_water_locked();
	}

	void clear_decode_arena_used() noexcept {
		std::lock_guard<std::mutex> guard(mutex_);
		decoded_arena_used_bytes_ = 0U;
		update_high_water_locked_noexcept();
	}

	void set_active_schedule_bytes(const size_t bytes) {
		std::lock_guard<std::mutex> guard(mutex_);
		active_schedule_bytes_ = bytes;
		metrics_.active_schedule_peak_bytes = std::max(metrics_.active_schedule_peak_bytes, bytes);
		update_high_water_locked();
	}

	void record_active_schedule_build_peak(const size_t bytes) {
		std::lock_guard<std::mutex> guard(mutex_);
		metrics_.active_schedule_peak_bytes = std::max(metrics_.active_schedule_peak_bytes, bytes);
		update_high_water_with_schedule_locked(bytes);
	}

	void add_ring_fixed_buffer_bytes(const size_t bytes) {
		if (bytes == 0U) {
			return;
		}
		std::lock_guard<std::mutex> guard(mutex_);
		ring_fixed_buffer_bytes_ = checked_add(ring_fixed_buffer_bytes_, bytes, "ring fixed buffer");
		metrics_.ring_fixed_buffer_peak_bytes =
		    std::max(metrics_.ring_fixed_buffer_peak_bytes, ring_fixed_buffer_bytes_);
		update_high_water_locked();
	}

	void set_kernel_referenced_backing(const size_t bytes) {
		std::lock_guard<std::mutex> guard(mutex_);
		kernel_referenced_backing_bytes_ = bytes;
		metrics_.kernel_referenced_backing_peak_bytes =
		    std::max(metrics_.kernel_referenced_backing_peak_bytes, bytes);
		// Kernel-referenced backing is a subset of compressed_live_bytes_ and
		// is therefore intentionally not added to the total a second time.
		update_high_water_locked();
	}

	void clear_kernel_referenced_backing() noexcept {
		std::lock_guard<std::mutex> guard(mutex_);
		kernel_referenced_backing_bytes_ = 0U;
		update_high_water_locked_noexcept();
	}

	Snapshot snapshot() const {
		std::lock_guard<std::mutex> guard(mutex_);
		return metrics_;
	}

private:
	static size_t checked_add(const size_t lhs, const size_t rhs, const char* const label) {
		if (rhs > std::numeric_limits<size_t>::max() - lhs) {
			throw std::overflow_error(std::string("actual transient ") + label + " byte count overflow");
		}
		return lhs + rhs;
	}

	void release_compressed_backing(const size_t bytes) noexcept {
		std::lock_guard<std::mutex> guard(mutex_);
		compressed_live_bytes_ = bytes <= compressed_live_bytes_ ? compressed_live_bytes_ - bytes : 0U;
		update_high_water_locked_noexcept();
	}

	void update_high_water_locked() {
		const auto used = checked_add(checked_add(compressed_live_bytes_, decoded_arena_used_bytes_, "used"),
		                              checked_add(checked_add(active_schedule_bytes_, ring_fixed_buffer_bytes_, "used"),
		                                          split_used_bytes_,
		                                          "used"),
		                              "used");
		const auto allocated =
		    checked_add(checked_add(compressed_live_bytes_, decoded_arena_capacity_bytes_, "allocated"),
		                checked_add(checked_add(active_schedule_bytes_, ring_fixed_buffer_bytes_, "allocated"),
		                            split_capacity_bytes_,
		                            "allocated"),
		                "allocated");
		metrics_.total_used_high_water_bytes = std::max(metrics_.total_used_high_water_bytes, used);
		metrics_.total_allocated_high_water_bytes =
		    std::max(metrics_.total_allocated_high_water_bytes, allocated);
	}

	void update_high_water_with_schedule_locked(const size_t schedule_bytes) {
		const auto used =
		    checked_add(checked_add(compressed_live_bytes_, decoded_arena_used_bytes_, "schedule-build used"),
		                checked_add(checked_add(schedule_bytes, ring_fixed_buffer_bytes_, "schedule-build used"),
		                            split_used_bytes_,
		                            "schedule-build used"),
		                "schedule-build used");
		const auto allocated =
		    checked_add(checked_add(compressed_live_bytes_, decoded_arena_capacity_bytes_, "schedule-build allocated"),
		                checked_add(checked_add(schedule_bytes, ring_fixed_buffer_bytes_, "schedule-build allocated"),
		                            split_capacity_bytes_,
		                            "schedule-build allocated"),
		                "schedule-build allocated");
		metrics_.total_used_high_water_bytes = std::max(metrics_.total_used_high_water_bytes, used);
		metrics_.total_allocated_high_water_bytes =
		    std::max(metrics_.total_allocated_high_water_bytes, allocated);
	}

	void update_high_water_locked_noexcept() noexcept {
		const auto saturating_add = [](const size_t lhs, const size_t rhs) {
			return rhs > std::numeric_limits<size_t>::max() - lhs
			           ? std::numeric_limits<size_t>::max()
			           : lhs + rhs;
		};
		const auto used = saturating_add(
		    saturating_add(compressed_live_bytes_, decoded_arena_used_bytes_),
		    saturating_add(saturating_add(active_schedule_bytes_, ring_fixed_buffer_bytes_), split_used_bytes_));
		const auto allocated = saturating_add(
		    saturating_add(compressed_live_bytes_, decoded_arena_capacity_bytes_),
		    saturating_add(saturating_add(active_schedule_bytes_, ring_fixed_buffer_bytes_), split_capacity_bytes_));
		metrics_.total_used_high_water_bytes = std::max(metrics_.total_used_high_water_bytes, used);
		metrics_.total_allocated_high_water_bytes =
		    std::max(metrics_.total_allocated_high_water_bytes, allocated);
	}

	mutable std::mutex mutex_;
	Snapshot metrics_ {};
	size_t compressed_live_bytes_ = 0U;
	size_t decoded_arena_used_bytes_ = 0U;
	size_t decoded_arena_capacity_bytes_ = 0U;
	size_t             split_used_bytes_                = 0U;
	size_t             split_capacity_bytes_            = 0U;
	size_t ring_fixed_buffer_bytes_ = 0U;
	size_t active_schedule_bytes_ = 0U;
	size_t kernel_referenced_backing_bytes_ = 0U;
};

bool recoverable_pinned_allocation_error(const fastlens::memory::CudaError& error) noexcept {
	return error.code() == cudaErrorMemoryAllocation || error.code() == cudaErrorNotSupported ||
	       error.code() == cudaErrorNoDevice || error.code() == cudaErrorInsufficientDriver ||
	       error.code() == cudaErrorInitializationError || error.code() == cudaErrorSystemDriverMismatch;
}

fastlens::format::ZeroCopyRowgroup read_full_rowgroup_zero_copy(fastlens::format::FlsReader&          rdr,
    const size_t             rowgroup_index,
    const bool               use_pinned_backing,
                                                            const std::vector<uint8_t>* const selected_coefficients,
    fastlens::format::ZeroCopyReadTiming* const timing) {
	if (!use_pinned_backing) {
		return selected_coefficients == nullptr
		           ? rdr.read_rowgroup_zero_copy(rowgroup_index, timing)
		           : rdr.read_rowgroup_zero_copy_selected_columns(rowgroup_index, *selected_coefficients, timing);
	}

	const size_t storage_bytes = rdr.rowgroup_storage_bytes(rowgroup_index);
	if (storage_bytes == 0U) {
		// Match the ordinary FlsReader zero-copy entry points: an empty rowgroup
		// has no backing allocation, pinned or otherwise.  alloc_pinned(0)
		// intentionally returns nullptr, which is not an allocation failure.
		return selected_coefficients == nullptr
		           ? rdr.read_rowgroup_zero_copy(rowgroup_index, timing)
		           : rdr.read_rowgroup_zero_copy_selected_columns(
		                 rowgroup_index, *selected_coefficients, timing);
	}
	void*        pinned_raw    = nullptr;
	try {
		pinned_raw = fastlens::memory::DevicePool::instance().alloc_pinned(storage_bytes);
	} catch (const fastlens::memory::CudaError& error) {
		if (!recoverable_pinned_allocation_error(error)) {
			throw;
		}
		return rdr.read_rowgroup_zero_copy(rowgroup_index, timing);
	}
	if (pinned_raw == nullptr) {
		throw std::runtime_error("JPEG DCT pinned rowgroup allocation returned null");
	}
	auto pinned_owner = std::shared_ptr<void>(pinned_raw, [](void* ptr) {
		if (ptr == nullptr) {
			return;
		}
		try {
			fastlens::memory::DevicePool::instance().release_pinned(ptr);
		} catch (const std::exception& e) {
			std::fprintf(stderr, "JPEG DCT pinned rowgroup release failed: %s\n", e.what());
		}
	});
	return selected_coefficients == nullptr
	           ? rdr.read_rowgroup_zero_copy_into(rowgroup_index,
	                                              std::move(pinned_owner),
	                                              reinterpret_cast<std::byte*>(pinned_raw),
	                                              storage_bytes,
	                                              /*backing_is_pinned=*/true,
	                                              timing)
	           : rdr.read_rowgroup_zero_copy_selected_columns_into(rowgroup_index,
	                                                               *selected_coefficients,
	                                        std::move(pinned_owner),
	                                        reinterpret_cast<std::byte*>(pinned_raw),
	                                        storage_bytes,
	                                        /*backing_is_pinned=*/true,
	                                        timing);
}

DecodedRowgroupReadResult read_decoded_rowgroup(fastlens::format::FlsReader&         rdr,
                                                const JpegDctDeviceRowgroupPlan& rowgroup_plan,
                                                const std::vector<uint8_t>&               selected_coefficients,
	                                            const unsigned                   decode_unpack_n_vectors,
	                                            const bool                       use_pinned_backing,
	                                            const fastlens::format::SparseVectorReadPlan* compiled_sparse_plan) {
	DecodedRowgroupReadResult result {};
	fastlens::format::ZeroCopyRowgroup zero_copy {};
	const bool can_issue_sparse_read =
	    rowgroup_plan.has_vector_plan && rowgroup_plan.sparse_storage_read &&
	    rowgroup_plan.runtime_policy.decision == JpegDctRuntimePolicyDecision::kSelectedVectors &&
	    decode_unpack_n_vectors == kJpegDctDeviceUnpackNVectors && !rowgroup_plan.selected_vectors.empty();
	if (can_issue_sparse_read) {
		if (compiled_sparse_plan != nullptr) {
			zero_copy = rdr.read_rowgroup_zero_copy_compiled(*compiled_sparse_plan, &result.io_timing);
		} else {
			auto physical_vectors = expand_selected_decode_chunks(
			    rowgroup_plan.selected_vectors, rowgroup_plan.full_vector_count, decode_unpack_n_vectors);
			const bool use_packed_device_scatter = std::getenv("FASTLENS_VECTOR_BUNDLE_DEVICE_SCATTER") != nullptr;
			zero_copy = use_packed_device_scatter
			                ? rdr.read_rowgroup_zero_copy_selected_vectors_packed(
			                      rowgroup_plan.rowgroup_index, physical_vectors, &result.io_timing)
			                : rdr.read_rowgroup_zero_copy_selected_vectors(
			                      rowgroup_plan.rowgroup_index, physical_vectors, &result.io_timing);
		}
	} else {
		if (compiled_sparse_plan != nullptr) {
			throw std::invalid_argument("compiled sparse read plan supplied for a full-rowgroup read");
		}
		const auto* coefficient_read =
		    !selects_all_coefficients(selected_coefficients) ? &selected_coefficients : nullptr;
		zero_copy = read_full_rowgroup_zero_copy(
		    rdr, rowgroup_plan.rowgroup_index, use_pinned_backing, coefficient_read, &result.io_timing);
	}
	result.rowgroup = rdr.materialize_zero_copy_rowgroup(std::move(zero_copy));
	return result;
}

DecodedRowgroupReadResult take_staged_or_read_decoded_rowgroup(fastlens::format::FlsReader&         rdr,
	const JpegDctDeviceRowgroupPlan& rowgroup_plan,
                                                               const std::vector<uint8_t>&      selected_coefficients,
	const unsigned                   decode_unpack_n_vectors) {
	if (!rowgroup_plan.staged_read) {
		return read_decoded_rowgroup(rdr,
		                             rowgroup_plan,
		                             selected_coefficients,
		                             decode_unpack_n_vectors,
		                             /*use_pinned_backing=*/false,
		                             /*compiled_sparse_plan=*/nullptr);
	}
	if (rowgroup_plan.staged_read->consumed.exchange(true, std::memory_order_acq_rel)) {
		throw std::runtime_error("JPEG DCT staged rowgroup was consumed more than once");
	}
	DecodedRowgroupReadResult result;
	result.rowgroup   = std::move(rowgroup_plan.staged_read->rowgroup);
	result.io_timing = std::move(rowgroup_plan.staged_read->io_timing);
	return result;
}

void compile_jpeg_dct_device_batch_io_impl(JpegDctDeviceBatchPlan& plan, JpegDctHostIoContext& context) {
	if (plan.cache_enabled || !plan.uses_planless_fixed_transform) {
		return;
	}
	plan.sparse_recipe_reader_hit_count               = 0U;
	plan.sparse_recipe_reader_miss_count              = 0U;
	plan.sparse_recipe_rowgroup_hit_count             = 0U;
	plan.sparse_recipe_rowgroup_miss_count            = 0U;
	plan.sparse_recipe_sidecar_bytes                  = 0U;
	plan.sparse_recipe_record_count                   = 0U;
	plan.sparse_recipe_source_metadata_bytes          = 0U;
	plan.sparse_recipe_source_metadata_pread_count    = 0U;
	plan.sparse_descriptor_open_ms                    = 0.0;
	plan.sparse_source_validation_ms                  = 0.0;
	plan.sparse_access_index_build_ms                 = 0.0;
	plan.sparse_recipe_load_ms                        = 0.0;
	plan.sparse_recipe_validation_ms                  = 0.0;
	plan.sparse_recipe_lookup_ms                      = 0.0;
	plan.sparse_recipe_rehydrate_ms                   = 0.0;
	plan.sparse_recipe_rehydrate_service_ms           = 0.0;
	plan.sparse_recipe_rehydrate_workers              = 0U;
	plan.sparse_endpoint_resolution_ms                = 0.0;
	plan.sparse_range_gather_ms                       = 0.0;
	plan.sparse_range_sort_exact_coalesce_ms          = 0.0;
	const bool block_major_planless = std::any_of(plan.shards->begin(), plan.shards->end(), [](const auto& shard) {
		return std::any_of(shard.rowgroups.begin(), shard.rowgroups.end(), [](const auto& rowgroup) {
			return static_cast<bool>(rowgroup.block_major_planless);
		});
	});
	if (!block_major_planless && plan.static_metadata_prewarm_paths &&
	    !plan.static_metadata_prewarm_paths->empty()) {
		const auto prewarm = context.prewarm_static_metadata(
		    *plan.static_metadata_prewarm_paths,
		    std::max<size_t>(8U, plan.rowgroup_prefetch.workers),
		    plan.image_layouts.size());
		plan.static_metadata_prewarm_performed = prewarm.performed;
		plan.static_metadata_prewarm_ms        = prewarm.wall_ms;
		plan.static_metadata_prewarm_shards    = prewarm.shards;
		plan.static_metadata_prewarm_workers   = prewarm.workers;
		plan.compact_batch_pool_prewarm_performed = prewarm.compact_pool_prewarm_performed;
		plan.compact_batch_pool_capacity_contract_complete =
		    prewarm.compact_pool_capacity_contract_complete;
		plan.compact_batch_pool_capacity_contract_images =
		    prewarm.compact_pool_capacity_contract_images;
		plan.compact_batch_pool_capacity_contract_groups =
		    prewarm.compact_pool_capacity_contract_groups;
		plan.compact_batch_pool_capacity_contract_batches =
		    prewarm.compact_pool_capacity_contract_batches;
		plan.compact_batch_pool_capacity_contract_bytes =
		    prewarm.compact_pool_capacity_contract_bytes;
	}
	// A block-major plan owns exactly the readers required by that batch.  Reuse
	// them within the plan, but do not enter the historical entry-count-bounded
	// process cache.  Rowgroup plans keep shared ownership through execution, so
	// this remains O(touched shards + selected rowgroups) and retains nothing
	// after the compact batch is released.
	std::unordered_map<std::string, std::shared_ptr<fastlens::format::FlsReader>> block_major_batch_readers;
	const auto block_major_reader = [&](const std::filesystem::path& source_path,
	                                    const bool                   enable_sparse_vector_reads,
	                                    const uint32_t               source_shard_id,
	                                    const uint64_t               source_payload_crc64) {
		const auto key = source_path.lexically_normal().string() +
		                 (enable_sparse_vector_reads ? "#sparse-vector" : "#rowgroup-only");
		if (const auto found = block_major_batch_readers.find(key); found != block_major_batch_readers.end()) {
			return found->second;
		}
		fastlens::format::FlsReaderOptions reader_options;
		reader_options.load_column_names                  = false;
		reader_options.enable_sparse_vector_reads         = enable_sparse_vector_reads;
		reader_options.build_shared_zero_copy_schema_plan = enable_sparse_vector_reads;
		if (enable_sparse_vector_reads && source_shard_id != std::numeric_limits<uint32_t>::max()) {
			const auto recipe_path = fastlens::format::sparse_read_recipe_path(
			    source_path.parent_path().parent_path(), source_shard_id);
			if (std::filesystem::is_regular_file(recipe_path)) {
				reader_options.sparse_read_recipe_path               = recipe_path;
				reader_options.sparse_read_recipe_source_fingerprint = source_payload_crc64;
			}
		}
		reader_options.sparse_read_recipe_rehydrate_workers =
		    std::max<size_t>(1U, plan.rowgroup_prefetch.workers);
		auto opened = std::make_shared<fastlens::format::FlsReader>(source_path, reader_options);
		if (enable_sparse_vector_reads) {
			const auto& initialization = opened->sparse_initialization_stats();
			plan.sparse_recipe_reader_hit_count += initialization.sparse_recipe_loaded ? 1U : 0U;
			plan.sparse_recipe_reader_miss_count += initialization.sparse_recipe_loaded ? 0U : 1U;
			plan.sparse_recipe_sidecar_bytes += initialization.sparse_recipe_sidecar_bytes;
			plan.sparse_recipe_record_count += initialization.sparse_recipe_record_count;
			plan.sparse_descriptor_open_ms += initialization.descriptor_open_ms;
			plan.sparse_source_validation_ms += initialization.source_validation_ms;
			plan.sparse_access_index_build_ms += initialization.sparse_access_index_build_ms;
			plan.sparse_recipe_load_ms += initialization.sparse_recipe_load_ms;
			plan.sparse_recipe_validation_ms += initialization.sparse_recipe_validation_ms;
			plan.sparse_recipe_rehydrate_ms += initialization.sparse_recipe_rehydrate_ms;
			plan.sparse_recipe_rehydrate_service_ms += initialization.sparse_recipe_rehydrate_service_ms;
			plan.sparse_recipe_rehydrate_workers = std::max(
			    plan.sparse_recipe_rehydrate_workers,
			    initialization.sparse_recipe_rehydrate_workers);
			plan.sparse_recipe_source_metadata_bytes +=
			    initialization.sparse_recipe_source_metadata_bytes;
			plan.sparse_recipe_source_metadata_pread_count +=
			    initialization.sparse_recipe_source_metadata_pread_count;
		}
		block_major_batch_readers.emplace(key, opened);
		return opened;
	};
	unsigned batch_unpack_n_vectors = kJpegDctDeviceUnpackNVectors;
	for (const auto& shard : *plan.shards) {
		for (const auto& rowgroup : shard.rowgroups) {
			batch_unpack_n_vectors = constrain_jpeg_dct_batch_unpack_n_vectors(batch_unpack_n_vectors, rowgroup);
		}
	}
	const bool packed_device_scatter = std::getenv("FASTLENS_VECTOR_BUNDLE_DEVICE_SCATTER") != nullptr;
	if (plan.bounded_io_uring_enabled != (plan.bounded_io_uring_queue_depth != 0U)) {
		throw std::invalid_argument("bounded io_uring mode requires a positive queue depth only when enabled");
	}
	plan.run_interval_exact_rowgroup_count   = 0U;
	plan.run_interval_bounded_rowgroup_count = 0U;
	plan.bitmap_exact_rowgroup_count       = 0U;
	plan.full_rowgroup_strategy_count      = 0U;
	plan.automatic_sparse_storage_candidate_rowgroup_count = 0U;
	plan.automatic_sparse_storage_selected_rowgroup_count  = 0U;
	plan.automatic_sparse_storage_rejected_rowgroup_count  = 0U;
	plan.automatic_sparse_storage_early_rejected_rowgroup_count = 0U;
	plan.automatic_sparse_storage_full_bytes               = 0U;
	plan.automatic_sparse_storage_candidate_bytes          = 0U;
	plan.automatic_sparse_storage_candidate_pread_count    = 0U;
	plan.automatic_sparse_storage_optimistic_bytes         = 0U;
	plan.automatic_sparse_storage_optimistic_pread_count   = 0U;
	plan.automatic_sparse_storage_full_estimated_ns        = 0.0;
	plan.automatic_sparse_storage_candidate_estimated_ns   = 0.0;
	plan.adaptive_run_interval_estimated_ns                 = 0.0;
	plan.adaptive_bitmap_estimated_ns                       = 0.0;
	plan.adaptive_full_rowgroup_estimated_ns                = 0.0;
	plan.adaptive_selected_memory_fit_rowgroup_count        = 0U;
	plan.adaptive_full_memory_fit_rowgroup_count            = 0U;
	plan.estimated_selected_vector_count                    = 0U;
	plan.estimated_max_decode_workset_bytes                 = 0U;
	plan.estimated_oversized_decode_rowgroups               = 0U;
	plan.sparse_bounded_coalesce_ms                          = 0.0;
	plan.bounded_exact_storage_bytes                         = 0U;
	plan.bounded_physical_storage_bytes                      = 0U;
	plan.bounded_merged_gap_bytes                            = 0U;
	plan.bounded_exact_extent_count                          = 0U;
	plan.bounded_physical_run_count                          = 0U;
	plan.bounded_selected_gap_count                          = 0U;
	plan.bounded_max_run_rejected_gap_count                 = 0U;
	plan.bounded_budget_rejected_gap_count                  = 0U;
	plan.reader_lookup_ms                                   = 0.0;
	plan.descriptor_open_ms                                 = 0.0;
	plan.schema_plan_build_ms                               = 0.0;
	plan.static_metadata_wait_ms                            = 0.0;
	plan.reader_cache_hit_count                             = 0U;
	plan.reader_cache_miss_count                            = 0U;
	plan.reader_cache_eviction_count                        = 0U;
	plan.static_metadata_cache_hit_count                    = 0U;
	plan.static_metadata_cache_miss_count                   = 0U;
	plan.descriptor_map_count                               = 0U;
	plan.static_metadata_wait_count                         = 0U;
	plan.parallel_reader_resolve_ms                         = 0.0;
	plan.parallel_reader_resolve_workers                    = 0U;
	plan.planning_unique_shard_count                        = 0U;
	plan.planning_rowgroup_binding_count                    = 0U;
	std::unordered_set<std::string> planning_unique_shards;
	struct ReaderResolveTask {
		const std::filesystem::path*              path = nullptr;
		bool                                      sparse = false;
		std::shared_ptr<fastlens::format::FlsReader> reader;
		JpegDctHostIoContext::ReaderLookupTelemetry telemetry;
	};
	std::vector<ReaderResolveTask> reader_resolve_tasks;
	std::unordered_map<std::string, size_t> reader_resolve_index;
	const auto reader_key = [](const std::filesystem::path& path, const bool sparse) {
		return path.lexically_normal().string() + (sparse ? "#sparse-vector" : "#rowgroup-only");
	};
	if (block_major_planless) {
		// Forced sparse requests already need these indexes. Resolve independent
		// rowgroups on the existing I/O workers before serial range compilation.
		std::vector<JpegDctDeviceRowgroupPlan*> sparse_rowgroups;
		for (auto& shard : *plan.shards) {
			for (auto& rowgroup : shard.rowgroups) {
				if (!rowgroup.has_vector_plan || !rowgroup.sparse_storage_read ||
				    batch_unpack_n_vectors != kJpegDctDeviceUnpackNVectors || rowgroup.selected_vectors.empty()) {
					continue;
				}
				const auto* path = rowgroup.source_fls_path == nullptr ? shard.fls_path : rowgroup.source_fls_path;
				if (path == nullptr) {
					throw std::runtime_error("JPEG DCT compiled I/O plan has no source path");
				}
				if (!rowgroup.prepared_reader) {
					rowgroup.prepared_reader =
					    block_major_reader(*path, true, rowgroup.source_shard_id, rowgroup.source_payload_crc64);
				}
				sparse_rowgroups.push_back(&rowgroup);
			}
		}
		std::vector<double> endpoint_ms(sparse_rowgroups.size());
		std::atomic<size_t> next_rowgroup {0U};
		context.worker_pool.run(std::min(sparse_rowgroups.size(), std::max<size_t>(1U, plan.rowgroup_prefetch.workers)),
		                        [&] {
			                        for (;;) {
				                        const auto index = next_rowgroup.fetch_add(1U, std::memory_order_relaxed);
				                        if (index >= sparse_rowgroups.size()) {
					                        return;
				                        }
				                        const auto  start    = Clock::now();
				                        const auto& rowgroup = *sparse_rowgroups[index];
				                        rowgroup.prepared_reader->sparse_vector_read_supported(rowgroup.rowgroup_index);
				                        endpoint_ms[index] = elapsed_ms(start, Clock::now());
			                        }
		                        });
		plan.sparse_endpoint_resolution_ms += std::accumulate(endpoint_ms.begin(), endpoint_ms.end(), 0.0);
	}
	if (!block_major_planless) {
		for (auto& shard : *plan.shards) {
			for (auto& rowgroup : shard.rowgroups) {
				if (rowgroup.prepared_reader) {
					continue;
				}
				const auto* source_path =
				    rowgroup.source_fls_path == nullptr ? shard.fls_path : rowgroup.source_fls_path;
				if (source_path == nullptr) {
					throw std::runtime_error("JPEG DCT compiled I/O plan has no source path");
				}
				const bool sparse =
				    rowgroup.has_vector_plan &&
				    (rowgroup.sparse_storage_read || rowgroup.automatic_sparse_storage_candidate) &&
				    batch_unpack_n_vectors == kJpegDctDeviceUnpackNVectors && !rowgroup.selected_vectors.empty();
				const auto key = reader_key(*source_path, sparse);
				if (reader_resolve_index.emplace(key, reader_resolve_tasks.size()).second) {
					reader_resolve_tasks.push_back({source_path, sparse, {}, {}});
				}
			}
		}
		if (!reader_resolve_tasks.empty()) {
			const auto resolve_begin = Clock::now();
			std::atomic<size_t> next_reader {0U};
			const size_t worker_count = std::min(
			    reader_resolve_tasks.size(), std::max<size_t>(1U, plan.rowgroup_prefetch.workers));
			plan.parallel_reader_resolve_workers = worker_count;
			context.worker_pool.run(worker_count, [&] {
				for (;;) {
					const auto index = next_reader.fetch_add(1U, std::memory_order_relaxed);
					if (index >= reader_resolve_tasks.size()) {
						return;
					}
					auto& task = reader_resolve_tasks[index];
					task.reader = context.reader(*task.path, task.sparse, &task.telemetry);
				}
			});
			plan.parallel_reader_resolve_ms = elapsed_ms(resolve_begin, Clock::now());
			for (const auto& task : reader_resolve_tasks) {
				plan.reader_lookup_ms += task.telemetry.lookup_ms;
				plan.descriptor_open_ms += task.telemetry.descriptor_open_ms;
				plan.schema_plan_build_ms += task.telemetry.schema_plan_build_ms;
				plan.static_metadata_wait_ms += task.telemetry.static_metadata_wait_ms;
				plan.reader_cache_hit_count += task.telemetry.active_hit_count;
				plan.reader_cache_miss_count += task.telemetry.active_miss_count;
				plan.reader_cache_eviction_count += task.telemetry.active_eviction_count;
				plan.static_metadata_cache_hit_count += task.telemetry.static_metadata_hit_count;
				plan.static_metadata_cache_miss_count += task.telemetry.static_metadata_miss_count;
				plan.descriptor_map_count += task.telemetry.descriptor_map_count;
				plan.static_metadata_wait_count += task.telemetry.static_metadata_wait_count;
			}
		}
	}
	for (auto& shard : *plan.shards) {
		for (auto& rowgroup : shard.rowgroups) {
			++plan.planning_rowgroup_binding_count;
			const auto* source_path = rowgroup.source_fls_path == nullptr ? shard.fls_path : rowgroup.source_fls_path;
			if (source_path == nullptr) {
				throw std::runtime_error("JPEG DCT compiled I/O plan has no source path");
			}
			planning_unique_shards.insert(source_path->lexically_normal().string());
			// Forced selected decode and automatic physical-I/O evaluation both need
			// a sparse candidate.  The latter is intentionally independent of the
			// logical preview policy: physical byte/pread costs are not available
			// until this compiled-I/O phase.
			bool can_compile_sparse_read =
			    rowgroup.has_vector_plan &&
			    (rowgroup.sparse_storage_read || rowgroup.automatic_sparse_storage_candidate) &&
			    batch_unpack_n_vectors == kJpegDctDeviceUnpackNVectors && !rowgroup.selected_vectors.empty();
			if (!rowgroup.prepared_reader) {
				if (block_major_planless) {
					rowgroup.prepared_reader = block_major_reader(*source_path,
					                                               can_compile_sparse_read,
					                                               rowgroup.source_shard_id,
					                                               rowgroup.source_payload_crc64);
				} else {
					const auto found = reader_resolve_index.find(reader_key(*source_path, can_compile_sparse_read));
					if (found == reader_resolve_index.end() ||
					    found->second >= reader_resolve_tasks.size() || !reader_resolve_tasks[found->second].reader) {
						throw std::logic_error("JPEG DCT parallel reader resolution omitted a planned shard");
					}
					rowgroup.prepared_reader = reader_resolve_tasks[found->second].reader;
				}
			}
			if (block_major_planless && rowgroup.automatic_sparse_storage_candidate &&
			    can_compile_sparse_read && !rowgroup.compiled_sparse_read_plan) {
				const auto full_storage_bytes =
				    rowgroup.prepared_reader->rowgroup_storage_bytes(rowgroup.rowgroup_index);
				auto physical_vectors = expand_selected_decode_chunks(
				    rowgroup.selected_vectors, rowgroup.full_vector_count, batch_unpack_n_vectors);
				size_t vector_run_count = 0U;
				for (size_t index = 0U; index < physical_vectors.size(); ++index) {
					if (index == 0U || physical_vectors[index] != physical_vectors[index - 1U] + 1U) {
						++vector_run_count;
					}
				}
				const auto coefficient_count = std::max<size_t>(1U, plan.selected_coefficients.size());
				const auto optimistic_pread_count =
				    vector_run_count > std::numeric_limits<size_t>::max() / coefficient_count
				        ? std::numeric_limits<size_t>::max()
				        : vector_run_count * coefficient_count;
				const auto optimistic_storage_bytes = rowgroup.full_vector_count == 0U
				                                          ? full_storage_bytes
				                                          : static_cast<size_t>(std::ceil(
				                                                static_cast<long double>(full_storage_bytes) *
				                                                physical_vectors.size() / rowgroup.full_vector_count));
				constexpr size_t decoded_bytes_per_vector =
				    fastlanes::CFG::VEC_SZ * kJpegDctCoefficientCount * sizeof(int16_t);
				const auto optimistic = choose_jpeg_dct_adaptive_read_policy({
				    full_storage_bytes,
				    std::min(full_storage_bytes, optimistic_storage_bytes),
				    optimistic_pread_count,
				    rowgroup.selected_vector_count,
				    rowgroup.full_vector_count,
				    decoded_bytes_per_vector,
				    plan.decode_workset_capacity_bytes,
				    true,
				    optimistic_storage_bytes < full_storage_bytes,
				    !packed_device_scatter,
				});
				if (optimistic.strategy != JpegDctReadStrategy::kRunIntervalExact) {
					++plan.automatic_sparse_storage_candidate_rowgroup_count;
					++plan.automatic_sparse_storage_rejected_rowgroup_count;
					++plan.automatic_sparse_storage_early_rejected_rowgroup_count;
					plan.automatic_sparse_storage_full_bytes += full_storage_bytes;
					plan.automatic_sparse_storage_optimistic_bytes +=
					    std::min(full_storage_bytes, optimistic_storage_bytes);
					plan.automatic_sparse_storage_optimistic_pread_count += optimistic_pread_count;
					plan.automatic_sparse_storage_full_estimated_ns += optimistic.full_rowgroup_estimated_ns;
					plan.automatic_sparse_storage_candidate_estimated_ns += optimistic.run_interval_estimated_ns;
					plan.adaptive_run_interval_estimated_ns += optimistic.run_interval_estimated_ns;
					plan.adaptive_bitmap_estimated_ns += optimistic.bitmap_estimated_ns;
					plan.adaptive_full_rowgroup_estimated_ns += optimistic.full_rowgroup_estimated_ns;
					plan.adaptive_selected_memory_fit_rowgroup_count += optimistic.selected_fits_memory ? 1U : 0U;
					plan.adaptive_full_memory_fit_rowgroup_count += optimistic.full_fits_memory ? 1U : 0U;
					rowgroup.read_strategy       = optimistic.strategy;
					rowgroup.sparse_storage_read = false;
					rowgroup.runtime_policy =
					    optimistic.strategy == JpegDctReadStrategy::kFullRowgroup
					        ? JpegDctRuntimePolicyResult {JpegDctRuntimePolicyDecision::kFullRowgroup,
					                                      JpegDctRuntimePolicyReason::kSavingsTooSmall}
					        : JpegDctRuntimePolicyResult {JpegDctRuntimePolicyDecision::kSelectedVectors,
					                                      JpegDctRuntimePolicyReason::kCropSavesEnoughVectors};
					can_compile_sparse_read = false;
				}
			}
			if (can_compile_sparse_read && !rowgroup.compiled_sparse_read_plan) {
				auto physical_vectors = expand_selected_decode_chunks(
				    rowgroup.selected_vectors, rowgroup.full_vector_count, batch_unpack_n_vectors);
				std::shared_ptr<const fastlens::format::SparseVectorReadPlan> candidate;
				if (block_major_planless) {
					candidate = std::make_shared<const fastlens::format::SparseVectorReadPlan>(
					    selects_all_coefficients(plan.selected_coefficients)
					        ? rowgroup.prepared_reader->compile_sparse_vector_read_plan(
					              rowgroup.rowgroup_index, physical_vectors, packed_device_scatter)
					        : rowgroup.prepared_reader->compile_sparse_vector_read_plan(
					              rowgroup.rowgroup_index,
					              physical_vectors,
					              plan.selected_coefficients,
					              packed_device_scatter));
				} else {
					candidate = context.sparse_plan(*source_path,
					                                rowgroup.prepared_reader,
					                                rowgroup.rowgroup_index,
					                                std::move(physical_vectors),
					                                packed_device_scatter);
				}
				if (block_major_planless) {
					plan.sparse_recipe_rowgroup_hit_count += candidate->recipe_hit() ? 1U : 0U;
					plan.sparse_recipe_rowgroup_miss_count += candidate->recipe_hit() ? 0U : 1U;
					plan.sparse_recipe_source_metadata_bytes += candidate->recipe_source_metadata_bytes();
					plan.sparse_recipe_source_metadata_pread_count +=
					    candidate->recipe_source_metadata_pread_count();
					plan.sparse_recipe_lookup_ms += candidate->recipe_lookup_ms();
					plan.sparse_recipe_rehydrate_ms += candidate->recipe_rehydrate_ms();
					plan.sparse_endpoint_resolution_ms += candidate->endpoint_resolution_ms();
					plan.sparse_range_gather_ms += candidate->range_gather_ms();
					plan.sparse_range_sort_exact_coalesce_ms += candidate->range_sort_coalesce_ms();
				}
				if (rowgroup.automatic_sparse_storage_candidate) {
					constexpr size_t decoded_bytes_per_vector =
					    fastlanes::CFG::VEC_SZ * kJpegDctCoefficientCount * sizeof(int16_t);
					const auto adaptive = choose_jpeg_dct_adaptive_read_policy({
					    candidate->full_storage_bytes(),
					    candidate->storage_bytes(),
					    candidate->estimated_pread_count(),
					    rowgroup.selected_vector_count,
					    rowgroup.full_vector_count,
					    decoded_bytes_per_vector,
					    plan.decode_workset_capacity_bytes,
					    true,
					    candidate->uses_sparse_read(),
					    !packed_device_scatter,
					});
					++plan.automatic_sparse_storage_candidate_rowgroup_count;
					plan.automatic_sparse_storage_full_bytes += candidate->full_storage_bytes();
					plan.automatic_sparse_storage_candidate_bytes += candidate->storage_bytes();
					plan.automatic_sparse_storage_candidate_pread_count += candidate->estimated_pread_count();
					plan.automatic_sparse_storage_full_estimated_ns += adaptive.full_rowgroup_estimated_ns;
					plan.automatic_sparse_storage_candidate_estimated_ns += adaptive.run_interval_estimated_ns;
					plan.adaptive_run_interval_estimated_ns += adaptive.run_interval_estimated_ns;
					plan.adaptive_bitmap_estimated_ns += adaptive.bitmap_estimated_ns;
					plan.adaptive_full_rowgroup_estimated_ns += adaptive.full_rowgroup_estimated_ns;
					plan.adaptive_selected_memory_fit_rowgroup_count += adaptive.selected_fits_memory ? 1U : 0U;
					plan.adaptive_full_memory_fit_rowgroup_count += adaptive.full_fits_memory ? 1U : 0U;
					rowgroup.read_strategy = adaptive.strategy;
					rowgroup.sparse_storage_read = adaptive.strategy == JpegDctReadStrategy::kRunIntervalExact;
					rowgroup.runtime_policy =
					    adaptive.strategy == JpegDctReadStrategy::kFullRowgroup
					        ? JpegDctRuntimePolicyResult {JpegDctRuntimePolicyDecision::kFullRowgroup,
					                                      JpegDctRuntimePolicyReason::kSavingsTooSmall}
					        : JpegDctRuntimePolicyResult {JpegDctRuntimePolicyDecision::kSelectedVectors,
					                                      JpegDctRuntimePolicyReason::kCropSavesEnoughVectors};
					if (adaptive.strategy == JpegDctReadStrategy::kRunIntervalExact) {
						++plan.automatic_sparse_storage_selected_rowgroup_count;
					} else {
						++plan.automatic_sparse_storage_rejected_rowgroup_count;
					}
				}
				if (rowgroup.sparse_storage_read) {
					rowgroup.compiled_sparse_read_plan = std::move(candidate);
				}
			}
			if (rowgroup.runtime_policy.decision == JpegDctRuntimePolicyDecision::kFullRowgroup) {
				rowgroup.read_strategy = JpegDctReadStrategy::kFullRowgroup;
			} else if (rowgroup.sparse_storage_read && rowgroup.compiled_sparse_read_plan &&
			           rowgroup.compiled_sparse_read_plan->uses_sparse_read()) {
				if (rowgroup.read_strategy != JpegDctReadStrategy::kRunIntervalBounded) {
					rowgroup.read_strategy = JpegDctReadStrategy::kRunIntervalExact;
				}
			} else {
				rowgroup.read_strategy = JpegDctReadStrategy::kBitmapExact;
			}
			constexpr size_t decoded_bytes_per_vector =
			    fastlanes::CFG::VEC_SZ * kJpegDctCoefficientCount * sizeof(int16_t);
			const auto decoded_vectors = rowgroup.read_strategy == JpegDctReadStrategy::kFullRowgroup
			                                 ? rowgroup.full_vector_count
			                                 : rowgroup.selected_vector_count;
			if (rowgroup.full_vector_count > std::numeric_limits<size_t>::max() / decoded_bytes_per_vector ||
			    decoded_vectors > std::numeric_limits<size_t>::max() / decoded_bytes_per_vector -
			                          rowgroup.full_vector_count) {
				throw std::runtime_error("adaptive JPEG DCT workset byte estimate overflow");
			}
			rowgroup.estimated_workset_resident_bytes =
			    (rowgroup.full_vector_count + decoded_vectors) * decoded_bytes_per_vector;
			plan.estimated_selected_vector_count += decoded_vectors;
			if (plan.decode_workset_capacity_bytes != 0U &&
			    rowgroup.estimated_workset_resident_bytes > plan.decode_workset_capacity_bytes) {
				++plan.estimated_oversized_decode_rowgroups;
			}
			switch (rowgroup.read_strategy) {
			case JpegDctReadStrategy::kRunIntervalExact:
				++plan.run_interval_exact_rowgroup_count;
				break;
			case JpegDctReadStrategy::kRunIntervalBounded:
				++plan.run_interval_bounded_rowgroup_count;
				break;
			case JpegDctReadStrategy::kBitmapExact:
				++plan.bitmap_exact_rowgroup_count;
				break;
			case JpegDctReadStrategy::kFullRowgroup:
				++plan.full_rowgroup_strategy_count;
				break;
			}
		}
	}
	// The explicit bounded mode freezes all physical decisions only after every
	// exact rowgroup plan is available.  This is intentionally before the
	// workset partition below and before active-output schedule construction.
	// Completion order can therefore never influence which gaps are selected.
	struct BoundedPlanRef {
		JpegDctDeviceRowgroupPlan* rowgroup = nullptr;
	};
	std::vector<BoundedPlanRef> bounded_plan_refs;
	std::vector<fastlens::format::SparseReadBoundedRowgroupInput> bounded_inputs;
	for (auto& shard : *plan.shards) {
		for (auto& rowgroup : shard.rowgroups) {
			if (rowgroup.read_strategy != JpegDctReadStrategy::kRunIntervalBounded) {
				continue;
			}
			if (!rowgroup.compiled_sparse_read_plan ||
			    rowgroup.compiled_sparse_read_plan->backend() !=
			        fastlens::format::SparseVectorReadPlan::Backend::kSourceRanges) {
				throw std::runtime_error(
				    "bounded selected decode requires an exact source-range sparse read plan");
			}
			const uint32_t source_shard_id =
			    rowgroup.source_shard_id == std::numeric_limits<uint32_t>::max()
			        ? shard.shard_id
			        : rowgroup.source_shard_id;
			bounded_plan_refs.push_back({&rowgroup});
			bounded_inputs.push_back({source_shard_id,
			                          rowgroup.rowgroup_index,
			                          rowgroup.compiled_sparse_read_plan->full_storage_bytes(),
			                          rowgroup.compiled_sparse_read_plan->exact_source_ranges()});
		}
	}
	if (!bounded_inputs.empty()) {
		fastlens::format::SparseReadBoundedCoalesceOptions bounded_options;
		bounded_options.whole_run_amplification_ppm    = plan.bounded_read_amplification_ppm;
		bounded_options.per_shard_amplification_ppm    = plan.bounded_read_amplification_ppm;
		bounded_options.per_rowgroup_amplification_ppm = plan.bounded_read_local_amplification_ppm;
		bounded_options.max_physical_run_bytes         = plan.bounded_read_max_run_bytes;
		const auto bounded_begin = Clock::now();
		auto bounded = fastlens::format::coalesce_sparse_read_ranges_bounded(bounded_inputs, bounded_options);
		plan.sparse_bounded_coalesce_ms = elapsed_ms(bounded_begin, Clock::now());
		if (bounded.rowgroups.size() != bounded_plan_refs.size()) {
			throw std::logic_error("bounded selected decode result count mismatch");
		}
		for (size_t index = 0U; index < bounded.rowgroups.size(); ++index) {
			auto plan_value = bounded_plan_refs[index].rowgroup->compiled_sparse_read_plan->
			    with_bounded_coalescing(
			        bounded.rowgroups[index],
			        plan.bounded_io_uring_enabled
			            ? fastlens::format::SparseVectorReadPlan::SubmissionBackend::kIoUring
			            : fastlens::format::SparseVectorReadPlan::SubmissionBackend::kSynchronousPread,
			        plan.bounded_io_uring_queue_depth);
			bounded_plan_refs[index].rowgroup->compiled_sparse_read_plan =
			    std::make_shared<const fastlens::format::SparseVectorReadPlan>(std::move(plan_value));
		}
		plan.bounded_exact_storage_bytes           = bounded.exact_storage_bytes;
		plan.bounded_physical_storage_bytes        = bounded.physical_storage_bytes;
		plan.bounded_merged_gap_bytes              = bounded.merged_gap_bytes;
		plan.bounded_exact_extent_count            = bounded.exact_extent_count;
		plan.bounded_physical_run_count            = bounded.physical_run_count;
		plan.bounded_selected_gap_count            = bounded.selected_gap_count;
		plan.bounded_max_run_rejected_gap_count    = bounded.max_run_rejected_gap_count;
		plan.bounded_budget_rejected_gap_count     = bounded.budget_rejected_gap_count;
	}
	plan.estimated_saved_vector_count =
	    plan.full_vector_count >= plan.estimated_selected_vector_count
	        ? plan.full_vector_count - plan.estimated_selected_vector_count
	        : 0U;
	plan.estimated_selected_vector_ratio =
	    plan.full_vector_count == 0U
	        ? 0.0
	        : static_cast<double>(plan.estimated_selected_vector_count) / plan.full_vector_count;
	size_t pending_bytes     = 0U;
	size_t pending_rowgroups = 0U;
	for (const auto& shard : *plan.shards) {
		for (const auto& rowgroup : shard.rowgroups) {
			const auto bytes = rowgroup.estimated_workset_resident_bytes;
			const bool count_full = pending_rowgroups >= plan.decode_batch_rowgroups;
			const bool bytes_full = plan.decode_workset_capacity_bytes != 0U && pending_bytes != 0U &&
			                        (pending_bytes >= plan.decode_workset_capacity_bytes ||
			                         bytes > plan.decode_workset_capacity_bytes - pending_bytes);
			if (count_full || bytes_full) {
				plan.estimated_max_decode_workset_bytes =
				    std::max(plan.estimated_max_decode_workset_bytes, pending_bytes);
				pending_bytes     = 0U;
				pending_rowgroups = 0U;
			}
			if (bytes > std::numeric_limits<size_t>::max() - pending_bytes) {
				throw std::runtime_error("adaptive JPEG DCT workset aggregate byte estimate overflow");
			}
			pending_bytes += bytes;
			++pending_rowgroups;
		}
	}
	plan.estimated_max_decode_workset_bytes =
	    std::max(plan.estimated_max_decode_workset_bytes, pending_bytes);
	plan.planning_unique_shard_count = planning_unique_shards.size();
	const auto cache = context.cache_snapshot();
	plan.active_reader_count        = cache.active_reader_count;
	plan.active_reader_peak_count   = cache.active_reader_peak_count;
	plan.static_metadata_count      = cache.static_metadata_count;
	plan.static_metadata_peak_count = cache.static_metadata_peak_count;
	plan.static_metadata_bytes      = cache.static_metadata_bytes;
	plan.static_metadata_peak_bytes = cache.static_metadata_peak_bytes;
}

void stage_jpeg_dct_device_batch_io_impl(JpegDctDeviceBatchPlan& plan, JpegDctHostIoContext& context) {
	if (plan.host_io_staged) {
		return;
	}
	if (plan.compact_v3_storage) {
		// Preserve whole-batch compact scatter while moving the physical read and
		// zero-copy Rowgroup materialization ahead of ordered CUDA submission.
		// Every staged rowgroup retains shared ownership of its shard arena through
		// the materialized column chunks, so the prepared plan is the lifetime
		// boundary until Execute consumes it.
		const auto staging_start = Clock::now();
		const auto read_group_planning_start = staging_start;
		struct CompactReadTask {
			JpegDctDeviceRowgroupPlan*                 rowgroup = nullptr;
			uint32_t                                   shard_id = std::numeric_limits<uint32_t>::max();
			std::shared_ptr<fastlens::format::FlsReader> reader;
		};
		std::vector<CompactReadTask> tasks;
		std::unordered_map<fastlens::format::FlsReader*, size_t> reader_group_indices;
		std::vector<std::vector<size_t>>                     reader_groups;
		for (auto& shard : *plan.shards) {
			for (auto& rowgroup : shard.rowgroups) {
				const auto source_shard_id = rowgroup.source_shard_id == std::numeric_limits<uint32_t>::max()
				                                 ? shard.shard_id
				                                 : rowgroup.source_shard_id;
				const auto* source_path = rowgroup.source_fls_path == nullptr ? shard.fls_path : rowgroup.source_fls_path;
				if (source_path == nullptr) {
					throw std::runtime_error("JPEG DCT compact staged I/O plan has no source path");
				}
				auto reader = rowgroup.prepared_reader
				                  ? rowgroup.prepared_reader
				                  : context.reader(*source_path, /*enable_sparse_vector_reads=*/false);
				if (!reader || !reader->vector_source()) {
					throw std::runtime_error("JPEG DCT compact staged I/O resolved to a non-compact shard");
				}
				const auto task_index = tasks.size();
				tasks.push_back(CompactReadTask {&rowgroup, source_shard_id, reader});
				const auto [group_it, inserted] = reader_group_indices.emplace(reader.get(), reader_groups.size());
				if (inserted) {
					reader_groups.emplace_back();
				}
				reader_groups[group_it->second].push_back(task_index);
			}
		}
		if (tasks.empty()) {
			plan.compact_read_group_planning_ms =
			    elapsed_ms(read_group_planning_start, Clock::now());
			plan.host_io_staged           = true;
			plan.host_io_staged_rowgroups = 0U;
			plan.host_io_staging_ms       = elapsed_ms(staging_start, Clock::now());
			return;
		}
		std::vector<std::vector<size_t>> reader_group_rowgroup_indices(reader_groups.size());
		std::vector<size_t>              reader_group_backing_bytes(reader_groups.size(), 0U);
		for (size_t reader_group_index = 0U; reader_group_index < reader_groups.size(); ++reader_group_index) {
			const auto& group = reader_groups[reader_group_index];
			auto& rowgroup_indices = reader_group_rowgroup_indices[reader_group_index];
			rowgroup_indices.reserve(group.size());
			for (const size_t task_index : group) {
				rowgroup_indices.push_back(tasks[task_index].rowgroup->rowgroup_index);
			}
			reader_group_backing_bytes[reader_group_index] =
			    tasks[group.front()].reader->batch_backing_bytes(rowgroup_indices);
		}
		plan.compact_read_group_planning_ms = elapsed_ms(read_group_planning_start, Clock::now());
		{
			std::lock_guard<std::mutex> lock(context.compact_batch_pool_prewarm_mutex);
			if (!context.compact_batch_pool_prewarmed) {
				fastlens::runtime::PinnedRowgroupBufferPool::PrewarmStats prewarm;
				if (!context.compact_batch_pool_capacity_contract_profile.empty()) {
					// Install the CPU-derived profile at the host-I/O boundary. This keeps
					// prepare-only planning CUDA-free while ensuring all cudaHostAlloc
					// calls precede the first staged read and every timed batch.
					prewarm = context.compact_batch_pinned_pool->prewarm_capacities(
					    context.compact_batch_pool_capacity_contract_profile);
					context.compact_batch_pool_capacity_contract_complete =
					    context.compact_batch_pool_capacity_contract_profile_complete && prewarm.complete;
					context.compact_batch_pool_capacity_contract_bytes = prewarm.requested_bytes;
				} else {
					// Size-class prewarming for callers without a dataset-wide static
					// prewarm path. It is deliberately marked as an incomplete capacity
					// contract and cannot satisfy the training stability gate.
					prewarm = context.compact_batch_pinned_pool->prewarm_size_classes(
					    reader_group_backing_bytes, JpegDctHostIoContext::kCompactBatchPinnedPoolSlots);
				}
				context.compact_batch_pool_prewarmed       = true;
				context.compact_batch_pool_prewarmed_slots = prewarm.warmed_slots;
				context.compact_batch_pool_prewarmed_bytes = prewarm.warmed_bytes;
				context.compact_batch_pool_largest_class   = prewarm.largest_class;
				plan.compact_batch_pool_prewarm_performed  = true;
			}
			plan.compact_batch_pool_prewarmed_slots = context.compact_batch_pool_prewarmed_slots;
			plan.compact_batch_pool_prewarmed_bytes = context.compact_batch_pool_prewarmed_bytes;
			plan.compact_batch_pool_largest_size_class_bytes = context.compact_batch_pool_largest_class;
			plan.compact_batch_pool_capacity_contract_complete =
			    context.compact_batch_pool_capacity_contract_complete &&
			    plan.image_layouts.size() <= context.compact_batch_pool_capacity_contract_images;
			plan.compact_batch_pool_capacity_contract_images =
			    context.compact_batch_pool_capacity_contract_images;
			plan.compact_batch_pool_capacity_contract_groups =
			    context.compact_batch_pool_capacity_contract_groups;
			plan.compact_batch_pool_capacity_contract_batches =
			    context.compact_batch_pool_capacity_contract_batches;
			plan.compact_batch_pool_capacity_contract_bytes =
			    context.compact_batch_pool_capacity_contract_bytes;
		}

		struct CompactBatchArenaStats {
			size_t requested_bytes  = 0U;
			size_t capacity_bytes   = 0U;
			bool   acquired         = false;
			bool   grew             = false;
			bool   pageable_fallback = false;
		};
		std::vector<std::shared_ptr<JpegDctStagedRowgroupRead>> staged(tasks.size());
		std::vector<std::exception_ptr>                          read_errors(reader_groups.size());
		std::vector<CompactBatchArenaStats>                      arena_stats(reader_groups.size());
		const size_t configured_workers = std::max<size_t>(1U, plan.rowgroup_prefetch.workers);
		const size_t compact_read_workers = std::min(configured_workers, reader_groups.size());
		const size_t compact_view_workers =
		    std::max<size_t>(1U, configured_workers / std::max<size_t>(1U, reader_groups.size()));
		const auto read_group = [&](const size_t reader_group_index) {
			const auto& group = reader_groups[reader_group_index];
			const auto& rowgroup_indices = reader_group_rowgroup_indices[reader_group_index];
			const auto& reader = tasks[group.front()].reader;
			const size_t backing_bytes = reader_group_backing_bytes[reader_group_index];
			fastlens::runtime::PinnedRowgroupBufferPool::Lease lease;
			fastlens::runtime::PinnedRowgroupBufferPool::AcquireStats acquire_stats {};
			if (backing_bytes != 0U &&
			    reader_group_index < JpegDctHostIoContext::kCompactBatchPinnedPoolSlots) {
				try {
					lease = context.compact_batch_pinned_pool->acquire_for_owner(
					    tasks[group.front()].shard_id, backing_bytes, &acquire_stats);
					arena_stats[reader_group_index] = CompactBatchArenaStats {
					    backing_bytes, lease.capacity, true, acquire_stats.allocated, false};
				} catch (const fastlens::memory::CudaError& error) {
					if (!recoverable_pinned_allocation_error(error)) {
						throw;
					}
					arena_stats[reader_group_index] =
					    CompactBatchArenaStats {backing_bytes, 0U, false, false, true};
				}
			} else if (backing_bytes != 0U) {
				arena_stats[reader_group_index] =
				    CompactBatchArenaStats {backing_bytes, 0U, false, false, true};
			}

			std::vector<fastlens::format::ZeroCopyReadTiming> io_timings;
			std::vector<fastlens::format::ZeroCopyRowgroup>   zero_copy_rowgroups;
			const bool use_external_arena = backing_bytes == 0U || lease.data != nullptr;
			if (selects_all_coefficients(plan.selected_coefficients) && use_external_arena) {
				zero_copy_rowgroups = reader->read_vector_rowgroups_zero_copy_scatter_into(
				    rowgroup_indices,
				    std::move(lease.owner),
				    lease.data,
				    lease.capacity,
				    /*backing_is_pinned=*/backing_bytes != 0U,
				    &io_timings,
				    compact_view_workers);
			} else if (selects_all_coefficients(plan.selected_coefficients)) {
				zero_copy_rowgroups = reader->read_vector_rowgroups_zero_copy_scatter(
				    rowgroup_indices, &io_timings, compact_view_workers);
			} else if (use_external_arena) {
				zero_copy_rowgroups = reader->read_vector_rowgroups_zero_copy_selected_columns_into(
				    rowgroup_indices,
				    plan.selected_coefficients,
				    std::move(lease.owner),
				    lease.data,
				    lease.capacity,
				    /*backing_is_pinned=*/backing_bytes != 0U,
				    &io_timings,
				    compact_view_workers);
			} else {
				zero_copy_rowgroups = reader->read_vector_rowgroups_zero_copy_selected_columns(
				    rowgroup_indices, plan.selected_coefficients, &io_timings, compact_view_workers);
			}
			if (zero_copy_rowgroups.size() != group.size() || io_timings.size() != group.size()) {
				throw std::runtime_error("JPEG DCT compact staged batch read result size mismatch");
			}
			// Scatter packs this shard's rows in task order. Upload its slice in each
			// workset once, keeping the original shared pinned allocation alive.
			const auto& compact = plan.shards->front().image_major_planless_owner;
			if (lease.data && compact) {
				size_t cursor = 0, boundary = 0;
				for (const auto& part : compact->worksets) {
					boundary += part.rowgroups;
					const size_t first = cursor;
					std::byte* begin = nullptr;
					std::byte* end = nullptr;
					while (cursor < group.size() && group[cursor] < boundary) {
						const auto span = zero_copy_rowgroups[cursor++].backing_span;
						if (span.empty())
							continue;
						if (!begin)
							begin = span.data();
						end = span.data() + span.size();
					}
					if (begin) {
						const fastlanes::span<std::byte> slice {begin, static_cast<size_t>(end - begin)};
						for (size_t i = first; i < cursor; ++i)
							zero_copy_rowgroups[i].transfer_backing_span = slice;
					}
				}
			}
			parallel_for_jpeg_dct_items(group.size(), compact_view_workers, [&](const size_t group_index) {
				const size_t task_index = group[group_index];
				auto entry = std::make_shared<JpegDctStagedRowgroupRead>();
				entry->rowgroup =
				    tasks[task_index].reader->materialize_zero_copy_rowgroup(std::move(zero_copy_rowgroups[group_index]));
				entry->io_timing = std::move(io_timings[group_index]);
				entry->reader    = tasks[task_index].reader;
				staged[task_index] = std::move(entry);
			});
		};
		std::atomic<size_t> next_reader_group {0U};
		context.worker_pool.run(compact_read_workers, [&]() {
			while (true) {
				const size_t reader_group_index = next_reader_group.fetch_add(1U, std::memory_order_relaxed);
				if (reader_group_index >= reader_groups.size()) {
					return;
				}
				try {
					read_group(reader_group_index);
				} catch (...) { read_errors[reader_group_index] = std::current_exception(); }
			}
		});
		for (const auto& error : read_errors) {
			if (error) {
				std::rethrow_exception(error);
			}
		}
		for (size_t task_index = 0U; task_index < tasks.size(); ++task_index) {
			if (!staged[task_index]) {
				throw std::runtime_error("JPEG DCT compact staged batch omitted a rowgroup");
			}
			tasks[task_index].rowgroup->staged_read = std::move(staged[task_index]);
		}

		plan.compact_batch_read_group_count = reader_groups.size();
		plan.compact_batch_read_worker_count =
		    std::min(configured_workers, compact_read_workers * compact_view_workers);
		size_t batch_arena_capacity = 0U;
		for (const auto& arena : arena_stats) {
			plan.compact_batch_buffer_pageable_fallback_count += arena.pageable_fallback ? 1U : 0U;
			if (!arena.acquired) {
				continue;
			}
			++plan.compact_batch_buffer_acquire_count;
			plan.compact_batch_buffer_growth_count += arena.grew ? 1U : 0U;
			plan.compact_batch_buffer_reuse_count += arena.grew ? 0U : 1U;
			plan.compact_batch_buffer_requested_bytes += arena.requested_bytes;
			if (arena.capacity_bytes > std::numeric_limits<size_t>::max() - batch_arena_capacity) {
				throw std::overflow_error("JPEG DCT compact staged pinned capacity overflow");
			}
			batch_arena_capacity += arena.capacity_bytes;
		}
		plan.compact_batch_buffer_capacity_bytes = batch_arena_capacity;
		auto high_water = context.compact_batch_pinned_high_water_bytes.load(std::memory_order_relaxed);
		while (high_water < batch_arena_capacity &&
		       !context.compact_batch_pinned_high_water_bytes.compare_exchange_weak(
		           high_water, batch_arena_capacity, std::memory_order_relaxed, std::memory_order_relaxed)) {}
		plan.compact_batch_buffer_high_water_bytes =
		    context.compact_batch_pinned_high_water_bytes.load(std::memory_order_relaxed);
		plan.host_io_staged           = true;
		plan.host_io_staged_rowgroups = tasks.size();
		plan.host_io_staging_ms       = elapsed_ms(staging_start, Clock::now());
		return;
	}
	const bool block_major_planless = std::any_of(plan.shards->begin(), plan.shards->end(), [](const auto& shard) {
		return std::any_of(shard.rowgroups.begin(), shard.rowgroups.end(), [](const auto& rowgroup) {
			return static_cast<bool>(rowgroup.block_major_planless);
		});
	});
	if (block_major_planless) {
		// Staging every spatial rowgroup would retain the entire segment in
		// pinned host memory before the byte-bounded decoder starts. Block-major
		// therefore performs bounded synchronous reads at workset consumption
		// time. A future double buffer may overlap only the next bounded workset.
		plan.host_io_staged           = true;
		plan.host_io_staged_rowgroups = 0U;
		plan.host_io_staging_ms       = 0.0;
		return;
	}
	// Cache hit classification mutates the device-resident decoded-rowgroup
	// cache and therefore remains part of ordered submission. The compact
	// planless path deliberately disables that cache, so all of its storage I/O
	// can be completed before entering the CUDA submission queue.
	if (plan.cache_enabled || !plan.uses_planless_fixed_transform) {
		plan.host_io_staged = true;
		return;
	}
	const auto staging_start = Clock::now();

	struct ReadTask {
		JpegDctDeviceRowgroupPlan* rowgroup = nullptr;
		uint32_t                   shard_id = std::numeric_limits<uint32_t>::max();
		std::filesystem::path      path;
	};
	std::vector<ReadTask> tasks;
	for (auto& shard : *plan.shards) {
		for (auto& rowgroup : shard.rowgroups) {
			const auto source_shard_id = rowgroup.source_shard_id == std::numeric_limits<uint32_t>::max()
			                                 ? shard.shard_id
			                                 : rowgroup.source_shard_id;
			const auto* source_path = rowgroup.source_fls_path == nullptr ? shard.fls_path : rowgroup.source_fls_path;
			if (source_path == nullptr) {
				throw std::runtime_error("JPEG DCT staged I/O plan has no source path");
			}
			tasks.push_back(ReadTask {&rowgroup, source_shard_id, *source_path});
		}
	}
	if (tasks.empty()) {
		plan.host_io_staged = true;
		plan.host_io_staging_ms = elapsed_ms(staging_start, Clock::now());
		return;
	}
	unsigned batch_unpack_n_vectors = kJpegDctDeviceUnpackNVectors;
	for (const auto& task : tasks) {
		batch_unpack_n_vectors = constrain_jpeg_dct_batch_unpack_n_vectors(batch_unpack_n_vectors, *task.rowgroup);
	}
	std::vector<std::shared_ptr<fastlens::format::FlsReader>> readers(tasks.size());
	std::vector<std::shared_ptr<JpegDctStagedRowgroupRead>> staged(tasks.size());
	std::vector<std::exception_ptr> errors(tasks.size());
	std::atomic<size_t> next_task {0U};
	const size_t worker_count = std::min(tasks.size(), std::max<size_t>(1U, plan.rowgroup_prefetch.workers));
	context.worker_pool.run(worker_count, [&]() {
			while (true) {
				const auto task_index = next_task.fetch_add(1U, std::memory_order_relaxed);
				if (task_index >= tasks.size()) {
					return;
				}
				try {
					const auto& rowgroup_plan = *tasks[task_index].rowgroup;
					auto compiled_sparse_plan = rowgroup_plan.compiled_sparse_read_plan;
					const bool can_issue_sparse_read =
					    rowgroup_plan.has_vector_plan && rowgroup_plan.sparse_storage_read &&
					    rowgroup_plan.runtime_policy.decision == JpegDctRuntimePolicyDecision::kSelectedVectors &&
				    batch_unpack_n_vectors == kJpegDctDeviceUnpackNVectors && !rowgroup_plan.selected_vectors.empty();
					readers[task_index] = rowgroup_plan.prepared_reader
					                          ? rowgroup_plan.prepared_reader
					                          : context.reader(tasks[task_index].path, can_issue_sparse_read);
					if (can_issue_sparse_read && !compiled_sparse_plan) {
					auto physical_vectors = expand_selected_decode_chunks(
					    rowgroup_plan.selected_vectors, rowgroup_plan.full_vector_count, batch_unpack_n_vectors);
					const bool packed_device_scatter = std::getenv("FASTLENS_VECTOR_BUNDLE_DEVICE_SCATTER") != nullptr;
						compiled_sparse_plan = context.sparse_plan(tasks[task_index].path,
						                                                   readers[task_index],
						                                                   rowgroup_plan.rowgroup_index,
						                                                   std::move(physical_vectors),
						                                                   packed_device_scatter);
					}
					auto result = read_decoded_rowgroup(*readers[task_index],
					                                    rowgroup_plan,
                                                    plan.selected_coefficients,
					                                    batch_unpack_n_vectors,
					                                    /*use_pinned_backing=*/true,
					                                    compiled_sparse_plan.get());
					auto entry       = std::make_shared<JpegDctStagedRowgroupRead>();
					entry->rowgroup   = std::move(result.rowgroup);
					entry->io_timing  = std::move(result.io_timing);
					entry->reader     = readers[task_index];
					staged[task_index] = std::move(entry);
			} catch (...) { errors[task_index] = std::current_exception(); }
			}
		});
	for (const auto& error : errors) {
		if (error) {
			std::rethrow_exception(error);
		}
	}
	for (size_t task_index = 0; task_index < tasks.size(); ++task_index) {
		tasks[task_index].rowgroup->staged_read = std::move(staged[task_index]);
	}
	plan.host_io_staged           = true;
	plan.host_io_staged_rowgroups = tasks.size();
	plan.host_io_staging_ms       = elapsed_ms(staging_start, Clock::now());
}

void record_decoded_rowgroup_read(const fastlens::format::ZeroCopyReadTiming& io_timing,
	                              JpegDctDeviceExecutionStats&             execution_stats,
	                              const size_t selected_coefficient_count) {
	if (selected_coefficient_count == 0U || selected_coefficient_count > kJpegDctCoefficientCount) {
		throw std::logic_error("JPEG DCT read telemetry received an invalid coefficient selection");
	}
	execution_stats.rowgroup_storage_bytes_read += io_timing.storage_bytes;
	execution_stats.compressed_payload_bytes_read += io_timing.storage_bytes;
	execution_stats.selected_compressed_payload_bytes +=
	    io_timing.selected_storage_bytes == 0U ? io_timing.storage_bytes : io_timing.selected_storage_bytes;
	execution_stats.full_compressed_payload_bytes += io_timing.full_storage_bytes;
	execution_stats.pread_count += io_timing.pread_count;
	execution_stats.preadv_count += io_timing.preadv_count;
	execution_stats.io_uring_read_request_count += io_timing.io_uring_read_request_count;
	execution_stats.io_uring_completion_count += io_timing.io_uring_completion_count;
	execution_stats.io_uring_submit_syscall_count += io_timing.io_uring_submit_syscall_count;
	execution_stats.io_uring_wait_syscall_count += io_timing.io_uring_wait_syscall_count;
	execution_stats.io_uring_setup_count += io_timing.io_uring_newly_mapped_ring_bytes != 0U ? 1U : 0U;
	execution_stats.io_uring_ring_mapped_bytes += io_timing.io_uring_newly_mapped_ring_bytes;
	execution_stats.io_uring_read_ms += io_timing.io_uring_ms;
	execution_stats.merged_gap_bytes += io_timing.merged_gap_bytes;
	execution_stats.hole_clear_bytes += io_timing.hole_clear_bytes;
	execution_stats.static_prefix_restore_bytes += io_timing.static_prefix_restore_bytes;
	execution_stats.hole_clear_ms += io_timing.hole_clear_ms;
	execution_stats.static_prefix_restore_ms += io_timing.static_prefix_restore_ms;
	if (io_timing.used_column_range_read) {
		++execution_stats.coefficient_range_rowgroup_count;
		execution_stats.coefficient_range_bytes_read += io_timing.storage_bytes;
	}
	// Compact-v3 records these physical coverage values for both full-rowgroup
	// and coefficient-range reads. Keep Full-All observable when it does not use
	// the sparse coefficient path.
	execution_stats.coefficient_logical_bytes_requested += io_timing.logical_storage_bytes;
	execution_stats.physical_page_bytes_covered += io_timing.physical_page_bytes;
	execution_stats.full_physical_page_bytes += io_timing.full_physical_page_bytes;
	execution_stats.coalesced_read_run_count += io_timing.coalesced_read_run_count;
	// Coefficient selection is a JPEG request semantic, independent of whether
	// the physical reader can issue compact-v3 column ranges.  The byte/page/run
	// counters above continue to describe the actual storage work, including a
	// manifest-v1 full-rowgroup fallback for a smaller logical selection.
	execution_stats.selected_coefficient_count += selected_coefficient_count;
	execution_stats.full_coefficient_count += kJpegDctCoefficientCount;
	if (io_timing.used_pinned_backing) {
		++execution_stats.pinned_rowgroup_read_count;
		execution_stats.pinned_rowgroup_read_bytes += io_timing.storage_bytes;
	}
	if (io_timing.used_vector_bundle_read) {
		++execution_stats.vector_bundle_rowgroup_count;
		execution_stats.vector_bundle_pread_count += io_timing.pread_count;
		execution_stats.vector_bundle_envelope_rowgroup_count += io_timing.used_vector_bundle_envelope_read ? 1U : 0U;
	}
	execution_stats.sparse_read_supported = execution_stats.sparse_read_supported || io_timing.sparse_read_supported;
	if (!io_timing.sparse_fallback_reason.empty()) {
		++execution_stats.sparse_read_fallback_rowgroup_count;
		execution_stats.sparse_read_fallback_reason = io_timing.sparse_fallback_reason;
	}
}

DecodedRowgroupWork prepare_decoded_rowgroup_work(fastlens::format::FlsReader&                rdr,
                                                  const uint32_t                          shard_id,
                                                  const JpegDctDeviceRowgroupPlan&        rowgroup_plan,
                                                  const std::vector<uint8_t>&             selected_coefficients,
                                                  const JpegDctCoefficientSelectionShape& selection_shape,
                                                  const bool                              force_projection,
                                                  const unsigned                          decode_unpack_n_vectors,
                                                  JpegDctDeviceDecodedRowgroupCache*      cache,
                                                  JpegDctDeviceExecutionStats&            execution_stats) {
	const auto sync_read_start = Clock::now();
	auto       read_result =
	    take_staged_or_read_decoded_rowgroup(rdr, rowgroup_plan, selected_coefficients, decode_unpack_n_vectors);
	const auto                       sync_read_end = Clock::now();
	execution_stats.sync_rowgroup_read_ms += elapsed_ms(sync_read_start, sync_read_end);
	record_decoded_rowgroup_read(read_result.io_timing, execution_stats, selected_coefficients.size());

	return prepare_decoded_rowgroup_work_from_materialized(std::move(read_result.rowgroup),
	                                                       shard_id,
	                                                       rowgroup_plan,
	                                                       selected_coefficients,
	                                                       selection_shape,
	                                                       force_projection,
	                                                       decode_unpack_n_vectors,
	                                                       cache,
	                                                       execution_stats);
}

DecodedRowgroupWork
prepare_decoded_rowgroup_work_from_materialized(fastlens::execution::Rowgroup               rowgroup,
                                                const uint32_t                          shard_id,
                                                const JpegDctDeviceRowgroupPlan&        rowgroup_plan,
                                                const std::vector<uint8_t>&             selected_coefficients,
                                                const JpegDctCoefficientSelectionShape& selection_shape,
                                                const bool                              force_projection,
                                                const unsigned                          decode_unpack_n_vectors,
                                                JpegDctDeviceDecodedRowgroupCache*      cache,
                                                JpegDctDeviceExecutionStats&            execution_stats) {
	DecodedRowgroupWork work;
	work.shard_id       = shard_id;
	work.rowgroup_index = rowgroup_plan.rowgroup_index;
	work.cache_key      = JpegDctDeviceDecodedRowgroupCacheKey {shard_id, rowgroup_plan.rowgroup_index};
	work.rowgroup       = std::move(rowgroup);
	work.logical_rowgroup_n_vecs =
	    work.rowgroup.source_n_vecs != 0 ? work.rowgroup.source_n_vecs : work.rowgroup.n_vecs;
	work.owns_rowgroup  = true;
	// JPEG's projection/selected-vector path appends columns directly instead
	// of using append_expressions(), so resolve external dictionaries here.
	// This keeps DICTREF strictly host-side and guarantees that cache misses,
	// selected-vector decodes, and full-rowgroup decodes all upload local plans.
	{
		std::vector<fastlens::expression::Expression> expressions;
		if (work.rowgroup.materialized_column_indices.empty()) {
			expressions = fastlens::expression::assemble(work.rowgroup);
		} else {
			// A coefficient-range read deliberately leaves non-selected columns
			// unmaterialized while preserving their physical indices. DICTREF
			// resolution still needs an index-addressable expression vector, but
			// must not validate or inspect those unmaterialized placeholders.
			expressions.reserve(work.rowgroup.columns.size());
			for (auto& column : work.rowgroup.columns) {
				expressions.push_back(fastlens::expression::Expression {&column});
			}
		}
		fastlens::execution::resolve_dict_refs(expressions);
	}
	if (work.rowgroup.columns.size() < 64) {
		throw std::runtime_error("JPEG DCT FLS rowgroup has fewer than 64 coefficient columns");
	}

	fastlens::execution::ExecutionConfig cfg;
	cfg.write_out                                    = true;
	cfg.unpack_n_vectors                             = std::max(1U, decode_unpack_n_vectors);
	work.decode_unpack_n_vectors                     = cfg.unpack_n_vectors;
	size_t                     selected_vector_count = 0;
	JpegDctRuntimePolicyResult policy {};
	const bool                 can_reuse_vector_plan = rowgroup_plan.has_vector_plan &&
	                                   rowgroup_plan.full_vector_count == work.logical_rowgroup_n_vecs &&
	                                   cfg.unpack_n_vectors == kJpegDctDeviceUnpackNVectors;
	if (can_reuse_vector_plan) {
		work.selected_vectors = &rowgroup_plan.selected_vectors;
		selected_vector_count = rowgroup_plan.selected_vector_count;
		policy                = rowgroup_plan.runtime_policy;
	} else {
		work.owned_selected_vectors =
		    selected_decode_vectors(rowgroup_plan.items, work.rowgroup.n_vecs, cfg.unpack_n_vectors);
		work.selected_vectors = &work.owned_selected_vectors;
		const bool selected_chunks_fit =
		    selected_decode_chunks_fit(*work.selected_vectors, work.rowgroup.n_vecs, cfg.unpack_n_vectors);
		selected_vector_count =
		    selected_decode_vector_count(*work.selected_vectors, work.rowgroup.n_vecs, cfg.unpack_n_vectors);
		policy = choose_jpeg_dct_runtime_policy(selected_vector_count, work.rowgroup.n_vecs, selected_chunks_fit);
	}
	record_runtime_policy(policy, execution_stats);
	work.decodes_full_rowgroup = policy.decision == JpegDctRuntimePolicyDecision::kFullRowgroup;
	if (work.decodes_full_rowgroup && work.rowgroup.n_vecs % cfg.unpack_n_vectors != 0U) {
		throw std::runtime_error("JPEG DCT batch unpack width is incompatible with a full rowgroup");
	}
	if (work.decodes_full_rowgroup) {
		work.gather_items = &rowgroup_plan.items;
	} else if (can_reuse_vector_plan && !rowgroup_plan.selected_gather_items.empty()) {
		work.gather_items = &rowgroup_plan.selected_gather_items;
	} else {
		work.owned_gather_items =
		    remap_items_to_selected_vectors(rowgroup_plan.items, *work.selected_vectors, cfg.unpack_n_vectors);
		work.gather_items = &work.owned_gather_items;
	}
	if (rowgroup_plan.image_major_planless) {
		work.active_physical_coefficients = selected_coefficients;
	} else if (rowgroup_plan.block_major_planless) {
		work.active_physical_coefficients = selected_coefficients;
		work.block_major_planless         = rowgroup_plan.block_major_planless;
	} else if (!rowgroup_plan.planless_images.empty()) {
		work.active_physical_coefficients = selected_coefficients;
		work.planless_images              = &rowgroup_plan.planless_images;
	} else if (!rowgroup_plan.fixed_transform_items.empty()) {
		work.active_physical_coefficients = selected_coefficients;
		if (work.decodes_full_rowgroup) {
			work.fixed_transform_items = &rowgroup_plan.fixed_transform_items;
		} else if (can_reuse_vector_plan && !rowgroup_plan.selected_fixed_transform_items.empty()) {
			work.fixed_transform_items = &rowgroup_plan.selected_fixed_transform_items;
		} else {
			work.owned_fixed_transform_items = remap_fixed_transform_items_to_selected_vectors(
			    rowgroup_plan.fixed_transform_items, *work.selected_vectors, cfg.unpack_n_vectors);
			work.fixed_transform_items = &work.owned_fixed_transform_items;
		}
	} else if (!force_projection) {
		work.active_physical_coefficients = selected_coefficients;
	} else {
		const std::vector<JpegDctDeviceProjectionItem>* logical_projection_items = nullptr;
		if (work.decodes_full_rowgroup) {
			logical_projection_items = &rowgroup_plan.projection_items;
		} else if (can_reuse_vector_plan && !rowgroup_plan.selected_projection_items.empty()) {
			logical_projection_items = &rowgroup_plan.selected_projection_items;
		} else {
			work.owned_projection_items = remap_projection_items_to_selected_vectors(
			    rowgroup_plan.projection_items, *work.selected_vectors, cfg.unpack_n_vectors);
			logical_projection_items = &work.owned_projection_items;
		}
		if (logical_projection_items == nullptr || logical_projection_items->empty()) {
			throw std::runtime_error("JPEG DCT rowgroup projection plan is missing");
		}
		auto resolved_projection    = resolve_projection_physical_columns(work.rowgroup, *logical_projection_items);
		work.owned_projection_items = std::move(resolved_projection.items);
		work.projection_items       = &work.owned_projection_items;
		work.active_physical_coefficients = std::move(resolved_projection.active_physical_coefficients);
	}
	const size_t actual_selected_vector_count =
	    work.decodes_full_rowgroup ? work.rowgroup.n_vecs : selected_vector_count;
	execution_stats.selected_vector_count += actual_selected_vector_count;
	if (!work.decodes_full_rowgroup && work.rowgroup.packed_device_payload != nullptr &&
	    std::getenv("FASTLENS_VECTOR_BUNDLE_COMPACT_SELECTED") != nullptr) {
		fastlens::runtime::compact_selected_vectors(work.rowgroup, *work.selected_vectors);
		work.owned_decode_vectors.resize(work.rowgroup.n_vecs);
		std::iota(work.owned_decode_vectors.begin(), work.owned_decode_vectors.end(), uint32_t {0});
		work.decode_vectors = &work.owned_decode_vectors;
	}
	if (work.rowgroup.source_n_vecs != 0) {
		if (!can_reuse_vector_plan || work.decodes_full_rowgroup || cfg.unpack_n_vectors != 1)
			throw std::logic_error("compact read requires the selected-vector decode plan");
		work.owned_decode_vectors.resize(work.rowgroup.n_vecs);
		std::iota(work.owned_decode_vectors.begin(), work.owned_decode_vectors.end(), uint32_t {0});
		work.decode_vectors = &work.owned_decode_vectors;
	}
	if (cache != nullptr && cache->capacity > 0 && work.decodes_full_rowgroup) {
		const auto rowgroup_bytes = decoded_rowgroup_bytes(work.rowgroup.n_tuples);
		if (rowgroup_bytes <= cache->capacity && work.rowgroup.n_tuples <= std::numeric_limits<uint32_t>::max()) {
			work.cache_entry              = std::make_unique<JpegDctDeviceDecodedRowgroupCacheEntry>();
			work.cache_entry->rows        = static_cast<uint32_t>(work.rowgroup.n_tuples);
			work.cache_entry->bytes       = rowgroup_bytes;
			work.cache_entry->last_access = ++cache->clock;
			work.cache_entry->blocks.emplace(work.rowgroup.n_tuples * 64U);
		}
	}
	return work;
}

void finish_cached_gather_after_wait(JpegDctDeviceScratch& scratch, JpegDctDeviceExecutionStats& execution_stats) {
	if (!scratch.cached_gather_in_flight) {
		return;
	}
	const auto elapsed_ms = static_cast<double>(scratch.cached_gather_done.elapsed_since(scratch.cached_gather_start));
	if (scratch.cached_fixed_transform_in_flight) {
		execution_stats.fixed_transform_ms += elapsed_ms;
	} else {
		execution_stats.cached_gather_ms += elapsed_ms;
		execution_stats.gather_ms += elapsed_ms;
	}
	if (scratch.cache_hit_stream) {
		fastlens::memory::complete_h2d(scratch.cache_hit_stream.get());
	}
	scratch.host_cached_gather_uploads.clear();
	scratch.host_cached_fixed_transform_uploads.clear();
	scratch.cached_gather_in_flight          = false;
	scratch.cached_fixed_transform_in_flight = false;
}

void drain_cached_gather(JpegDctDeviceScratch& scratch, JpegDctDeviceExecutionStats& execution_stats) {
	if (!scratch.cached_gather_in_flight) {
		return;
	}
	// Drain only when cached-gather scratch must be reused or a legacy default-stream caller needs host ordering.
	scratch.cached_gather_done.synchronize();
	++execution_stats.internal_sync_count;
	++execution_stats.cached_gather_sync_count;
	finish_cached_gather_after_wait(scratch, execution_stats);
}

void make_stream_wait_for_cached_gather(cudaStream_t                 stream,
                                        JpegDctDeviceScratch&        scratch,
                                        JpegDctDeviceExecutionStats& execution_stats) {
	if (!scratch.cached_gather_in_flight) {
		return;
	}
	if (stream == nullptr) {
		drain_cached_gather(scratch, execution_stats);
		return;
	}
	CUDA_SAFE_CALL(cudaStreamWaitEvent(stream, scratch.cached_gather_done.get(), 0));
	++execution_stats.cached_gather_event_handoff_count;
}

void finish_workset_run_after_stream_tail_wait(fastlens::runtime::AsyncWorksetRun& run) {
	if (!run.active) {
		return;
	}
	if (run.queued != nullptr && run.start != nullptr) {
		run.pre_kernel_event_ms = static_cast<double>(run.start->elapsed_since(*run.queued));
	}
	if (run.start != nullptr && run.stop != nullptr) {
		run.elapsed_ms = static_cast<double>(run.stop->elapsed_since(*run.start));
	}
	run.queued = nullptr;
	run.start  = nullptr;
	run.stop   = nullptr;
	run.active = false;
}

void release_completed_workset(fastlens::runtime::ExecutionWorkset&      workset,
                               fastlens::runtime::ExecutionWorksetGuard& guard,
                               const bool                            preserve_resources) {
	fastlens::runtime::release_workset(workset, preserve_resources, true);
	guard.dismiss();
}

void execute_decoded_rowgroup_batch(std::vector<DecodedRowgroupWork>&       works,
                                    const std::vector<uint32_t>*            fixed_transform_item_order,
                                    const std::vector<uint32_t>*            fixed_transform_group_offsets,
                                    int16_t*                                output,
                                    int16_t*                                y_output,
                                    int16_t*                                cbcr_output,
                                    float*                                  y_accum,
                                    float*                                  cbcr_accum,
                                    const uint16_t*                         fixed_quant_tables,
                                    const float*                            fixed_resize_weight_matrices,
	                                const JpegDctDeviceImageMajorPlanlessPlan* image_major_planless,
                                    const JpegDctGridTransformSpec&         grid_transform,
                                    const std::vector<uint8_t>&             selected_coefficients,
                                    const JpegDctCoefficientSelectionShape& selection_shape,
                                    const bool                              output_ycbcr_dct_grid,
                                    const bool                              output_transformed_dct_grid,
                                    JpegDctDeviceDecodedRowgroupCache*      cache,
                                    JpegDctDeviceCacheStats&                batch_cache_stats,
                                    JpegDctDeviceExecutionStats&            execution_stats,
                                    JpegDctDeviceScratch&                   scratch,
	                                const bool                              async_completion,
	                                const std::shared_ptr<ActualTransientMemoryTracker>& transient_tracker,
	                                const size_t                            kernel_referenced_backing_bytes) {
	if (works.empty()) {
		return;
	}
	struct TransientScope {
		std::shared_ptr<ActualTransientMemoryTracker> tracker;
		~TransientScope() {
			if (tracker) {
				tracker->clear_decode_arena_used();
				tracker->clear_kernel_referenced_backing();
			}
		}
	} transient_scope {transient_tracker};
	if (transient_tracker) {
		transient_tracker->set_kernel_referenced_backing(kernel_referenced_backing_bytes);
	}

	fastlens::execution::ExecutionConfig cfg;
	cfg.write_out        = true;
	cfg.unpack_n_vectors = works.front().decode_unpack_n_vectors;
	for (const auto& work : works) {
		if (work.decode_unpack_n_vectors != cfg.unpack_n_vectors) {
			throw std::runtime_error("JPEG DCT decode batch mixed incompatible unpack widths");
		}
	}
	auto&                                workset = scratch.decode_workset;
	fastlens::runtime::ExecutionWorksetGuard guard(workset);
	workset.outputs.minimum_capacity_bytes = scratch.decode_workset_output_arena_capacity_plan_bytes;
	const auto                           build_start = Clock::now();
	fastlens::runtime::reserve_batch_expr_storage(workset, works.size() * kJpegDctCoefficientCount);
	workset.buffers.pending_device_scatters.reserve(works.size());
	size_t packed_scatter_range_count = 0U;
	for (const auto& work : works) {
		if (work.rowgroup.packed_device_payload) {
			packed_scatter_range_count += work.rowgroup.packed_device_payload->ranges.size();
		}
	}
	workset.buffers.device_scatter_copies.reserve(packed_scatter_range_count);
	for (size_t idx = 0; idx < works.size(); ++idx) {
		auto& work                          = works[idx];
		work.expr_index_base                = idx * 64U;
		const auto physical_selection_shape = classify_coefficient_selection(work.active_physical_coefficients);
		append_jpeg_rowgroup_columns(
		    workset,
		                             work.rowgroup,
		                             cfg,
		                             work.expr_index_base,
		                             work.active_physical_coefficients,
		                             physical_selection_shape,
		                             work.decodes_full_rowgroup
		                                 ? nullptr
		                                 : (work.decode_vectors != nullptr ? work.decode_vectors : work.selected_vectors));
	}
	if (workset.buffers.chunk_arena != nullptr) {
		workset.buffers.chunk_arena->set_minimum_capacity_bytes(
		    scratch.decode_workset_chunk_arena_capacity_plan_bytes);
	}
	const auto build_end = Clock::now();
	execution_stats.workset_build_ms += elapsed_ms(build_start, build_end);
	const auto upload_start     = Clock::now();
	const auto upload_breakdown = fastlens::runtime::upload_workset(workset, cfg);
	const auto upload_end       = Clock::now();
	execution_stats.workset_upload_ms += elapsed_ms(upload_start, upload_end);
	execution_stats.workset_upload_prep_ms += upload_breakdown.prep_ms;
	execution_stats.workset_upload_arena_ms += upload_breakdown.arena_upload_ms;
	execution_stats.workset_upload_arena_pack_ms += upload_breakdown.arena_pack_ms;
	execution_stats.workset_upload_arena_layout_ms += upload_breakdown.arena.layout_ms;
	execution_stats.workset_upload_arena_alloc_ms += upload_breakdown.arena.alloc_ms;
	execution_stats.workset_upload_arena_resolve_ms += upload_breakdown.arena.resolve_ms;
	execution_stats.workset_upload_dma_issue_ms += upload_breakdown.arena.dma_issue_ms;
	execution_stats.workset_upload_event_record_ms += upload_breakdown.event_record_ms;
	execution_stats.workset_upload_dma_bytes += upload_breakdown.arena.dma_bytes;
	execution_stats.workset_upload_dma_count += upload_breakdown.arena.dma_count;
	execution_stats.decode_workset_output_arena_requested_bytes =
	    std::max(execution_stats.decode_workset_output_arena_requested_bytes,
	             upload_breakdown.output_arena.requested_bytes);
	execution_stats.decode_workset_output_arena_capacity_bytes =
	    std::max(execution_stats.decode_workset_output_arena_capacity_bytes,
	             upload_breakdown.output_arena.capacity_bytes);
	execution_stats.decode_workset_output_arena_growth_count += upload_breakdown.output_arena.growth_count;
	execution_stats.decode_workset_output_arena_growth_bytes += upload_breakdown.output_arena.growth_bytes;
	execution_stats.decode_workset_chunk_arena_requested_bytes =
	    std::max(execution_stats.decode_workset_chunk_arena_requested_bytes,
	             upload_breakdown.arena.device_capacity.requested_bytes);
	execution_stats.decode_workset_chunk_arena_capacity_bytes =
	    std::max(execution_stats.decode_workset_chunk_arena_capacity_bytes,
	             upload_breakdown.arena.device_capacity.capacity_bytes);
	execution_stats.decode_workset_chunk_arena_growth_count +=
	    upload_breakdown.arena.device_capacity.growth_count;
	execution_stats.decode_workset_chunk_arena_growth_bytes +=
	    upload_breakdown.arena.device_capacity.growth_bytes;
	if (transient_tracker) {
		const auto checked_sum = [](const size_t lhs, const size_t rhs, const char* const label) {
			if (rhs > std::numeric_limits<size_t>::max() - lhs) {
				throw std::overflow_error(std::string("actual transient ") + label + " overflow");
			}
			return lhs + rhs;
		};
		transient_tracker->set_decode_arena(
		    checked_sum(upload_breakdown.output_arena.requested_bytes,
		                upload_breakdown.arena.device_capacity.requested_bytes,
		                "decoded arena used bytes"),
		    checked_sum(upload_breakdown.output_arena.capacity_bytes,
		                upload_breakdown.arena.device_capacity.capacity_bytes,
		                "decoded arena capacity bytes"));
	}
	++execution_stats.workset_count;
	++execution_stats.workset_upload_count;
	size_t launches = 0;
	auto   run      = fastlens::runtime::run_workset_async(workset, 1, cfg, nullptr, &launches);
	execution_stats.decode_kernel_launch_count += launches;
	if (fastlens::runtime::use_async_h2d() && workset.transfer.h2d_stream && workset.transfer.h2d_ready_event) {
		++execution_stats.copy_to_decode_event_handoff_count;
	}
	const cudaStream_t decode_stream = run.stream;

	auto& sources = scratch.host_bound_sources;
	const bool materializes_dense_cache =
	    cache != nullptr && cache->capacity > 0 && selects_all_coefficients(selected_coefficients);
	const bool uses_decoded_gather = !output_ycbcr_dct_grid;
	const bool batch_has_expanded_fixed_transform =
	    output_transformed_dct_grid && std::any_of(works.begin(), works.end(), [](const auto& work) {
		    return work.fixed_transform_items != nullptr && !work.fixed_transform_items->empty();
	    });
	const bool batch_has_planless_fixed_transform = output_transformed_dct_grid &&
	    (image_major_planless != nullptr || std::any_of(works.begin(), works.end(), [](const auto& work) {
		    return (work.planless_images != nullptr && !work.planless_images->empty()) ||
		           static_cast<bool>(work.block_major_planless);
	    }));
	if (batch_has_expanded_fixed_transform && batch_has_planless_fixed_transform) {
		throw std::runtime_error("JPEG DCT workset mixed expanded and planless fixed transforms");
	}
	const bool batch_has_fixed_transform = batch_has_expanded_fixed_transform || batch_has_planless_fixed_transform;
	if (async_completion && (!batch_has_planless_fixed_transform || cache != nullptr ||
	                         scratch.decoded_batch_cleanup_pending)) {
		throw std::runtime_error("asynchronous JPEG DCT completion requires one uncached planless workset");
	}
	if (async_completion && run.start != nullptr && run.stop != nullptr) {
		scratch.async_decode_start_event = std::move(*run.start);
		scratch.async_decode_done_event  = std::move(*run.stop);
		run.start  = nullptr;
		run.stop   = nullptr;
		run.active = false;
	}
	cudaStream_t materialize_stream = decode_stream;
	if (batch_has_fixed_transform) {
		scratch.decode_to_transform_event.create_with_flags(cudaEventDisableTiming);
		scratch.decode_to_transform_event.record(decode_stream);
		materialize_stream = scratch.stream_for_transform();
		CUDA_SAFE_CALL(cudaStreamWaitEvent(materialize_stream, scratch.decode_to_transform_event.get(), 0));
		++execution_stats.decode_to_transform_event_handoff_count;
	}
	scratch.make_stream_wait_for_output_initialization(materialize_stream);
	make_stream_wait_for_cached_gather(materialize_stream, scratch, execution_stats);
	const bool use_dense_bindings        = materializes_dense_cache || uses_decoded_gather || batch_has_fixed_transform;
	bind_coeff_columns_batch(works,
	                         workset,
	                         selected_coefficients,
	                         selection_shape,
	                         use_dense_bindings,
	                         sources,
	                         execution_stats);
	if (batch_has_planless_fixed_transform) {
		project_planless_transformed_dct_grid_batch(sources,
		                                            works,
		                                            image_major_planless,
		                                            fixed_quant_tables,
		                                            fixed_resize_weight_matrices,
		                                            grid_transform,
		                                            y_accum,
		                                            cbcr_accum,
		                                            scratch,
		                                            execution_stats,
		                                            scratch.transform_blocks_per_launch,
		                                            scratch.transform_ctas_per_launch,
		                                            materialize_stream);
	} else if (batch_has_expanded_fixed_transform) {
		project_transformed_dct_grid_batch(sources,
		                                   works,
		                                   fixed_transform_item_order,
		                                   fixed_transform_group_offsets,
		                                   fixed_quant_tables,
		                                   fixed_resize_weight_matrices,
		                                   grid_transform,
		                                   y_accum,
		                                   cbcr_accum,
		                                   scratch,
		                                   execution_stats,
		                                   materialize_stream);
	} else if (uses_decoded_gather) {
		gather_decoded_rowgroup_batch(
		    sources, works, selected_coefficients, output, scratch, execution_stats, materialize_stream);
	} else if (output_ycbcr_dct_grid) {
		project_decoded_ycbcr_grid_batch(sources,
		                                 works,
		                                 materializes_dense_cache,
		                                 y_output,
		                                 cbcr_output,
		                                 y_accum,
		                                 cbcr_accum,
		                                 scratch,
		                                 execution_stats,
		                                 materialize_stream);

	}
	if (materializes_dense_cache) {
		auto& materialize_items = scratch.host_materialize_items;
		materialize_items.clear();
		materialize_items.reserve(works.size());
		for (size_t source_idx = 0; source_idx < works.size(); ++source_idx) {
			auto& work = works[source_idx];
			if (work.cache_entry) {
				if (work.rowgroup.n_tuples > std::numeric_limits<uint32_t>::max()) {
					throw std::runtime_error("JPEG DCT rowgroup is too large for device cache materialization");
				}
				const auto row_count = static_cast<uint32_t>(work.rowgroup.n_tuples);
				materialize_items.push_back(JpegDctDeviceMaterializeBatchItem {
				    static_cast<uint32_t>(source_idx), row_count, work.cache_entry->blocks->get()});
			}
		}
		materialize_dense_rowgroup_batch(materialize_items, scratch, execution_stats, materialize_stream);
	}
	scratch.ensure_decoded_batch_events();
	scratch.decoded_batch_gather_done.record(materialize_stream);
	if (async_completion) {
		if (transient_scope.tracker) {
			if (scratch.decoded_batch_transient_cleanup) {
				throw std::runtime_error("asynchronous JPEG DCT transient cleanup is already pending");
			}
			const auto deferred_tracker = transient_scope.tracker;
			scratch.decoded_batch_transient_cleanup = [deferred_tracker]() noexcept {
				deferred_tracker->clear_decode_arena_used();
				deferred_tracker->clear_kernel_referenced_backing();
			};
			// The scratch now owns the cleanup lifetime.  Keep the decode arenas and
			// kernel-referenced backing accounted until its asynchronous tail is joined.
			transient_scope.tracker.reset();
		}
		guard.dismiss();
		scratch.decoded_batch_cleanup_pending = true;
		return;
	}

	// Rowgroup metadata, workset output arena, and scratch are reused after this batch.
	// Wait only for the projection completion event; batch-level workset ownership can remove this later.
	scratch.decoded_batch_gather_done.synchronize();
	++execution_stats.internal_sync_count;
	++execution_stats.decoded_batch_sync_count;
	if (scratch.planless_transform_timing_in_flight) {
		execution_stats.planless_transform_gpu_kernel_ms += static_cast<double>(
		    scratch.planless_transform_done_event.elapsed_since(scratch.planless_transform_start_event));
		scratch.planless_transform_timing_in_flight = false;
	}
	if (decode_stream != nullptr) {
		fastlens::memory::complete_h2d(decode_stream);
	}
	if (materialize_stream != nullptr && materialize_stream != decode_stream) {
		fastlens::memory::complete_h2d(materialize_stream);
	}
	finish_cached_gather_after_wait(scratch, execution_stats);
	if (run.stop != nullptr) {
		const auto elapsed_ms = static_cast<double>(scratch.decoded_batch_gather_done.elapsed_since(*run.stop));
		if (uses_decoded_gather) {
			execution_stats.decoded_gather_ms += elapsed_ms;
			execution_stats.gather_ms += elapsed_ms;
		} else if (batch_has_fixed_transform) {
			execution_stats.fixed_transform_ms += elapsed_ms;
		} else {
			execution_stats.decoded_projection_ms += elapsed_ms;
			execution_stats.projection_ms += elapsed_ms;
		}
	}
	finish_workset_run_after_stream_tail_wait(run);
	execution_stats.decode_ms += run.elapsed_ms;

	if (cache != nullptr && cache->capacity > 0) {
		for (auto& work : works) {
			cache->insert_ready_entry(work.cache_key, std::move(work.cache_entry), batch_cache_stats);
		}
	}
	works.clear();
	release_completed_workset(workset, guard, /*preserve_resources=*/true);
}

void execute_cached_rowgroup_hits(const std::vector<JpegDctDeviceCachedGatherBatchItem>& items,
                                  int16_t*                                               output,
                                  JpegDctDeviceExecutionStats&                           execution_stats,
                                  JpegDctDeviceScratch&                                  scratch) {
	if (items.empty()) {
		return;
	}
	if (scratch.cached_gather_in_flight && scratch.cached_fixed_transform_in_flight) {
		drain_cached_gather(scratch, execution_stats);
	}
	// Cached gathers use one stream. If the item scratch already has capacity, the next upload is
	// stream-ordered after the previous gather and does not need a host wait. Growing the buffer may
	// free the old device pointer, so that path still drains first.
	if (scratch.cached_gather_in_flight && scratch.cached_gather_items.needs_reallocation(items.size())) {
		drain_cached_gather(scratch, execution_stats);
	}
	auto& upload_items = scratch.host_cached_gather_uploads.emplace_back(items.begin(), items.end());
	execution_stats.gather_item_count += items.size();
	execution_stats.cached_gather_item_count += items.size();
	const cudaStream_t stream = scratch.stream_for_cache_hit();
	scratch.ensure_cached_gather_events();
	if (!scratch.cached_gather_in_flight) {
		scratch.cached_gather_start.record(stream);
		scratch.cached_fixed_transform_in_flight = false;
	}
	gather_cached_rowgroups_batch(upload_items, output, scratch, execution_stats, stream);
	scratch.cached_gather_done.record(stream);
	scratch.cached_gather_in_flight = true;
}

void execute_cached_fixed_transform_hits(const std::vector<JpegDctDeviceCachedFixedTransformBatchItem>& items,
    const uint16_t*                                                quant_tables,
    const float*                                                   resize_weight_matrices,
    const JpegDctGridTransformSpec&                                transform,
    float*                                                         y_accum,
    float*                                                         cbcr_accum,
    JpegDctDeviceExecutionStats&                                   execution_stats,
    JpegDctDeviceScratch&                                          scratch) {
	if (items.empty()) {
		return;
	}
	if (scratch.cached_gather_in_flight && !scratch.cached_fixed_transform_in_flight) {
		drain_cached_gather(scratch, execution_stats);
	}
	if (scratch.cached_gather_in_flight && scratch.cached_fixed_transform_items.needs_reallocation(items.size())) {
		drain_cached_gather(scratch, execution_stats);
	}
	auto& upload_items = scratch.host_cached_fixed_transform_uploads.emplace_back(items.begin(), items.end());
	const auto stream = scratch.stream_for_cache_hit();
	scratch.make_stream_wait_for_output_initialization(stream);
	if (scratch.fixed_constants_ready_event) {
		CUDA_SAFE_CALL(cudaStreamWaitEvent(stream, scratch.fixed_constants_ready_event.get(), 0));
	}
	scratch.ensure_cached_gather_events();
	if (!scratch.cached_gather_in_flight) {
		scratch.cached_gather_start.record(stream);
		scratch.cached_fixed_transform_in_flight = true;
	}
	scratch.cached_fixed_transform_items.upload(upload_items.data(), upload_items.size(), stream, execution_stats);
	constexpr unsigned kThreads = 64;
	const dim3 block(kThreads);
	const dim3 grid(static_cast<unsigned>(upload_items.size()));
	transformed_dct_grid_cached_kernel<<<grid, block, 0, stream>>>(scratch.cached_fixed_transform_items.data,
	    upload_items.size(),
	    quant_tables,
	    resize_weight_matrices,
	    transform.clamp_min,
	    transform.clamp_max,
	    y_accum,
	    cbcr_accum);
	CUDA_SAFE_CALL(cudaGetLastError());
	++execution_stats.materialize_kernel_launch_count;
	execution_stats.fixed_transform_item_count += upload_items.size();
	execution_stats.cached_gather_item_count += upload_items.size();
	scratch.cached_gather_done.record(stream);
	scratch.cached_gather_in_flight = true;
}

void execute_unified_image_major_plan(const std::vector<JpegDctDeviceShardPlan>&       shards,
                                      const std::vector<uint32_t>*                     fixed_transform_item_order,
                                      const std::vector<uint32_t>*                     fixed_transform_group_offsets,
                                      int16_t*                                         output,
                                      int16_t*                                         y_output,
                                      int16_t*                                         cbcr_output,
                                      float*                                           y_accum,
                                      float*                                           cbcr_accum,
                                      const uint16_t*                                  fixed_quant_tables,
                                      const float*                                     fixed_resize_weight_matrices,
                                      const JpegDctGridTransformSpec&                  grid_transform,
                                      const bool                                       output_ycbcr_dct_grid,
                                      const bool                                       output_transformed_dct_grid,
                                      const bool                                       compact_v3_storage,
                                      const bool                                       async_planless_completion,
                                      const std::vector<uint8_t>&                      selected_coefficients,
                                      const JpegDctCoefficientSelectionShape&          selection_shape,
                                      JpegDctDeviceDecodedRowgroupCache*               cache,
                                      JpegDctDeviceCacheStats&                         batch_cache_stats,
                                      JpegDctDeviceExecutionStats&                     execution_stats,
                                      JpegDctDeviceScratch&                            scratch,
                                      const size_t                                     decode_batch_rowgroups,
	                                  const size_t                                     decode_workset_capacity_bytes,
	                                  const JpegDctBlockMajorDoubleBufferPolicy        double_buffer_policy,
                                      const JpegDctDeviceRowgroupPrefetchConfig&       rowgroup_read_parallelism,
                                      std::vector<JpegDctDeviceCachedGatherBatchItem>& cached_pending,
                                      std::vector<JpegDctDeviceCachedFixedTransformBatchItem>& cached_fixed_pending) {
	auto& pending = scratch.host_pending_works;
	pending.clear();
	auto transient_tracker = std::make_shared<ActualTransientMemoryTracker>();
	// These allocations belong to the reusable reader scratch, including on a
	// later request that needs no split-source values of its own.
	transient_tracker->set_split_buffers(0U,
	                                     scratch.split_down2_source.capacity * sizeof(float),
	                                     0U,
	                                     scratch.split_down2_blocks.capacity * sizeof(JpegDctSplitDown2Block));
	scratch.host_planless_active_output_blocks.clear();
	scratch.host_planless_output_groups.clear();
	scratch.host_planless_group_offsets.clear();
	scratch.host_planless_image_indices.clear();
	scratch.host_planless_active_output_offsets.clear();
	scratch.host_planless_repeated_image_count = 1U;
	scratch.planless_integer_upsample          = false;
	scratch.host_planless_output_block_counts.clear();
	scratch.host_planless_active_output_schedule_mapping.reset();
	scratch.host_planless_active_output_workset       = 0U;
	scratch.planless_active_output_schedule_uploaded = false;
	size_t rowgroup_count = 0;
	const JpegDctDeviceImageMajorPlanlessPlan* image_major_planless = nullptr;
	for (const auto& shard : shards) {
		rowgroup_count += shard.rowgroups.size();
		if (shard.image_major_planless_owner) {
			if (image_major_planless != nullptr && image_major_planless != shard.image_major_planless_owner.get()) {
				throw std::runtime_error("unified JPEG DCT plan contains multiple image-major compact plans");
			}
			image_major_planless = shard.image_major_planless_owner.get();
		}
	}
	pending.reserve(rowgroup_count);
	const size_t effective_decode_batch_rowgroups =
	    decode_batch_rowgroups == 0 ? kDefaultJpegDctDecodeBatchRowgroups : decode_batch_rowgroups;
	const bool split_images = image_major_planless && !image_major_planless->worksets.empty();
	const bool defer_compact_final_flush =
	    async_planless_completion && compact_v3_storage && image_major_planless != nullptr;

	struct MissPlanRef {
		const JpegDctDeviceRowgroupPlan* rowgroup = nullptr;
		uint32_t                         shard_id = std::numeric_limits<uint32_t>::max();
		const std::filesystem::path*     fls_path = nullptr;
	};
	std::vector<MissPlanRef> misses;
	misses.reserve(rowgroup_count);

	// Classify the entire cross-shard batch before any miss can insert into and
	// evict from the cache. Hit buffers are gathered first; all remaining misses
	// are then safe to aggregate into worksets independent of physical shard.
	for (const auto& shard : shards) {
		for (const auto& rowgroup_plan : shard.rowgroups) {
			const auto source_shard_id = rowgroup_plan.source_shard_id == std::numeric_limits<uint32_t>::max()
			                                 ? shard.shard_id
			                                 : rowgroup_plan.source_shard_id;
			const auto* source_fls_path =
			    rowgroup_plan.source_fls_path == nullptr ? shard.fls_path : rowgroup_plan.source_fls_path;
			const auto key = JpegDctDeviceDecodedRowgroupCacheKey {source_shard_id, rowgroup_plan.rowgroup_index};
			if (cache != nullptr && cache->capacity > 0) {
				auto it = cache->entries.find(key);
				if (it != cache->entries.end() && it->second->blocks.has_value()) {
					it->second->last_access = ++cache->clock;
					++batch_cache_stats.hits;
					const auto* dense = it->second->blocks->get();
					if (output_transformed_dct_grid) {
						cached_fixed_pending.reserve(cached_fixed_pending.size() +
						                             rowgroup_plan.fixed_transform_items.size());
						for (const auto& item : rowgroup_plan.fixed_transform_items) {
							cached_fixed_pending.push_back(JpegDctDeviceCachedFixedTransformBatchItem {
							    dense,
							    JpegDctDeviceFixedTransformBatchItem {
							        0U,
							                                          item.row_in_rowgroup,
								          item.output_block_index,
								          item.component,
								          static_cast<uint8_t>(item.zigzag_columns ? 1U : 0U),
								          static_cast<uint8_t>(item.horizontal_flip ? 1U : 0U),
								          item.x_factor,
							                                          item.y_factor,
							                                          item.x_subblock,
							                                          item.y_subblock,
							                                          static_cast<uint8_t>(item.x_upsample ? 1U : 0U),
							                                          static_cast<uint8_t>(item.y_upsample ? 1U : 0U),
							                                          item.x_up_factor,
							                                          item.y_up_factor,
							                                          item.x_down_factor,
							                                          item.y_down_factor,
							                                          item.quant_table_index,
							                                          item.x_weight_matrix_index,
							                                          item.y_weight_matrix_index}});
						}
					} else {
						cached_pending.reserve(cached_pending.size() + rowgroup_plan.items.size());
						for (const auto& item : rowgroup_plan.items) {
							cached_pending.push_back(JpegDctDeviceCachedGatherBatchItem {
							    dense, item.row_in_rowgroup, item.output_block_index});
						}
					}
					continue;
				}
				++batch_cache_stats.misses;
			}
			misses.push_back(MissPlanRef {&rowgroup_plan, source_shard_id, source_fls_path});
		}
	}

	execute_cached_rowgroup_hits(cached_pending, output, execution_stats, scratch);
	execute_cached_fixed_transform_hits(cached_fixed_pending,
	                                    fixed_quant_tables,
	                                    fixed_resize_weight_matrices,
	                                    grid_transform,
	                                    y_accum,
	                                    cbcr_accum,
	                                    execution_stats,
	                                    scratch);
	cached_pending.clear();
	cached_fixed_pending.clear();
	unsigned batch_unpack_n_vectors = kJpegDctDeviceUnpackNVectors;
	for (const auto miss : misses) {
		if (miss.rowgroup == nullptr) {
			throw std::runtime_error("unified JPEG DCT cache miss plan is invalid");
		}
		batch_unpack_n_vectors = constrain_jpeg_dct_batch_unpack_n_vectors(batch_unpack_n_vectors, *miss.rowgroup);
	}

	size_t fixed_transform_source_item_offset = 0;
	size_t pending_estimated_resident_bytes   = 0U;
	execution_stats.decode_workset_capacity_bytes = decode_workset_capacity_bytes;
	const auto flush_pending = [&](const bool async_completion = false) {
		if (pending.empty()) {
			return;
		}
		const bool owns_active_output_slice = !scratch.host_planless_active_output_offsets.empty();
		const auto workset_item_count = fixed_transform_item_count(pending);
		size_t kernel_referenced_backing_bytes = 0U;
		for (const auto& work : pending) {
			if (work.rowgroup.backing_storage_capacity_bytes >
			    std::numeric_limits<size_t>::max() - kernel_referenced_backing_bytes) {
				throw std::overflow_error("actual transient kernel-referenced backing byte count overflow");
			}
			kernel_referenced_backing_bytes += work.rowgroup.backing_storage_capacity_bytes;
		}
        const auto workset_fixed_transform_plan = fixed_transform_plan_for_workset(fixed_transform_item_order,
		                                     fixed_transform_group_offsets,
		                                     fixed_transform_source_item_offset,
		                                     workset_item_count,
		                                     scratch);
		execute_decoded_rowgroup_batch(pending,
		                               workset_fixed_transform_plan.item_order,
		                               workset_fixed_transform_plan.group_offsets,
		                               output,
		                               y_output,
		                               cbcr_output,
		                               y_accum,
		                               cbcr_accum,
		                               fixed_quant_tables,
		                               fixed_resize_weight_matrices,
		                               image_major_planless,
		                               grid_transform,
		                               selected_coefficients,
		                               selection_shape,
		                               output_ycbcr_dct_grid,
		                               output_transformed_dct_grid,
		                               cache,
		                               batch_cache_stats,
		                               execution_stats,
		                               scratch,
		                               async_completion,
		                               transient_tracker,
		                               kernel_referenced_backing_bytes);
		fixed_transform_source_item_offset += workset_item_count;
		execution_stats.max_estimated_decode_workset_bytes =
		    std::max(execution_stats.max_estimated_decode_workset_bytes, pending_estimated_resident_bytes);
		pending_estimated_resident_bytes = 0U;
		if (owns_active_output_slice || split_images) {
			++scratch.host_planless_active_output_workset;
		}
	};
	const auto append_pending = [&](DecodedRowgroupWork work, const size_t estimated_resident_bytes) {
		const bool exceeds_remaining =
		    decode_workset_capacity_bytes != 0U && !pending.empty() &&
		    (pending_estimated_resident_bytes >= decode_workset_capacity_bytes ||
		     estimated_resident_bytes > decode_workset_capacity_bytes - pending_estimated_resident_bytes);
		if (exceeds_remaining && !defer_compact_final_flush) {
			flush_pending();
		}
		if (decode_workset_capacity_bytes != 0U && estimated_resident_bytes > decode_workset_capacity_bytes) {
			++execution_stats.oversized_decode_rowgroup_count;
		}
		pending_estimated_resident_bytes += estimated_resident_bytes;
		pending.push_back(std::move(work));
		if (pending.size() >= effective_decode_batch_rowgroups && !defer_compact_final_flush) {
			flush_pending();
		}
	};

	const bool block_major_planless = std::any_of(misses.begin(), misses.end(), [](const MissPlanRef& miss) {
		return miss.rowgroup != nullptr && static_cast<bool>(miss.rowgroup->block_major_planless);
	});
	// The parallel branch owns one materialized result per miss. Keep block-major
	// on the streaming branch until its prefetcher is replaced by a byte-bounded
	// double buffer; otherwise a large segment silently defeats the workset cap.
	const size_t configured_read_worker_count =
	    rowgroup_read_parallelism.enabled ? std::min(rowgroup_read_parallelism.workers, misses.size()) : 1U;
	const size_t read_worker_count = block_major_planless ? 1U : configured_read_worker_count;
	struct BoundedReadChunk {
		size_t begin           = 0U;
		size_t end             = 0U;
		size_t estimated_bytes = 0U;
	};
	std::vector<BoundedReadChunk> bounded_read_chunks;
	const bool bounded_double_buffer_candidate =
	    block_major_planless && !compact_v3_storage && rowgroup_read_parallelism.enabled &&
	    configured_read_worker_count > 1U &&
	    misses.size() > 1U;
	execution_stats.bounded_double_buffer_candidate = bounded_double_buffer_candidate;
	switch (double_buffer_policy) {
	case JpegDctBlockMajorDoubleBufferPolicy::kAutomatic:
		execution_stats.bounded_double_buffer_policy = "automatic";
		break;
	case JpegDctBlockMajorDoubleBufferPolicy::kEnabled:
		execution_stats.bounded_double_buffer_policy = "enabled";
		break;
	case JpegDctBlockMajorDoubleBufferPolicy::kDisabled:
		execution_stats.bounded_double_buffer_policy = "disabled";
		break;
	}
	const bool use_bounded_double_buffer =
	    bounded_double_buffer_candidate &&
	    double_buffer_policy != JpegDctBlockMajorDoubleBufferPolicy::kDisabled;
	if (use_bounded_double_buffer) {
		const size_t buffer_budget = std::max<size_t>(1U, decode_workset_capacity_bytes / 2U);
		for (size_t begin = 0U; begin < misses.size();) {
			size_t end   = begin;
			size_t bytes = 0U;
			while (end < misses.size() && end - begin < effective_decode_batch_rowgroups) {
				const auto* rowgroup = misses[end].rowgroup;
				if (rowgroup == nullptr) {
					throw std::runtime_error("bounded block-major read has an invalid rowgroup");
				}
				const auto next = rowgroup->estimated_workset_resident_bytes;
				if (end != begin && (bytes >= buffer_budget || next > buffer_budget - bytes)) {
					break;
				}
				bytes += next;
				++end;
			}
			if (end == begin) {
				throw std::runtime_error("bounded block-major read failed to make progress");
			}
			bounded_read_chunks.push_back({begin, end, bytes});
			begin = end;
		}
	}
	if (split_images) {
		const auto row_bytes = misses.front().rowgroup->estimated_workset_resident_bytes;
		size_t begin = 0;
		for (const auto& part : image_major_planless->worksets) {
			bounded_read_chunks.push_back({begin, begin + part.rowgroups, part.rowgroups * row_bytes});
			begin += part.rowgroups;
		}
		execution_stats.bounded_double_buffer_candidate = true;
	}
	if (block_major_planless) {
		std::vector<uint32_t> miss_worksets(misses.size(), 0U);
		uint32_t workset_count = 0U;
		if (!bounded_read_chunks.empty()) {
			if (bounded_read_chunks.size() > std::numeric_limits<uint32_t>::max()) {
				throw std::runtime_error("block-major active-output workset count exceeds uint32 range");
			}
			workset_count = static_cast<uint32_t>(bounded_read_chunks.size());
			for (uint32_t workset = 0U; workset < workset_count; ++workset) {
				const auto& chunk = bounded_read_chunks[workset];
				for (size_t miss_index = chunk.begin; miss_index < chunk.end; ++miss_index) {
					miss_worksets[miss_index] = workset;
				}
			}
		} else {
			size_t pending_bytes = 0U;
			size_t pending_rowgroups = 0U;
			for (size_t miss_index = 0U; miss_index < misses.size(); ++miss_index) {
				const auto bytes = misses[miss_index].rowgroup->estimated_workset_resident_bytes;
				const bool count_full = pending_rowgroups >= effective_decode_batch_rowgroups;
				const bool bytes_full = decode_workset_capacity_bytes != 0U && pending_bytes != 0U &&
				                        (pending_bytes >= decode_workset_capacity_bytes ||
				                         bytes > decode_workset_capacity_bytes - pending_bytes);
				if (count_full || bytes_full) {
					if (workset_count == std::numeric_limits<uint32_t>::max()) {
						throw std::runtime_error("block-major active-output workset count exceeds uint32 range");
					}
					++workset_count;
					pending_bytes     = 0U;
					pending_rowgroups = 0U;
				}
				miss_worksets[miss_index] = workset_count;
				pending_bytes += bytes;
				++pending_rowgroups;
			}
			if (!misses.empty()) {
				++workset_count;
			}
		}
		std::shared_ptr<const JpegDctDeviceBlockMajorPlanlessPlan> schedule_plan;
		std::vector<JpegDctDeviceBlockMajorRowgroupWorkset> rowgroup_worksets;
		rowgroup_worksets.reserve(misses.size());
		for (size_t miss_index = 0U; miss_index < misses.size(); ++miss_index) {
			const auto& rowgroup = *misses[miss_index].rowgroup;
			if (!schedule_plan) {
				schedule_plan = rowgroup.block_major_planless;
			} else if (schedule_plan.get() != rowgroup.block_major_planless.get()) {
				throw std::runtime_error("block-major execution contains multiple compact plans");
			}
			rowgroup_worksets.push_back(
			    {misses[miss_index].shard_id, rowgroup.rowgroup_index, miss_worksets[miss_index]});
		}
		if (!schedule_plan || workset_count == 0U) {
			throw std::runtime_error("block-major execution could not resolve its active-output worksets");
		}
		const auto schedule_start = Clock::now();
		JpegDctDeviceBlockMajorActiveOutputSchedule schedule;
		bool schedule_built = false;
		if (rowgroup_worksets.empty()) {
			throw std::runtime_error("active-output execution has no rowgroups");
		}
		// P3 evidence shows >99% of consumer wait on canonical shard 0; later
		// schedule construction is already hidden. Persisting all 49 expanded
		// schedules would spend storage without improving the critical path, so
		// P4 deliberately publishes only that first-shard interval sidecar.
		const bool use_schedule_sidecar = schedule_plan->active_output_schedule_sidecar_enabled &&
		                                  rowgroup_worksets.front().shard_id == 0U;
		if (use_schedule_sidecar) {
			const auto schedule_shard_id = rowgroup_worksets.front().shard_id;
			std::vector<JpegDctActiveOutputDecisionRecord> ownership_decisions;
			ownership_decisions.reserve(misses.size());
			for (size_t miss_index = 0U; miss_index < misses.size(); ++miss_index) {
				const auto& rowgroup = *misses[miss_index].rowgroup;
				if (misses[miss_index].shard_id != schedule_shard_id) {
					throw std::runtime_error("scheduled active-output execution requires one shard");
				}
				// The persisted active-output schedule is a pure mapping from output
				// blocks to rowgroup worksets.  A legal full/bitmap read has no
				// compiled sparse plan, and its physical I/O choice cannot affect
				// that mapping.
				ownership_decisions.push_back(
				    {misses[miss_index].shard_id, rowgroup.rowgroup_index, miss_worksets[miss_index]});
			}
			const JpegDctActiveOutputScheduleKey sidecar_key {
			    schedule_plan->active_output_schedule_directory,
			    schedule_shard_id,
			    schedule_plan->canonical_plan_digest,
			    jpeg_dct_active_output_decision_digest(ownership_decisions),
			    jpeg_dct_active_output_transform_digest(grid_transform),
			    decode_workset_capacity_bytes,
			    static_cast<uint32_t>(effective_decode_batch_rowgroups),
			    static_cast<uint32_t>(double_buffer_policy),
			    workset_count,
			    kJpegDctActiveOutputSchedulePlannerAbi};
			auto loaded = load_jpeg_dct_active_output_schedule(sidecar_key);
			if (loaded.hit && loaded.schedule.has_value()) {
				schedule = std::move(*loaded.schedule);
				++execution_stats.active_output_schedule_sidecar_hit_count;
			} else {
				++execution_stats.active_output_schedule_sidecar_miss_count;
				if (loaded.rejected) {
					++execution_stats.active_output_schedule_sidecar_reject_count;
				}
				// Existing interval sidecars store expanded logical indices.
				schedule = build_block_major_active_output_schedule(*schedule_plan, rowgroup_worksets, grid_transform, false);
				schedule_built = true;
				auto persisted = persist_jpeg_dct_active_output_schedule(sidecar_key, schedule);
				if (persisted.rejected) {
					throw std::runtime_error("failed to persist active-output schedule sidecar: " +
					                         persisted.rejection_reason);
				}
				if (persisted.hit && persisted.schedule.has_value() &&
				    (persisted.schedule->offsets != schedule.offsets ||
				     persisted.schedule->active_output_blocks != schedule.active_output_blocks)) {
					throw std::runtime_error("racing active-output sidecar differs from the deterministic schedule");
				}
				schedule.sidecar_rejected = loaded.rejected;
				schedule.sidecar_persisted = persisted.persisted;
				schedule.sidecar_bytes = persisted.sidecar_bytes;
				schedule.sidecar_interval_count = persisted.interval_count;
				schedule.sidecar_load_ms = loaded.load_ms;
				schedule.sidecar_validation_ms = loaded.validation_ms;
				schedule.sidecar_persist_ms = persisted.persist_ms;
				if (persisted.persisted) {
					++execution_stats.active_output_schedule_sidecar_persist_count;
				}
			}
		} else {
			schedule = build_block_major_active_output_schedule(*schedule_plan, rowgroup_worksets, grid_transform);
			schedule_built = true;
		}
		execution_stats.planless_transform_active_output_planning_ms +=
		    elapsed_ms(schedule_start, Clock::now());
		if (schedule.offsets.size() != static_cast<size_t>(workset_count) + 1U) {
			throw std::runtime_error("block-major active-output schedule workset count mismatch");
		}
		if (schedule.logical_output_block_count != 0U &&
		    workset_count > std::numeric_limits<uint64_t>::max() / schedule.logical_output_block_count) {
			throw std::runtime_error("block-major full-scan diagnostic count overflow");
		}
		const auto full_scan = schedule.logical_output_block_count * workset_count;
		if (schedule.output_workset_ownership_count > full_scan) {
			throw std::runtime_error("block-major active-output schedule exceeds full-scan accounting");
		}
		execution_stats.planless_transform_full_scan_output_block_count += full_scan;
		execution_stats.planless_transform_skipped_output_block_count +=
		    full_scan - schedule.output_workset_ownership_count;
		execution_stats.planless_transform_active_output_index_bytes +=
		    schedule.active_output_blocks.size() * sizeof(uint32_t);
		execution_stats.planless_transform_active_output_offset_bytes +=
		    schedule.offsets.size() * sizeof(uint64_t);
		scratch.host_split_down2 = build_split_down2_plan(schedule, *schedule_plan, grid_transform);
		// Reserve before decoding so the full live working set includes the split
		// source and its device map. Upload/initialization still use the transform stream.
		scratch.split_down2_source.ensure_capacity(
		    scratch.host_split_down2.source_value_count, scratch.stream_for_transform(), execution_stats);
		scratch.split_down2_blocks.ensure_capacity(
		    scratch.host_split_down2.blocks.size(), scratch.stream_for_transform(), execution_stats);
		transient_tracker->set_split_buffers(scratch.host_split_down2.source_value_count * sizeof(float),
		                                     scratch.split_down2_source.capacity * sizeof(float),
		                                     scratch.host_split_down2.blocks.size() * sizeof(JpegDctSplitDown2Block),
		                                     scratch.split_down2_blocks.capacity * sizeof(JpegDctSplitDown2Block));
		const auto persistent_schedule_bytes =
		    static_cast<uint64_t>(schedule.active_output_blocks.size()) * sizeof(uint32_t) +
		    static_cast<uint64_t>(schedule.offsets.size()) * sizeof(uint64_t) +
		    schedule.groups.size() * sizeof(JpegDctDeviceActiveOutputGroup) +
		    schedule.group_offsets.size() * sizeof(uint64_t) + schedule.image_indices.size() * sizeof(uint32_t) +
		    scratch.host_split_down2.blocks.size() * sizeof(JpegDctSplitDown2Block);
		const auto persistent_schedule_capacity_bytes =
		    static_cast<uint64_t>(schedule.active_output_blocks.capacity()) * sizeof(uint32_t) +
		    static_cast<uint64_t>(schedule.offsets.capacity()) * sizeof(uint64_t) +
		    schedule.groups.capacity() * sizeof(JpegDctDeviceActiveOutputGroup) +
		    schedule.group_offsets.capacity() * sizeof(uint64_t) +
		    schedule.image_indices.capacity() * sizeof(uint32_t) +
		    scratch.host_split_down2.blocks.capacity() * sizeof(JpegDctSplitDown2Block);
		const auto sidecar_mapped_bytes = schedule.sidecar_mapped_bytes;
		const auto schedule_base_bytes =
		    persistent_schedule_bytes > std::numeric_limits<uint64_t>::max() - sidecar_mapped_bytes
		        ? std::numeric_limits<uint64_t>::max()
		        : persistent_schedule_bytes + sidecar_mapped_bytes;
		const auto schedule_peak = schedule_base_bytes > std::numeric_limits<uint64_t>::max() -
		                                                schedule.temporary_bytes_peak
		                               ? std::numeric_limits<uint64_t>::max()
		                               : schedule_base_bytes + schedule.temporary_bytes_peak;
		execution_stats.planless_transform_active_output_schedule_peak_bytes =
		    std::max(execution_stats.planless_transform_active_output_schedule_peak_bytes,
		             static_cast<size_t>(std::min<uint64_t>(schedule_peak, std::numeric_limits<size_t>::max())));
		const auto actual_schedule_base_bytes =
		    persistent_schedule_capacity_bytes > std::numeric_limits<uint64_t>::max() - sidecar_mapped_bytes
		        ? std::numeric_limits<uint64_t>::max()
		        : persistent_schedule_capacity_bytes + sidecar_mapped_bytes;
		const auto actual_schedule_peak = actual_schedule_base_bytes >
		                                          std::numeric_limits<uint64_t>::max() - schedule.temporary_bytes_peak
		                                      ? std::numeric_limits<uint64_t>::max()
		                                      : actual_schedule_base_bytes + schedule.temporary_bytes_peak;
		transient_tracker->record_active_schedule_build_peak(
		    static_cast<size_t>(std::min<uint64_t>(actual_schedule_peak, std::numeric_limits<size_t>::max())));
		execution_stats.planless_transform_source_contribution_count +=
		    static_cast<size_t>(schedule.source_contribution_count);
		execution_stats.planless_transform_source_contribution_visit_count +=
		    static_cast<size_t>(schedule.source_contribution_visit_count);
		execution_stats.planless_transform_output_workset_ownership_count +=
		    static_cast<size_t>(schedule.output_workset_ownership_count);
		execution_stats.planless_transform_group_workset_build_ms += schedule.group_workset_build_ms;
		execution_stats.planless_transform_active_output_count_ms += schedule.active_output_count_ms;
		execution_stats.planless_transform_active_output_prefix_ms += schedule.active_output_prefix_ms;
		execution_stats.planless_transform_active_output_fill_ms += schedule.active_output_fill_ms;
		execution_stats.planless_transform_active_output_workset_count += workset_count;
		execution_stats.planless_transform_active_output_schedule_build_count += schedule_built ? 1U : 0U;
		execution_stats.active_output_schedule_sidecar_bytes +=
		    static_cast<size_t>(std::min<uint64_t>(schedule.sidecar_bytes, std::numeric_limits<size_t>::max()));
		execution_stats.active_output_schedule_interval_count +=
		    static_cast<size_t>(std::min<uint64_t>(schedule.sidecar_interval_count,
		                                           std::numeric_limits<size_t>::max()));
		execution_stats.active_output_schedule_mapped_bytes_peak =
		    std::max(execution_stats.active_output_schedule_mapped_bytes_peak,
		             static_cast<size_t>(std::min<uint64_t>(schedule.sidecar_mapped_bytes,
		                                                    std::numeric_limits<size_t>::max())));
		if (schedule_plan->active_output_schedule_sidecar_enabled) {
			execution_stats.active_output_schedule_mmap_capacity_bytes =
			    kJpegDctActiveOutputScheduleMmapCapacityBytes;
			execution_stats.active_output_schedule_mmap_window_count =
			    kJpegDctActiveOutputScheduleMmapWindowCount;
		}
		execution_stats.active_output_schedule_load_ms += schedule.sidecar_load_ms;
		execution_stats.active_output_schedule_validation_ms += schedule.sidecar_validation_ms;
		execution_stats.active_output_schedule_materialize_ms += schedule.sidecar_materialize_ms;
		execution_stats.active_output_schedule_persist_ms += schedule.sidecar_persist_ms;
		execution_stats.planless_transform_active_output_offsets_valid = true;
		scratch.host_planless_output_block_counts.assign(workset_count, 0U);
		for (size_t w = 0; w < workset_count; ++w) {
			if (schedule.groups.empty())
				scratch.host_planless_output_block_counts[w] =
				    (schedule.offsets[w + 1] - schedule.offsets[w]) * schedule.repeated_image_count;
			else
				for (auto g = schedule.group_offsets[w]; g < schedule.group_offsets[w + 1]; ++g)
					scratch.host_planless_output_block_counts[w] +=
					    uint64_t(schedule.groups[g].block_count) * std::max(schedule.groups[g].image_count, 1U);
		}
		uint32_t max_integer_outputs = 1U;
		for (const auto& image : schedule_plan->images)
			for (const auto& component : image.components)
				if (component.present)
					max_integer_outputs =
					    std::max(max_integer_outputs, uint32_t(component.x_up_factor) * component.y_up_factor);
		scratch.planless_integer_upsample =
		    selected_coefficients.size() == 64U &&
		    (scratch.transform_blocks_per_launch == 0 || max_integer_outputs <= scratch.transform_blocks_per_launch) &&
		    compact_integer_upsample_schedule(schedule, *schedule_plan, grid_transform);
		if (scratch.planless_integer_upsample)
			scratch.transform_work_runs = build_transform_work_runs(schedule, *schedule_plan, grid_transform, true);
		if (scratch.output_ready_events != nullptr) {
			const auto y_blocks =
			    uint64_t(grid_transform.y_output_width_blocks) * grid_transform.y_output_height_blocks;
			const auto c_blocks =
			    uint64_t(grid_transform.cbcr_output_width_blocks) * grid_transform.cbcr_output_height_blocks;
			scratch.output_ready_points = build_output_batch_completion_schedule(
			    schedule, y_blocks + 2 * c_blocks, schedule_plan->images, scratch.output_batch_images);
		}
		scratch.host_planless_active_output_schedule_mapping = std::move(schedule.sidecar_mapping);
		scratch.host_planless_active_output_blocks = std::move(schedule.active_output_blocks);
		scratch.host_planless_repeated_image_count = schedule.repeated_image_count;
		scratch.host_planless_output_groups                  = std::move(schedule.groups);
		scratch.host_planless_group_offsets                  = std::move(schedule.group_offsets);
		scratch.host_planless_image_indices                  = std::move(schedule.image_indices);
		scratch.host_planless_active_output_offsets = std::move(schedule.offsets);
		transient_tracker->set_active_schedule_bytes(
		    static_cast<size_t>(std::min<uint64_t>(
		        actual_schedule_base_bytes, std::numeric_limits<size_t>::max())));
	}
	const bool use_compact_batch_read =
	    compact_v3_storage && std::none_of(misses.begin(), misses.end(), [](const MissPlanRef& miss) {
		    return miss.rowgroup == nullptr || miss.fls_path == nullptr || miss.rowgroup->staged_read != nullptr;
	    });
	if (!bounded_read_chunks.empty()) {
		std::vector<std::shared_ptr<fastlens::format::FlsReader>> readers;
		readers.reserve(misses.size());
		for (const auto& miss : misses) {
			if (miss.rowgroup == nullptr || miss.fls_path == nullptr ||
			    miss.shard_id == std::numeric_limits<uint32_t>::max()) {
				throw std::runtime_error("bounded block-major read plan is invalid");
			}
			readers.push_back(miss.rowgroup->prepared_reader
			                      ? miss.rowgroup->prepared_reader
			                      : scratch.fls_reader(*miss.fls_path, miss.rowgroup->sparse_storage_read));
			if (!readers.back()) {
				throw std::runtime_error("bounded block-major read has no source reader");
			}
		}
		const auto read_rows = [&](const BoundedReadChunk& chunk, std::vector<DecodedRowgroupReadResult>& results,
		                           size_t local, const size_t limit) {
			// Amortize io_uring submissions across adjacent rowgroups in each range.
			while (local < limit) {
				const auto  miss_index = chunk.begin + local;
				const auto& rowgroup   = *misses[miss_index].rowgroup;
				const auto* plan       = rowgroup.compiled_sparse_read_plan.get();
				size_t      end        = local + 1;
				if (plan && plan->backend() == fastlens::format::SparseVectorReadPlan::Backend::kBoundedSourceRanges &&
				    plan->submission_backend() == fastlens::format::SparseVectorReadPlan::SubmissionBackend::kIoUring) {
					while (end < limit) {
						const auto  next      = chunk.begin + end;
						const auto* next_plan = misses[next].rowgroup->compiled_sparse_read_plan.get();
						if (readers[next] != readers[miss_index] || !next_plan ||
						    next_plan->backend() != plan->backend() ||
						    next_plan->submission_backend() != plan->submission_backend() ||
						    next_plan->io_uring_queue_depth() != plan->io_uring_queue_depth())
							break;
						++end;
					}
				}
				if (split_images) {
					results[local] = take_staged_or_read_decoded_rowgroup(*readers[miss_index], rowgroup,
					                                                     selected_coefficients, batch_unpack_n_vectors);
				} else if (end - local > 1 ||
				    (plan && plan->backend() == fastlens::format::SparseVectorReadPlan::Backend::kBoundedSourceRanges &&
				     plan->submission_backend() == fastlens::format::SparseVectorReadPlan::SubmissionBackend::kIoUring)) {
					std::vector<const fastlens::format::SparseVectorReadPlan*> plans;
					for (size_t i = local; i < end; ++i)
						plans.push_back(misses[chunk.begin + i].rowgroup->compiled_sparse_read_plan.get());
					std::vector<fastlens::format::ZeroCopyReadTiming> timings;
					auto views = batch_unpack_n_vectors == 1 && selects_all_coefficients(selected_coefficients)
					                 ? readers[miss_index]->read_rowgroups_zero_copy_compact(plans, timings)
					                 : readers[miss_index]->read_rowgroups_zero_copy_compiled(plans, timings);
					for (size_t i = local; i < end; ++i) {
						results[i].rowgroup =
						    readers[miss_index]->materialize_zero_copy_rowgroup(std::move(views[i - local]));
						results[i].io_timing = std::move(timings[i - local]);
					}
				} else {
					results[local] = read_decoded_rowgroup(
					    *readers[miss_index], rowgroup, selected_coefficients, batch_unpack_n_vectors, false, plan);
				}
				for (; local < end; ++local) {
					transient_tracker->add_ring_fixed_buffer_bytes(
					    results[local].io_timing.io_uring_newly_mapped_ring_bytes);
					results[local].rowgroup.transient_memory_accounting = transient_tracker->acquire_compressed_backing(
					    results[local].rowgroup.backing_storage_capacity_bytes);
				}
			}
		};
		const auto read_chunk = [&](const size_t chunk_index) {
			const auto                             chunk = bounded_read_chunks.at(chunk_index);
			std::vector<DecodedRowgroupReadResult> results(chunk.end - chunk.begin);
			// RGB keeps every frequency. Balance rowgroup reads within the byte cap.
			// The submitting worker occupies one pool slot until this chunk completes.
			if (grid_transform.rgb && results.size() > 2) {
				const auto workers = std::min(configured_read_worker_count, results.size() + 1);
				const auto span    = std::max<size_t>(1, results.size() / workers);
				std::atomic<size_t> next {0};
				scratch.bounded_read_workers.run(workers, [&] {
					for (;;) {
						const auto i = next.fetch_add(span, std::memory_order_relaxed);
						if (i >= results.size())
							break;
						read_rows(chunk, results, i, std::min(i + span, results.size()));
					}
				});
			} else {
				read_rows(chunk, results, 0, results.size());
			}
			return results;
		};
		auto launch_chunk = [&](const size_t chunk_index) {
			return scratch.bounded_read_workers.submit([&, chunk_index] { return read_chunk(chunk_index); });
		};
		execution_stats.bounded_double_buffer_enabled       = bounded_read_chunks.size() > 1U;
		execution_stats.bounded_double_buffer_workset_count = bounded_read_chunks.size();
		std::vector<bool>                                   prefetched_as_next(bounded_read_chunks.size(), false);
		auto                                                current = launch_chunk(0U);
		std::future<std::vector<DecodedRowgroupReadResult>> next;
		// Unlike std::async futures, packaged-task futures do not join on destruction.
		// Drain outstanding reads before their captured locals unwind on an error.
		struct JoinChunkReads {
			decltype(current)& current_read;
			decltype(next)&    next_read;
			~JoinChunkReads() {
				if (current_read.valid()) {
					current_read.wait();
				}
				if (next_read.valid()) {
					next_read.wait();
				}
			}
		} join_reads {current, next};
		for (size_t chunk_index = 0U; chunk_index < bounded_read_chunks.size(); ++chunk_index) {
			const auto wait_start         = Clock::now();
			auto       results            = current.get();
			size_t     actual_chunk_bytes = 0U;
			for (const auto& result : results) {
				if (result.rowgroup.backing_storage_capacity_bytes >
				    std::numeric_limits<size_t>::max() - actual_chunk_bytes) {
					throw std::overflow_error("actual transient chunk backing byte count overflow");
				}
				actual_chunk_bytes += result.rowgroup.backing_storage_capacity_bytes;
			}
			transient_tracker->record_chunk_bytes(actual_chunk_bytes, prefetched_as_next[chunk_index]);
			execution_stats.sync_rowgroup_read_ms += elapsed_ms(wait_start, Clock::now());
			const bool has_next = chunk_index + 1U < bounded_read_chunks.size();
			const bool overlap_next =
			    has_next && bounded_read_chunks[chunk_index].estimated_bytes <= decode_workset_capacity_bytes &&
			    bounded_read_chunks[chunk_index + 1U].estimated_bytes <=
			        decode_workset_capacity_bytes - bounded_read_chunks[chunk_index].estimated_bytes;
			if (overlap_next) {
				prefetched_as_next[chunk_index + 1U] = true;
				next                                 = launch_chunk(chunk_index + 1U);
				execution_stats.bounded_double_buffer_peak_estimated_bytes =
				    std::max(execution_stats.bounded_double_buffer_peak_estimated_bytes,
				             bounded_read_chunks[chunk_index].estimated_bytes +
				                 bounded_read_chunks[chunk_index + 1U].estimated_bytes);
			} else {
				execution_stats.bounded_double_buffer_peak_estimated_bytes =
				    std::max(execution_stats.bounded_double_buffer_peak_estimated_bytes,
				             bounded_read_chunks[chunk_index].estimated_bytes);
			}
			for (size_t local = 0U; local < results.size(); ++local) {
				const auto miss_index = bounded_read_chunks[chunk_index].begin + local;
				record_decoded_rowgroup_read(results[local].io_timing, execution_stats, selected_coefficients.size());
				auto work = prepare_decoded_rowgroup_work_from_materialized(std::move(results[local].rowgroup),
				                                                            misses[miss_index].shard_id,
				                                                            *misses[miss_index].rowgroup,
				                                                            selected_coefficients,
				                                                            selection_shape,
				                                                            output_ycbcr_dct_grid,
				                                                            batch_unpack_n_vectors,
				                                                            cache,
				                                                            execution_stats);
				append_pending(std::move(work), misses[miss_index].rowgroup->estimated_workset_resident_bytes);
			}
			flush_pending();
			if (has_next) {
				current = overlap_next ? std::move(next) : launch_chunk(chunk_index + 1U);
			}
		}
	} else if (use_compact_batch_read) {
		const auto                                            compact_read_start = Clock::now();
		std::vector<std::shared_ptr<fastlens::format::FlsReader>> readers;
		readers.reserve(misses.size());
		std::unordered_map<fastlens::format::FlsReader*, size_t> reader_group_indices;
		std::vector<std::vector<size_t>>                     reader_groups;
		for (size_t miss_index = 0U; miss_index < misses.size(); ++miss_index) {
			const auto miss = misses[miss_index];
			if (miss.rowgroup == nullptr || miss.fls_path == nullptr ||
			    miss.shard_id == std::numeric_limits<uint32_t>::max()) {
				throw std::runtime_error("unified JPEG DCT compact miss plan is invalid");
			}
			readers.push_back(scratch.fls_reader(*miss.fls_path, /*enable_sparse_vector_reads=*/false));
			if (!readers.back() || !readers.back()->vector_source()) {
				throw std::runtime_error("JPEG DCT compact-v3 plan resolved to a non-compact shard");
			}
			const auto [group_it, inserted] = reader_group_indices.emplace(readers.back().get(), reader_groups.size());
			if (inserted) {
				reader_groups.emplace_back();
			}
			reader_groups[group_it->second].push_back(miss_index);
		}

			std::vector<DecodedRowgroupReadResult> read_results(misses.size());
			std::vector<std::exception_ptr>        read_errors(reader_groups.size());
			struct CompactBatchArenaStats {
				size_t requested_bytes = 0U;
				size_t capacity_bytes  = 0U;
				bool   acquired        = false;
				bool   grew            = false;
				bool   pageable_fallback = false;
			};
			std::vector<CompactBatchArenaStats> arena_stats(reader_groups.size());
			const size_t compact_pool_slots = std::max<size_t>(1U, reader_groups.size());
			const size_t compact_view_workers =
			    std::max<size_t>(1U, read_worker_count / std::max<size_t>(1U, reader_groups.size()));
			if (!scratch.compact_batch_pinned_pool ||
			    scratch.compact_batch_pinned_pool_slots < compact_pool_slots) {
				scratch.compact_batch_pinned_pool =
				    fastlens::runtime::PinnedRowgroupBufferPool::create(compact_pool_slots);
				scratch.compact_batch_pinned_pool_slots = compact_pool_slots;
			}
			const auto read_group = [&](const size_t reader_group_index) {
				const auto&         group = reader_groups[reader_group_index];
				std::vector<size_t> rowgroup_indices;
				rowgroup_indices.reserve(group.size());
				for (const size_t miss_index : group) {
					const auto rowgroup_index = misses[miss_index].rowgroup->rowgroup_index;
					rowgroup_indices.push_back(rowgroup_index);
				}
				const size_t backing_bytes =
				    readers[group.front()]->batch_backing_bytes(rowgroup_indices);
				fastlens::runtime::PinnedRowgroupBufferPool::Lease lease;
				fastlens::runtime::PinnedRowgroupBufferPool::AcquireStats acquire_stats {};
				if (backing_bytes != 0U) {
					try {
						lease = scratch.compact_batch_pinned_pool->acquire_for_owner(
						    misses[group.front()].shard_id, backing_bytes, &acquire_stats);
						arena_stats[reader_group_index] = CompactBatchArenaStats {
						    backing_bytes, lease.capacity, true, acquire_stats.allocated, false};
					} catch (const fastlens::memory::CudaError& error) {
						if (!recoverable_pinned_allocation_error(error)) {
							throw;
						}
						arena_stats[reader_group_index] =
						    CompactBatchArenaStats {backing_bytes, 0U, false, false, true};
					}
				}
				std::vector<fastlens::format::ZeroCopyReadTiming> io_timings;
				std::vector<fastlens::format::ZeroCopyRowgroup>   zero_copy_rowgroups;
				const bool use_external_arena = backing_bytes == 0U || lease.data != nullptr;
				if (selects_all_coefficients(selected_coefficients) && use_external_arena) {
					zero_copy_rowgroups = readers[group.front()]->read_vector_rowgroups_zero_copy_scatter_into(
					    rowgroup_indices,
					    std::move(lease.owner),
					    lease.data,
					    lease.capacity,
					    /*backing_is_pinned=*/backing_bytes != 0U,
					    &io_timings,
					    compact_view_workers);
				} else if (selects_all_coefficients(selected_coefficients)) {
					zero_copy_rowgroups = readers[group.front()]->read_vector_rowgroups_zero_copy_scatter(
					    rowgroup_indices, &io_timings, compact_view_workers);
				} else if (use_external_arena) {
					zero_copy_rowgroups =
					    readers[group.front()]->read_vector_rowgroups_zero_copy_selected_columns_into(
					        rowgroup_indices,
					        selected_coefficients,
					        std::move(lease.owner),
					        lease.data,
					        lease.capacity,
					        /*backing_is_pinned=*/backing_bytes != 0U,
					        &io_timings,
					        compact_view_workers);
				} else {
					zero_copy_rowgroups =
					    readers[group.front()]->read_vector_rowgroups_zero_copy_selected_columns(
					        rowgroup_indices, selected_coefficients, &io_timings, compact_view_workers);
				}
				if (zero_copy_rowgroups.size() != group.size() || io_timings.size() != group.size()) {
					throw std::runtime_error("JPEG DCT compact batch read result size mismatch");
				}
				parallel_for_jpeg_dct_items(group.size(), compact_view_workers, [&](const size_t group_index) {
					const size_t miss_index = group[group_index];
					read_results[miss_index].rowgroup =
					    readers[miss_index]->materialize_zero_copy_rowgroup(std::move(zero_copy_rowgroups[group_index]));
					read_results[miss_index].io_timing = std::move(io_timings[group_index]);
				});
			};
			const size_t compact_read_workers = std::min(read_worker_count, reader_groups.size());
			execution_stats.compact_batch_read_group_count += reader_groups.size();
			execution_stats.compact_batch_read_worker_count =
			    std::max(execution_stats.compact_batch_read_worker_count,
			             std::min(read_worker_count, compact_read_workers * compact_view_workers));
		if (compact_read_workers <= 1U) {
			for (size_t reader_group_index = 0U; reader_group_index < reader_groups.size(); ++reader_group_index) {
				read_group(reader_group_index);
			}
		} else {
			std::atomic<size_t>      next_reader_group {0U};
			std::vector<std::thread> workers;
			workers.reserve(compact_read_workers);
			for (size_t worker_index = 0U; worker_index < compact_read_workers; ++worker_index) {
				workers.emplace_back([&]() {
					while (true) {
						const size_t reader_group_index = next_reader_group.fetch_add(1U, std::memory_order_relaxed);
						if (reader_group_index >= reader_groups.size()) {
							return;
						}
						try {
							read_group(reader_group_index);
						} catch (...) { read_errors[reader_group_index] = std::current_exception(); }
					}
				});
			}
			for (auto& worker : workers) {
				worker.join();
			}
			for (const auto& error : read_errors) {
				if (error) {
					std::rethrow_exception(error);
				}
			}
			}
			size_t batch_arena_capacity = 0U;
			for (const auto& arena : arena_stats) {
				execution_stats.compact_batch_buffer_pageable_fallback_count += arena.pageable_fallback ? 1U : 0U;
				if (!arena.acquired) {
					continue;
				}
				++execution_stats.compact_batch_buffer_acquire_count;
				execution_stats.compact_batch_buffer_growth_count += arena.grew ? 1U : 0U;
				execution_stats.compact_batch_buffer_reuse_count += arena.grew ? 0U : 1U;
				execution_stats.compact_batch_buffer_requested_bytes += arena.requested_bytes;
				if (arena.capacity_bytes > std::numeric_limits<size_t>::max() - batch_arena_capacity) {
					throw std::overflow_error("JPEG DCT compact batch pinned capacity overflow");
				}
				batch_arena_capacity += arena.capacity_bytes;
			}
			execution_stats.compact_batch_buffer_capacity_bytes += batch_arena_capacity;
			scratch.compact_batch_pinned_high_water_bytes =
			    std::max(scratch.compact_batch_pinned_high_water_bytes, batch_arena_capacity);
			execution_stats.compact_batch_buffer_high_water_bytes =
			    scratch.compact_batch_pinned_high_water_bytes;
			execution_stats.sync_rowgroup_read_ms += elapsed_ms(compact_read_start, Clock::now());

		if (cache == nullptr) {
			std::vector<std::unique_ptr<DecodedRowgroupWork>> prepared(misses.size());
			std::vector<JpegDctDeviceExecutionStats>          preparation_stats(misses.size());
			parallel_for_jpeg_dct_items(misses.size(), read_worker_count, [&](const size_t miss_index) {
				const auto miss = misses[miss_index];
				prepared[miss_index] = std::make_unique<DecodedRowgroupWork>(
				    prepare_decoded_rowgroup_work_from_materialized(std::move(read_results[miss_index].rowgroup),
				                                                    miss.shard_id,
				                                                    *miss.rowgroup,
				                                                    selected_coefficients,
				                                                    selection_shape,
				                                                    output_ycbcr_dct_grid,
				                                                    batch_unpack_n_vectors,
				                                                    nullptr,
				                                                    preparation_stats[miss_index]));
			});
			for (size_t miss_index = 0U; miss_index < misses.size(); ++miss_index) {
				const auto miss = misses[miss_index];
				record_decoded_rowgroup_read(
				    read_results[miss_index].io_timing, execution_stats, selected_coefficients.size());
				merge_decoded_rowgroup_preparation_stats(execution_stats, preparation_stats[miss_index]);
				append_pending(std::move(*prepared[miss_index]), miss.rowgroup->estimated_workset_resident_bytes);
			}
		} else {
			for (size_t miss_index = 0U; miss_index < misses.size(); ++miss_index) {
				auto&      read_result = read_results[miss_index];
				const auto miss        = misses[miss_index];
				record_decoded_rowgroup_read(
				    read_result.io_timing, execution_stats, selected_coefficients.size());
				auto work = prepare_decoded_rowgroup_work_from_materialized(std::move(read_result.rowgroup),
				                                                            miss.shard_id,
				                                                            *miss.rowgroup,
				                                                            selected_coefficients,
				                                                            selection_shape,
				                                                            output_ycbcr_dct_grid,
				                                                            batch_unpack_n_vectors,
				                                                            cache,
				                                                            execution_stats);
				append_pending(std::move(work), miss.rowgroup->estimated_workset_resident_bytes);
			}
		}
	} else if (read_worker_count <= 1U) {
		uint32_t                                 current_shard_id            = std::numeric_limits<uint32_t>::max();
		bool                                     current_sparse_vector_reads = false;
		std::shared_ptr<fastlens::format::FlsReader> rdr;
		for (const auto miss : misses) {
			if (miss.rowgroup == nullptr || miss.fls_path == nullptr ||
			    miss.shard_id == std::numeric_limits<uint32_t>::max()) {
				throw std::runtime_error("unified JPEG DCT cache miss plan is invalid");
			}
			const bool miss_sparse_vector_reads = miss.rowgroup->sparse_storage_read;
			if (miss.rowgroup->staged_read) {
				rdr = miss.rowgroup->staged_read->reader;
			} else if (!rdr || current_shard_id != miss.shard_id ||
			           current_sparse_vector_reads != miss_sparse_vector_reads) {
				current_shard_id            = miss.shard_id;
				current_sparse_vector_reads = miss_sparse_vector_reads;
				rdr = scratch.fls_reader(*miss.fls_path, miss_sparse_vector_reads);
			}
			if (!rdr) {
				throw std::runtime_error("JPEG DCT staged rowgroup has no bound reader");
			}
			auto work = prepare_decoded_rowgroup_work(*rdr,
			                                          miss.shard_id,
			                                          *miss.rowgroup,
			                                          selected_coefficients,
			                                          selection_shape,
			                                          output_ycbcr_dct_grid,
			                                          batch_unpack_n_vectors,
			                                          cache,
			                                          execution_stats);
			append_pending(std::move(work), miss.rowgroup->estimated_workset_resident_bytes);
		}
	} else {
		std::vector<std::shared_ptr<fastlens::format::FlsReader>> readers;
		readers.reserve(misses.size());
		for (const auto miss : misses) {
			if (miss.rowgroup == nullptr || miss.fls_path == nullptr ||
			    miss.shard_id == std::numeric_limits<uint32_t>::max()) {
				throw std::runtime_error("unified JPEG DCT cache miss plan is invalid");
			}
			readers.push_back(miss.rowgroup->staged_read
			        ? miss.rowgroup->staged_read->reader
			        : scratch.fls_reader(*miss.fls_path, miss.rowgroup->sparse_storage_read));
			if (!readers.back()) {
				throw std::runtime_error("JPEG DCT staged rowgroup has no bound reader");
			}
		}

		std::vector<DecodedRowgroupReadResult> read_results(misses.size());
		std::vector<std::exception_ptr>         read_errors(misses.size());
		std::atomic<size_t>                     next_read {0U};
		std::vector<std::thread>                workers;
		workers.reserve(read_worker_count);
		const auto parallel_read_start = Clock::now();
		for (size_t worker_index = 0U; worker_index < read_worker_count; ++worker_index) {
			workers.emplace_back([&]() {
				while (true) {
					const size_t miss_index = next_read.fetch_add(1U, std::memory_order_relaxed);
					if (miss_index >= misses.size()) {
						return;
					}
					try {
						read_results[miss_index] = take_staged_or_read_decoded_rowgroup(*readers[miss_index],
						    *misses[miss_index].rowgroup,
						                                                                selected_coefficients,
						    batch_unpack_n_vectors);
					} catch (...) { read_errors[miss_index] = std::current_exception(); }
				}
			});
		}
		for (auto& worker : workers) {
			worker.join();
		}
		const auto parallel_read_end = Clock::now();
		execution_stats.sync_rowgroup_read_ms += elapsed_ms(parallel_read_start, parallel_read_end);
		for (const auto& error : read_errors) {
			if (error) {
				std::rethrow_exception(error);
			}
		}

		for (size_t miss_index = 0U; miss_index < misses.size(); ++miss_index) {
			auto& read_result = read_results[miss_index];
			const auto miss = misses[miss_index];
			record_decoded_rowgroup_read(
			    read_result.io_timing, execution_stats, selected_coefficients.size());
			auto work = prepare_decoded_rowgroup_work_from_materialized(std::move(read_result.rowgroup),
			                                                               miss.shard_id,
			                                                               *miss.rowgroup,
			                                                               selected_coefficients,
			                                                               selection_shape,
			                                                               output_ycbcr_dct_grid,
			                                                               batch_unpack_n_vectors,
			                                                               cache,
			                                                               execution_stats);
			append_pending(std::move(work), miss.rowgroup->estimated_workset_resident_bytes);
		}
	}
	flush_pending(async_planless_completion);
	if (block_major_planless && scratch.host_planless_active_output_workset + 1U !=
	                                  scratch.host_planless_active_output_offsets.size()) {
		throw std::runtime_error("block-major active-output schedule was not consumed exactly once per workset");
	}
	if (fixed_transform_item_order != nullptr &&
	    fixed_transform_source_item_offset != fixed_transform_item_order->size()) {
		throw std::runtime_error("JPEG DCT deterministic fixed-transform plan was not fully consumed");
	}
	auto actual_transient = transient_tracker->snapshot();
	if (grid_transform.rgb) {
		const auto bytes = scratch.host_planless_image_descriptors.size() * grid_transform.rgb->grid().blocks() * 64U;
		actual_transient.total_used_high_water_bytes += bytes;
		actual_transient.total_allocated_high_water_bytes += bytes;
	}
	execution_stats.actual_transient_split_source_used_peak_bytes = std::max(
	    execution_stats.actual_transient_split_source_used_peak_bytes, actual_transient.split_source_used_peak_bytes);
	execution_stats.actual_transient_split_source_capacity_peak_bytes =
	    std::max(execution_stats.actual_transient_split_source_capacity_peak_bytes,
	             actual_transient.split_source_capacity_peak_bytes);
	execution_stats.actual_transient_split_metadata_used_peak_bytes =
	    std::max(execution_stats.actual_transient_split_metadata_used_peak_bytes,
	             actual_transient.split_metadata_used_peak_bytes);
	execution_stats.actual_transient_split_metadata_capacity_peak_bytes =
	    std::max(execution_stats.actual_transient_split_metadata_capacity_peak_bytes,
	             actual_transient.split_metadata_capacity_peak_bytes);
	execution_stats.actual_transient_current_chunk_compressed_peak_bytes = std::max(
	    execution_stats.actual_transient_current_chunk_compressed_peak_bytes,
	    actual_transient.current_chunk_compressed_peak_bytes);
	execution_stats.actual_transient_next_chunk_compressed_peak_bytes = std::max(
	    execution_stats.actual_transient_next_chunk_compressed_peak_bytes,
	    actual_transient.next_chunk_compressed_peak_bytes);
	execution_stats.actual_transient_compressed_backing_live_peak_bytes = std::max(
	    execution_stats.actual_transient_compressed_backing_live_peak_bytes,
	    actual_transient.compressed_backing_live_peak_bytes);
	execution_stats.actual_transient_decoded_arena_used_peak_bytes = std::max(
	    execution_stats.actual_transient_decoded_arena_used_peak_bytes,
	    actual_transient.decoded_arena_used_peak_bytes);
	execution_stats.actual_transient_decoded_arena_capacity_peak_bytes = std::max(
	    execution_stats.actual_transient_decoded_arena_capacity_peak_bytes,
	    actual_transient.decoded_arena_capacity_peak_bytes);
	execution_stats.actual_transient_ring_fixed_buffer_peak_bytes = std::max(
	    execution_stats.actual_transient_ring_fixed_buffer_peak_bytes,
	    actual_transient.ring_fixed_buffer_peak_bytes);
	execution_stats.actual_transient_active_schedule_peak_bytes = std::max(
	    execution_stats.actual_transient_active_schedule_peak_bytes,
	    actual_transient.active_schedule_peak_bytes);
	execution_stats.actual_transient_kernel_referenced_backing_peak_bytes = std::max(
	    execution_stats.actual_transient_kernel_referenced_backing_peak_bytes,
	    actual_transient.kernel_referenced_backing_peak_bytes);
	execution_stats.actual_transient_total_used_high_water_bytes = std::max(
	    execution_stats.actual_transient_total_used_high_water_bytes,
	    actual_transient.total_used_high_water_bytes);
	execution_stats.actual_transient_total_allocated_high_water_bytes = std::max(
	    execution_stats.actual_transient_total_allocated_high_water_bytes,
	    actual_transient.total_allocated_high_water_bytes);
	execution_stats.actual_transient_memory_gate_passed =
	    actual_transient.total_allocated_high_water_bytes <= 512U * 1024U * 1024U;
}

void execute_shard_plan(const std::shared_ptr<fastlens::format::FlsReader>&  rdr,
                        const JpegDctDeviceShardPlan&                    shard,
	                    const std::vector<uint32_t>*                     fixed_transform_item_order,
	                    const std::vector<uint32_t>*                     fixed_transform_group_offsets,
                        int16_t*                                         output,
                        int16_t*                                         y_output,
                        int16_t*                                         cbcr_output,
                        float*                                           y_accum,
                        float*                                           cbcr_accum,
                        const uint16_t*                                  fixed_quant_tables,
                        const float*                                     fixed_resize_weight_matrices,
                        const JpegDctGridTransformSpec&                   grid_transform,
                        const bool                                       output_ycbcr_dct_grid,
                        const bool                                       output_transformed_dct_grid,
                        const std::vector<uint8_t>&                      selected_coefficients,
                        const JpegDctCoefficientSelectionShape&          selection_shape,
                        JpegDctDeviceDecodedRowgroupCache*               cache,
                        JpegDctDeviceCacheStats&                         batch_cache_stats,
                        JpegDctDeviceExecutionStats&                     execution_stats,
                        JpegDctDeviceScratch&                            scratch,
                        const size_t                                     decode_batch_rowgroups,
	                        const JpegDctDeviceRowgroupPrefetchConfig&       rowgroup_prefetch,
	                        std::vector<JpegDctDeviceCachedGatherBatchItem>& cached_pending,
	                        std::vector<JpegDctDeviceCachedFixedTransformBatchItem>& cached_fixed_pending) {
	if (!rdr) {
		throw std::runtime_error("execute_shard_plan: reader is null");
	}
	auto& pending = scratch.host_pending_works;
	pending.clear();
	const size_t effective_decode_batch_rowgroups =
	    decode_batch_rowgroups == 0 ? kDefaultJpegDctDecodeBatchRowgroups : decode_batch_rowgroups;
	pending.reserve(std::min(effective_decode_batch_rowgroups, shard.rowgroups.size()));
	unsigned batch_unpack_n_vectors = kJpegDctDeviceUnpackNVectors;
	for (const auto& rowgroup_plan : shard.rowgroups) {
		batch_unpack_n_vectors = constrain_jpeg_dct_batch_unpack_n_vectors(batch_unpack_n_vectors, rowgroup_plan);
	}
	bool pending_may_insert_cache = false;
	auto prefetch_plan =
	    plan_jpeg_dct_rowgroup_prefetch(shard, cache, rowgroup_prefetch, effective_decode_batch_rowgroups);
	if (prefetch_plan.enabled && rdr->vector_source() && !selects_all_coefficients(selected_coefficients)) {
		// The generic prefetch queue has only rowgroup/vector selection.
		// Keep Compact-v3 coefficient pushdown in the JPEG-owned range reader
		// instead of silently prefetching full rowgroups.
		prefetch_plan.enabled            = false;
		prefetch_plan.disabled_by_config = true;
	}
	if (prefetch_plan.enabled) {
		size_t scheduled_position = 0;
		for (size_t rowgroup_position = 0; rowgroup_position < shard.rowgroups.size(); ++rowgroup_position) {
			if (!prefetch_plan.use_prefetch_for_position[rowgroup_position]) {
				continue;
			}
			auto& selected = prefetch_plan.selected_vectors[scheduled_position++];
			if (!selected.empty()) {
				const auto& rowgroup_plan = shard.rowgroups[rowgroup_position];
				selected =
				    expand_selected_decode_chunks(selected, rowgroup_plan.full_vector_count, batch_unpack_n_vectors);
			}
		}
	}
	std::unique_ptr<fastlens::runtime::RowgroupPrefetchQueue> prefetch_queue;
	if (prefetch_plan.enabled) {
		const size_t scheduled_rowgroups  = prefetch_plan.rowgroup_indices.size();
		const auto   prefetch_queue_start = Clock::now();
		// Popped rowgroups remain live until the current decode workset completes, while
		// the producer may keep `depth` more rowgroups queued. Size the shared pool for
		// both sets so workers cannot deadlock waiting for leases held by `pending`.
		const size_t pinned_pool_slots = effective_decode_batch_rowgroups + rowgroup_prefetch.depth +
		                                 std::max<size_t>(1U, rowgroup_prefetch.workers);
		if (!scratch.rowgroup_prefetch_pinned_pool || scratch.rowgroup_prefetch_pinned_pool_slots < pinned_pool_slots) {
			scratch.rowgroup_prefetch_pinned_pool = fastlens::runtime::PinnedRowgroupBufferPool::create(pinned_pool_slots);
			scratch.rowgroup_prefetch_pinned_pool_slots = pinned_pool_slots;
		}
		prefetch_queue =
		    std::make_unique<fastlens::runtime::RowgroupPrefetchQueue>(rdr,
		    std::move(prefetch_plan.rowgroup_indices),
		    rowgroup_prefetch.depth,
		    rowgroup_prefetch.workers,
		    scratch.rowgroup_prefetch_pinned_pool,
		    /*max_inflight_storage_bytes=*/0,
		    std::move(prefetch_plan.selected_vectors));
		const auto prefetch_queue_end = Clock::now();
		execution_stats.prefetch_queue_start_ms += elapsed_ms(prefetch_queue_start, prefetch_queue_end);
		execution_stats.prefetched_rowgroup_count += scheduled_rowgroups;
	}
	execution_stats.prefetch_initial_cache_hit_rowgroup_count += prefetch_plan.initial_cache_hit_rowgroup_count;
	execution_stats.prefetch_candidate_rowgroup_count += prefetch_plan.candidate_rowgroup_count;
	execution_stats.prefetch_active_shard_count += prefetch_plan.enabled ? 1U : 0U;
	execution_stats.prefetch_config_disabled_shard_count += prefetch_plan.disabled_by_config ? 1U : 0U;
	execution_stats.prefetch_all_hit_shard_count += prefetch_plan.disabled_by_all_hits ? 1U : 0U;
	execution_stats.prefetch_small_batch_disabled_shard_count += prefetch_plan.disabled_by_small_batch_count ? 1U : 0U;
	execution_stats.prefetch_selected_vector_disabled_shard_count +=
	    prefetch_plan.disabled_by_selected_vector_miss ? 1U : 0U;
	execution_stats.prefetch_selected_vector_miss_rowgroup_count += prefetch_plan.selected_vector_miss_rowgroup_count;
	execution_stats.prefetch_skipped_repeated_rowgroup_count += prefetch_plan.skipped_repeated_rowgroup_count;

	const auto flush_cached = [&]() {
		execute_cached_rowgroup_hits(cached_pending, output, execution_stats, scratch);
		execute_cached_fixed_transform_hits(cached_fixed_pending,
		                                    fixed_quant_tables,
		                                    fixed_resize_weight_matrices,
		                                    grid_transform,
		                                    y_accum,
		                                    cbcr_accum,
		                                    execution_stats,
		                                    scratch);
		cached_pending.clear();
		cached_fixed_pending.clear();
	};
	size_t fixed_transform_source_item_offset = 0;
	const auto flush_pending                      = [&]() {
		// Pending dense materialization can evict cached dense buffers referenced by cached_pending.
		// Launch cached gathers first; the decoded stream will wait on their completion event.
		if (pending_may_insert_cache) {
			flush_cached();
		}
		const auto workset_item_count = fixed_transform_item_count(pending);
        const auto workset_fixed_transform_plan = fixed_transform_plan_for_workset(fixed_transform_item_order,
		                                     fixed_transform_group_offsets,
		                                     fixed_transform_source_item_offset,
		                                     workset_item_count,
		                                     scratch);
        execute_decoded_rowgroup_batch(pending,
                                       workset_fixed_transform_plan.item_order,
                                       workset_fixed_transform_plan.group_offsets,
                                       output,
                                       y_output,
                                       cbcr_output,
                                       y_accum,
                                       cbcr_accum,
                                       fixed_quant_tables,
                                       fixed_resize_weight_matrices,
	                                   nullptr,
                                       grid_transform,
                                       selected_coefficients,
                                       selection_shape,
                                       output_ycbcr_dct_grid,
                                       output_transformed_dct_grid,
                                       cache,
                                       batch_cache_stats,
	                                   execution_stats,
	                                   scratch,
	                                   /*async_completion=*/false,
	                                   /*transient_tracker=*/nullptr,
	                                   /*kernel_referenced_backing_bytes=*/0U);
        fixed_transform_source_item_offset += workset_item_count;
        pending_may_insert_cache = false;
	};
	const auto pop_prefetched_rowgroup = [&](const JpegDctDeviceRowgroupPlan& rowgroup_plan,
	                                         const bool                       consumed_as_hit = false) {
		auto result = prefetch_queue->pop();
		if (result.rowgroup_index != rowgroup_plan.rowgroup_index) {
			fastlens::execution::free_rowgroup(result.rowgroup);
			throw std::runtime_error("JPEG DCT rowgroup prefetch queue returned an unexpected rowgroup");
		}
		execution_stats.prefetch_rowgroup_read_ms += result.timing.read_ms;
		execution_stats.rowgroup_storage_bytes_read += result.storage_bytes;
		execution_stats.compressed_payload_bytes_read += result.storage_bytes;
		execution_stats.selected_compressed_payload_bytes +=
		    result.selected_storage_bytes == 0U ? result.storage_bytes : result.selected_storage_bytes;
		execution_stats.full_compressed_payload_bytes += result.full_storage_bytes;
		execution_stats.pread_count += result.pread_count;
		if (result.used_pinned_backing) {
			++execution_stats.pinned_rowgroup_read_count;
			execution_stats.pinned_rowgroup_read_bytes += result.storage_bytes;
		}
		if (result.used_vector_bundle_read) {
			++execution_stats.vector_bundle_rowgroup_count;
			execution_stats.vector_bundle_pread_count += result.pread_count;
			execution_stats.vector_bundle_envelope_rowgroup_count += result.used_vector_bundle_envelope_read ? 1U : 0U;
		}
		execution_stats.sparse_read_supported = execution_stats.sparse_read_supported || result.sparse_read_supported;
		if (!result.sparse_fallback_reason.empty()) {
			++execution_stats.sparse_read_fallback_rowgroup_count;
			execution_stats.sparse_read_fallback_reason = result.sparse_fallback_reason;
		}
		execution_stats.prefetch_depth_block_ms += result.prefetch.depth_block_ms;
		const auto ready_push = result.timing.timeline.ready_push;
		const auto wait_start = result.timing.timeline.consumer_wait_start;
		const auto wait_end   = result.timing.timeline.consumer_wait_end;
		double     wait_ms    = 0.0;
		if (wait_start != Clock::time_point {} && wait_end != Clock::time_point {} && wait_start <= wait_end) {
			wait_ms = elapsed_ms(wait_start, wait_end);
		}
		if (consumed_as_hit) {
			execution_stats.prefetch_consumed_as_hit_read_ms += result.timing.read_ms;
			execution_stats.prefetch_consumed_as_hit_wait_ms += wait_ms;
		}
		if (ready_push != Clock::time_point {} && wait_start != Clock::time_point {} && ready_push < wait_start) {
			execution_stats.prefetch_ready_ahead_ms += elapsed_ms(ready_push, wait_start);
		}
		return std::move(result.rowgroup);
	};

	for (size_t rowgroup_pos = 0; rowgroup_pos < shard.rowgroups.size(); ++rowgroup_pos) {
		const auto& rowgroup_plan = shard.rowgroups[rowgroup_pos];
		const auto  key           = JpegDctDeviceDecodedRowgroupCacheKey {shard.shard_id, rowgroup_plan.rowgroup_index};
		if (cache != nullptr && cache->capacity > 0) {
			auto it = cache->entries.find(key);
			if (it != cache->entries.end() && it->second->blocks.has_value()) {
				// Pending selected-vector decodes do not materialize dense cache entries, so they cannot
				// evict this hit. Keep accumulating them across cache hits to avoid tiny worksets.
				if (pending_may_insert_cache) {
					flush_pending();
				}
				it = cache->entries.find(key);
				if (it != cache->entries.end() && it->second->blocks.has_value()) {
					it->second->last_access = ++cache->clock;
					++batch_cache_stats.hits;
					const auto* dense = it->second->blocks->get();
					if (output_transformed_dct_grid) {
						cached_fixed_pending.reserve(cached_fixed_pending.size() +
						                             rowgroup_plan.fixed_transform_items.size());
						for (const auto& item : rowgroup_plan.fixed_transform_items) {
							cached_fixed_pending.push_back(JpegDctDeviceCachedFixedTransformBatchItem {
							    dense,
							    JpegDctDeviceFixedTransformBatchItem {
							        0U,
							        item.row_in_rowgroup,
								        item.output_block_index,
								        item.component,
								        static_cast<uint8_t>(item.zigzag_columns ? 1U : 0U),
								        static_cast<uint8_t>(item.horizontal_flip ? 1U : 0U),
								        item.x_factor,
							        item.y_factor,
							        item.x_subblock,
							        item.y_subblock,
							        static_cast<uint8_t>(item.x_upsample ? 1U : 0U),
							        static_cast<uint8_t>(item.y_upsample ? 1U : 0U),
							        item.x_up_factor,
							        item.y_up_factor,
							        item.x_down_factor,
							        item.y_down_factor,
							        item.quant_table_index,
							        item.x_weight_matrix_index,
							        item.y_weight_matrix_index}});
						}
					} else {
						cached_pending.reserve(cached_pending.size() + rowgroup_plan.items.size());
						for (const auto& item : rowgroup_plan.items) {
							cached_pending.push_back(JpegDctDeviceCachedGatherBatchItem {
							    dense, item.row_in_rowgroup, item.output_block_index});
						}
					}
					if (prefetch_plan.use_prefetch_for_position[rowgroup_pos]) {
						auto rowgroup = pop_prefetched_rowgroup(rowgroup_plan, /*consumed_as_hit=*/true);
						fastlens::execution::free_rowgroup(rowgroup);
						++execution_stats.prefetch_consumed_as_hit_count;
					}
					continue;
				}
			}
			++batch_cache_stats.misses;
			execution_stats.prefetch_initial_hit_runtime_miss_count +=
			    prefetch_plan.initial_cache_hit_for_position[rowgroup_pos] ? 1U : 0U;
			execution_stats.prefetch_skipped_repeated_runtime_miss_count +=
			    prefetch_plan.skipped_repeated_for_position[rowgroup_pos] ? 1U : 0U;
		}

		auto work                = prefetch_plan.use_prefetch_for_position[rowgroup_pos]
		                               ? prepare_decoded_rowgroup_work_from_materialized(pop_prefetched_rowgroup(rowgroup_plan),
                                                                          shard.shard_id,
                                                                          rowgroup_plan,
                                                                          selected_coefficients,
                                                                          selection_shape,
		                                                                          output_ycbcr_dct_grid,
		                                                                          batch_unpack_n_vectors,
		                                                                          cache,
                                                                          execution_stats)
			                               : prepare_decoded_rowgroup_work(*rdr,
                                                        shard.shard_id,
                                                        rowgroup_plan,
                                                        selected_coefficients,
                                                        selection_shape,
		                                                        output_ycbcr_dct_grid,
		                                                        batch_unpack_n_vectors,
		                                                        cache,
                                                        execution_stats);
		pending_may_insert_cache = pending_may_insert_cache || static_cast<bool>(work.cache_entry);
		pending.push_back(std::move(work));
		if (pending.size() >= effective_decode_batch_rowgroups) {
			flush_pending();
		}
	}
	flush_pending();
	if (fixed_transform_item_order != nullptr &&
	    fixed_transform_source_item_offset != fixed_transform_item_order->size()) {
		throw std::runtime_error("JPEG DCT deterministic fixed-transform plan was not fully consumed");
	}
	if (prefetch_queue) {
		execution_stats.prefetch_wait_ms += prefetch_queue->wait_ms();
	}
}

} // namespace

void stage_jpeg_dct_device_batch_io(JpegDctDeviceBatchPlan& plan, JpegDctHostIoContext& context) {
	stage_jpeg_dct_device_batch_io_impl(plan, context);
}

void compile_jpeg_dct_device_batch_io(JpegDctDeviceBatchPlan& plan, JpegDctHostIoContext& context) {
	compile_jpeg_dct_device_batch_io_impl(plan, context);
}

void append_jpeg_rowgroup_columns(fastlens::runtime::ExecutionWorkset&        workset,
                                  const fastlens::execution::Rowgroup&        rowgroup,
                                  const fastlens::execution::ExecutionConfig& cfg,
                                  const size_t                            expr_index_base,
                                  const std::vector<uint8_t>&             selected_coefficients,
                                  const std::vector<uint32_t>*            selected_vectors) {
	append_jpeg_rowgroup_columns(workset,
	                             rowgroup,
	                             cfg,
	                             expr_index_base,
	                             selected_coefficients,
	                             classify_coefficient_selection(selected_coefficients),
	                             selected_vectors);
}

void append_jpeg_rowgroup_columns(fastlens::runtime::ExecutionWorkset&        workset,
                                  const fastlens::execution::Rowgroup&        rowgroup,
                                  const fastlens::execution::ExecutionConfig& cfg,
                                  const size_t                            expr_index_base,
                                  const std::vector<uint8_t>&             selected_coefficients,
                                  const JpegDctCoefficientSelectionShape& selection_shape,
                                  const std::vector<uint32_t>*            selected_vectors) {
	workset.outputs.required = workset.outputs.required || cfg.write_out;
	fastlens::runtime::begin_workset_chunk_arena(workset, rowgroup.columns.size());
	auto* active_chunk_arena = workset.buffers.chunk_arena.get();
	fastlens::runtime::append_packed_rowgroup_device_scatter(workset, rowgroup, *active_chunk_arena);

	const void* last_backing_base  = nullptr;
	size_t      last_backing_bytes = 0;
	const auto append_coefficient = [&](const size_t coeff_idx) {
		const auto& column = rowgroup.columns[coeff_idx];
		if (column.skip_decompress) {
			return;
		}
		if (fastlens::runtime::has_pinned_backing(column) &&
		    (column.backing_base != last_backing_base || column.backing_bytes != last_backing_bytes)) {
			active_chunk_arena->register_backing(column.backing_base, column.backing_bytes);
			last_backing_base  = column.backing_base;
			last_backing_bytes = column.backing_bytes;
		}
		const uint32_t selected_vector_width = std::max(1U, cfg.unpack_n_vectors);
		fastlens::runtime::append_column_to_workset(workset,
		                                        column,
		                                        cfg,
		                                        expr_index_base + coeff_idx,
		                                        *active_chunk_arena,
		                                        nullptr,
		                                        /*emit_typed_work_items=*/
		                                            cfg.launch_strategy != fastlens::execution::LaunchStrategy::MixedDispatch ||
		                                                selected_vectors != nullptr,
		                                        /*register_backing=*/false,
		                                        selected_vectors,
		                                        selected_vector_width);
	};
	if (selection_shape.kind == JpegDctCoefficientSelectionKind::kAll) {
		for (size_t coeff_idx = 0; coeff_idx < kJpegDctCoefficientCount && coeff_idx < rowgroup.columns.size();
		     ++coeff_idx) {
			append_coefficient(coeff_idx);
		}
		return;
	}

	std::array<bool, kJpegDctCoefficientCount> decode_coefficients {};
	const auto mark_decode_coefficient = [&](const auto& self, const size_t coeff_idx) -> void {
		if (coeff_idx >= kJpegDctCoefficientCount || coeff_idx >= rowgroup.columns.size()) {
			throw std::out_of_range("JPEG DCT selected coefficient is outside the rowgroup column range");
		}
		if (decode_coefficients[coeff_idx]) {
			return;
		}
		decode_coefficients[coeff_idx] = true;
		const auto& column             = rowgroup.columns[coeff_idx];
		if (column.alias_of.has_value()) {
			self(self, *column.alias_of);
		}
	};
	for_each_selected_coefficient(selected_coefficients, selection_shape, [&](const size_t coeff_idx) {
		mark_decode_coefficient(mark_decode_coefficient, coeff_idx);
	});
	for (size_t coeff_idx = 0; coeff_idx < kJpegDctCoefficientCount && coeff_idx < rowgroup.columns.size();
	     ++coeff_idx) {
		if (!decode_coefficients[coeff_idx]) {
			continue;
		}
		append_coefficient(coeff_idx);
	}
}

void JpegDctDeviceDecodedRowgroupCache::insert_ready_entry(
    const JpegDctDeviceDecodedRowgroupCacheKey&             key,
    std::unique_ptr<JpegDctDeviceDecodedRowgroupCacheEntry> entry,
    JpegDctDeviceCacheStats&                                batch_cache_stats) {
	if (!entry || capacity == 0) {
		return;
	}
	if (entry->bytes > capacity) {
		return;
	}
	const auto existing = entries.find(key);
	if (existing != entries.end()) {
		resident = existing->second->bytes <= resident ? resident - existing->second->bytes : 0;
		entries.erase(existing);
	}
	while (resident > capacity - entry->bytes && !entries.empty()) {
		auto evict_it          = entries.end();
		auto evict_last_access = std::numeric_limits<uint64_t>::max();
		for (auto it = entries.begin(); it != entries.end(); ++it) {
			if (it->second->last_access < evict_last_access) {
				evict_it          = it;
				evict_last_access = it->second->last_access;
			}
		}
		if (evict_it == entries.end()) {
			break;
		}
		resident = evict_it->second->bytes <= resident ? resident - evict_it->second->bytes : 0;
		entries.erase(evict_it);
		++batch_cache_stats.evictions;
	}
	resident += entry->bytes;
	entries.emplace(key, std::move(entry));
	++batch_cache_stats.inserts;
	batch_cache_stats.peak_resident_bytes =
	    std::max(batch_cache_stats.peak_resident_bytes, resident);
	batch_cache_stats.peak_resident_rowgroups =
	    std::max(batch_cache_stats.peak_resident_rowgroups, entries.size());
}

void JpegDctDeviceDecodedRowgroupCache::set_capacity(const size_t bytes) {
	capacity = bytes;
	while (resident > capacity && !entries.empty()) {
		auto evict_it          = entries.end();
		auto evict_last_access = std::numeric_limits<uint64_t>::max();
		for (auto it = entries.begin(); it != entries.end(); ++it) {
			if (it->second->last_access < evict_last_access) {
				evict_it          = it;
				evict_last_access = it->second->last_access;
			}
		}
		if (evict_it == entries.end()) {
			break;
		}
		resident -= evict_it->second->bytes;
		entries.erase(evict_it);
	}
	if (capacity == 0) {
		clear();
	}
}

void JpegDctDeviceDecodedRowgroupCache::clear() {
	entries.clear();
	resident = 0;
	clock    = 0;
}

size_t JpegDctDeviceDecodedRowgroupCache::capacity_bytes() const noexcept {
	return capacity;
}

size_t JpegDctDeviceDecodedRowgroupCache::resident_bytes() const noexcept {
	return resident;
}

size_t JpegDctDeviceDecodedRowgroupCache::resident_rowgroups() const noexcept {
	return entries.size();
}

bool has_decoded_cache_entry(const JpegDctDeviceDecodedRowgroupCache*    cache,
                             const JpegDctDeviceDecodedRowgroupCacheKey& key) {
	if (cache == nullptr || cache->capacity == 0) {
		return false;
	}
	const auto it = cache->entries.find(key);
	return it != cache->entries.end() && it->second->blocks.has_value();
}

JpegDctDeviceRowgroupPrefetchPlan plan_jpeg_dct_rowgroup_prefetch(const JpegDctDeviceShardPlan&              shard,
                                const JpegDctDeviceDecodedRowgroupCache*   cache,
                                const JpegDctDeviceRowgroupPrefetchConfig& config,
                                const size_t effective_decode_batch_rowgroups) {
	std::vector<bool> cache_hit_by_position(shard.rowgroups.size(), false);
	for (size_t rowgroup_pos = 0; rowgroup_pos < shard.rowgroups.size(); ++rowgroup_pos) {
		const auto& rowgroup_plan = shard.rowgroups[rowgroup_pos];
		const auto key = JpegDctDeviceDecodedRowgroupCacheKey {shard.shard_id, rowgroup_plan.rowgroup_index};
		cache_hit_by_position[rowgroup_pos] = has_decoded_cache_entry(cache, key);
	}
	return plan_jpeg_dct_rowgroup_prefetch_from_hits(shard,
	                                                 cache_hit_by_position,
	                                                 config,
	                                                 effective_decode_batch_rowgroups,
	                                                 cache == nullptr ? 0U : cache->capacity);
}

JpegDctDeviceBatch execute_jpeg_dct_device_batch_plan(JpegDctDeviceBatchPlan       plan,
                                                       JpegDctDeviceExecutionFence* reuse_fence) {
	auto impl = std::make_unique<JpegDctDeviceBatch::Impl>();
	try {
	CUDA_SAFE_CALL(cudaGetDevice(&impl->cuda_device));
	impl->layout                                             = plan.layout;
	impl->image_layouts                                      = std::move(plan.image_layouts);
	impl->block_metadata                                     = std::move(plan.block_metadata);
	impl->rowgroups                                          = std::move(plan.rowgroups);
	impl->selected_coefficients                              = std::move(plan.selected_coefficients);
	impl->coefficients_per_block                             = plan.coefficients_per_block;
	impl->execution_stats.planning_ms                        = plan.planning_ms;
	impl->execution_stats.plan_device_batch_ms               = plan.plan_device_batch_ms;
	impl->execution_stats.compile_io_plan_ms                 = plan.compile_io_plan_ms;
	impl->execution_stats.reader_lookup_ms                   = plan.reader_lookup_ms;
	impl->execution_stats.descriptor_open_ms                 = plan.descriptor_open_ms;
	impl->execution_stats.schema_plan_build_ms               = plan.schema_plan_build_ms;
	impl->execution_stats.static_metadata_wait_ms            = plan.static_metadata_wait_ms;
	impl->execution_stats.reader_cache_hit_count             = plan.reader_cache_hit_count;
	impl->execution_stats.reader_cache_miss_count            = plan.reader_cache_miss_count;
	impl->execution_stats.reader_cache_eviction_count        = plan.reader_cache_eviction_count;
	impl->execution_stats.static_metadata_cache_hit_count    = plan.static_metadata_cache_hit_count;
	impl->execution_stats.static_metadata_cache_miss_count   = plan.static_metadata_cache_miss_count;
	impl->execution_stats.descriptor_map_count               = plan.descriptor_map_count;
	impl->execution_stats.static_metadata_wait_count         = plan.static_metadata_wait_count;
	impl->execution_stats.parallel_reader_resolve_ms         = plan.parallel_reader_resolve_ms;
	impl->execution_stats.parallel_reader_resolve_workers    = plan.parallel_reader_resolve_workers;
	impl->execution_stats.dynamic_image_planning_ms          = plan.dynamic_image_planning_ms;
	impl->execution_stats.crop_geometry_planning_ms          = plan.crop_geometry_planning_ms;
	impl->execution_stats.crop_interval_planning_ms          = plan.crop_interval_planning_ms;
	impl->execution_stats.axis_program_planning_ms           = plan.axis_program_planning_ms;
	impl->execution_stats.rowgroup_binding_planning_ms       = plan.rowgroup_binding_planning_ms;
	impl->execution_stats.plan_finalize_ms                   = plan.plan_finalize_ms;
	impl->execution_stats.active_reader_count                = plan.active_reader_count;
	impl->execution_stats.active_reader_peak_count           = plan.active_reader_peak_count;
	impl->execution_stats.static_metadata_count              = plan.static_metadata_count;
	impl->execution_stats.static_metadata_peak_count         = plan.static_metadata_peak_count;
	impl->execution_stats.static_metadata_bytes              = plan.static_metadata_bytes;
	impl->execution_stats.static_metadata_peak_bytes         = plan.static_metadata_peak_bytes;
	impl->execution_stats.planning_unique_shard_count        = plan.planning_unique_shard_count;
	impl->execution_stats.planning_rowgroup_binding_count    = plan.planning_rowgroup_binding_count;
	impl->execution_stats.static_metadata_prewarm_performed = plan.static_metadata_prewarm_performed;
	impl->execution_stats.static_metadata_prewarm_ms        = plan.static_metadata_prewarm_ms;
	impl->execution_stats.static_metadata_prewarm_shards    = plan.static_metadata_prewarm_shards;
	impl->execution_stats.static_metadata_prewarm_workers   = plan.static_metadata_prewarm_workers;
	impl->execution_stats.sparse_recipe_reader_hit_count     = plan.sparse_recipe_reader_hit_count;
	impl->execution_stats.sparse_recipe_reader_miss_count    = plan.sparse_recipe_reader_miss_count;
	impl->execution_stats.sparse_recipe_rowgroup_hit_count   = plan.sparse_recipe_rowgroup_hit_count;
	impl->execution_stats.sparse_recipe_rowgroup_miss_count  = plan.sparse_recipe_rowgroup_miss_count;
	impl->execution_stats.sparse_recipe_sidecar_bytes        = plan.sparse_recipe_sidecar_bytes;
	impl->execution_stats.sparse_recipe_record_count         = plan.sparse_recipe_record_count;
	impl->execution_stats.sparse_recipe_source_metadata_bytes = plan.sparse_recipe_source_metadata_bytes;
	impl->execution_stats.sparse_recipe_source_metadata_pread_count =
	    plan.sparse_recipe_source_metadata_pread_count;
	impl->execution_stats.sparse_descriptor_open_ms          = plan.sparse_descriptor_open_ms;
	impl->execution_stats.sparse_source_validation_ms        = plan.sparse_source_validation_ms;
	impl->execution_stats.sparse_access_index_build_ms       = plan.sparse_access_index_build_ms;
	impl->execution_stats.sparse_recipe_load_ms              = plan.sparse_recipe_load_ms;
	impl->execution_stats.sparse_recipe_validation_ms        = plan.sparse_recipe_validation_ms;
	impl->execution_stats.sparse_recipe_lookup_ms            = plan.sparse_recipe_lookup_ms;
	impl->execution_stats.sparse_recipe_rehydrate_ms         = plan.sparse_recipe_rehydrate_ms;
	impl->execution_stats.sparse_recipe_rehydrate_service_ms = plan.sparse_recipe_rehydrate_service_ms;
	impl->execution_stats.sparse_recipe_rehydrate_workers    = plan.sparse_recipe_rehydrate_workers;
	impl->execution_stats.sparse_endpoint_resolution_ms      = plan.sparse_endpoint_resolution_ms;
	impl->execution_stats.sparse_range_gather_ms             = plan.sparse_range_gather_ms;
	impl->execution_stats.sparse_range_sort_exact_coalesce_ms =
	    plan.sparse_range_sort_exact_coalesce_ms;
	impl->execution_stats.bounded_coalesce_ms = plan.sparse_bounded_coalesce_ms;
	impl->execution_stats.host_io_staging_ms                 = plan.host_io_staging_ms;
	impl->execution_stats.compact_read_group_planning_ms     = plan.compact_read_group_planning_ms;
	impl->execution_stats.host_io_staged_rowgroups           = plan.host_io_staged_rowgroups;
	impl->execution_stats.compact_batch_buffer_acquire_count = plan.compact_batch_buffer_acquire_count;
	impl->execution_stats.compact_batch_buffer_growth_count = plan.compact_batch_buffer_growth_count;
	impl->execution_stats.compact_batch_buffer_reuse_count = plan.compact_batch_buffer_reuse_count;
	impl->execution_stats.compact_batch_buffer_requested_bytes = plan.compact_batch_buffer_requested_bytes;
	impl->execution_stats.compact_batch_buffer_capacity_bytes = plan.compact_batch_buffer_capacity_bytes;
	impl->execution_stats.compact_batch_buffer_high_water_bytes = plan.compact_batch_buffer_high_water_bytes;
	impl->execution_stats.compact_batch_buffer_pageable_fallback_count =
	    plan.compact_batch_buffer_pageable_fallback_count;
	impl->execution_stats.compact_batch_read_group_count = plan.compact_batch_read_group_count;
	impl->execution_stats.compact_batch_read_worker_count = plan.compact_batch_read_worker_count;
	impl->execution_stats.compact_batch_pool_prewarm_performed = plan.compact_batch_pool_prewarm_performed;
	impl->execution_stats.compact_batch_pool_prewarmed_slots = plan.compact_batch_pool_prewarmed_slots;
	impl->execution_stats.compact_batch_pool_prewarmed_bytes = plan.compact_batch_pool_prewarmed_bytes;
	impl->execution_stats.compact_batch_pool_largest_size_class_bytes =
	    plan.compact_batch_pool_largest_size_class_bytes;
	impl->execution_stats.compact_batch_pool_capacity_contract_complete =
	    plan.compact_batch_pool_capacity_contract_complete;
	impl->execution_stats.compact_batch_pool_capacity_contract_images =
	    plan.compact_batch_pool_capacity_contract_images;
	impl->execution_stats.compact_batch_pool_capacity_contract_groups =
	    plan.compact_batch_pool_capacity_contract_groups;
	impl->execution_stats.compact_batch_pool_capacity_contract_batches =
	    plan.compact_batch_pool_capacity_contract_batches;
	impl->execution_stats.compact_batch_pool_capacity_contract_bytes =
	    plan.compact_batch_pool_capacity_contract_bytes;
	impl->execution_stats.plan_cache_hits                    = plan.plan_cache_hits;
	impl->execution_stats.plan_cache_misses                  = plan.plan_cache_misses;
	impl->execution_stats.plan_cache_evictions               = plan.plan_cache_evictions;
	impl->execution_stats.exact_batch_plan_cache_enabled     = plan.exact_batch_plan_cache_enabled;
	impl->execution_stats.uses_planless_fixed_transform      = plan.uses_planless_fixed_transform;
	impl->execution_stats.async_planless_completion_batch_count =
	    plan.async_planless_completion ? 1U : 0U;
	impl->execution_stats.resize_weight_build_ms             = plan.resize_weight_build_ms;
	impl->execution_stats.dct_resize_weight_cache_hits       = plan.dct_resize_weight_cache_hits;
	impl->execution_stats.dct_resize_weight_cache_misses     = plan.dct_resize_weight_cache_misses;
	impl->execution_stats.dct_conversion_matrix_cache_hits   = plan.dct_conversion_matrix_cache_hits;
	impl->execution_stats.dct_conversion_matrix_cache_misses = plan.dct_conversion_matrix_cache_misses;
	if (plan.cache != nullptr) {
		impl->cache_stats.capacity_bytes          = plan.cache->capacity_bytes();
		impl->cache_stats.resident_bytes          = plan.cache->resident_bytes();
		impl->cache_stats.resident_rowgroups      = plan.cache->resident_rowgroups();
		impl->cache_stats.peak_resident_bytes     = impl->cache_stats.resident_bytes;
		impl->cache_stats.peak_resident_rowgroups = impl->cache_stats.resident_rowgroups;
	}
	impl->execution_stats.rowgroup_count                     = impl->rowgroups.size();
	impl->execution_stats.planned_selected_vector_count      = plan.planned_selected_vector_count;
	impl->execution_stats.full_vector_count                  = plan.full_vector_count;
	impl->execution_stats.planned_saved_vector_count         = plan.planned_saved_vector_count;
	impl->execution_stats.automatic_sparse_storage_candidate_rowgroup_count =
	    plan.automatic_sparse_storage_candidate_rowgroup_count;
	impl->execution_stats.automatic_sparse_storage_selected_rowgroup_count =
	    plan.automatic_sparse_storage_selected_rowgroup_count;
	impl->execution_stats.automatic_sparse_storage_rejected_rowgroup_count =
	    plan.automatic_sparse_storage_rejected_rowgroup_count;
	impl->execution_stats.automatic_sparse_storage_early_rejected_rowgroup_count =
	    plan.automatic_sparse_storage_early_rejected_rowgroup_count;
	impl->execution_stats.automatic_sparse_storage_full_bytes = plan.automatic_sparse_storage_full_bytes;
		impl->execution_stats.automatic_sparse_storage_candidate_bytes = plan.automatic_sparse_storage_candidate_bytes;
	impl->execution_stats.automatic_sparse_storage_candidate_pread_count =
	    plan.automatic_sparse_storage_candidate_pread_count;
	impl->execution_stats.automatic_sparse_storage_optimistic_bytes =
	    plan.automatic_sparse_storage_optimistic_bytes;
	impl->execution_stats.automatic_sparse_storage_optimistic_pread_count =
	    plan.automatic_sparse_storage_optimistic_pread_count;
	impl->execution_stats.automatic_sparse_storage_full_estimated_ns =
	    plan.automatic_sparse_storage_full_estimated_ns;
	impl->execution_stats.automatic_sparse_storage_candidate_estimated_ns =
	    plan.automatic_sparse_storage_candidate_estimated_ns;
	impl->execution_stats.adaptive_run_interval_estimated_ns = plan.adaptive_run_interval_estimated_ns;
	impl->execution_stats.adaptive_bitmap_estimated_ns       = plan.adaptive_bitmap_estimated_ns;
	impl->execution_stats.adaptive_full_rowgroup_estimated_ns = plan.adaptive_full_rowgroup_estimated_ns;
	impl->execution_stats.adaptive_selected_memory_fit_rowgroup_count =
	    plan.adaptive_selected_memory_fit_rowgroup_count;
	impl->execution_stats.adaptive_full_memory_fit_rowgroup_count =
	    plan.adaptive_full_memory_fit_rowgroup_count;
	impl->execution_stats.run_interval_exact_rowgroup_count = plan.run_interval_exact_rowgroup_count;
	impl->execution_stats.run_interval_bounded_rowgroup_count = plan.run_interval_bounded_rowgroup_count;
	impl->execution_stats.bitmap_exact_rowgroup_count       = plan.bitmap_exact_rowgroup_count;
	impl->execution_stats.full_rowgroup_strategy_count      = plan.full_rowgroup_strategy_count;
	impl->execution_stats.bounded_read_amplification_ppm = plan.bounded_read_amplification_ppm;
	impl->execution_stats.bounded_read_local_amplification_ppm =
	    plan.bounded_read_local_amplification_ppm;
	impl->execution_stats.bounded_read_max_run_bytes = plan.bounded_read_max_run_bytes;
	impl->execution_stats.bounded_io_backend =
	    plan.bounded_io_uring_enabled ? "io-uring" : "sync-pread";
	impl->execution_stats.bounded_io_uring_queue_depth = plan.bounded_io_uring_queue_depth;
	impl->execution_stats.bounded_exact_storage_bytes = plan.bounded_exact_storage_bytes;
	impl->execution_stats.bounded_physical_storage_bytes = plan.bounded_physical_storage_bytes;
	impl->execution_stats.bounded_merged_gap_bytes = plan.bounded_merged_gap_bytes;
	impl->execution_stats.bounded_exact_extent_count = plan.bounded_exact_extent_count;
	impl->execution_stats.bounded_physical_run_count = plan.bounded_physical_run_count;
	impl->execution_stats.bounded_selected_gap_count = plan.bounded_selected_gap_count;
	impl->execution_stats.bounded_max_run_rejected_gap_count =
	    plan.bounded_max_run_rejected_gap_count;
	impl->execution_stats.bounded_budget_rejected_gap_count = plan.bounded_budget_rejected_gap_count;
	impl->execution_stats.requested_source_block_count       = plan.fixed_transform_source_block_count;
	impl->execution_stats.planned_vector_count                = plan.planned_selected_vector_count;
	impl->execution_stats.source_blocks_transformed           = plan.fixed_transform_source_block_count;
	impl->execution_stats.cache_enabled                      = plan.cache_enabled;
	impl->execution_stats.fixed_transform_image_count =
	    plan.layout == JpegDctDeviceLayout::kTransformedDctGrid ? impl->image_layouts.size() : 0;
	impl->execution_stats.fixed_transform_component_count        = plan.fixed_transform_component_count;
	impl->execution_stats.fixed_transform_source_block_count     = plan.fixed_transform_source_block_count;
	impl->execution_stats.fixed_transform_output_block_count     = plan.fixed_transform_output_block_count;
	impl->execution_stats.host_expanded_transform_items_created  = plan.host_expanded_transform_items_created;
	impl->execution_stats.host_output_block_source_lists_created = plan.host_output_block_source_lists_created;
	impl->execution_stats.host_global_transform_sort_items       = plan.host_global_transform_sort_items;
	impl->execution_stats.planless_axis_program_count            = plan.planless_axis_program_count;
	impl->execution_stats.planless_axis_phase_matrix_count       = plan.planless_axis_phase_matrix_count;
	impl->execution_stats.planless_axis_program_bytes = plan.fixed_resize_weight_matrices.size() * sizeof(float);
	impl->execution_stats.planless_axis_program_capacity_contract_bytes =
	    plan.planless_axis_program_capacity_contract_count * sizeof(float);
	impl->execution_stats.planless_axis_program_capacity_contract_complete =
	    plan.planless_axis_program_capacity_contract_complete;
	impl->execution_stats.compact_plan_bytes          = plan.compact_plan_bytes;
	impl->execution_stats.compact_plan_peak_bytes     = plan.compact_plan_peak_bytes;
	impl->execution_stats.canonical_template_hit_count = plan.canonical_template_hit_count;
	impl->execution_stats.canonical_template_miss_count = plan.canonical_template_miss_count;
	impl->execution_stats.canonical_template_sidecar_bytes = plan.canonical_template_sidecar_bytes;
	impl->execution_stats.canonical_template_audit_digest = plan.canonical_template_audit_digest;
	impl->execution_stats.canonical_template_load_ms = plan.canonical_template_load_ms;
	impl->execution_stats.canonical_template_validation_ms = plan.canonical_template_validation_ms;
	impl->execution_stats.duplicate_physical_read_count = plan.duplicate_physical_read_count;
	impl->execution_stats.rowgroup_revisit_count        = plan.rowgroup_revisit_count;
	impl->execution_stats.vector_run_revisit_count      = plan.vector_run_revisit_count;
	impl->execution_stats.physical_read_order_inversions = plan.physical_read_order_inversions;
	impl->execution_stats.coordinate_group_lookup_count    = plan.coordinate_group_lookup_count;
	impl->execution_stats.coordinate_group_index_entries   = plan.coordinate_group_index_entries;
	impl->execution_stats.coordinate_group_index_populated = plan.coordinate_group_index_populated;
	impl->execution_stats.coordinate_group_index_holes     = plan.coordinate_group_index_holes;
	impl->execution_stats.coordinate_group_index_bytes     = plan.coordinate_group_index_bytes;
	impl->execution_stats.coordinate_group_index_density   = plan.coordinate_group_index_density;
	impl->ycbcr_dct_grid_shape                        = plan.ycbcr_dct_grid_shape;

		const bool output_ycbcr_dct_grid = plan.layout == JpegDctDeviceLayout::kYcbcrDctGrid ||
		                                   plan.layout == JpegDctDeviceLayout::kTransformedDctGrid;
	const bool output_weighted_grid = plan.layout == JpegDctDeviceLayout::kTransformedDctGrid;
	impl->grid_output_data_type =
	    output_weighted_grid ? plan.grid_transform.output_data_type : JpegDctGridOutputDataType::kInt16;
	impl->execution_stats.fixed_grid_output_float32 =
	    impl->grid_output_data_type == JpegDctGridOutputDataType::kFloat32;
	impl->execution_stats.fixed_grid_output_affine_applied = impl->execution_stats.fixed_grid_output_float32;
	impl->execution_stats.fixed_grid_output_add            = plan.grid_transform.output_add;
	impl->execution_stats.fixed_grid_output_scale          = plan.grid_transform.output_scale;
	impl->execution_stats.fixed_grid_output_divide         = plan.grid_transform.output_divide;
	impl->execution_stats.fixed_grid_output_shift          = plan.grid_transform.output_shift;
	const bool has_weighted_grid_output = output_weighted_grid && (impl->ycbcr_dct_grid_shape.y_count() != 0U ||
		                                                           impl->ycbcr_dct_grid_shape.cbcr_count() != 0U);
	if (plan.async_planless_completion && (!plan.uses_planless_fixed_transform || !has_weighted_grid_output ||
		                                   !plan.unify_rowgroups_across_shards || plan.cache != nullptr)) {
		throw std::runtime_error("asynchronous JPEG DCT completion is only supported by uncached planless FP32 output");
	}
	if (plan.async_planless_completion && plan.transform_submission_gate) {
		// Planning and host I/O staging have already completed before Execute.
		// Wait before allocating the full transformed-grid output so a prefetched
		// next shard cannot coexist with the current full-shard output merely
		// because its low-priority transform was submitted early.
		plan.transform_submission_gate->wait();
		plan.transform_submission_gate.reset();
	}
	if ((plan.grid_transform.rgb || !plan.grid_transform.output_channels.empty()) &&
		(!plan.uses_planless_fixed_transform || plan.cache != nullptr)) {
		throw std::runtime_error("projected NCHW output requires uncached planless execution");
	}
	JpegDctDeviceScratch local_scratch;
	auto&                scratch = plan.scratch != nullptr ? *plan.scratch : local_scratch;
	scratch.configure_scheduling(plan.use_low_priority_streams,
	                             plan.transform_blocks_per_launch,
	                             plan.transform_ctas_per_launch);
	scratch.transform_submission_gate = std::move(plan.transform_submission_gate);
	scratch.begin_batch();
	if (plan.output_batch_images != 0 && !plan.grid_transform.output_channels.empty() &&
		plan.grid_transform.output_data_type == JpegDctGridOutputDataType::kFloat32) {
		impl->output_batch_images = plan.output_batch_images;
		const size_t images       = impl->image_layouts.size();
		impl->output_ready_events.resize(images / plan.output_batch_images + (images % plan.output_batch_images != 0));
		for (auto& event : impl->output_ready_events)
			event.create_with_flags(cudaEventDisableTiming);
		scratch.output_batch_images = plan.output_batch_images;
		scratch.output_image_count  = images;
		scratch.output_ready_events = &impl->output_ready_events;
		scratch.output_ready_recorded.assign(impl->output_ready_events.size(), false);
	}

	// Keep initialization asynchronous and inside the same execution graph as
	// decode/transform/finalize.  All alternate writer streams wait on the event
	// recorded below; no device-wide or host-side synchronization is required.
	cudaStream_t output_initialization_stream = nullptr;
	scratch.finalize_projection_on_store      = false;
	if (!plan.grid_transform.output_channels.empty()) {
		JpegDctOutputProjection projection {};
		// The block-major plan maps each source block to one physical rowgroup;
		// worksets visit those rowgroups once. With unit down-factors, each
		// output depends on one source block, for identity and integer expansion
		// alike. Finalize at that sole writer. Missing outputs keep normalized zero.
		if (!plan.shards->empty() && !plan.shards->front().rowgroups.empty()) {
			const auto& block_plan = plan.shards->front().rowgroups.front().block_major_planless;
			projection.finalize_on_store =
				block_plan && plan.grid_transform.clamp_min <= 0 && plan.grid_transform.clamp_max >= 0 &&
				std::all_of(block_plan->images.begin(), block_plan->images.end(), [](const auto& image) {
					return std::all_of(std::begin(image.components), std::end(image.components), [](const auto& c) {
						return c.present != 0 && c.x_up_factor >= 1 && c.y_up_factor >= 1 && c.x_down_factor == 1 &&
						       c.y_down_factor == 1;
					});
				});
		}
		projection.add                       = plan.grid_transform.output_add;
		projection.scale                     = plan.grid_transform.output_scale;
		projection.output_divide             = plan.grid_transform.output_divide;
		projection.shift                     = plan.grid_transform.output_shift;
		scratch.finalize_projection_on_store = projection.finalize_on_store;

		std::fill(std::begin(projection.channel), std::end(projection.channel), int16_t {-1});
		projection.count = plan.grid_transform.output_channels.size();
		for (size_t i = 0; i < projection.count; ++i) {
			const auto& c                                       = plan.grid_transform.output_channels[i];
			projection.channel[c.component * 64U + c.frequency] = static_cast<int16_t>(i);
			projection.subtract[i]                              = c.subtract;
			projection.divide[i]                                = c.divide;
		}
		for (uint32_t component = 0; component < 3U; ++component) {
			bool selected_x[8] {};
			for (uint32_t frequency = 0; frequency < 64U; ++frequency) {
				if (projection.channel[component * 64U + frequency] >= 0) {
					projection.frequencies[component][projection.frequency_count[component]++] =
						static_cast<uint8_t>(frequency);
					selected_x[frequency % 8U] = true;
				}
			}
			for (uint32_t frequency = 0; frequency < 64U; ++frequency) {
				if (selected_x[frequency % 8U])
					projection.horizontal_frequencies[component][projection.horizontal_count[component]++] =
						static_cast<uint8_t>(frequency);
			}
		}
		output_initialization_stream = scratch.stream_for_transform();
		scratch.output_projection.upload(&projection, 1, output_initialization_stream, impl->execution_stats);
		impl->projected_shape = {plan.ycbcr_dct_grid_shape.y[0],
			                     projection.count,
			                     plan.grid_transform.y_output_height_blocks,
			                     plan.grid_transform.y_output_width_blocks,
			                     1,
			                     1};
	}
	scratch.rgb_samples.reset();
	if (plan.grid_transform.rgb) {
		const auto grid           = plan.grid_transform.rgb->grid();
		const auto images         = impl->image_layouts.size();
		impl->projected_shape     = {images, 3, grid.side, grid.side, 1, 1};
		impl->y_coefficient_count = images * 3 * grid.side * grid.side;
		// Each IDCT block and each final RGB pixel has one writer.
		impl->y_accum.emplace(impl->y_coefficient_count);
		scratch.rgb_samples.emplace(images * grid.blocks() * 64U, scratch.stream_for_transform());
	} else if (output_ycbcr_dct_grid) {
		impl->coefficient_count      = 0;
		impl->y_coefficient_count    = impl->ycbcr_dct_grid_shape.y_count();
		impl->cbcr_coefficient_count = impl->ycbcr_dct_grid_shape.cbcr_count();
		if (!plan.grid_transform.output_channels.empty()) {
			const auto& shape            = impl->projected_shape;
			impl->y_coefficient_count    = shape[0] * shape[1] * shape[2] * shape[3];
			impl->cbcr_coefficient_count = 0;
		}

		if (impl->y_coefficient_count != 0) {
			if (impl->grid_output_data_type == JpegDctGridOutputDataType::kInt16) {
				impl->y_coefficients.emplace(impl->y_coefficient_count);
				output_initialization_stream = scratch.stream_for_transform();
				CUDA_SAFE_CALL(cudaMemsetAsync(impl->y_coefficients->get(),
				                               0,
				                               impl->y_coefficient_count * sizeof(int16_t),
				                               output_initialization_stream));
			}
			if (output_weighted_grid) {
				impl->y_accum.emplace(impl->y_coefficient_count);
				output_initialization_stream = scratch.stream_for_transform();
				if (scratch.finalize_projection_on_store) {
					finalize_projected_dct_kernel<<<static_cast<unsigned>((impl->y_coefficient_count + 255U) / 256U),
						                            256,
						                            0,
						                            output_initialization_stream>>>(
						impl->y_accum->get(),
						impl->y_coefficient_count,
						static_cast<size_t>(plan.grid_transform.y_output_width_blocks) *
						    plan.grid_transform.y_output_height_blocks,
						scratch.output_projection.data,
						plan.grid_transform.output_add,
						plan.grid_transform.output_scale,
						plan.grid_transform.output_divide,
						plan.grid_transform.output_shift,
						true);
					CUDA_SAFE_CALL(cudaGetLastError());
				} else {
					CUDA_SAFE_CALL(cudaMemsetAsync(impl->y_accum->get(),
						                           0,
						                           impl->y_coefficient_count * sizeof(float),
						                           output_initialization_stream));
				}
			}
		}
		if (impl->cbcr_coefficient_count != 0) {
			if (impl->grid_output_data_type == JpegDctGridOutputDataType::kInt16) {
				impl->cbcr_coefficients.emplace(impl->cbcr_coefficient_count);
				output_initialization_stream = scratch.stream_for_transform();
				CUDA_SAFE_CALL(cudaMemsetAsync(impl->cbcr_coefficients->get(),
				                               0,
				                               impl->cbcr_coefficient_count * sizeof(int16_t),
				                               output_initialization_stream));
			}
			if (output_weighted_grid) {
				impl->cbcr_accum.emplace(impl->cbcr_coefficient_count);
				output_initialization_stream = scratch.stream_for_transform();
				CUDA_SAFE_CALL(cudaMemsetAsync(impl->cbcr_accum->get(),
				                               0,
				                               impl->cbcr_coefficient_count * sizeof(float),
				                               output_initialization_stream));
			}
		}
		if (output_initialization_stream != nullptr) {
			scratch.record_output_initialization(output_initialization_stream);
		}
	} else {
		impl->coefficient_count = impl->block_metadata.size() * impl->coefficients_per_block;
	}
	if (impl->coefficient_count != 0) {
		impl->coefficients.emplace(impl->coefficient_count);
	}

	int16_t*   output      = impl->coefficients.has_value() ? impl->coefficients->get() : nullptr;
	int16_t*   y_output    = impl->y_coefficients.has_value() ? impl->y_coefficients->get() : nullptr;
	int16_t*   cbcr_output = impl->cbcr_coefficients.has_value() ? impl->cbcr_coefficients->get() : nullptr;
	float*     y_accum     = impl->y_accum.has_value() ? impl->y_accum->get() : nullptr;
	float*     cbcr_accum  = impl->cbcr_accum.has_value() ? impl->cbcr_accum->get() : nullptr;
	if (has_weighted_grid_output) {
		if (plan.fixed_quant_tables.empty() || plan.fixed_quant_tables.size() % 64U != 0U) {
			throw std::runtime_error("JPEG DCT fixed transform plan has invalid quantization tables");
		}
		if (!plan.uses_planless_fixed_transform &&
		    (plan.fixed_resize_weight_matrices.empty() || plan.fixed_resize_weight_matrices.size() % 64U != 0U)) {
			throw std::runtime_error("JPEG DCT fixed transform plan has invalid resize weight matrices");
		}
	}
	const bool bounded_block_major_arena =
	    !plan.compact_v3_storage && plan.rowgroup_prefetch.enabled &&
	    plan.block_major_double_buffer_policy != JpegDctBlockMajorDoubleBufferPolicy::kDisabled &&
	    std::any_of(plan.shards->begin(), plan.shards->end(), [](const auto& shard) {
		    return std::any_of(shard.rowgroups.begin(), shard.rowgroups.end(), [](const auto& rowgroup) {
			    return static_cast<bool>(rowgroup.block_major_planless);
		    });
	    });
	const bool async_image_major_arena = plan.compact_v3_storage && plan.async_planless_completion;
	// The workset planner bounds execution. Grow these reusable GPU arenas
	// from the actual output and compressed chunk requests for both paths.
	const size_t decode_arena_capacity_plan =
	    bounded_block_major_arena || async_image_major_arena
	        ? 0U
	        : decode_arena_capacity_plan_bytes(impl->image_layouts.size(), plan.decode_workset_capacity_bytes);
	scratch.decode_workset_capacity_plan_image_count =
	    std::max(scratch.decode_workset_capacity_plan_image_count, impl->image_layouts.size());
	scratch.decode_workset_output_arena_capacity_plan_bytes =
	    std::max(scratch.decode_workset_output_arena_capacity_plan_bytes, decode_arena_capacity_plan);
	scratch.decode_workset_chunk_arena_capacity_plan_bytes =
	    std::max(scratch.decode_workset_chunk_arena_capacity_plan_bytes, decode_arena_capacity_plan);
	impl->execution_stats.decode_workset_capacity_plan_image_count =
	    scratch.decode_workset_capacity_plan_image_count;
	impl->execution_stats.decode_workset_output_arena_capacity_plan_bytes =
	    scratch.decode_workset_output_arena_capacity_plan_bytes;
	impl->execution_stats.decode_workset_chunk_arena_capacity_plan_bytes =
	    scratch.decode_workset_chunk_arena_capacity_plan_bytes;
	const uint16_t* fixed_quant_tables          = nullptr;
	const float*    fixed_resize_weight_matrices = nullptr;
	if (has_weighted_grid_output) {
		const auto constant_stream = scratch.stream_for_transform();
		scratch.fixed_quant_tables.upload_with_persistent_pinned_staging(
		    plan.fixed_quant_tables.data(), plan.fixed_quant_tables.size(), constant_stream, impl->execution_stats);
		fixed_quant_tables = scratch.fixed_quant_tables.data;
		const auto resize_device_capacity_before = scratch.fixed_resize_weight_matrices.capacity;
		const auto resize_pinned_capacity_before = scratch.fixed_resize_weight_matrices.pinned_staging_capacity;
		scratch.fixed_resize_weight_matrices.upload_with_persistent_pinned_staging(
		    plan.fixed_resize_weight_matrices.data(),
		    plan.fixed_resize_weight_matrices.size(),
		    constant_stream,
		    impl->execution_stats,
		    plan.planless_axis_program_capacity_contract_complete
		        ? plan.planless_axis_program_capacity_contract_count
		        : 0U);
		impl->execution_stats.planless_axis_program_device_capacity_bytes =
		    scratch.fixed_resize_weight_matrices.capacity * sizeof(float);
		impl->execution_stats.planless_axis_program_pinned_capacity_bytes =
		    scratch.fixed_resize_weight_matrices.pinned_staging_capacity * sizeof(float);
		impl->execution_stats.planless_axis_program_device_growth_count =
		    static_cast<size_t>(scratch.fixed_resize_weight_matrices.capacity > resize_device_capacity_before);
		impl->execution_stats.planless_axis_program_pinned_growth_count =
		    static_cast<size_t>(scratch.fixed_resize_weight_matrices.pinned_staging_capacity >
		                        resize_pinned_capacity_before);
		if (!plan.fixed_resize_weight_matrices.empty()) {
			fixed_resize_weight_matrices = scratch.fixed_resize_weight_matrices.data;
		}
		scratch.fixed_constants_ready_event.create_with_flags(cudaEventDisableTiming);
		scratch.fixed_constants_ready_event.record(constant_stream);
	}
	impl->execution_stats.direct_dct_stream_priority      = scratch.direct_dct_stream_priority;
	impl->execution_stats.cuda_least_stream_priority      = scratch.cuda_least_stream_priority;
	impl->execution_stats.cuda_greatest_stream_priority   = scratch.cuda_greatest_stream_priority;
	impl->execution_stats.direct_dct_low_priority_streams = scratch.direct_dct_low_priority_streams;
	switch (plan.scheduling_policy) {
	case JpegDctSchedulingPolicy::kFullyOverlapped:
		impl->execution_stats.scheduling_policy = "fully-overlapped";
		break;
	case JpegDctSchedulingPolicy::kLimitedOverlap:
		impl->execution_stats.scheduling_policy = "limited-overlap";
		break;
	case JpegDctSchedulingPolicy::kSerial:
		impl->execution_stats.scheduling_policy = "serial";
		break;
	}
	auto& cached_pending       = scratch.host_cached_gather_items;
	auto& cached_fixed_pending = scratch.host_cached_fixed_transform_items;
	cached_pending.clear();
	cached_fixed_pending.clear();
	auto*      decode_cache = output_ycbcr_dct_grid && !output_weighted_grid ? nullptr : plan.cache;
	const bool use_deterministic_fixed_transform =
	    plan.unify_rowgroups_across_shards && decode_cache == nullptr && !plan.fixed_transform_item_order->empty();
	const auto* fixed_transform_item_order =
	    use_deterministic_fixed_transform ? plan.fixed_transform_item_order.get() : nullptr;
	const auto* fixed_transform_group_offsets =
	    use_deterministic_fixed_transform ? plan.fixed_transform_group_offsets.get() : nullptr;
	const bool mixed_physical_shards =
		plan.shards->size() > 1U || (!plan.shards->empty() && plan.shards->front().mixed_physical_shards);
	if (plan.unify_rowgroups_across_shards &&
		(plan.uses_planless_fixed_transform || mixed_physical_shards || plan.host_io_staged_rowgroups != 0U ||
		 plan.compact_v3_storage)) {
		execute_unified_image_major_plan(*plan.shards,
			                             fixed_transform_item_order,
			                             fixed_transform_group_offsets,
			                             output,
			                             y_output,
			                             cbcr_output,
			                             y_accum,
			                             cbcr_accum,
			                             fixed_quant_tables,
			                             fixed_resize_weight_matrices,
			                             plan.grid_transform,
			                             output_ycbcr_dct_grid,
			                             output_weighted_grid,
			                             plan.compact_v3_storage,
			                             plan.async_planless_completion,
			                             impl->selected_coefficients,
			                             plan.coefficient_selection_shape,
			                             decode_cache,
			                             impl->cache_stats,
			                             impl->execution_stats,
			                             scratch,
			                             plan.decode_batch_rowgroups,
			                             plan.decode_workset_capacity_bytes,
			                             plan.block_major_double_buffer_policy,
			                             plan.rowgroup_prefetch,
			                             cached_pending,
			                             cached_fixed_pending);
	} else {
		for (const auto& shard : *plan.shards) {
			if (shard.fls_path == nullptr) {
				throw std::runtime_error("JPEG DCT shard plan has no FLS path");
			}
			const bool enable_sparse_vector_reads =
			    std::any_of(shard.rowgroups.begin(), shard.rowgroups.end(), [](const auto& rowgroup) {
				    return rowgroup.sparse_storage_read;
			    });
			auto rdr = scratch.fls_reader(*shard.fls_path, enable_sparse_vector_reads);
			execute_shard_plan(rdr,
			                   shard,
			                   fixed_transform_item_order,
			                   fixed_transform_group_offsets,
			                   output,
			                   y_output,
			                   cbcr_output,
			                   y_accum,
			                   cbcr_accum,
			                   fixed_quant_tables,
			                   fixed_resize_weight_matrices,
			                   plan.grid_transform,
			                   output_ycbcr_dct_grid,
			                   output_weighted_grid,
			                   impl->selected_coefficients,
			                   plan.coefficient_selection_shape,
			                   decode_cache,
			                   impl->cache_stats,
			                   impl->execution_stats,
			                   scratch,
			                   use_deterministic_fixed_transform
			                       ? std::max(plan.decode_batch_rowgroups, shard.rowgroups.size())
			                       : plan.decode_batch_rowgroups,
			                   plan.rowgroup_prefetch,
			                   cached_pending,
			                   cached_fixed_pending);
		}
	}
	if (!output_ycbcr_dct_grid) {
		execute_cached_rowgroup_hits(cached_pending, output, impl->execution_stats, scratch);
	} else if (output_weighted_grid) {
		execute_cached_fixed_transform_hits(cached_fixed_pending,
		                                    fixed_quant_tables,
		                                    fixed_resize_weight_matrices,
		                                    plan.grid_transform,
		                                    y_accum,
		                                    cbcr_accum,
		                                    impl->execution_stats,
		                                    scratch);
	}
	drain_cached_gather(scratch, impl->execution_stats);
	cached_pending.clear();
	cached_fixed_pending.clear();
	if (plan.async_planless_completion && scratch.planless_transform_timing_in_flight) {
		impl->decode_start_event = std::move(scratch.async_decode_start_event);
		impl->decode_done_event  = std::move(scratch.async_decode_done_event);
		impl->planless_transform_start_event = std::move(scratch.planless_transform_start_event);
		impl->planless_transform_done_event  = std::move(scratch.planless_transform_done_event);
		scratch.planless_transform_timing_in_flight = false;
	}
	if (output_weighted_grid) {
		round_fixed_ycbcr_grid_outputs(y_accum,
		                               cbcr_accum,
		                               y_output,
		                               cbcr_output,
		                               impl->y_coefficient_count,
		                               impl->cbcr_coefficient_count,
		                               scratch,
		                               impl->execution_stats,
		                               impl->fixed_grid_round_start_event,
		                               impl->completion_event,
		                               plan.grid_transform);
	}
	if (plan.cache != nullptr) {
		impl->cache_stats.capacity_bytes     = plan.cache->capacity_bytes();
		impl->cache_stats.resident_bytes     = plan.cache->resident_bytes();
		impl->cache_stats.resident_rowgroups = plan.cache->resident_rowgroups();
		impl->cache_stats.peak_resident_bytes =
		    std::max(impl->cache_stats.peak_resident_bytes, impl->cache_stats.resident_bytes);
		impl->cache_stats.peak_resident_rowgroups =
		    std::max(impl->cache_stats.peak_resident_rowgroups, impl->cache_stats.resident_rowgroups);
	}
	refresh_runtime_policy_summary(impl->execution_stats);
	impl->execution_stats.actual_saved_vector_count =
	    impl->execution_stats.full_vector_count >= impl->execution_stats.selected_vector_count
	        ? impl->execution_stats.full_vector_count - impl->execution_stats.selected_vector_count
	        : 0;
	impl->execution_stats.actual_vector_count = impl->execution_stats.selected_vector_count;
	constexpr size_t decoded_bytes_per_vector =
	    fastlanes::CFG::VEC_SZ * detail::kJpegDctCoefficientCount * sizeof(int16_t);
	impl->execution_stats.decoded_coefficient_bytes =
	    impl->execution_stats.actual_vector_count <= std::numeric_limits<size_t>::max() / decoded_bytes_per_vector
	        ? impl->execution_stats.actual_vector_count * decoded_bytes_per_vector
	        : std::numeric_limits<size_t>::max();
	impl->execution_stats.decode_granularity =
	    impl->execution_stats.selected_vector_count < impl->execution_stats.full_vector_count ? "selected-vector"
	                                                                                           : "rowgroup";
	impl->execution_stats.storage_read_granularity =
		    impl->execution_stats.coefficient_range_rowgroup_count != 0U        ? "selected-coefficient-range"
		    : impl->execution_stats.vector_bundle_envelope_rowgroup_count != 0U ? "vector-bundle-envelope"
		    : impl->execution_stats.vector_bundle_rowgroup_count != 0U          ? "vector-bundle-range"
		    : impl->execution_stats.run_interval_bounded_rowgroup_count != 0U    ? "bounded-selected-vector-range"
		    : impl->execution_stats.compressed_payload_bytes_read < impl->execution_stats.full_compressed_payload_bytes
	                                                     ? "selected-vector-range"
	                                                     : "rowgroup";
	impl->execution_stats.read_amplification =
	    impl->execution_stats.selected_compressed_payload_bytes == 0
	        ? 0.0
	        : static_cast<double>(impl->execution_stats.compressed_payload_bytes_read) /
	              static_cast<double>(impl->execution_stats.selected_compressed_payload_bytes);
		impl->execution_stats.selected_coefficient_ratio =
		    impl->execution_stats.full_coefficient_count == 0U
		        ? 0.0
		        : static_cast<double>(impl->execution_stats.selected_coefficient_count) /
		              static_cast<double>(impl->execution_stats.full_coefficient_count);
		impl->execution_stats.physical_page_coverage_ratio =
		    impl->execution_stats.full_physical_page_bytes == 0U
		        ? 0.0
		        : static_cast<double>(impl->execution_stats.physical_page_bytes_covered) /
		              static_cast<double>(impl->execution_stats.full_physical_page_bytes);
	const auto native_device = fastlens::memory::device_pool_stats();
	const auto native_pinned = fastlens::memory::pinned_host_pool_stats();
	const auto descriptor_mappings = fastlens::format::compact_descriptor_v3_mapping_stats();
#if defined(FASTLENS_HAVE_FD_STATS)
	impl->execution_stats.payload_fd_stats_available = true;
	const auto payload_fds = fastlanes::File::read_handle_stats();
	impl->execution_stats.payload_fd_current_count = payload_fds.current_open_handles;
	impl->execution_stats.payload_fd_peak_count    = payload_fds.peak_open_handles;
	impl->execution_stats.payload_fd_open_count    = payload_fds.open_count;
	impl->execution_stats.payload_fd_close_count   = payload_fds.close_count;
#endif
	impl->execution_stats.descriptor_mapping_current_count = descriptor_mappings.current_mapping_count;
	impl->execution_stats.descriptor_mapping_peak_count    = descriptor_mappings.peak_mapping_count;
	impl->execution_stats.descriptor_map_process_count     = descriptor_mappings.map_count;
	impl->execution_stats.descriptor_unmap_count           = descriptor_mappings.unmap_count;
	impl->execution_stats.descriptor_mapped_current_bytes  = descriptor_mappings.current_mapped_bytes;
	impl->execution_stats.descriptor_mapped_peak_bytes     = descriptor_mappings.peak_mapped_bytes;
	impl->execution_stats.direct_dct_h2d_stream_priority = scratch.actual_stream_priority(
	    scratch.decode_workset.transfer.h2d_stream ? scratch.decode_workset.transfer.h2d_stream.get() : nullptr);
	impl->execution_stats.direct_dct_decode_stream_priority = scratch.actual_stream_priority(
	    scratch.decode_workset.transfer.compute_stream ? scratch.decode_workset.transfer.compute_stream.get()
	                                                   : nullptr);
	impl->execution_stats.direct_dct_transform_stream_priority =
	    scratch.actual_stream_priority(scratch.transform_stream ? scratch.transform_stream.get() : nullptr);
	impl->execution_stats.direct_dct_round_stream_priority = scratch.actual_stream_priority(
	    scratch.fixed_grid_round_stream ? scratch.fixed_grid_round_stream.get() : nullptr);
	impl->execution_stats.direct_dct_stream_priority      = impl->execution_stats.direct_dct_transform_stream_priority;
	impl->execution_stats.fastlens_native_device_in_use_bytes = native_device.in_use_bytes;
	impl->execution_stats.fastlens_native_device_peak_in_use_bytes     = native_device.peak_in_use_bytes;
	impl->execution_stats.fastlens_native_device_cached_bytes          = native_device.cached_bytes;
	impl->execution_stats.fastlens_native_device_allocation_requests   = native_device.allocation_requests;
	impl->execution_stats.fastlens_native_device_cuda_allocation_count = native_device.cuda_allocation_count;
	impl->execution_stats.fastlens_native_device_cuda_allocation_bytes = native_device.cuda_allocation_bytes;
	impl->execution_stats.fastlens_native_pinned_in_use_bytes          = native_pinned.in_use_bytes;
	impl->execution_stats.fastlens_native_pinned_peak_in_use_bytes     = native_pinned.peak_in_use_bytes;
	impl->execution_stats.fastlens_native_pinned_cached_bytes          = native_pinned.cached_bytes;
	impl->execution_stats.fastlens_native_pinned_allocation_requests   = native_pinned.allocation_requests;
	impl->execution_stats.fastlens_native_pinned_cuda_allocation_count = native_pinned.cuda_allocation_count;
	impl->execution_stats.fastlens_native_pinned_cuda_allocation_bytes = native_pinned.cuda_allocation_bytes;
	if (reuse_fence != nullptr) {
		if (impl->completion_event && scratch.fixed_grid_round_stream) {
			// Record a reader-owned event after the batch-owned public event on
			// the same stream. A later submission can join this tail without
			// requiring the earlier batch object to be synchronized or destroyed.
			reuse_fence->record(scratch.fixed_grid_round_stream.get());
		} else {
			// Non-rounding paths join their workset streams internally before
			// returning from the executor.
			reuse_fence->mark_complete();
		}
	}
	return JpegDctDeviceBatch(std::move(impl));
	} catch (...) {
		if (reuse_fence != nullptr) {
			// Do not permit a possibly in-flight, partially submitted context to
			// be rebound after an execution failure.
			reuse_fence->mark_failed(std::current_exception());
		}
		throw;
	}
}

} // namespace fastlens::jpeg::detail
