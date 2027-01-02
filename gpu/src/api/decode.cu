// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/api/decode.cu
// ────────────────────────────────────────────────────────
#include "cuda/launch/launch.cuh"
#include "engine/materialization/metadata.cuh"
#include "engine/operators/rowgroup.cuh"
#include "engine/unpack_dispatch.cuh"
#include "engine/workset/append.cuh"
#include "engine/workset/upload.cuh"
#include "fls/gpu/decode.hpp"
#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace fastlanes::gpu {

namespace execution {
void free_rowgroup(fastlanes::gpu::format::Rowgroup& rowgroup) {
	for (auto& col : rowgroup.columns) {
		if (col.alias_of.has_value()) {
			// Alias columns (e.g. EXP_EQUAL) share storage with source columns.
			// Skip freeing to avoid double-free.
			continue;
		}
		if (rowgroup.backing_storage && col.host_owned_by_backing) {
			// Zero-copy-backed columns are released via rowgroup.backing_storage lifetime.
			continue;
		}
		std::visit([](auto& host_col) { fastlanes::gpu::codec::host::free_column(host_col); }, col.host);
	}
	rowgroup.columns.clear();
	if (rowgroup.backing_storage) {
		rowgroup.backing_storage.reset();
	}
	rowgroup.materialized_column_indices.clear();
	rowgroup.packed_device_payload.reset();
}

} // namespace execution

void resolve_dependencies(execution::Rowgroup& rowgroup) {
	std::vector<expression::Expression> expressions;
	if (rowgroup.materialized_column_indices.empty()) {
		expressions = expression::assemble(rowgroup);
	} else {
		// Keep physical indices without inspecting unmaterialized placeholders.
		expressions.reserve(rowgroup.columns.size());
		for (auto& column : rowgroup.columns) {
			expressions.push_back(expression::Expression {&column});
		}
	}
	execution::resolve_dict_refs(expressions);
}

struct DecodedBatch::State {
	runtime::ExecutionWorkset          workset;
	runtime::AsyncWorksetRun           run;
	DecodeMetrics                      metrics;
	std::vector<uint8_t>               selected;
	std::vector<DeviceColumn<int8_t>>  i8;
	std::vector<DeviceColumn<int16_t>> i16;

	void append(const RowgroupRequest& request, const execution::ExecutionConfig& cfg) {
		const auto& rowgroup     = request.rowgroup;
		const auto  count        = rowgroup.columns.size();
		workset.outputs.required = true;
		runtime::begin_workset_chunk_arena(workset, count);
		auto& arena = *workset.buffers.chunk_arena;
		runtime::append_packed_rowgroup_device_scatter(workset, rowgroup, arena);

		const void* last_base     = nullptr;
		size_t      last_bytes    = 0;
		const auto  append_column = [&](size_t index) {
            const auto& column = rowgroup.columns[index];
            if (column.skip_decompress) {
                return;
            }
            if (runtime::has_pinned_backing(column) &&
                (column.backing_base != last_base || column.backing_bytes != last_bytes)) {
                arena.register_backing(column.backing_base, column.backing_bytes);
                last_base  = column.backing_base;
                last_bytes = column.backing_bytes;
            }
            runtime::append_column_to_workset(workset,
                                              column,
                                              rowgroup.n_values,
                                              cfg,
                                              request.output_base + index,
                                              arena,
                                              nullptr,
                                              request.vectors != nullptr,
                                              false,
                                              request.vectors,
                                              cfg.unpack_n_vectors);
		};
		if (request.columns.empty()) {
			for (size_t index = 0; index < count; ++index) {
				append_column(index);
			}
			return;
		}
		// Resolve aliases in physical order, once per source, including sparse projections.
		selected.assign(count, 0);
		for (size_t index : request.columns) {
			while (!selected.at(index)) {
				selected[index]   = 1;
				const auto& alias = rowgroup.columns[index].alias_of;
				if (!alias) {
					break;
				}
				index = *alias;
			}
		}
		for (size_t index = 0; index < count; ++index) {
			if (selected[index]) {
				append_column(index);
			}
		}
	}

	template <typename T>
	void bind(std::vector<DeviceColumn<T>>& columns) {
		const auto& batch = workset.buffers.host_batches.get<T>();
		columns.clear();
		columns.reserve(batch.device_exprs.size());
		for (size_t i = 0; i < batch.device_exprs.size(); ++i) {
			columns.push_back({batch.expr_indices[i], batch.device_exprs[i].out});
		}
	}
};

DecodeContext::DecodeContext()
    : state_(std::make_shared<DecodedBatch::State>()) {
}

void DecodeContext::set_stream_priority(int priority) {
	state_->workset.transfer.stream_priority = priority;
}

cudaStream_t DecodeContext::upload_stream() const noexcept {
	return state_->workset.transfer.h2d_stream.get();
}

cudaStream_t DecodeContext::compute_stream() const noexcept {
	return state_->workset.transfer.compute_stream.get();
}

DecodedBatch DecodeContext::decode_async(std::span<const RowgroupRequest> requests, const DecodeOptions& options) {
	if (state_.use_count() != 1) {
		throw std::logic_error("Previous GPU decode batch is still in use");
	}
	if (requests.empty()) {
		throw std::invalid_argument("GPU decode needs input");
	}
	using Clock                            = std::chrono::steady_clock;
	const auto                     begin   = Clock::now();
	auto&                          state   = *state_;
	auto&                          workset = state.workset;
	runtime::ExecutionWorksetGuard guard(workset);
	execution::ExecutionConfig     cfg;
	cfg.unpack_n_vectors = options.unpack_n_vectors;
	runtime::validate_unpack_config(cfg);
	workset.outputs.minimum_capacity_bytes = options.minimum_output_bytes;
	size_t columns = 0, scatters = 0;
	for (const auto& request : requests) {
		// Kernels write complete physical vectors, including the padded logical tail.
		const auto&      group = request.rowgroup;
		constexpr size_t width = codec::consts::VALUES_PER_VECTOR;
		if (group.n_values % width != 0 || group.n_vecs != group.n_values / width || group.n_tuples == 0 ||
		    group.n_tuples > group.n_values || group.n_values - group.n_tuples >= width) {
			throw std::invalid_argument(
			    "GPU rowgroup needs complete physical vectors matching its logical tuple count");
		}
		if (request.vectors && request.vectors->empty()) {
			throw std::invalid_argument("GPU vector selection cannot be empty");
		}
		constexpr auto max_vectors = std::numeric_limits<uint32_t>::max();
		if (group.n_vecs > max_vectors ||
		    (request.vectors && request.vectors->size() > max_vectors / cfg.unpack_n_vectors)) {
			throw std::overflow_error("GPU vector index exceeds the work item capacity");
		}
		columns += group.columns.size();
		if (request.rowgroup.packed_device_payload) {
			scatters += request.rowgroup.packed_device_payload->ranges.size();
		}
	}
	runtime::reserve_batch_expr_storage(workset, columns);
	workset.buffers.pending_device_scatters.reserve(requests.size());
	workset.buffers.device_scatter_copies.reserve(scatters);
	for (const auto& request : requests) {
		state.append(request, cfg);
	}
	workset.buffers.chunk_arena->set_minimum_capacity_bytes(options.minimum_upload_bytes);
	const auto built     = Clock::now();
	auto&      metrics   = state.metrics;
	metrics.build_ms     = std::chrono::duration<double, std::milli>(built - begin).count();
	metrics.upload       = runtime::upload_workset(workset, cfg);
	metrics.upload_ms    = std::chrono::duration<double, std::milli>(Clock::now() - built).count();
	state.run            = runtime::run_workset_async(workset, 1, cfg, nullptr, &metrics.launches);
	metrics.async_upload = runtime::use_async_h2d() && workset.transfer.h2d_stream && workset.transfer.h2d_ready_event;
	state.bind(state.i8);
	state.bind(state.i16);
	guard.dismiss();
	return DecodedBatch(state_);
}

DecodedBatch::DecodedBatch(std::shared_ptr<State> state)
    : state_(std::move(state)) {
}

DecodedBatch::~DecodedBatch() noexcept {
	if (state_) {
		// A caller that already joined the consumer event uses release_after_wait().
		// Only an abandoned batch needs a blocking stream cleanup.
		if (state_->run.stream) {
			CUDA_LOG_CALL(cudaStreamSynchronize(state_->run.stream));
		}
		runtime::ExecutionWorksetGuard cleanup(state_->workset);
	}
}

std::span<const DeviceColumn<int8_t>> DecodedBatch::i8() const noexcept {
	return state_->i8;
}

std::span<const DeviceColumn<int16_t>> DecodedBatch::i16() const noexcept {
	return state_->i16;
}

cudaStream_t DecodedBatch::stream() const noexcept {
	return state_->run.stream;
}

const memory::CudaEvent* DecodedBatch::ready_event() const noexcept {
	return state_->run.stop;
}

const DecodeMetrics& DecodedBatch::metrics() const noexcept {
	return state_->metrics;
}

double DecodedBatch::elapsed_ms_after_wait() const {
	const auto& run = state_->run;
	return run.stop ? run.stop->elapsed_since(*run.start) : 0.0;
}

void DecodedBatch::take_timing_events(memory::CudaEvent& start, memory::CudaEvent& stop) {
	auto& run = state_->run;
	if (run.stop) {
		start     = std::move(*run.start);
		stop      = std::move(*run.stop);
		run.start = run.stop = nullptr;
	}
}

void DecodedBatch::release_after_wait() {
	if (state_->run.stream) {
		memory::complete_h2d(state_->run.stream);
	}
	runtime::release_workset(state_->workset, true, true);
	state_.reset();
}

} // namespace fastlanes::gpu
