// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/engine/pipeline/pipeline.cuh
// ────────────────────────────────────────────────────────
#ifndef ENGINE_RUNTIME_PIPELINE_CUH
#define ENGINE_RUNTIME_PIPELINE_CUH

#include "core/expression.cuh"
#include "engine/pipeline/rowgroup_prefetch_queue.cuh"
#include "engine/table/runner.cuh"
#include "engine/unpack_dispatch.cuh"
#include <chrono>
#include <flatbuffers/base.h>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace fastlanes::gpu::runtime {

namespace detail {

template <typename RowgroupPredicate>
inline std::vector<size_t> select_rowgroups_for_prefetch(const TableExecutionRequest&  request,
                                                         const PreparedTableResources& resources,
                                                         RowgroupPredicate&            should_process) {
	std::vector<size_t> rowgroups;
	const auto          append_if_selected = [&](const size_t rowgroup_index) {
        if (should_process(rowgroup_index)) {
            rowgroups.push_back(rowgroup_index);
        }
	};

	if (!request.rowgroup_schedule.empty()) {
		rowgroups.reserve(request.rowgroup_schedule.size());
		for (const size_t rowgroup_index : request.rowgroup_schedule) {
			append_if_selected(rowgroup_index);
		}
		return rowgroups;
	}

	rowgroups.reserve(resources.end > resources.start ? resources.end - resources.start : 0);
	for (size_t rowgroup_index = resources.start; rowgroup_index < resources.end; ++rowgroup_index) {
		append_if_selected(rowgroup_index);
	}
	return rowgroups;
}

template <typename ForEach>
inline void for_each_requested_rowgroup(const TableExecutionRequest&  request,
                                        const PreparedTableResources& resources,
                                        ForEach&&                     for_each) {
	if (!request.rowgroup_schedule.empty()) {
		for (const size_t rowgroup_index : request.rowgroup_schedule) {
			for_each(rowgroup_index);
		}
		return;
	}

	for (size_t rowgroup_index = resources.start; rowgroup_index < resources.end; ++rowgroup_index) {
		for_each(rowgroup_index);
	}
}

} // namespace detail

template <typename Observer>
inline PreparedTableResources prepare_table_resources(const std::filesystem::path& fls_path,
                                                      const TableExecutionRequest& request,
                                                      Observer&                    observer) {
	if (request.materialize_results && !request.config.execution.write_out) {
		throw std::invalid_argument("table materialization requires execution.write_out=true");
	}

	detail::validate_table_request(request);
	runtime::validate_unpack_config(request.config.execution);

	PreparedTableResources resources {};
	const auto             reader_open_start = std::chrono::steady_clock::now();
	resources.shared_rdr = std::make_shared<fastlanes::gpu::format::FlsReader>(fls_path, request.load_column_names);
	fastlanes::gpu::format::FlsReader& rdr = *resources.shared_rdr;
	resources.n_rowgroups                  = rdr.rowgroup_count();
	const auto reader_open_end             = std::chrono::steady_clock::now();
	observer.on_reader_open(std::chrono::duration<double, std::milli>(reader_open_end - reader_open_start).count());
	detail::check_rowgroup_index(resources.n_rowgroups, request.rowgroup);
	detail::check_rowgroup_schedule(resources.n_rowgroups, request.rowgroup_schedule);

	resources.start = 0;
	resources.end   = resources.n_rowgroups;
	if (request.rowgroup.has_value()) {
		resources.start = *request.rowgroup;
		resources.end   = resources.start + 1;
	}

	constexpr bool collect_logical_bytes = !std::is_same_v<std::decay_t<Observer>, NoopTableExecutionObserver>;
	if constexpr (collect_logical_bytes) {
		const auto descriptor_load_start = std::chrono::steady_clock::now();
		resources.table_descriptor       = rdr.table_descriptor();
		const auto descriptor_load_end   = std::chrono::steady_clock::now();
		observer.on_descriptor_load(
		    std::chrono::duration<double, std::milli>(descriptor_load_end - descriptor_load_start).count());
	}

	resources.whole_table             = detail::use_whole_table_pipeline(request);
	resources.use_rowgroup_prefetch   = resources.whole_table && request.config.enable_rowgroup_prefetch;
	resources.max_rowgroups_per_chunk = (request.config.streaming_target_rowgroups > 0)
	                                        ? request.config.streaming_target_rowgroups
	                                        : (resources.n_rowgroups > 0 ? resources.n_rowgroups : 1U);
	const size_t requested_rowgroups =
	    !request.rowgroup_schedule.empty() ? request.rowgroup_schedule.size() : resources.end - resources.start;
	resources.prefetch_workers = detail::choose_prefetch_workers(
	    request.config.prefetch_workers, requested_rowgroups, resources.max_rowgroups_per_chunk);
	resources.compute_inflight_chunks =
	    resources.whole_table
	        ? detail::choose_compute_inflight_chunks(request.config, resources.max_rowgroups_per_chunk)
	        : 1U;
	resources.rowgroup_prefetch_depth = resources.whole_table
	                                        ? detail::choose_rowgroup_prefetch_depth(request.config,
	                                                                                 resources.max_rowgroups_per_chunk,
	                                                                                 resources.compute_inflight_chunks)
	                                        : std::max<size_t>(1, request.config.prefetch_depth);
	observer.on_compute_inflight_chunks(resources.compute_inflight_chunks);
	observer.on_rowgroup_prefetch_depth(resources.rowgroup_prefetch_depth);

	if (resources.whole_table) {
		const size_t active_io_workers    = resources.prefetch_workers;
		const size_t prefetch_depth_slots = resources.rowgroup_prefetch_depth;
		const auto   saturated_add        = [](const size_t lhs, const size_t rhs) {
            return lhs > std::numeric_limits<size_t>::max() - rhs ? std::numeric_limits<size_t>::max() : lhs + rhs;
		};
		const auto saturated_mul = [](const size_t lhs, const size_t rhs) {
			return lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs ? std::numeric_limits<size_t>::max()
			                                                                  : lhs * rhs;
		};
		const size_t compute_slots =
		    saturated_mul(resources.compute_inflight_chunks + 1U, resources.max_rowgroups_per_chunk);
		const size_t prefetch_slots    = saturated_add(prefetch_depth_slots, saturated_add(active_io_workers, 2U));
		const size_t pooled_slots      = saturated_add(compute_slots, prefetch_slots);
		const auto   pool_create_start = std::chrono::steady_clock::now();
		resources.pinned_rowgroup_pool = PinnedRowgroupBufferPool::create(pooled_slots);
		const auto pool_create_end     = std::chrono::steady_clock::now();
		observer.on_pinned_pool_create(
		    std::chrono::duration<double, std::milli>(pool_create_end - pool_create_start).count());
		const size_t total_rowgroups = requested_rowgroups;
		const size_t warm_slots      = resources.use_rowgroup_prefetch
		                                   ? detail::choose_pinned_prewarm_slots(pooled_slots,
                                                                            total_rowgroups,
                                                                            resources.max_rowgroups_per_chunk,
                                                                            resources.compute_inflight_chunks,
                                                                            prefetch_depth_slots,
                                                                            active_io_workers)
		                                   : detail::choose_direct_pinned_prewarm_slots(
                                            pooled_slots, total_rowgroups, resources.max_rowgroups_per_chunk);
		if (resources.use_rowgroup_prefetch || warm_slots != 0) {
			const auto max_storage_scan_start = std::chrono::steady_clock::now();
			resources.max_storage_bytes       = !request.rowgroup_schedule.empty()
			                                        ? detail::max_rowgroup_storage_bytes(rdr, request.rowgroup_schedule)
			                                        : detail::max_rowgroup_storage_bytes(rdr, resources.start, resources.end);
			const auto max_storage_scan_end   = std::chrono::steady_clock::now();
			observer.on_max_storage_scan(
			    std::chrono::duration<double, std::milli>(max_storage_scan_end - max_storage_scan_start).count());
			if (resources.use_rowgroup_prefetch) {
				if (request.config.max_prefetch_storage_bytes != 0) {
					resources.fused_prefetch_storage_budget = request.config.max_prefetch_storage_bytes;
				} else if (resources.max_storage_bytes != 0) {
					const size_t depth = resources.rowgroup_prefetch_depth;
					resources.fused_prefetch_storage_budget =
					    resources.max_storage_bytes > std::numeric_limits<size_t>::max() / depth
					        ? std::numeric_limits<size_t>::max()
					        : resources.max_storage_bytes * depth;
				}
			}
			const auto   prewarm_start  = std::chrono::steady_clock::now();
			const size_t prewarm_owners = resources.use_rowgroup_prefetch ? resources.prefetch_workers : 0U;
			resources.pinned_rowgroup_pool->prewarm(resources.max_storage_bytes, warm_slots, prewarm_owners);
			const auto prewarm_end = std::chrono::steady_clock::now();
			observer.on_pinned_pool_prewarm(
			    std::chrono::duration<double, std::milli>(prewarm_end - prewarm_start).count());
		}
	}

	return resources;
}

template <typename RowgroupPredicate, typename RowgroupCallback, typename Observer>
inline TableData execute_prepared_table_pipeline(PreparedTableResources&                      resources,
                                                 const TableExecutionRequest&                 request,
                                                 RowgroupPredicate&&                          should_process,
                                                 RowgroupCallback&&                           on_rowgroup,
                                                 Observer&                                    observer,
                                                 const std::chrono::steady_clock::time_point& setup_start) {
	if (request.materialize_results && !request.config.execution.write_out) {
		throw std::invalid_argument("table materialization requires execution.write_out=true");
	}

	detail::validate_table_request(request);
	runtime::validate_unpack_config(request.config.execution);
	detail::check_rowgroup_index(resources.n_rowgroups, request.rowgroup);
	detail::check_rowgroup_schedule(resources.n_rowgroups, request.rowgroup_schedule);

	fastlanes::gpu::format::FlsReader& rdr = *resources.shared_rdr;
	constexpr bool collect_logical_bytes   = !std::is_same_v<std::decay_t<Observer>, NoopTableExecutionObserver>;
	if constexpr (collect_logical_bytes) {
		if (resources.table_descriptor == nullptr) {
			resources.table_descriptor = rdr.table_descriptor();
		}
	}

	std::unique_ptr<RowgroupPrefetchQueue> prefetch_queue;
	std::vector<size_t>                    prefetched_rowgroups;
	if (resources.use_rowgroup_prefetch) {
		prefetched_rowgroups = detail::select_rowgroups_for_prefetch(request, resources, should_process);
	}
	if (resources.use_rowgroup_prefetch && !prefetched_rowgroups.empty()) {
		const auto prefetch_queue_start = std::chrono::steady_clock::now();
		prefetch_queue                  = std::make_unique<RowgroupPrefetchQueue>(resources.shared_rdr,
                                                                 prefetched_rowgroups,
                                                                 resources.rowgroup_prefetch_depth,
                                                                 resources.prefetch_workers,
                                                                 resources.pinned_rowgroup_pool,
                                                                 resources.fused_prefetch_storage_budget);
		const auto prefetch_queue_end   = std::chrono::steady_clock::now();
		observer.on_prefetch_queue_start(
		    std::chrono::duration<double, std::milli>(prefetch_queue_end - prefetch_queue_start).count());
	}
	const auto setup_end = std::chrono::steady_clock::now();
	observer.on_pipeline_setup_total(std::chrono::duration<double, std::milli>(setup_end - setup_start).count());

	const auto from_prefetch = [&]() {
		return prefetch_queue != nullptr;
	};
	const auto fetch_rowgroup = [&](const size_t rowgroup_index) -> RowgroupReadResult {
		if (prefetch_queue) {
			auto result = prefetch_queue->pop();
			if (result.rowgroup_index != rowgroup_index) {
				free_rowgroup(result.rowgroup);
				throw std::runtime_error("rowgroup prefetch queue returned an unexpected rowgroup");
			}
			return result;
		}
		return detail::read_rowgroup(rdr, rowgroup_index, resources.pinned_rowgroup_pool);
	};
	const auto build_pending = [&](const size_t       rowgroup_index,
	                               RowgroupReadResult read_result,
	                               const size_t       logical_bytes) -> detail::PendingRowgroup {
		detail::PendingRowgroup pending {};
		pending.rowgroup_index = rowgroup_index;
		pending.logical_bytes  = logical_bytes;
		pending.rowgroup       = std::move(read_result.rowgroup);
		if (request.direct_append_no_materialize && !request.materialize_results &&
		    runtime::can_direct_append_rowgroup(pending.rowgroup)) {
			pending.active_columns = runtime::count_active_columns(pending.rowgroup);
			pending.direct_append  = true;
			observer.on_assemble_expr(0.0);
			return pending;
		}

		const auto assemble_start = std::chrono::steady_clock::now();
		auto       expressions    = fastlanes::gpu::expression::assemble(pending.rowgroup);
		const auto assemble_end   = std::chrono::steady_clock::now();
		observer.on_assemble_expr(std::chrono::duration<double, std::milli>(assemble_end - assemble_start).count());

		pending.active_columns = detail::count_active_columns(expressions);
		pending.expressions    = std::move(expressions);
		return pending;
	};

	TableData  out {};
	bool       did_warmup        = !request.warmup_first_run;
	const auto logical_bytes_for = [&](const size_t rowgroup_index) -> size_t {
		if constexpr (!collect_logical_bytes) {
			(void)rowgroup_index;
			return 0;
		}

		const auto* rg_desc = resources.table_descriptor->m_rowgroup_descriptors()->Get(
		    static_cast<flatbuffers::uoffset_t>(rowgroup_index));
		return detail::rowgroup_logical_bytes(rg_desc);
	};

	if (!resources.whole_table) {
		for (size_t rowgroup_index = resources.start; rowgroup_index < resources.end; ++rowgroup_index) {
			if (!should_process(rowgroup_index)) {
				continue;
			}

			auto read_result = fetch_rowgroup(rowgroup_index);
			observer.on_rowgroup_read(read_result, from_prefetch());
			auto pending = build_pending(rowgroup_index, std::move(read_result), logical_bytes_for(rowgroup_index));

			detail::TableChunkState chunk {};
			detail::add_rowgroup_to_chunk(chunk, std::move(pending), out, request, observer);
			detail::run_chunk_sync(chunk, request, on_rowgroup, observer, did_warmup);
		}

		if (prefetch_queue) {
			observer.on_prefetch_wait(prefetch_queue->wait_ms());
		}
		return out;
	}

	StreamingChunkRing<detail::TableChunkState> pipeline {resources.compute_inflight_chunks};

	const auto submit_chunk = [&](detail::TableChunkState& chunk) {
		if (chunk.rowgroups.empty()) {
			return false;
		}

		detail::prepare_chunk_workset(chunk, request, observer);
		const bool warmup           = request.warmup_first_run && !did_warmup;
		const auto run_submit_start = std::chrono::steady_clock::now();
		chunk.run                   = runtime::run_workset_async(
            chunk.workset, request.samples, request.config.execution, &chunk.launch_grid, &chunk.launches, warmup);
		const auto run_submit_end = std::chrono::steady_clock::now();
		observer.on_run_submit(std::chrono::duration<double, std::milli>(run_submit_end - run_submit_start).count(),
		                       chunk.run.timing_event_create_ms,
		                       chunk.run.warmup_wall_ms);
		chunk.submitted = true;
		did_warmup      = did_warmup || warmup;

		if (request.materialize_results) {
			chunk.pending_materialize = runtime::kick_pinned_d2h_materialize(chunk.workset,
			                                                                 /*clear_workset_state=*/false);
		}
		return true;
	};

	const auto consume_chunk = [&](detail::TableChunkState& chunk) {
		detail::consume_completed_chunk(chunk, request, on_rowgroup, observer, /*preserve_resources=*/true);
	};

	const auto drain_ready_chunks = [&]() {
		pipeline.drain_ready(
		    [](const detail::TableChunkState& chunk) {
			    return !chunk.submitted || chunk.rowgroups.empty() || runtime::workset_run_is_ready(chunk.run);
		    },
		    consume_chunk);
	};

	const auto read_and_stage_rowgroup = [&](const size_t rowgroup_index) {
		drain_ready_chunks();

		auto read_result = fetch_rowgroup(rowgroup_index);
		observer.on_rowgroup_read(read_result, from_prefetch());

		auto  pending = build_pending(rowgroup_index, std::move(read_result), logical_bytes_for(rowgroup_index));
		auto& chunk   = pipeline.build_chunk();
		detail::add_rowgroup_to_chunk(chunk, std::move(pending), out, request, observer);

		const bool reach_items     = chunk.work_items >= request.config.streaming_target_work_items;
		const bool reach_rowgroups = (request.config.streaming_target_rowgroups > 0) &&
		                             (chunk.rowgroups.size() >= request.config.streaming_target_rowgroups);
		if (reach_items || reach_rowgroups) {
			drain_ready_chunks();
			pipeline.submit_build_and_rotate(submit_chunk, consume_chunk);
			drain_ready_chunks();
		}
	};

	if (resources.use_rowgroup_prefetch) {
		for (const size_t rowgroup_index : prefetched_rowgroups) {
			read_and_stage_rowgroup(rowgroup_index);
		}
	} else {
		detail::for_each_requested_rowgroup(request, resources, [&](const size_t rowgroup_index) {
			if (should_process(rowgroup_index)) {
				read_and_stage_rowgroup(rowgroup_index);
			}
		});
	}

	pipeline.flush(submit_chunk, consume_chunk);
	pipeline.for_each_chunk([&](detail::TableChunkState& chunk) {
		const auto release_start           = std::chrono::steady_clock::now();
		double     timing_event_destroy_ms = 0.0;
		runtime::release_workset(chunk.workset, false, false, &timing_event_destroy_ms);
		const auto release_end = std::chrono::steady_clock::now();
		observer.on_release_workset(std::chrono::duration<double, std::milli>(release_end - release_start).count(),
		                            timing_event_destroy_ms);
	});
	if (prefetch_queue) {
		observer.on_prefetch_wait(prefetch_queue->wait_ms());
	}
	return out;
}

template <typename RowgroupPredicate, typename RowgroupCallback, typename Observer>
inline TableData execute_table_pipeline(const std::filesystem::path& fls_path,
                                        const TableExecutionRequest& request,
                                        RowgroupPredicate&&          should_process,
                                        RowgroupCallback&&           on_rowgroup,
                                        Observer&                    observer) {
	const auto setup_start = std::chrono::steady_clock::now();
	auto       resources   = prepare_table_resources(fls_path, request, observer);
	return execute_prepared_table_pipeline(resources,
	                                       request,
	                                       std::forward<RowgroupPredicate>(should_process),
	                                       std::forward<RowgroupCallback>(on_rowgroup),
	                                       observer,
	                                       setup_start);
}

} // namespace fastlanes::gpu::runtime

#endif // ENGINE_RUNTIME_PIPELINE_CUH
