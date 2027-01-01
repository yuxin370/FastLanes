// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/parallel_rowgroups.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_PARALLEL_ROWGROUPS_HPP
#define FLS_PARALLEL_ROWGROUPS_HPP

#include "fls/common/alias.hpp"
#include "fls/std/vector.hpp"
#include <algorithm>
#include <future>

namespace fastlanes::detail {

// Each lane owns disjoint rowgroups. The caller runs lane zero. Async futures
// join on destruction even when launching a lane or processing a group throws.
template <typename Function>
void parallel_rowgroups(n_t count, n_t worker_count, Function&& process) {
	const auto workers = std::min(count, worker_count);
	const auto run     = [&](n_t lane) {
        for (n_t i = lane; i < count; i += workers) {
            process(i);
        }
	};
	vector<std::future<void>> lanes;
	for (n_t lane = 1; lane < workers; ++lane) {
		lanes.emplace_back(std::async(std::launch::async, run, lane));
	}
	run(0);
	for (auto& lane : lanes) {
		lane.get();
	}
}

} // namespace fastlanes::detail

#endif // FLS_PARALLEL_ROWGROUPS_HPP
