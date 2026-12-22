#ifndef FASTLENS_JPEG_DCT_PARALLEL_HPP
#define FASTLENS_JPEG_DCT_PARALLEL_HPP

#include <algorithm>
#include <cstddef>
#include <future>
#include <vector>

namespace fastlens::jpeg::detail {

template <typename Function>
void parallel_ranges(size_t count, size_t requested_threads, Function&& run) {
	const auto threads = std::min(requested_threads, count);
	if (threads <= 1) {
		run(0, count);
		return;
	}
	std::vector<std::future<void>> futures;
	futures.reserve(threads - 1);
	for (size_t worker = 1; worker < threads; ++worker) {
		futures.push_back(
		    std::async(std::launch::async, run, count * worker / threads, count * (worker + 1) / threads));
	}
	run(0, count / threads);
	for (auto& future : futures) {
		future.get();
	}
}

} // namespace fastlens::jpeg::detail

#endif
