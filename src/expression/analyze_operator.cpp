// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/expression/analyze_operator.cpp
// ────────────────────────────────────────────────────────
// Signed-type instantiations + Histogram class instantiations.
// Unsigned-type instantiations are in analyze_operator_unsigned.cpp.
// ────────────────────────────────────────────────────────
#include "fls/expression/analyze_operator.hpp"
#include "analyze_operator_impl.hpp" // NOLINT(misc-include-cleaner) — template definitions needed for explicit instantiations below
#include "fls/cfg/cfg.hpp"
#include "fls/common/alias.hpp"
#include "fls/expression/data_type.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace fastlanes {

template <typename PT>
void AnalyzeHistogram<PT>::Cal(PT* data) {
	val_vec.clear();
	rep_vec.clear();

	if constexpr (sizeof(PT) <= 2) {
		// The common byte and narrow 16-bit ranges fit a counting histogram.
		constexpr size_t bins  = sizeof(PT) == 1 ? 256 : CFG::VEC_SZ;
		int              first = std::numeric_limits<PT>::lowest();
		int              last  = std::numeric_limits<PT>::max();
		if constexpr (sizeof(PT) == 2) {
			first = last = data[0];
			for (size_t i = 1; i < CFG::VEC_SZ; ++i) {
				first = std::min<int>(first, data[i]);
				last  = std::max<int>(last, data[i]);
			}
		}
		if (static_cast<size_t>(last - first) < bins) {
			// Stripe counters to avoid a dependency chain on long runs of zeroes.
			std::array<std::array<uint16_t, bins>, 4> counts {};
			for (size_t i = 0; i < CFG::VEC_SZ; ++i) {
				++counts[i % counts.size()][static_cast<size_t>(data[i] - first)];
			}
			for (size_t i = 0; i <= static_cast<size_t>(last - first); ++i) {
				const auto count = counts[0][i] + counts[1][i] + counts[2][i] + counts[3][i];
				if (count != 0) {
					val_vec.push_back(static_cast<PT>(static_cast<int>(i) + first));
					rep_vec.push_back(static_cast<uint16_t>(count));
				}
			}
			return;
		}
	}

	/* Sort. */
	std::sort(data, data + CFG::VEC_SZ);

	/* Push the first one. */
	val_vec.push_back(data[0]);
	rep_vec.push_back(1);

	/* Make the histogram. */
	for (n_t i = 1; i < CFG::VEC_SZ; ++i) {
		/* Same value. Increase the rep*/
		if (data[i] == data[i - 1]) {
			rep_vec.back() += 1;
		}
		/* New seq. add it to vec. Set the rep to one. */
		else {
			val_vec.push_back(data[i]);
			rep_vec.push_back(1);
		}
	}
}

template <typename PT>
void AnalyzeHistogram<PT>::Reset() {
	val_vec.clear();
	rep_vec.clear();
} //

template class AnalyzeHistogram<u08_pt>;
template class AnalyzeHistogram<u16_pt>;
template class AnalyzeHistogram<u32_pt>;
template class AnalyzeHistogram<u64_pt>;
template class AnalyzeHistogram<i08_pt>;
template class AnalyzeHistogram<i16_pt>;
template class AnalyzeHistogram<i32_pt>;
template class AnalyzeHistogram<i64_pt>;

template struct enc_analyze_opr<i64_pt, false>;
template struct enc_analyze_opr<i32_pt, false>;
template struct enc_analyze_opr<i16_pt, false>;
template struct enc_analyze_opr<i08_pt, false>;
template struct enc_analyze_opr<i64_pt, true>;
template struct enc_analyze_opr<i32_pt, true>;
template struct enc_analyze_opr<i16_pt, true>;
template struct enc_analyze_opr<i08_pt, true>;

} // namespace fastlanes
