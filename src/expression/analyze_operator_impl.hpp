// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/expression/analyze_operator_impl.hpp
// ────────────────────────────────────────────────────────
// Private implementation header for enc_analyze_opr template definitions.
// Included by analyze_operator.cpp and analyze_operator_unsigned.cpp
// to split instantiations across two TUs for parallel compilation.
// ────────────────────────────────────────────────────────
#ifndef FLS_EXPRESSION_ANALYZE_OPERATOR_IMPL_HPP
#define FLS_EXPRESSION_ANALYZE_OPERATOR_IMPL_HPP

#include "alp/common.hpp"
#include "fls/cfg/cfg.hpp"
#include "fls/common/alias.hpp"
#include "fls/common/assert.hpp"
#include "fls/common/common.hpp"
#include "fls/cor/prm/ffor_prm.hpp"
#include "fls/expression/analyze_operator.hpp"
#include "fls/expression/data_type.hpp"
#include "fls/expression/encoding_operator.hpp"
#include "fls/expression/physical_expression.hpp"
#include "fls/expression/rsum_operator.hpp"
#include "fls/ffor_util.hpp"
#include "fls/primitive/copy/fls_copy.hpp"
#include "fls/std/type_traits.hpp"
#include "fls/std/variant.hpp"
#include "fls/std/vector.hpp"
#include "fls/table/rowgroup.hpp"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <variant>

namespace fastlanes {

static constexpr vec_idx_t LOCAL_EXC_LIMIT_C = 20;

template <typename T>
class Option {
public:
	n_t size() {
		return (1024 * bw / CHAR_BIT) + n_exceptions * sizeof(T) + n_exceptions * sizeof(vec_idx_t);
	} //
public:
	bw_t      bw;           //
	T         base;         //
	vec_idx_t n_exceptions; //
	T         upper;        //
};

template <typename T>
constexpr T pow2(uint8_t bw) {
	static_assert(std::is_unsigned<T>::value, "pow2() only supports unsigned integer types");

	if (bw >= sizeof(T) * 8) {
		return 0; // Avoid undefined behavior
	}

	return static_cast<T>(T(1) << bw); // Ensure correct type before shifting
}

template <typename T>
bool is_exception(Option<T>& option, T val) {
	FLS_ASSERT_CORRECT_BW(option.bw)
	FLS_ASSERT_CORRECT_N(option.n_exceptions)
	FLS_ASSERT_CORRECT_SZ(option.size())

	if (option.bw >= sizeof(make_unsigned_t<T>) * CHAR_BIT) {
		return false;
	}

	// Use unsigned delta to correctly handle base + 2^bw overflow/wraparound.
	make_unsigned_t<T> uval  = *reinterpret_cast<make_unsigned_t<T>*>(&val);
	make_unsigned_t<T> ubase = *reinterpret_cast<make_unsigned_t<T>*>(&option.base);
	return static_cast<make_unsigned_t<T>>(uval - ubase) >= pow2<make_unsigned_t<T>>(option.bw);
}

template <typename T>
bool is_exception(T lower_bound, T upper_bound, T val) {
	if (val <= upper_bound && val >= lower_bound) {
		return false;
	}
	return true;
}

template <typename T>
n_t count_exceptions(const T                 lower_bound,
                     const T                 upper_bound,
                     const vector<T>&        val_vec,
                     const vector<uint16_t>& rep_vec) {

	FLS_ASSERT(!val_vec.empty(), "an empty vec", " ");
	FLS_ASSERT(!rep_vec.empty(), "an empty vec", " ");

	n_t  result {0};
	bool is_exc {false};

	for (n_t i = 0; i < val_vec.size(); ++i) {
		is_exc = is_exception<T>(lower_bound, upper_bound, val_vec[i]);
		if (!is_exc) {
			continue;
		}
		/* It is an exception.
		 * Increase the number of exception by the repetition of this value.
		 */
		result += rep_vec[i];
	}

	return result;
}

template <typename T>
Option<T> find_best_option(const AnalyzeHistogram<T>& histogram) {
	const auto& values = histogram.val_vec;
	const auto& counts = histogram.rep_vec;
	Option<T>   best {64, 0, 0};

	// A valid interval can drop fewer than LOCAL_EXC_LIMIT_C values in total.
	// Enumerate the feasible ends in the original order so ties choose the same base.
	size_t    first_end = values.size() - 1;
	vec_idx_t above     = 0;
	while (above + counts[first_end] < LOCAL_EXC_LIMIT_C) {
		above += counts[first_end--];
	}
	vec_idx_t below = 0;
	for (size_t begin = 0; below < LOCAL_EXC_LIMIT_C; ++begin) {
		auto excluded = static_cast<vec_idx_t>(below + above);
		for (size_t end = first_end; end < values.size(); ++end) {
			if (end != first_end) {
				excluded -= counts[end];
			}
			if (excluded < LOCAL_EXC_LIMIT_C) {
				Option<T> option {count_bits<T>(values[end], values[begin]), values[begin], excluded, values[end]};
				if (option.size() < best.size()) {
					best = option;
				}
			}
		}
		below += counts[begin];
	}
	return best;
}

template <typename PT, bool IS_PATCHED>
enc_analyze_opr<PT, IS_PATCHED>::enc_analyze_opr(const PhysicalExpr& expr,
                                                 const col_pt&       col,
                                                 ColumnDescriptorT&  column_descriptor,
                                                 InterpreterState&   state)
    : null_map_view(col) {

	is_rsum = false;
	visit_enc(overloaded {
	              [&](const sp<enc_scan_opr<PT>>& opr) { data = opr->data; },
	              [&](const sp<enc_rsum_opr<PT>>& opr) {
		              data    = opr->deltas;
		              is_rsum = true;
	              },
	              [&]<typename VALUE_PT>(const sp<enc_dict_map_opr<VALUE_PT, PT>>& opr) { data = opr->index_arr; },
	              [&](std::monostate&) { FLS_UNREACHABLE(); },
	              [&](auto&) { FLS_UNREACHABLE(); },
	          },
	          expr.operators.back());
}

template <typename PT, bool USE_PATCH>
void enc_analyze_opr<PT, USE_PATCH>::Analyze() {
	auto* null_map_arr = null_map_view.NullMap();

	if constexpr (!USE_PATCH) {
		if (is_rsum) {
			auto min = std::numeric_limits<PT>::max();
			auto max = std::numeric_limits<PT>::min();

			for (n_t i {0}; i < CFG::VEC_SZ; ++i) {
				if (data[i] < min) {
					min = data[i];
				}
				if (data[i] > max) {
					max = data[i];
				}
			}
			bw   = count_bits<PT>(max, min);
			base = min;
			return;
		}
		auto min = std::numeric_limits<PT>::max();
		auto max = std::numeric_limits<PT>::min();

		bool all_null = true;

		for (n_t i {0}; i < CFG::VEC_SZ; ++i) {
			if (data[i] < min && !null_map_arr[i]) {
				min      = data[i];
				all_null = false;
			}
			if (data[i] > max && !null_map_arr[i]) {
				max      = data[i];
				all_null = false;
			}
		}

		for (n_t i {0}; i < CFG::VEC_SZ; ++i) {
			if (null_map_arr[i]) {
				data[i] = min;
			}
		}

		if (all_null) {
			bw   = 0;
			base = 0;
		} else {
			bw   = count_bits<PT>(max, min);
			base = min;
		}
	} else {
		copy<PT>(data, copy_of_data);
		histogram.Cal(copy_of_data);
		auto best    = find_best_option(histogram);
		bw           = best.bw;
		base         = best.base;
		n_exceptions = best.n_exceptions;

		/* Add exception positions . */
		uint16_t exc_c {0};

		for (alp::exp_c_t i {0}; i < vec_n_tup(); ++i) {
			if (const auto& val = data[i]; is_exception(best, val) && (is_rsum || !null_map_arr[i])) {
				exception_pos_arr[exc_c] = i;
				exceptions[exc_c]        = data[i];
				exc_c++;
			}
		}

		if (!is_rsum) {
			for (n_t i {0}; i < CFG::VEC_SZ; ++i) {
				if (null_map_arr[i]) {
					data[i] = base;
				}
			}
		}

		n_exceptions = exc_c;
	}
}

template <typename PT, bool IS_PATCHED>
void enc_analyze_opr<PT, IS_PATCHED>::PointTo(n_t vec_idx) {
	null_map_view.PointTo(vec_idx);
}

} // namespace fastlanes

#endif // FLS_EXPRESSION_ANALYZE_OPERATOR_IMPL_HPP
