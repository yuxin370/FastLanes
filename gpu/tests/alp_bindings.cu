// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/tests/alp_bindings.cu
// ────────────────────────────────────────────────────────
#include "alp.hpp"
#include "alp_bindings.cuh"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fastlanes::gpu::codec::alp {

inline uint32_t checked_u32_offset(const size_t value, const char* field) {
	if (value > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
		throw std::overflow_error(std::string(field) + " exceeds uint32_t range");
	}
	return static_cast<uint32_t>(value);
}

template <typename T>
::alp::state<T> configure_alpstate(const T* input_array, const size_t n_values) {
	std::vector<T>  sample_array(n_values);
	::alp::state<T> alpstate;

	::alp::encoder<T>::init(input_array, n_values, sample_array.data(), alpstate);
	if (alpstate.scheme != ::alp::Scheme::ALP) {
		throw std::runtime_error("Expected the ALP encoding for this test input");
	}
	return alpstate;
}

template <typename T>
fastlanes::gpu::codec::host::ALPColumn<T> encode(const T* input_array, const size_t n_values) {
	using INT_T  = typename fastlanes::gpu::codec::utils::same_width_int<T>::type;
	using UINT_T = typename fastlanes::gpu::codec::utils::same_width_uint<T>::type;

	const size_t    n_vecs   = fastlanes::gpu::codec::utils::get_n_vecs_from_size(n_values);
	::alp::state<T> alpstate = configure_alpstate(input_array, n_values);

	// Intermediate arrays
	std::vector<UINT_T>   packed_array_tmp(fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);
	std::vector<T>        exceptions_tmp(fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);
	std::vector<uint16_t> positions_tmp(fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);

	auto v_packed_array = std::vector<UINT_T>();
	auto v_exceptions   = std::vector<T>();
	auto v_positions    = std::vector<uint16_t>();

	// Final arrays
	auto bit_widths         = std::make_unique<vbw_t[]>(n_vecs);
	auto vector_offsets     = std::make_unique<uint32_t[]>(n_vecs);
	auto bases              = std::make_unique<UINT_T[]>(n_vecs);
	auto factor_indices     = std::make_unique<uint8_t[]>(n_vecs);
	auto fraction_indices   = std::make_unique<uint8_t[]>(n_vecs);
	auto exceptions_offsets = std::make_unique<uint32_t[]>(n_vecs);
	auto counts             = std::make_unique<uint16_t[]>(n_vecs);

	std::vector<INT_T> encoded_array(fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);
	size_t             exceptions_offset = 0;
	size_t             vector_offset     = 0;

	for (size_t vi {0}; vi < n_vecs; vi++) {
		::alp::encoder<T>::encode(
		    input_array, exceptions_tmp.data(), positions_tmp.data(), encoded_array.data(), alpstate, nullptr);
		::alp::encoder<T>::analyze_ffor(encoded_array.data(), bit_widths[vi], reinterpret_cast<INT_T*>(&bases[vi]));

		counts[vi] = alpstate.n_exceptions;
		fastlanes::generated::ffor::fallback::scalar::ffor(
		    reinterpret_cast<UINT_T*>(encoded_array.data()), packed_array_tmp.data(), bit_widths[vi], &bases[vi]);

		input_array += fastlanes::gpu::codec::consts::VALUES_PER_VECTOR;
		size_t compressed_values_size = fastlanes::gpu::codec::utils::get_compressed_vector_size<T>(bit_widths[vi]);

		v_exceptions.insert(v_exceptions.end(), exceptions_tmp.data(), exceptions_tmp.data() + counts[vi]);
		v_positions.insert(v_positions.end(), positions_tmp.data(), positions_tmp.data() + counts[vi]);

		v_packed_array.insert(
		    v_packed_array.end(), packed_array_tmp.data(), packed_array_tmp.data() + compressed_values_size);

		factor_indices[vi]     = alpstate.fac;
		fraction_indices[vi]   = alpstate.exp;
		exceptions_offsets[vi] = checked_u32_offset(exceptions_offset, "ALP exception offset");
		exceptions_offset += counts[vi];
		vector_offsets[vi] = checked_u32_offset(vector_offset, "ALP vector offset");
		vector_offset += compressed_values_size;
	}

	auto packed_array = std::make_unique<UINT_T[]>(v_packed_array.size());
	auto exceptions   = std::make_unique<T[]>(v_exceptions.size());
	auto positions    = std::make_unique<uint16_t[]>(v_positions.size());

	std::copy(v_packed_array.begin(), v_packed_array.end(), packed_array.get());
	std::copy(v_exceptions.begin(), v_exceptions.end(), exceptions.get());
	std::copy(v_positions.begin(), v_positions.end(), positions.get());

	return fastlanes::gpu::codec::host::ALPColumn<T> {
	    fastlanes::gpu::codec::host::FFORColumn<UINT_T> {
	        fastlanes::gpu::codec::host::BPColumn<UINT_T> {
	            n_values,
	            v_packed_array.size(),
	            packed_array.release(),
	            bit_widths.release(),
	            vector_offsets.release(),
	        },
	        bases.release(),
	    },
	    factor_indices.release(),
	    fraction_indices.release(),
	    v_exceptions.size(),
	    exceptions_offsets.release(),
	    exceptions.release(),
	    positions.release(),
	    counts.release(),
	    0,
	    0, // Compression statistics are unused during decode.
	};
}

template fastlanes::gpu::codec::host::ALPColumn<float> encode(const float* input_array, const size_t n_values);

} // namespace fastlanes::gpu::codec::alp
