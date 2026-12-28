// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/include/fls/gpu/codecs/encodings/dict_slpatch.cuh
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_COMPRESSION_COLUMNS_DICT_SLPATCH_CUH
#define FLS_GPU_COMPRESSION_COLUMNS_DICT_SLPATCH_CUH

#include "fls/gpu/codecs/encodings/dict_ffor.cuh"
#include "fls/gpu/codecs/encodings/slpatch.cuh"

namespace fastlanes::gpu::codec {
namespace device {

template <typename T, typename IndexT = typename fastlanes::gpu::codec::utils::same_width_uint<T>::type>
struct DICTSLPATCHColumn {
	using KEY_T   = typename fastlanes::gpu::codec::utils::same_width_uint<T>::type;
	using INDEX_T = IndexT;
	using UINT_T  = KEY_T;
	size_t                n_values;
	SLPATCHColumn<IndexT> index;     // index stream (FFOR+SLPATCH)
	KEY_T*                keys;      // dictionary keys (shared by all vectors)
	size_t                key_count; // number of keys in dictionary
};

} // namespace device

namespace host {

template <typename T, typename IndexT = typename fastlanes::gpu::codec::utils::same_width_uint<T>::type>
struct DICTSLPATCHColumn {
	using KEY_T         = typename fastlanes::gpu::codec::utils::same_width_uint<T>::type;
	using INDEX_T       = IndexT;
	using UINT_T        = KEY_T;
	using DeviceColumnT = typename device::DICTSLPATCHColumn<T, IndexT>;

	SLPATCHColumn<IndexT> index;     // index stream (FFOR+SLPATCH)
	HostArray<KEY_T>      keys;      // host dictionary keys
	size_t                key_count; // number of keys

	size_t get_n_values() const {
		return index.get_n_values();
	}
	size_t get_n_vecs() const {
		return index.get_n_vecs();
	}

	device::DICTSLPATCHColumn<T, IndexT> copy_to_device() const {
		return device::DICTSLPATCHColumn<T, IndexT> {
		    get_n_values(), index.copy_to_device(), GPUArray<KEY_T>(key_count, keys).release(), key_count};
	}

	void copy_to_device(fastlanes::gpu::memory::DeviceArena& arena, device::DICTSLPATCHColumn<T, IndexT>& out) const {
		using UINT_IDX               = typename fastlanes::gpu::codec::utils::same_width_uint<IndexT>::type;
		const size_t bp_buffer_elems = fastlanes::gpu::codec::utils::get_n_lanes<IndexT>() * 4;
		const size_t buf             = fastlanes::gpu::codec::consts::MAX_UNPACK_N_VECS;
		const size_t sl_nvecs        = index.n_vecs;
		auto         i_packed =
		    arena.template add<UINT_IDX>(index.ffor.bp.n_packed_values, index.ffor.bp.packed_array, bp_buffer_elems);
		auto i_bw              = arena.template add<vbw_t>(index.ffor.bp.get_n_vecs(), index.ffor.bp.bit_widths);
		auto i_bp_off          = arena.template add<uint32_t>(index.ffor.bp.get_n_vecs(), index.ffor.bp.vector_offsets);
		auto i_bases           = arena.template add<UINT_IDX>(index.ffor.bp.get_n_vecs(), index.ffor.bases);
		auto i_exc_off         = arena.template add<uint32_t>(sl_nvecs, index.exceptions_offsets);
		auto i_exc             = arena.template add<IndexT>(index.n_exceptions, index.exceptions, buf);
		auto i_pos             = arena.template add<uint16_t>(index.n_exceptions, index.positions, buf);
		auto i_cnt             = arena.template add<uint16_t>(sl_nvecs, index.counts);
		auto i_keys            = arena.template add<KEY_T>(key_count, keys);
		out.n_values           = get_n_values();
		out.key_count          = key_count;
		out.index.n_values     = index.n_values;
		out.index.n_vecs       = sl_nvecs;
		out.index.n_exceptions = index.n_exceptions;
		out.index.ffor.n_values    = index.ffor.get_n_values();
		out.index.ffor.bp.n_values = index.ffor.bp.n_values;
		out.index.ffor.bp.n_vecs   = index.ffor.bp.get_n_vecs();
		arena.resolve_to(reinterpret_cast<void**>(&out.index.ffor.bp.packed_array), i_packed);
		arena.resolve_to(reinterpret_cast<void**>(&out.index.ffor.bp.bit_widths), i_bw);
		arena.resolve_to(reinterpret_cast<void**>(&out.index.ffor.bp.vector_offsets), i_bp_off);
		arena.resolve_to(reinterpret_cast<void**>(&out.index.ffor.bases), i_bases);
		arena.resolve_to(reinterpret_cast<void**>(&out.index.exceptions_offsets), i_exc_off);
		arena.resolve_to(reinterpret_cast<void**>(&out.index.exceptions), i_exc);
		arena.resolve_to(reinterpret_cast<void**>(&out.index.positions), i_pos);
		arena.resolve_to(reinterpret_cast<void**>(&out.index.counts), i_cnt);
		arena.resolve_to(reinterpret_cast<void**>(&out.keys), i_keys);
	}
};

template <typename T, typename IndexT>
void free_column(DICTSLPATCHColumn<T, IndexT>& column) {
	fastlanes::gpu::codec::host::free_column(column.index);
	column.keys.reset();
}

template <typename T, typename IndexT>
void free_column(device::DICTSLPATCHColumn<T, IndexT> column) {
	fastlanes::gpu::codec::host::free_column(column.index);
	free_device_pointer(column.keys);
}

template <typename IndexT, typename SourceT>
fastlanes::gpu::codec::host::SLPATCHColumn<IndexT>
make_index_slpatch_from_slpatch(const fastlanes::gpu::codec::host::SLPATCHColumn<SourceT>& col) {
	static_assert(std::is_unsigned_v<IndexT>, "dictionary indexes must be unsigned");
	static_assert(sizeof(IndexT) == sizeof(SourceT), "dictionary index conversion must preserve width");
	using SourceUInt = typename fastlanes::gpu::codec::utils::same_width_uint<SourceT>::type;
	static_assert(std::is_same_v<IndexT, SourceUInt>, "dictionary index storage types must match");

	auto  index_ffor = make_index_ffor_from_ffor<IndexT>(col.ffor);
	auto* offsets    = fastlanes::gpu::codec::utils::copy_array(col.exceptions_offsets.get(), col.n_vecs);
	auto* pos        = fastlanes::gpu::codec::utils::copy_array(col.positions.get(), col.n_exceptions);
	auto* cnt        = fastlanes::gpu::codec::utils::copy_array(col.counts.get(), col.n_vecs);
	auto* exc        = new IndexT[col.n_exceptions];
	for (size_t i = 0; i < col.n_exceptions; ++i) {
		exc[i] = static_cast<IndexT>(col.exceptions[i]);
	}

	return fastlanes::gpu::codec::host::SLPATCHColumn<IndexT> {
	    col.n_values, col.n_vecs, std::move(index_ffor), col.n_exceptions, offsets, exc, pos, cnt};
}

} // namespace host
} // namespace fastlanes::gpu::codec

#endif // FLS_GPU_COMPRESSION_COLUMNS_DICT_SLPATCH_CUH
