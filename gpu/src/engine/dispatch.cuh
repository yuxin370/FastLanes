// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/engine/dispatch.cuh
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_ENGINE_DISPATCH_CUH
#define FLS_GPU_ENGINE_DISPATCH_CUH

#include "codecs/consts.cuh"
#include "codecs/device_ops.cuh"
#include "core/expression.cuh"
#include "core/lane_policy.cuh"
#include "cuda/device_utils.cuh"
#include "engine/config.cuh"

namespace fastlanes::gpu::kernels::detail {

template <typename T,
          int  UNPACK_N_VECTORS,
          int  UNPACK_N_VALUES,
          bool WRITE_OUT         = true,
          typename MappingT      = T,
          typename UntransposerT = fastlanes::gpu::codec::device::IdentityUntransposer,
          typename DecompressorT>
__device__ __forceinline__ void run_decompressor(DecompressorT&& iterator, const lane_t lane, T* __restrict out) {
	const auto mapping = VectorToWarpMapping<MappingT, UNPACK_N_VECTORS>();
	T          registers[UNPACK_N_VALUES * UNPACK_N_VECTORS];
	uint32_t   acc = 2166136261u;
	for (si_t i = 0; i < mapping.N_VALUES_IN_LANE; i += UNPACK_N_VALUES) {
		iterator.unpack_next_into(registers);
		if constexpr (WRITE_OUT) {
			write_registers_to_global<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, mapping.N_LANES, UntransposerT>(
			    lane, i, registers, out);
		} else {
#pragma unroll
			for (int k = 0; k < UNPACK_N_VALUES * UNPACK_N_VECTORS; ++k) {
				acc ^= static_cast<uint32_t>(registers[k]);
			}
		}
	}
	if constexpr (!WRITE_OUT) {
		(void)out;
		asm volatile("" : : "r"(acc) : "memory");
	}
}

template <typename T, int UNPACK_N_VECTORS, bool WRITE_OUT = true, typename DecompressorT>
__device__ __forceinline__ void
run_delta_register_decompressor(DecompressorT&& iterator, const lane_t lane, T* __restrict out) {
	using UIntT = typename fastlanes::gpu::codec::utils::same_width_uint<T>::type;
	constexpr int N_VALUES = fastlanes::gpu::codec::utils::get_values_per_lane<T>();
	constexpr int N_LANES  = fastlanes::gpu::codec::utils::get_n_lanes<T>();
	UIntT        registers[N_VALUES * UNPACK_N_VECTORS];

	iterator.decode_lane_into(registers);
	if constexpr (WRITE_OUT) {
		write_registers_to_global<T,
		                          UNPACK_N_VECTORS,
		                          N_VALUES,
		                          N_LANES,
		                          fastlanes::gpu::codec::device::FastLanes1024InputUntransposer>(lane, 0, registers, out);
	} else {
		uint32_t acc = 2166136261u;
#pragma unroll
		for (int index = 0; index < N_VALUES * UNPACK_N_VECTORS; ++index) {
			acc ^= static_cast<uint32_t>(registers[index]);
		}
		(void)out;
		asm volatile("" : : "r"(acc) : "memory");
	}
}

template <typename T,
          int                           UNPACK_N_VECTORS,
          int                           UNPACK_N_VALUES,
          bool                          WRITE_OUT     = true,
	          fastlanes::gpu::execution::DeltaDecoder DELTA_DECODER = fastlanes::gpu::execution::DeltaDecoder::Register>
__device__ __forceinline__ void execute_plan(const fastlanes::gpu::execution::DeviceExpression<T>& expr,
                                             const vi_t                                  vector_index,
                                             const lane_t                                lane,
                                             T* __restrict out) {
	switch (expr.plan) {
	case fastlanes::gpu::execution::PlanKind::UNCOMPRESSED: {
		using UnpackerT = fastlanes::gpu::codec::device::
		    BitUnpackerStatefulBranchless<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, fastlanes::gpu::codec::device::BPFunctor<T>>;
		using DecompressorT =
		    fastlanes::gpu::codec::device::BPDecompressor<T, UNPACK_N_VECTORS, UnpackerT, fastlanes::gpu::codec::device::BPColumn<T>>;
		auto iterator = DecompressorT(expr.col.bp, vector_index, lane);
		run_decompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT>(iterator, lane, out);
		break;
	}
	case fastlanes::gpu::execution::PlanKind::CONSTANT: {
		using DecompressorT = fastlanes::gpu::codec::device::
		    CONSTANTDecompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, fastlanes::gpu::codec::device::CONSTANTColumn<T>>;
		auto iterator = DecompressorT(expr.col.constant, vector_index, lane);
		run_decompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT>(iterator, lane, out);
		break;
	}
	case fastlanes::gpu::execution::PlanKind::DELTA: {
		using UIntT   = typename fastlanes::gpu::codec::utils::same_width_uint<T>::type;
		using ColumnT = fastlanes::gpu::codec::device::DELTAColumn<T>;
		if constexpr (DELTA_DECODER == fastlanes::gpu::execution::DeltaDecoder::Register) {
			constexpr int REGISTER_N_VALUES = fastlanes::gpu::codec::utils::get_values_per_lane<T>();
			using UnpackerT                 = fastlanes::gpu::codec::device::BitUnpackerLaneTile<
			                    UIntT,
			                    UNPACK_N_VECTORS,
			                    REGISTER_N_VALUES,
			                    fastlanes::gpu::codec::device::FFORFunctor<UIntT, UNPACK_N_VECTORS>>;
			using DecompressorT =
			    fastlanes::gpu::codec::device::DELTARegisterDecompressor<T, UNPACK_N_VECTORS, UnpackerT, ColumnT>;
			auto iterator = DecompressorT(expr.col.delta, vector_index, lane);
			run_delta_register_decompressor<T, UNPACK_N_VECTORS, WRITE_OUT>(iterator, lane, out);
		} else {
			using UnpackerT = fastlanes::gpu::codec::device::BitUnpackerStatefulBranchless<
			    UIntT,
			    UNPACK_N_VECTORS,
			    UNPACK_N_VALUES,
			    fastlanes::gpu::codec::device::FFORFunctor<UIntT, UNPACK_N_VECTORS>>;
			using DecompressorT = fastlanes::gpu::codec::device::DELTADecompressor<T, UNPACK_N_VECTORS, UnpackerT, ColumnT>;
			auto iterator       = DecompressorT(expr.col.delta, vector_index, lane);
			run_decompressor<T,
			                 UNPACK_N_VECTORS,
			                 UNPACK_N_VALUES,
			                 WRITE_OUT,
			                 T,
			                 fastlanes::gpu::codec::device::FastLanes1024InputUntransposer>(iterator, lane, out);
		}
		break;
	}
	case fastlanes::gpu::execution::PlanKind::UNFFOR: {
		using UnpackerT =
		    fastlanes::gpu::codec::device::BitUnpackerStatefulBranchless<T,
		                                                       UNPACK_N_VECTORS,
		                                                       UNPACK_N_VALUES,
		                                                       fastlanes::gpu::codec::device::FFORFunctor<T, UNPACK_N_VECTORS>>;
		using DecompressorT =
		    fastlanes::gpu::codec::device::FFORDecompressor<T, UNPACK_N_VECTORS, UnpackerT, fastlanes::gpu::codec::device::FFORColumn<T>>;
		auto iterator = DecompressorT(expr.col.ffor, vector_index, lane);
		run_decompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT>(iterator, lane, out);
		break;
	}
	case fastlanes::gpu::execution::PlanKind::UNFFOR_SLPATCH: {
		using UnpackerT =
		    fastlanes::gpu::codec::device::BitUnpackerStatefulBranchless<T,
		                                                       UNPACK_N_VECTORS,
		                                                       UNPACK_N_VALUES,
		                                                       fastlanes::gpu::codec::device::FFORFunctor<T, UNPACK_N_VECTORS>>;
		using PatcherT = fastlanes::gpu::codec::device::StatefulSLPATCHExceptionPatcher<T, UNPACK_N_VECTORS, UNPACK_N_VALUES>;
		using DecompressorT = fastlanes::gpu::codec::device::
		    SLPATCHDecompressor<T, UNPACK_N_VECTORS, UnpackerT, PatcherT, fastlanes::gpu::codec::device::SLPATCHColumn<T>>;
		auto iterator = DecompressorT(expr.col.slpatch, vector_index, lane);
		run_decompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT>(iterator, lane, out);
		break;
	}
	case fastlanes::gpu::execution::PlanKind::DICT_FFOR_U8: {
		using ColumnT    = fastlanes::gpu::codec::device::DICTFFORColumn<T, uint8_t>;
		using IndexT     = typename ColumnT::INDEX_T;
		using ProcessorT = fastlanes::gpu::codec::device::DICTFunctor<T, UNPACK_N_VECTORS, IndexT>;
		using UnpackerT  = fastlanes::gpu::codec::device::
		    BitUnpackerStatefulBranchless<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, ProcessorT, IndexT>;
		using DecompressorT =
		    fastlanes::gpu::codec::device::DICTDecompressor<T, UNPACK_N_VECTORS, UnpackerT, ColumnT, ProcessorT>;
		auto iterator = DecompressorT(expr.col.dictffor_u8, vector_index, lane);
		run_decompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT, IndexT>(iterator, lane, out);
		break;
	}
	case fastlanes::gpu::execution::PlanKind::DICT_FFOR_U16: {
		using ColumnT    = fastlanes::gpu::codec::device::DICTFFORColumn<T, uint16_t>;
		using IndexT     = typename ColumnT::INDEX_T;
		using ProcessorT = fastlanes::gpu::codec::device::DICTFunctor<T, UNPACK_N_VECTORS, IndexT>;
		using UnpackerT  = fastlanes::gpu::codec::device::
		    BitUnpackerStatefulBranchless<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, ProcessorT, IndexT>;
		using DecompressorT =
		    fastlanes::gpu::codec::device::DICTDecompressor<T, UNPACK_N_VECTORS, UnpackerT, ColumnT, ProcessorT>;
		auto iterator = DecompressorT(expr.col.dictffor_u16, vector_index, lane);
		run_decompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT>(iterator, lane, out);
		break;
	}
	case fastlanes::gpu::execution::PlanKind::DICT_FFOR_SLPATCH_U8: {
		using ColumnT    = fastlanes::gpu::codec::device::DICTSLPATCHColumn<T, uint8_t>;
		using IndexT     = typename ColumnT::INDEX_T;
		using ProcessorT = fastlanes::gpu::codec::device::DICTFunctor<T, UNPACK_N_VECTORS, IndexT>;
		using UnpackerT  = fastlanes::gpu::codec::device::
		    BitUnpackerStatefulBranchless<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, ProcessorT, IndexT>;
		using PatcherT =
		    fastlanes::gpu::codec::device::StatefulSLPATCHDictExceptionPatcher<T, IndexT, UNPACK_N_VECTORS, UNPACK_N_VALUES>;
		using DecompressorT = fastlanes::gpu::codec::device::
		    DICTSLPATCHDecompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, UnpackerT, PatcherT, ColumnT, ProcessorT>;
		auto iterator = DecompressorT(expr.col.dictslpatch_u8, vector_index, lane);
		run_decompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT, IndexT>(iterator, lane, out);
		break;
	}
	case fastlanes::gpu::execution::PlanKind::DICT_FFOR_SLPATCH_U16: {
		using ColumnT    = fastlanes::gpu::codec::device::DICTSLPATCHColumn<T, uint16_t>;
		using IndexT     = typename ColumnT::INDEX_T;
		using ProcessorT = fastlanes::gpu::codec::device::DICTFunctor<T, UNPACK_N_VECTORS, IndexT>;
		using UnpackerT  = fastlanes::gpu::codec::device::
		    BitUnpackerStatefulBranchless<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, ProcessorT, IndexT>;
		using PatcherT =
		    fastlanes::gpu::codec::device::StatefulSLPATCHDictExceptionPatcher<T, IndexT, UNPACK_N_VECTORS, UNPACK_N_VALUES>;
		using DecompressorT = fastlanes::gpu::codec::device::
		    DICTSLPATCHDecompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, UnpackerT, PatcherT, ColumnT, ProcessorT>;
		auto iterator = DecompressorT(expr.col.dictslpatch_u16, vector_index, lane);
		run_decompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT>(iterator, lane, out);
		break;
	}
	case fastlanes::gpu::execution::PlanKind::FREQUENCY: {
		if (expr.freq_use_extended) {
			using PatcherT =
			    fastlanes::gpu::codec::device::PrefetchAllBranchlessFREQExceptionPatcher<T, UNPACK_N_VECTORS, UNPACK_N_VALUES>;
			using DecompressorT = fastlanes::gpu::codec::device::
			    FREQDecompressor<T, UNPACK_N_VECTORS, PatcherT, fastlanes::gpu::codec::device::FREQExtendedColumn<T>>;
			auto iterator = DecompressorT(expr.col.freq_extended, vector_index, lane);
			run_decompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT>(iterator, lane, out);
		} else {
			using PatcherT = fastlanes::gpu::codec::device::StatefulFREQExceptionPatcher<T, UNPACK_N_VECTORS, UNPACK_N_VALUES>;
			using DecompressorT = fastlanes::gpu::codec::device::
			    FREQDecompressor<T, UNPACK_N_VECTORS, PatcherT, fastlanes::gpu::codec::device::FREQColumn<T>>;
			auto iterator = DecompressorT(expr.col.freq, vector_index, lane);
			run_decompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT>(iterator, lane, out);
		}
		break;
	}
	case fastlanes::gpu::execution::PlanKind::CROSS_RLE: {
		using ExpanderT     = fastlanes::gpu::codec::device::StatefulCROSSRLEExpander<T, UNPACK_N_VECTORS, UNPACK_N_VALUES>;
		using DecompressorT = fastlanes::gpu::codec::device::
		    CROSSRLEDecompressor<T, UNPACK_N_VECTORS, ExpanderT, fastlanes::gpu::codec::device::CROSSRLEColumn<T>>;
		auto iterator = DecompressorT(expr.col.crossrle, vector_index, lane);
		run_decompressor<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT>(iterator, lane, out);
		break;
	}
	case fastlanes::gpu::execution::PlanKind::RLE_U8: {
		using IndexT                      = uint8_t;
		constexpr int RLE_UNPACK_N_VALUES = fastlanes::gpu::codec::utils::get_values_per_lane<IndexT>();
		using UnpackerT                   = fastlanes::gpu::codec::device::BitUnpackerStatefulBranchless<
		                      IndexT,
		                      UNPACK_N_VECTORS,
		                      RLE_UNPACK_N_VALUES,
		                      fastlanes::gpu::codec::device::FFORFunctor<IndexT, UNPACK_N_VECTORS>>;
		using ExpanderT     = fastlanes::gpu::codec::device::DummyRLEExpander<T, IndexT, UNPACK_N_VECTORS, RLE_UNPACK_N_VALUES>;
		using DecompressorT = fastlanes::gpu::codec::device::RLEDecompressor<T,
		                                                           IndexT,
		                                                           UNPACK_N_VECTORS,
		                                                           RLE_UNPACK_N_VALUES,
		                                                           UnpackerT,
		                                                           ExpanderT,
		                                                           fastlanes::gpu::codec::device::RLEColumn<T, IndexT>>;
		auto iterator       = DecompressorT(expr.col.rle_u8, vector_index, lane);
		run_decompressor<T,
		                 UNPACK_N_VECTORS,
		                 RLE_UNPACK_N_VALUES,
		                 WRITE_OUT,
		                 IndexT,
		                 fastlanes::gpu::codec::device::FastLanes1024InputUntransposer>(iterator, lane, out);
		break;
	}
	case fastlanes::gpu::execution::PlanKind::RLE_U16: {
		using IndexT                      = uint16_t;
		constexpr int RLE_UNPACK_N_VALUES = fastlanes::gpu::codec::utils::get_values_per_lane<IndexT>();
		using UnpackerT                   = fastlanes::gpu::codec::device::BitUnpackerStatefulBranchless<
		                      IndexT,
		                      UNPACK_N_VECTORS,
		                      RLE_UNPACK_N_VALUES,
		                      fastlanes::gpu::codec::device::FFORFunctor<IndexT, UNPACK_N_VECTORS>>;
		using ExpanderT     = fastlanes::gpu::codec::device::DummyRLEExpander<T, IndexT, UNPACK_N_VECTORS, RLE_UNPACK_N_VALUES>;
		using DecompressorT = fastlanes::gpu::codec::device::RLEDecompressor<T,
		                                                           IndexT,
		                                                           UNPACK_N_VECTORS,
		                                                           RLE_UNPACK_N_VALUES,
		                                                           UnpackerT,
		                                                           ExpanderT,
		                                                           fastlanes::gpu::codec::device::RLEColumn<T, IndexT>>;
		auto iterator       = DecompressorT(expr.col.rle_u16, vector_index, lane);
		run_decompressor<T,
		                 UNPACK_N_VECTORS,
		                 RLE_UNPACK_N_VALUES,
		                 WRITE_OUT,
		                 IndexT,
		                 fastlanes::gpu::codec::device::FastLanes1024InputUntransposer>(iterator, lane, out);
		break;
	}
	case fastlanes::gpu::execution::PlanKind::RLE_SLPATCH_U16: {
		using IndexT                      = uint16_t;
		constexpr int RLE_UNPACK_N_VALUES = fastlanes::gpu::codec::utils::get_values_per_lane<IndexT>();
		using UnpackerT                   = fastlanes::gpu::codec::device::BitUnpackerStatefulBranchless<
		                      IndexT,
		                      UNPACK_N_VECTORS,
		                      RLE_UNPACK_N_VALUES,
		                      fastlanes::gpu::codec::device::FFORFunctor<IndexT, UNPACK_N_VECTORS>>;
		using PatcherT =
		    fastlanes::gpu::codec::device::StatefulSLPATCHExceptionPatcher<IndexT, UNPACK_N_VECTORS, RLE_UNPACK_N_VALUES>;
		using ExpanderT = fastlanes::gpu::codec::device::DummyRLEExpander<T, IndexT, UNPACK_N_VECTORS, RLE_UNPACK_N_VALUES>;
		using DecompressorT =
		    fastlanes::gpu::codec::device::RLESLPATCHDecompressor<T,
		                                                IndexT,
		                                                UNPACK_N_VECTORS,
		                                                RLE_UNPACK_N_VALUES,
		                                                UnpackerT,
		                                                PatcherT,
		                                                ExpanderT,
		                                                fastlanes::gpu::codec::device::RLESLPATCHColumn<T, IndexT>>;
		auto iterator = DecompressorT(expr.col.rle_slpatch_u16, vector_index, lane);
		run_decompressor<T,
		                 UNPACK_N_VECTORS,
		                 RLE_UNPACK_N_VALUES,
		                 WRITE_OUT,
		                 IndexT,
		                 fastlanes::gpu::codec::device::FastLanes1024InputUntransposer>(iterator, lane, out);
		break;
	}
	default:
		break;
	}
}

} // namespace fastlanes::gpu::kernels::detail

namespace fastlanes::gpu::kernels { namespace device {

template <typename T,
          int                           UNPACK_N_VECTORS,
          int                           UNPACK_N_VALUES,
          bool                          WRITE_OUT     = true,
	          fastlanes::gpu::execution::DeltaDecoder DELTA_DECODER = fastlanes::gpu::execution::DeltaDecoder::Register>
__device__ __forceinline__ void execute_typed_work_item(const fastlanes::gpu::execution::DeviceExpression<T>* exprs,
                                                        const fastlanes::gpu::execution::WorkItemAny          work,
                                                        const lane_t                                lane) {
	if (exprs == nullptr) {
		return;
	}
	const auto*  expr         = exprs + work.expr_index;
	const vi_t   vector_index = static_cast<vi_t>(work.vector_index);
	const size_t n_vecs       = fastlanes::gpu::codec::utils::get_n_vecs_from_size(expr->n_values);
	// A multi-vector work item decodes UNPACK_N_VECTORS consecutive vectors starting at
	// vector_index, so every vector in the chunk must be in range; guarding only the first
	// lets the unpacker read vector_offsets/bit_widths past the column for a tail chunk.
	if (static_cast<size_t>(vector_index) + static_cast<size_t>(UNPACK_N_VECTORS) > n_vecs) {
		return;
	}
	if (static_cast<uint32_t>(lane) >=
	    fastlanes::gpu::execution::semantic_lane_count(fastlanes::gpu::execution::type_tag_for<T>(), expr->plan)) {
		return;
	}

	T* out = nullptr;
	if constexpr (WRITE_OUT) {
		out = expr->out + static_cast<size_t>(work.output_vector_index) * fastlanes::gpu::codec::consts::VALUES_PER_VECTOR;
	}
	fastlanes::gpu::kernels::detail::execute_plan<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT, DELTA_DECODER>(
	    *expr, vector_index, lane, out);
}

template <typename T,
          int                           UNPACK_N_VECTORS,
          int                           UNPACK_N_VALUES,
          bool                          WRITE_OUT     = true,
	          fastlanes::gpu::execution::DeltaDecoder DELTA_DECODER = fastlanes::gpu::execution::DeltaDecoder::Register>
__global__ void decompress_dispatch_typed(const fastlanes::gpu::execution::DeviceExpression<T>* exprs,
                                          const fastlanes::gpu::execution::WorkItemAny*         work_items,
                                          const size_t                                n_items) {
	const lane_t   lane     = static_cast<lane_t>(threadIdx.x);
	const uint32_t item_idx = static_cast<uint32_t>(blockIdx.x);
	if (item_idx >= n_items) {
		return;
	}

	const auto work = work_items[item_idx];
	if constexpr (std::is_same_v<T, int8_t>) {
		if (work.type != fastlanes::gpu::execution::TypeTag::I8) {
			return;
		}
	} else if constexpr (std::is_same_v<T, int16_t>) {
		if (work.type != fastlanes::gpu::execution::TypeTag::I16) {
			return;
		}
	}
	execute_typed_work_item<T, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT, DELTA_DECODER>(exprs, work, lane);
}

template <int                           UNPACK_N_VECTORS,
          int                           UNPACK_N_VALUES,
          bool                          WRITE_OUT     = true,
	          fastlanes::gpu::execution::DeltaDecoder DELTA_DECODER = fastlanes::gpu::execution::DeltaDecoder::Register>
__global__ void decompress_dispatch_mixed(const fastlanes::gpu::execution::DeviceExpression<int8_t>*  exprs_i8,
                                          const fastlanes::gpu::execution::DeviceExpression<int16_t>* exprs_i16,
                                          const fastlanes::gpu::execution::MixedWorkSlot*             slots,
                                          const size_t                                      n_slots) {
	const MixedSlotMapping mapping(n_slots);
	const uint32_t         slot_idx = mapping.slot_index();
	const uint32_t         lane     = mapping.slot_lane();
	if (slot_idx >= n_slots || slots == nullptr) {
		return;
	}

	const auto slot          = slots[slot_idx];
	const auto run_work_item = [&](const fastlanes::gpu::execution::WorkItemAny work, const lane_t work_lane) {
		if (!fastlanes::gpu::execution::is_valid_work_item(work)) {
			return;
		}
		switch (work.type) {
		case fastlanes::gpu::execution::TypeTag::I8:
			execute_typed_work_item<int8_t, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT, DELTA_DECODER>(
			    exprs_i8, work, work_lane);
			break;
		case fastlanes::gpu::execution::TypeTag::I16:
			execute_typed_work_item<int16_t, UNPACK_N_VECTORS, UNPACK_N_VALUES, WRITE_OUT, DELTA_DECODER>(
			    exprs_i16, work, work_lane);
			break;
		default:
			break;
		}
	};

	if (fastlanes::gpu::execution::is_valid_work_item(slot.second)) {
		if (mapping.is_first_half(lane)) {
			run_work_item(slot.first, static_cast<lane_t>(lane));
		} else {
			run_work_item(slot.second, static_cast<lane_t>(lane - MixedSlotMapping::HALF_SLOT_LANES));
		}
		return;
	}

	run_work_item(slot.first, static_cast<lane_t>(lane));
}

}} // namespace fastlanes::gpu::kernels::device

#endif // FLS_GPU_ENGINE_DISPATCH_CUH
