// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/engine/materialization/types.cuh
// ────────────────────────────────────────────────────────
#ifndef ENGINE_RUNTIME_MATERIALIZE_TYPES_CUH
#define ENGINE_RUNTIME_MATERIALIZE_TYPES_CUH

#include "core/data/model.cuh"
#include "engine/workset/model.cuh"
#include <cstddef>
#include <memory>
#include <vector>

namespace fastlanes::gpu::runtime {

using fastlanes::gpu::execution::ExecutionConfig;
using fastlanes::gpu::execution::MaterializedColumn;
using fastlanes::gpu::execution::RowgroupData;
using fastlanes::gpu::execution::ValueStore;

struct PendingMaterialize {
	struct Entry {
		size_t                           global_expr_index = 0;
		size_t                           n_values          = 0;
		size_t                           output_offset     = 0;
		size_t                           elem_size         = 0;
		fastlanes::gpu::format::DataType value_type        = fastlanes::gpu::format::DataType::I8;
	};

	std::shared_ptr<void>             pinned_owner;
	size_t                            total_bytes = 0;
	cudaStream_t                      d2h_stream  = nullptr;
	fastlanes::gpu::memory::CudaEvent d2h_event;
	std::vector<Entry>                entries;
	bool                              active = false;
};

} // namespace fastlanes::gpu::runtime

#endif // ENGINE_RUNTIME_MATERIALIZE_TYPES_CUH
