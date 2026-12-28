// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/engine/table/table.cuh
// ────────────────────────────────────────────────────────
#ifndef ENGINE_EXECUTION_TABLE_CUH
#define ENGINE_EXECUTION_TABLE_CUH

#include "core/data/model.cuh"
#include "engine/config.cuh"
#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <vector>

namespace fastlanes::gpu::expression {
struct Expression;
}

namespace fastlanes::gpu::execution {

enum class TableDecompressionScope {
	PerRowgroup,
	WholeTable,
};

struct TableDecompressionConfig {
	ExecutionConfig         execution                = {};
	TableDecompressionScope scope                    = TableDecompressionScope::PerRowgroup;
	bool                    enable_rowgroup_prefetch = true;
	size_t                  prefetch_depth           = 4;
	// Zero selects a rowgroup-count based default in the table pipeline. The
	// current warm path favors more fused workers on large tables after
	// owner-affine buffer reuse, while small tables still avoid extra CPU/cache
	// contention.
	size_t prefetch_workers = 0;
	// Zero derives a byte budget from prefetch_depth * max rowgroup storage
	// bytes. Non-zero caps compressed bytes reserved by fused prefetch workers.
	size_t max_prefetch_storage_bytes  = 0;
	size_t streaming_target_work_items = 1u << 18;
	size_t streaming_target_rowgroups  = 1;
	// Internal tuning knob for whole-table streaming. Zero selects an
	// automatic bounded in-flight compute depth.
	size_t compute_inflight_chunks = 0;
};

using TableRowgroupPredicate = std::function<bool(size_t)>;
using TableRowgroupCallback  = std::function<void(
    size_t, Rowgroup&, const std::vector<fastlanes::gpu::expression::Expression>&, const RowgroupData&)>;

TableData decompress_table(const std::filesystem::path& fls_path, const TableDecompressionConfig& cfg = {});
TableData decompress_table(const std::filesystem::path&    fls_path,
                           const TableDecompressionConfig& cfg,
                           const std::optional<size_t>&    rowgroup);
TableData decompress_table(const std::filesystem::path&    fls_path,
                           const TableDecompressionConfig& cfg,
                           const TableRowgroupPredicate&   should_decompress,
                           const TableRowgroupCallback&    on_rowgroup);

} // namespace fastlanes::gpu::execution

#endif // ENGINE_EXECUTION_TABLE_CUH
