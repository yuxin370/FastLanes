// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/include/fls/reader/vector_read_plan.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_READER_VECTOR_READ_PLAN_HPP
#define FLS_READER_VECTOR_READ_PLAN_HPP

#include "fls/api/api.hpp"
#include "fls/reader/encoded_rowgroup.hpp"
#include "fls/std/vector.hpp"
#include <cstddef>
#include <cstdint>

namespace fastlanes {

struct VectorReadRange {
	uint64_t file_offset    = 0U;
	uint32_t size           = 0U;
	uint32_t rowgroup_index = 0U;
	uint32_t backing_offset = 0U;
};

struct VectorReadPlanStats {
	uint64_t logical_bytes            = 0U;
	uint64_t read_bytes               = 0U;
	uint64_t full_rowgroup_bytes      = 0U;
	uint64_t physical_page_bytes      = 0U;
	uint64_t full_physical_page_bytes = 0U;
	uint64_t range_count              = 0U;
	uint64_t coalesced_run_count      = 0U;
	uint64_t selected_rowgroup_count  = 0U;
	uint64_t full_rowgroup_count      = 0U;
	uint64_t selected_column_count    = 0U;
	uint64_t full_column_count        = 0U;
	double   selected_vector_ratio    = 0.0;
	double   selected_column_ratio    = 0.0;
	double   physical_page_ratio      = 0.0;
};

struct VectorReadPlanOptions {
	uint32_t page_size                    = 4096U;
	bool     coalesce_ranges_on_same_page = true;
};

class VectorReadPlan {
public:
	[[nodiscard]] const vector<VectorReadRange>& ranges() const noexcept {
		return m_ranges;
	}
	[[nodiscard]] const vector<uint32_t>& rowgroups() const noexcept {
		return m_rowgroups;
	}
	[[nodiscard]] const vector<uint8_t>& requested_columns() const noexcept {
		return m_requested_columns;
	}
	[[nodiscard]] const VectorReadPlanStats& stats() const noexcept {
		return m_stats;
	}

private:
	friend FLS_API VectorReadPlan compile_vector_read_plan(const EncodedVectorSource&,
	                                                       const vector<uint32_t>&,
	                                                       const vector<uint8_t>&,
	                                                       const VectorReadPlanOptions&,
	                                                       vector<uint64_t>*,
	                                                       vector<sp<const EncodedRowgroup>>*);
	vector<VectorReadRange>       m_ranges;
	vector<uint32_t>              m_rowgroups;
	vector<uint8_t>               m_requested_columns;
	VectorReadPlanStats           m_stats;
};

FLS_API VectorReadPlan compile_vector_read_plan(const EncodedVectorSource&   descriptor,
                                                const vector<uint32_t>&      selected_rowgroups,
                                                const vector<uint8_t>&       selected_columns,
                                                const VectorReadPlanOptions& options = {});

// Optional logical sizes before coalescing, in the order of plan.rowgroups().
FLS_API VectorReadPlan compile_vector_read_plan(const EncodedVectorSource&   descriptor,
                                                const vector<uint32_t>&      selected_rowgroups,
                                                const vector<uint8_t>&       selected_columns,
                                                const VectorReadPlanOptions& options,
                                                vector<uint64_t>*            logical_bytes_by_rowgroup);

// For zero-copy readers, retain direct geometry in plan.rowgroups() order.
// The source owns the borrowed schemas and must outlive the decoded rowgroups.
FLS_API VectorReadPlan compile_vector_read_plan(const EncodedVectorSource&         descriptor,
                                                const vector<uint32_t>&            selected_rowgroups,
                                                const vector<uint8_t>&             selected_columns,
                                                const VectorReadPlanOptions&       options,
                                                vector<uint64_t>*                  logical_bytes_by_rowgroup,
                                                vector<sp<const EncodedRowgroup>>* direct_rowgroups);

} // namespace fastlanes

#endif // FLS_READER_VECTOR_READ_PLAN_HPP
