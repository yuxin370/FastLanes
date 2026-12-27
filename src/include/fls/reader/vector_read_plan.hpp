#ifndef FLS_READER_VECTOR_READ_PLAN_HPP
#define FLS_READER_VECTOR_READ_PLAN_HPP

#include "fls/api/api.hpp"
#include "fls/reader/encoded_rowgroup.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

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
	[[nodiscard]] const std::vector<VectorReadRange>& ranges() const noexcept {
		return ranges_;
	}
	[[nodiscard]] const std::vector<uint32_t>& rowgroups() const noexcept {
		return rowgroups_;
	}
	[[nodiscard]] const std::vector<uint8_t>& requested_columns() const noexcept {
		return requested_columns_;
	}
	[[nodiscard]] const VectorReadPlanStats& stats() const noexcept {
		return stats_;
	}

private:
	friend FLS_API VectorReadPlan compile_vector_read_plan(const EncodedVectorSource&,
	                                                      const std::vector<uint32_t>&,
	                                                      const std::vector<uint8_t>&,
	                                                      const VectorReadPlanOptions&,
	                                                      std::vector<uint64_t>*);
	std::vector<VectorReadRange> ranges_;
	std::vector<uint32_t>        rowgroups_;
	std::vector<uint8_t>         requested_columns_;
	VectorReadPlanStats          stats_;
};

FLS_API VectorReadPlan compile_vector_read_plan(const EncodedVectorSource&   descriptor,
                                               const std::vector<uint32_t>& selected_rowgroups,
                                               const std::vector<uint8_t>&  selected_columns,
                                               const VectorReadPlanOptions& options = {});

// Optional logical sizes before coalescing, in the order of plan.rowgroups().
FLS_API VectorReadPlan compile_vector_read_plan(const EncodedVectorSource&   descriptor,
                                               const std::vector<uint32_t>& selected_rowgroups,
                                               const std::vector<uint8_t>&  selected_columns,
                                               const VectorReadPlanOptions& options,
                                               std::vector<uint64_t>*       logical_bytes_by_rowgroup);

} // namespace fastlanes

#endif // FLS_READER_VECTOR_READ_PLAN_HPP
