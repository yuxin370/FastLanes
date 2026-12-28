#include "fls/reader/vector_read_plan.hpp"
#include "fls/footer/operator_token_generated.h"
#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace fastlanes {
namespace {

bool is_external_column_reference(const fastlanes::OperatorToken token) {
	return token == fastlanes::OperatorToken::EXP_EQUAL || token == fastlanes::OperatorToken::EXP_DICT_I08_U08 ||
	       token == fastlanes::OperatorToken::EXP_DICT_I16_U08 || token == fastlanes::OperatorToken::EXP_DICT_I16_U16;
}

template <class Rowgroup>
void add_column_dependencies(const Rowgroup&       rowgroup,
                             const size_t          column_index,
                             std::vector<uint8_t>& selected,
                             std::vector<uint8_t>& visiting) {
	if (column_index >= selected.size()) {
		throw std::out_of_range("Encoded vector source column dependency is outside the rowgroup schema");
	}
	if (selected[column_index] != 0U) {
		return;
	}
	if (visiting[column_index] != 0U) {
		throw std::runtime_error("Encoded vector source column dependency cycle detected");
	}
	visiting[column_index] = 1U;
	fastlanes::OperatorToken token;
	std::optional<uint64_t>  operand;
	if constexpr (std::is_same_v<Rowgroup, EncodedRowgroup>) {
		const auto* rpn = rowgroup.columns.at(column_index).schema->encoding_rpn();
		if (!rpn || !rpn->operator_tokens() || rpn->operator_tokens()->empty()) {
			throw std::runtime_error("Column schema is missing its encoding expression");
		}
		token = rpn->operator_tokens()->Get(0);
		if (rpn->operand_tokens() && !rpn->operand_tokens()->empty()) {
			operand = rpn->operand_tokens()->Get(0);
		}
	} else {
		const auto& column = rowgroup.m_column_descriptors.at(column_index);
		if (!column || !column->encoding_rpn || column->encoding_rpn->operator_tokens.empty()) {
			throw std::runtime_error("Column schema is missing its encoding expression");
		}
		token = column->encoding_rpn->operator_tokens.front();
		if (!column->encoding_rpn->operand_tokens.empty()) {
			operand = column->encoding_rpn->operand_tokens.front();
		}
	}
	if (is_external_column_reference(token)) {
		if (!operand) {
			throw std::runtime_error("External column reference has no operand");
		}
		const auto dependency = *operand;
		if (dependency > std::numeric_limits<size_t>::max()) {
			throw std::out_of_range("Encoded vector source column dependency exceeds addressable memory");
		}
		add_column_dependencies(rowgroup, static_cast<size_t>(dependency), selected, visiting);
	}
	visiting[column_index] = 0U;
	selected[column_index] = 1U;
}

uint64_t checked_add(const uint64_t left, const uint64_t right, const char* const label) {
	if (right > std::numeric_limits<uint64_t>::max() - left) {
		throw std::overflow_error(std::string("Encoded vector source ") + label + " overflow");
	}
	return left + right;
}

// Half-open page intervals. Rowgroup IDs need not follow physical file order.
using PageIntervals = std::vector<std::pair<uint64_t, uint64_t>>;

void add_pages(PageIntervals& pages, uint64_t offset, uint32_t size, uint32_t page_size) {
	if (size != 0U) {
		const auto end = checked_add(offset, size, "payload end");
		pages.emplace_back(offset / page_size, (end - 1U) / page_size + 1U);
	}
}

uint64_t covered_bytes(PageIntervals& pages, uint32_t page_size) {
	if (!std::is_sorted(pages.begin(), pages.end())) {
		std::sort(pages.begin(), pages.end());
	}
	uint64_t count = 0U;
	uint64_t end   = 0U;
	for (const auto& [first, past] : pages) {
		if (past > end) {
			count += past - std::max(first, end);
			end = past;
		}
	}
	if (count > std::numeric_limits<uint64_t>::max() / page_size) {
		throw std::overflow_error("Encoded vector source page coverage overflow");
	}
	return count * page_size;
}

} // namespace

VectorReadPlan compile_vector_read_plan(const EncodedVectorSource&   descriptor,
                                        const std::vector<uint32_t>& selected_rowgroups,
                                        const std::vector<uint8_t>&  selected_columns,
                                        const VectorReadPlanOptions& options) {
	return compile_vector_read_plan(descriptor, selected_rowgroups, selected_columns, options, nullptr);
}

VectorReadPlan compile_vector_read_plan(const EncodedVectorSource&   descriptor,
                                        const std::vector<uint32_t>& selected_rowgroups,
                                        const std::vector<uint8_t>&  selected_columns,
                                        const VectorReadPlanOptions& options,
                                        std::vector<uint64_t>*       logical_bytes_by_rowgroup) {
	if (options.page_size == 0U || (options.page_size & (options.page_size - 1U)) != 0U) {
		throw std::invalid_argument("Encoded vector source read-plan page size must be a non-zero power of two");
	}
	if (selected_rowgroups.empty()) {
		throw std::invalid_argument("Encoded vector source read plan requires at least one rowgroup");
	}
	if (selected_columns.empty()) {
		throw std::invalid_argument("Encoded vector source read plan requires at least one column");
	}

	VectorReadPlan plan;
	plan.rowgroups_         = selected_rowgroups;
	plan.requested_columns_ = selected_columns;
	std::sort(plan.rowgroups_.begin(), plan.rowgroups_.end());
	plan.rowgroups_.erase(std::unique(plan.rowgroups_.begin(), plan.rowgroups_.end()), plan.rowgroups_.end());
	std::sort(plan.requested_columns_.begin(), plan.requested_columns_.end());
	plan.requested_columns_.erase(std::unique(plan.requested_columns_.begin(), plan.requested_columns_.end()),
	                              plan.requested_columns_.end());
	if (plan.rowgroups_.back() >= descriptor.rowgroup_count()) {
		throw std::out_of_range("Encoded vector source selected rowgroup is out of range");
	}
	if (plan.requested_columns_.back() >= descriptor.column_count()) {
		throw std::out_of_range("Encoded vector source selected column is out of range");
	}

	plan.stats_.selected_rowgroup_count = plan.rowgroups_.size();
	plan.stats_.full_rowgroup_count     = descriptor.rowgroup_count();
	plan.stats_.selected_column_count   = plan.requested_columns_.size();
	plan.stats_.full_column_count       = descriptor.column_count();
	plan.stats_.selected_vector_ratio =
	    descriptor.rowgroup_count() == 0U
	        ? 0.0
	        : static_cast<double>(plan.rowgroups_.size()) / static_cast<double>(descriptor.rowgroup_count());
	plan.stats_.selected_column_ratio =
	    descriptor.column_count() == 0U
	        ? 0.0
	        : static_cast<double>(plan.requested_columns_.size()) / static_cast<double>(descriptor.column_count());

	if (logical_bytes_by_rowgroup) {
		logical_bytes_by_rowgroup->clear();
		logical_bytes_by_rowgroup->reserve(plan.rowgroups_.size());
	}
	PageIntervals pages;
	pages.reserve(plan.rowgroups_.size());
	std::vector<uint8_t>         physical_columns(descriptor.column_count());
	std::vector<uint8_t>         visiting(descriptor.column_count());
	std::vector<VectorReadRange> rowgroup_ranges;
	rowgroup_ranges.reserve(plan.requested_columns_.size());
	for (const auto rowgroup_index : plan.rowgroups_) {
		const auto record = descriptor.payload(rowgroup_index);
		plan.stats_.full_rowgroup_bytes =
		    checked_add(plan.stats_.full_rowgroup_bytes, record.payload_size, "full-rowgroup byte count");
		add_pages(pages, record.payload_offset, record.payload_size, options.page_size);
		std::fill(physical_columns.begin(), physical_columns.end(), 0U);
		const auto resolve = [&](const auto& rowgroup) {
			for (const auto column : plan.requested_columns_) {
				add_column_dependencies(rowgroup, column, physical_columns, visiting);
			}
		};
		if (descriptor.supports_direct_rowgroup_geometry()) {
			resolve(descriptor.decode_direct_rowgroup(rowgroup_index));
		} else {
			resolve(*descriptor.unpack_rowgroup(rowgroup_index));
		}
		const auto column_ranges = descriptor.column_ranges(rowgroup_index);

		rowgroup_ranges.clear();
		const auto logical_start = plan.stats_.logical_bytes;
		for (size_t column = 0U; column < physical_columns.size(); ++column) {
			if (physical_columns[column] == 0U) {
				continue;
			}
			const auto range = column_ranges.at(column);
			if (range.size == 0U) {
				continue;
			}
			// Offsets come from the external source. Validate before merging
			// ranges or using them as offsets into a rowgroup backing.
			if (range.offset > record.payload_size || range.size > record.payload_size - range.offset) {
				throw std::runtime_error("Selected column range exceeds its rowgroup payload");
			}
			plan.stats_.logical_bytes = checked_add(plan.stats_.logical_bytes, range.size, "logical byte count");
			rowgroup_ranges.push_back({record.payload_offset + range.offset, range.size, rowgroup_index, range.offset});
		}
		if (logical_bytes_by_rowgroup) {
			logical_bytes_by_rowgroup->push_back(plan.stats_.logical_bytes - logical_start);
		}
		plan.stats_.range_count += rowgroup_ranges.size();
		std::sort(rowgroup_ranges.begin(), rowgroup_ranges.end(), [](const auto& left, const auto& right) {
			return left.backing_offset < right.backing_offset;
		});
		for (const auto& range : rowgroup_ranges) {
			if (plan.ranges_.empty() || plan.ranges_.back().rowgroup_index != range.rowgroup_index) {
				plan.ranges_.push_back(range);
				continue;
			}
			auto&          previous     = plan.ranges_.back();
			const uint64_t previous_end = previous.file_offset + previous.size;
			const uint64_t range_end    = range.file_offset + range.size;
			const bool     adjacent     = range.file_offset <= previous_end;
			const bool     same_page    = options.coalesce_ranges_on_same_page && previous.size != 0U &&
			                       (previous_end - 1U) / options.page_size == range.file_offset / options.page_size;
			if (!adjacent && !same_page) {
				plan.ranges_.push_back(range);
				continue;
			}
			const uint64_t merged_end = std::max(previous_end, range_end);
			if (merged_end - previous.file_offset > std::numeric_limits<uint32_t>::max()) {
				throw std::overflow_error("Encoded vector source coalesced range exceeds uint32 size");
			}
			previous.size = static_cast<uint32_t>(merged_end - previous.file_offset);
		}
	}
	plan.stats_.full_physical_page_bytes = covered_bytes(pages, options.page_size);
	// Merging adjacent ranges or gaps within one page never adds a page.
	pages.clear();
	pages.reserve(plan.ranges_.size());
	for (const auto& range : plan.ranges_) {
		plan.stats_.read_bytes = checked_add(plan.stats_.read_bytes, range.size, "read byte count");
		add_pages(pages, range.file_offset, range.size, options.page_size);
	}
	plan.stats_.coalesced_run_count = plan.ranges_.size();
	plan.stats_.physical_page_bytes = covered_bytes(pages, options.page_size);
	plan.stats_.physical_page_ratio = plan.stats_.full_physical_page_bytes == 0U
	                                      ? 0.0
	                                      : static_cast<double>(plan.stats_.physical_page_bytes) /
	                                            static_cast<double>(plan.stats_.full_physical_page_bytes);
	return plan;
}

} // namespace fastlanes
