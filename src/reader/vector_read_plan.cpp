// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/reader/vector_read_plan.cpp
// ────────────────────────────────────────────────────────
#include "fls/reader/vector_read_plan.hpp"
#include "fls/footer/operator_token_generated.h"
#include "fls/reader/encoded_rowgroup.hpp"
#include "fls/std/vector.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace fastlanes {
namespace {

bool is_external_column_reference(const fastlanes::OperatorToken token) {
	return token == fastlanes::OperatorToken::EXP_EQUAL || token == fastlanes::OperatorToken::EXP_DICT_I08_U08 ||
	       token == fastlanes::OperatorToken::EXP_DICT_I16_U08 || token == fastlanes::OperatorToken::EXP_DICT_I16_U16;
}

template <class Rowgroup>
void add_column_dependencies(const Rowgroup&  rowgroup,
                             const size_t     column_index,
                             vector<uint8_t>& selected,
                             vector<uint8_t>& visiting) {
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
using PageIntervals = vector<std::pair<uint64_t, uint64_t>>;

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
                                        const vector<uint32_t>&      selected_rowgroups,
                                        const vector<uint8_t>&       selected_columns,
                                        const VectorReadPlanOptions& options) {
	return compile_vector_read_plan(descriptor, selected_rowgroups, selected_columns, options, nullptr);
}

VectorReadPlan compile_vector_read_plan(const EncodedVectorSource&   descriptor,
                                        const vector<uint32_t>&      selected_rowgroups,
                                        const vector<uint8_t>&       selected_columns,
                                        const VectorReadPlanOptions& options,
                                        vector<uint64_t>*            logical_bytes_by_rowgroup) {
	return compile_vector_read_plan(
	    descriptor, selected_rowgroups, selected_columns, options, logical_bytes_by_rowgroup, nullptr);
}

VectorReadPlan compile_vector_read_plan(const EncodedVectorSource&         descriptor,
                                        const vector<uint32_t>&            selected_rowgroups,
                                        const vector<uint8_t>&             selected_columns,
                                        const VectorReadPlanOptions&       options,
                                        vector<uint64_t>*                  logical_bytes_by_rowgroup,
                                        vector<sp<const EncodedRowgroup>>* direct_rowgroups) {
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
	plan.m_rowgroups         = selected_rowgroups;
	plan.m_requested_columns = selected_columns;
	std::sort(plan.m_rowgroups.begin(), plan.m_rowgroups.end());
	plan.m_rowgroups.erase(std::unique(plan.m_rowgroups.begin(), plan.m_rowgroups.end()), plan.m_rowgroups.end());
	std::sort(plan.m_requested_columns.begin(), plan.m_requested_columns.end());
	plan.m_requested_columns.erase(std::unique(plan.m_requested_columns.begin(), plan.m_requested_columns.end()),
	                               plan.m_requested_columns.end());
	if (plan.m_rowgroups.back() >= descriptor.rowgroup_count()) {
		throw std::out_of_range("Encoded vector source selected rowgroup is out of range");
	}
	if (plan.m_requested_columns.back() >= descriptor.column_count()) {
		throw std::out_of_range("Encoded vector source selected column is out of range");
	}

	plan.m_stats.selected_rowgroup_count = plan.m_rowgroups.size();
	plan.m_stats.full_rowgroup_count     = descriptor.rowgroup_count();
	plan.m_stats.selected_column_count   = plan.m_requested_columns.size();
	plan.m_stats.full_column_count       = descriptor.column_count();
	plan.m_stats.selected_vector_ratio =
	    descriptor.rowgroup_count() == 0U
	        ? 0.0
	        : static_cast<double>(plan.m_rowgroups.size()) / static_cast<double>(descriptor.rowgroup_count());
	plan.m_stats.selected_column_ratio =
	    descriptor.column_count() == 0U
	        ? 0.0
	        : static_cast<double>(plan.m_requested_columns.size()) / static_cast<double>(descriptor.column_count());

	if (logical_bytes_by_rowgroup) {
		logical_bytes_by_rowgroup->clear();
		logical_bytes_by_rowgroup->reserve(plan.m_rowgroups.size());
	}
	const bool direct = descriptor.supports_direct_rowgroup_geometry();
	if (direct_rowgroups) {
		direct_rowgroups->clear();
		if (direct) {
			direct_rowgroups->reserve(plan.m_rowgroups.size());
		}
	}
	PageIntervals pages;
	pages.reserve(plan.m_rowgroups.size());
	vector<uint8_t>         physical_columns(descriptor.column_count());
	vector<uint8_t>         visiting(descriptor.column_count());
	vector<VectorReadRange> rowgroup_ranges;
	rowgroup_ranges.reserve(plan.m_requested_columns.size());
	for (const auto rowgroup_index : plan.m_rowgroups) {
		const auto record = descriptor.payload(rowgroup_index);
		plan.m_stats.full_rowgroup_bytes =
		    checked_add(plan.m_stats.full_rowgroup_bytes, record.payload_size, "full-rowgroup byte count");
		add_pages(pages, record.payload_offset, record.payload_size, options.page_size);
		std::fill(physical_columns.begin(), physical_columns.end(), 0U);
		const auto resolve = [&](const auto& rowgroup) {
			for (const auto column : plan.m_requested_columns) {
				add_column_dependencies(rowgroup, column, physical_columns, visiting);
			}
		};
		if (direct) {
			auto geometry = descriptor.decode_direct_rowgroup(rowgroup_index);
			resolve(geometry);
			if (direct_rowgroups) {
				direct_rowgroups->push_back(make_shared<EncodedRowgroup>(std::move(geometry)));
			}
		} else {
			resolve(*descriptor.unpack_rowgroup(rowgroup_index));
		}
		const auto column_ranges = descriptor.column_ranges(rowgroup_index);

		rowgroup_ranges.clear();
		const auto logical_start = plan.m_stats.logical_bytes;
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
			plan.m_stats.logical_bytes = checked_add(plan.m_stats.logical_bytes, range.size, "logical byte count");
			rowgroup_ranges.push_back({record.payload_offset + range.offset, range.size, rowgroup_index, range.offset});
		}
		if (logical_bytes_by_rowgroup) {
			logical_bytes_by_rowgroup->push_back(plan.m_stats.logical_bytes - logical_start);
		}
		plan.m_stats.range_count += rowgroup_ranges.size();
		std::sort(rowgroup_ranges.begin(), rowgroup_ranges.end(), [](const auto& left, const auto& right) {
			return left.backing_offset < right.backing_offset;
		});
		for (const auto& range : rowgroup_ranges) {
			if (plan.m_ranges.empty() || plan.m_ranges.back().rowgroup_index != range.rowgroup_index) {
				plan.m_ranges.push_back(range);
				continue;
			}
			auto&          previous     = plan.m_ranges.back();
			const uint64_t previous_end = previous.file_offset + previous.size;
			const uint64_t range_end    = range.file_offset + range.size;
			const bool     adjacent     = range.file_offset <= previous_end;
			const bool     same_page    = options.coalesce_ranges_on_same_page && previous.size != 0U &&
			                       (previous_end - 1U) / options.page_size == range.file_offset / options.page_size;
			if (!adjacent && !same_page) {
				plan.m_ranges.push_back(range);
				continue;
			}
			const uint64_t merged_end = std::max(previous_end, range_end);
			if (merged_end - previous.file_offset > std::numeric_limits<uint32_t>::max()) {
				throw std::overflow_error("Encoded vector source coalesced range exceeds uint32 size");
			}
			previous.size = static_cast<uint32_t>(merged_end - previous.file_offset);
		}
	}
	plan.m_stats.full_physical_page_bytes = covered_bytes(pages, options.page_size);
	// Merging adjacent ranges or gaps within one page never adds a page.
	pages.clear();
	pages.reserve(plan.m_ranges.size());
	for (const auto& range : plan.m_ranges) {
		plan.m_stats.read_bytes = checked_add(plan.m_stats.read_bytes, range.size, "read byte count");
		add_pages(pages, range.file_offset, range.size, options.page_size);
	}
	plan.m_stats.coalesced_run_count = plan.m_ranges.size();
	plan.m_stats.physical_page_bytes = covered_bytes(pages, options.page_size);
	plan.m_stats.physical_page_ratio = plan.m_stats.full_physical_page_bytes == 0U
	                                       ? 0.0
	                                       : static_cast<double>(plan.m_stats.physical_page_bytes) /
	                                             static_cast<double>(plan.m_stats.full_physical_page_bytes);
	return plan;
}

} // namespace fastlanes
