// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/include/fls/table/table.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_TABLE_TABLE_HPP
#define FLS_TABLE_TABLE_HPP

#include "fls/api/api.hpp"
#include "fls/common/alias.hpp"
#include "fls/std/span.hpp"
#include "fls/std/vector.hpp"
#include "fls/table/rowgroup.hpp"
#include <fls/std/string.hpp>

namespace fastlanes {
/*--------------------------------------------------------------------------------------------------------------------*/
class Connection;
/*--------------------------------------------------------------------------------------------------------------------*/
class FLS_API TableComparisonResult {
public:
	bool   is_equal {true};
	n_t    first_failed_rowgroup_idx {0};
	n_t    first_failed_column_idx {0};
	n_t    first_failed_row_idx {0};
	string description;
};

class FLS_API Table {
public:
	Table(const Connection& connection);

	~Table();
	Table(const Table&)            = delete;
	Table& operator=(const Table&) = delete;
	Table(Table&&)                 = delete;
	Table& operator=(Table&&)      = delete;

public:
	n_t get_n_rowgroups() const;

public:
	//
	[[nodiscard]] up<Table> Project(const vector<idx_t>& idxs);
	//
	[[nodiscard]] Rowgroup& GetRowgroup(n_t idx);
	//
	TableComparisonResult operator==(const Table& other_table) const;

public:
	vector<up<Rowgroup>> m_rowgroups;
	const Connection&    m_connection;
};

// const Table& alone would still allow writes through the owning pointers.
// Reloading the connection invalidates this view. A cast also invalidates column spans.
class InputTableView {
public:
	explicit InputTableView(const Table& table)
	    : m_table(table) {
	}

	[[nodiscard]] n_t get_n_rowgroups() const {
		return m_table.get_n_rowgroups();
	}

	[[nodiscard]] n_t row_count(n_t group) const {
		return m_table.m_rowgroups.at(group)->n_tup;
	}

	template <typename T>
	[[nodiscard]] span<const T> values(n_t group, n_t column) const {
		const auto& rg  = *m_table.m_rowgroups.at(group);
		const auto& col = std::get<up<TypedCol<T>>>(rg.internal_rowgroup.at(column));
		return {col->data.data(), rg.n_tup};
	}

	[[nodiscard]] NullMapView null_map(n_t group, n_t column) const {
		return NullMapView(m_table.m_rowgroups.at(group)->internal_rowgroup.at(column));
	}

	TableComparisonResult operator==(const Table& other) const {
		return m_table == other;
	}

private:
	const Table& m_table;
};
} // namespace fastlanes

#endif // FLS_TABLE_TABLE_HPP
