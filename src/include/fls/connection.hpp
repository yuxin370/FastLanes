// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/include/fls/connection.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_CONNECTION_HPP
#define FLS_CONNECTION_HPP

#include "fls/api/api.hpp"
#include "fls/common/alias.hpp" // for up, idx_t
#include "fls/common/status.hpp"
#include "fls/footer/rowgroup_descriptor.hpp" // for Footer
#include "fls/footer/table_descriptor.hpp"
#include "fls/io/read_source.hpp"
#include "fls/reader/column_view.hpp" //
#include "fls/reader/rowgroup_reader.hpp"
#include "fls/reader/rowgroup_view.hpp" //
#include "fls/reader/segment.hpp"
#include "fls/reader/table_reader.hpp"
#include "fls/std/filesystem.hpp" // for path
#include "fls/std/span.hpp"
#include "fls/std/vector.hpp" // for vector
#include "fls/table/memory_table.hpp"
#include "fls/table/rowgroup.hpp" // for Rowgroup
#include "fls/table/table.hpp"    // for Reader
#include <optional>

namespace fastlanes {
/*--------------------------------------------------------------------------------------------------------------------*/
class Dir;
/*--------------------------------------------------------------------------------------------------------------------*/
/*--------------------------------------------------------------------------------------------------------------------*\
 * Config
\*--------------------------------------------------------------------------------------------------------------------*/
class FLS_API Config {
public:
	Config();

public:
	bool                  is_forced_schema_pool;
	vector<OperatorToken> forced_schema_pool;
	bool                  is_forced_schema;
	vector<OperatorToken> forced_schema;
	n_t                   sample_size;
	n_t                   n_vector_per_rowgroup;
	//
	fls_bool inline_footer;
	//
	bool enable_verbose;
};

/*--------------------------------------------------------------------------------------------------------------------*\
 * FLS
\*--------------------------------------------------------------------------------------------------------------------*/
class FLS_API Connection {
public:
	friend class column;
	friend class equal;
	friend class RowgroupEncoder;
	friend class Wizard;
	friend class Encoder;
	friend class CsvReader;
	friend class Rowgroup;

public:
	Connection();
	explicit Connection(const Config& config);

	Connection(const Connection&)            = delete;
	Connection& operator=(const Connection&) = delete;
	Connection(Connection&&)                 = default;
	Connection& operator=(Connection&&)      = default;

public:
	/// READ CSV
	Connection& read_csv(const path& dir_path);
	// Copies each column. With no layout, the configured vector count determines the group size.
	// Explicit sizes override that grouping and must be positive and sum to the row count.
	Connection& read_memory(span<const MemoryColumn> columns, span<const n_t> rowgroup_sizes = {});
	/// READ CSV
	Connection& read_json(const path& dir_path);
	///! read a fls file return a reader
	up<TableReader> read_fls(const path& file_path);
	up<TableReader> read_fls(ReadSource source, std::optional<ReadSource> external_descriptor = {});
	/// Prepare the loaded table and select encodings, as to_fls does implicitly.
	/// After automatic type narrowing, reload the input to force a different schema or pool.
	Connection& spell();
	/// Creates new outputs only, including any external table_descriptor.fbb and verbose JSON.
	Connection& to_fls(const path& dir_path);
	/// Encode with up to worker_count workers for this write. Zero is invalid.
	Connection& to_fls(const path& dir_path, n_t worker_count);
	//
	Status verify_fls(const path& file_path);
	Status verify_fls(const ReadSource& source);

	/**
	 *
	 */
	Connection& reset();
	/// CPU rowgroup projection is not implemented. Select columns before read_memory().
	Connection& project(const vector<idx_t>& idxs);
	///!
	[[nodiscard]] bool is_forced_schema_pool() const;
	///!
	[[nodiscard]] bool is_forced_schema() const;
	//
	[[nodiscard]] const vector<OperatorToken>& get_forced_schema_pool() const;
	/// Choose among standalone encodings compatible with each column in each rowgroup.
	Connection& force_schema_pool(const vector<OperatorToken>& operator_token);
	// API:
	// If the specified sample size exceeds the row group size, it is capped at the row group size.
	// A sample size of 0 is reserved for forcing fastlanes to use the entire row group as the sample size.
	//
	// Sets the sample size.
	// @param n_vecs The desired sample size in terms of vector count. Use 0 to default to the row group size.
	// @return Reference to the current Connection object.
	Connection& set_sample_size(n_t n_vecs);
	// API:
	// Enables verbose mode. When verbose is enabled, the table descriptor
	// is emitted in JSON format to the same file path as the “fastlanes”
	// artifact, but with a “.json” extension.
	Connection& enable_verbose();
	//
	[[nodiscard]] n_t get_sample_size() const;
	/// Require one compatible encoding per column. Invalid assignments fail during planning.
	Connection& force_schema(const vector<OperatorToken>& operator_token);
	//
	[[nodiscard]] const vector<OperatorToken>& get_forced_schema() const;
	//
	Connection& set_n_vectors_per_rowgroup(n_t n_vector_per_rowgroup);
	/// Inspect the copied input. Select and order columns before read_memory().
	/// Reload to change values. Reloading or resetting invalidates the view.
	[[nodiscard]] InputTableView get_table() const;
	//
	[[nodiscard]] fls_bool is_footer_inlined() const;
	//
	Connection& inline_footer();
	//
	string_view get_version() const;

private:
	Connection& replace_table(up<Table> table);
	void write_footer(const path& dir_path) const;

private:
	enum class Preparation { Unprepared, Ready, Cast };

	up<Config>           m_config;
	up<Table>            m_table;
	up<TableDescriptorT> m_table_descriptor;
	Preparation          m_preparation {Preparation::Unprepared};
};

constexpr static auto const* FASTLANES_FILE_NAME {"data.fls"};
constexpr static auto const* SCHEMA_FILE_NAME {"schema.json"};

FLS_API up<Connection> connect();

} // namespace fastlanes

#endif
