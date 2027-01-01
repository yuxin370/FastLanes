// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/connection.cpp
// ────────────────────────────────────────────────────────
#include "fls/connection.hpp" // for Connection
#include "fls/cfg/cfg.hpp"
#include "fls/common/alias.hpp"     // for make_unique<>, n_t, idx_t, fls_bool, FLS_TRUE
#include "fls/common/status.hpp"    // for Status
#include "fls/encoder/encoder.hpp"  // for Encoder
#include "fls/file/file_footer.hpp" // for FileFooter
#include "fls/file/file_header.hpp" // for FileHeader
#include "fls/flatbuffers/flatbuffers.hpp"
#include "fls/footer/operator_token_generated.h"
#include "fls/info.hpp"
#include "fls/json/fls_json.hpp"       // for JSON
#include "fls/reader/csv_reader.hpp"   // for CSVReader
#include "fls/reader/json_reader.hpp"  // for JSONReader
#include "fls/reader/table_reader.hpp" // for TableReader
#include "fls/std/filesystem.hpp"      // for std::filesystem::directory_iterator, begin, path
#include "fls/std/string.hpp"          // for std::string
#include "fls/std/vector.hpp"          // for fastlanes::vector
#include "fls/table/rowgroup.hpp"      // for Rowgroup
#include "fls/table/table.hpp"         // for Table
#include "fls/wizard/wizard.hpp"       // for Wizard
#include "parallel_rowgroups.hpp"
#include <atomic>
#include <algorithm>                   // for std::ranges::none_of
#include <cstdint>                     // for uint64_t
#include <filesystem>
#include <memory>    // for std::make_unique, unique_ptr
#include <stdexcept> // for std::runtime_error

namespace fastlanes {

Connection::Connection() {
	m_config = make_unique<Config>();
}

Connection::Connection(const Config& config) {
	m_config = make_unique<Config>(config);
}

Connection& Connection::replace_table(up<Table> table) {
	m_table       = std::move(table);
	m_preparation = Preparation::Unprepared;
	m_table_descriptor.reset();
	return *this;
}

Connection& Connection::read_csv(const path& dir_path) {
	return replace_table(CsvReader::Read(dir_path, *this));
}

Connection& Connection::read_json(const path& dir_path) {
	return replace_table(JsonReader::Read(dir_path, *this));
}

up<TableReader> Connection::read_fls(const path& file_path) {
	FileSystem::check_if_file_exists(file_path);

	// init
	return make_unique<TableReader>(file_path, *this);
}

bool prepare_rowgroup(Rowgroup& rowgroup, const Config& config) {
	// init
	rowgroup.Init();

	rowgroup.Finalize();
	rowgroup.GetStatistics();

	const bool cast = !config.is_forced_schema && !config.is_forced_schema_pool && rowgroup.Cast();

	// Populate bimap after Cast, so it reflects the final (possibly cast) column types
	rowgroup.PopulateBiMap();
	return cast;
}

up<Connection> connect() {
	return make_unique<Connection>();
}

void Connection::plan(n_t worker_count) {
	if (m_table == nullptr) {
		throw std::runtime_error("Data is not loaded.");
	}

	// Finalization and frequency counting modify the table. Replanning must not repeat them.
	if (m_preparation == Preparation::Unprepared) {
		std::atomic<bool> cast {false};
		try {
			detail::parallel_rowgroups(m_table->get_n_rowgroups(), worker_count, [&](n_t index) {
				if (prepare_rowgroup(*m_table->m_rowgroups[index], *m_config)) {
					cast.store(true, std::memory_order_relaxed);
				}
			});
		} catch (...) {
			// Partially finalized rowgroups cannot be prepared again.
			reset();
			throw;
		}
		m_preparation = cast ? Preparation::Cast : Preparation::Ready;
	} else if (m_preparation == Preparation::Cast && (is_forced_schema() || is_forced_schema_pool())) {
		throw std::invalid_argument("Reload the input before forcing an encoding after automatic type conversion");
	}
	// A completed write adds file-specific segment offsets and operands to the plan.
	if (!m_table_descriptor || m_table_descriptor->m_table_binary_size != 0) {
		m_table_descriptor = Wizard::Spell(*this, worker_count);
	}
}

Connection& Connection::spell() {
	plan(1);
	return *this;
}

Connection& Connection::to_fls(const path& file_path) {
	return to_fls(file_path, 1);
}

Connection& Connection::to_fls(const path& file_path, n_t worker_count) {
	if (worker_count == 0) {
		throw std::invalid_argument("worker_count must be positive");
	}
	if (exists(file_path)) {
		throw std::runtime_error("Fastlanes file already exists at: " + file_path.string());
	}

	plan(worker_count);
	Encoder::write_file(*this, file_path, worker_count);

	return *this;
}

Status Connection::verify_fls(const path& file_path) {
	FileHeader file_header {};
	FileHeader::Load(file_header, file_path);

	if (file_header.magic_bytes != Info::get_magic_bytes()) {
		return Status::Error(Status::ErrorCode::ERR_5_INVALID_MAGIC_BYTES);
	}

	if (constexpr auto versions = Info::get_all_versions();
	    std::none_of(versions.begin(), versions.end(), [&](uint64_t v) { return file_header.version == v; })) {
		return Status::Error(Status::ErrorCode::ERR_6_INVALID_VERSION_BYTES);
	}

	FileFooter file_footer {};
	FileFooter::Load(file_footer, file_path);

	if (file_footer.magic_bytes != Info::get_magic_bytes()) {
		return Status::Error(Status::ErrorCode::ERR_5_INVALID_MAGIC_BYTES);
	}

	return Status::Ok();
}

Connection& Connection::reset() {
	return replace_table(nullptr);
}

Connection& Connection::project(const vector<idx_t>& idxs) {
	if (m_table == nullptr) {
		throw std::runtime_error("Data is not loaded.");
	}
	return replace_table(m_table->Project(idxs));
}

bool Connection::is_forced_schema_pool() const {
	return m_config->is_forced_schema_pool;
}

bool Connection::is_forced_schema() const {
	return m_config->is_forced_schema;
}

const vector<OperatorToken>& Connection::get_forced_schema_pool() const {
	//
	return m_config->forced_schema_pool;
}

Connection& Connection::force_schema_pool(const vector<OperatorToken>& operator_token) {
	m_table_descriptor.reset();
	// A new pool replaces any per-column override, which otherwise takes precedence.
	m_config->is_forced_schema      = false;
	m_config->is_forced_schema_pool = true;

	m_config->forced_schema_pool = operator_token;

	return *this;
}

Connection& Connection::force_schema(const vector<OperatorToken>& operator_token) {
	m_table_descriptor.reset();
	m_config->is_forced_schema = true;

	m_config->forced_schema = operator_token;

	return *this;
}

const vector<OperatorToken>& Connection::get_forced_schema() const {
	//
	return m_config->forced_schema;
}

Connection& Connection::set_n_vectors_per_rowgroup(n_t n_vector_per_rowgroup) {
	m_config->n_vector_per_rowgroup = n_vector_per_rowgroup;
	return *this;
}

Connection& Connection::set_sample_size(n_t n_vecs) {
	m_table_descriptor.reset();
	m_config->sample_size = n_vecs;
	return *this;
}

Connection& Connection::enable_verbose() {
	m_config->enable_verbose = true;

	return *this;
}

n_t Connection::get_sample_size() const {
	return m_config->sample_size;
}

Table& Connection::get_table() const {
	//
	return *m_table;
}

fls_bool Connection::is_footer_inlined() const {
	return m_config->inline_footer;
}

Connection& Connection::inline_footer() {
	m_config->inline_footer = FLS_TRUE;

	return *this;
}

string_view Connection::get_version() const {
	return Info::get_version();
}

/*--------------------------------------------------------------------------------------------------------------------*\
 * Config
\*--------------------------------------------------------------------------------------------------------------------*/

Config::Config()
    : is_forced_schema_pool(false)
    , is_forced_schema(false)
    , sample_size(CFG::SAMPLER::SAMPLE_SIZE)
    , n_vector_per_rowgroup(CFG::RowGroup::N_VECTORS_PER_ROWGROUP)
    , inline_footer(CFG::Footer::IS_INLINED)
    , enable_verbose(CFG::Defaults::ENABLE_VERBOSE) {
}

} // namespace fastlanes
