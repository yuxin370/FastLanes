#ifndef FASTLENS_FORMAT_READ_COLUMNS_HPP
#define FASTLENS_FORMAT_READ_COLUMNS_HPP

#include "fls/connection.hpp"
#include "fls/table/memory_table.hpp"
#include <span>

namespace fastlens::format {

// The bundled core takes its grouping and schema through a per-load aggregate.
template <typename Connection>
Connection& read_columns(Connection&                              connection,
                         std::span<const fastlanes::MemoryColumn> columns,
                         fastlanes::n_t                           vectors,
                         std::span<const fastlanes::n_t>          groups = {}) {
	if constexpr (requires { connection.read_memory(columns, groups); }) {
		return connection.set_n_vectors_per_rowgroup(vectors).read_memory(columns, groups);
	} else {
		return connection.read_memory({columns},
		                              {.n_vectors_per_rowgroup = vectors,
		                               .force_schema           = connection.is_forced_schema(),
		                               .forced_schema          = connection.get_forced_schema(),
		                               .rowgroup_n_tuples      = groups});
	}
}

} // namespace fastlens::format

#endif // FASTLENS_FORMAT_READ_COLUMNS_HPP
