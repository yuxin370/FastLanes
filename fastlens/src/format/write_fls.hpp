#ifndef FASTLENS_FORMAT_WRITE_FLS_HPP
#define FASTLENS_FORMAT_WRITE_FLS_HPP

#include "fls/common/alias.hpp"
#include "fls/std/filesystem.hpp"

namespace fastlens::format {

// The bundled FastLanes snapshot takes an options aggregate. Newer cores
// accept the worker count directly for each write.
template <typename Connection>
void write_fls(Connection& connection, const fastlanes::path& path, fastlanes::n_t worker_count) {
	if constexpr (requires { connection.to_fls(path, worker_count); }) {
		connection.to_fls(path, worker_count);
	} else {
		connection.to_fls(path, {.worker_count = worker_count});
	}
}

} // namespace fastlens::format

#endif // FASTLENS_FORMAT_WRITE_FLS_HPP
