// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/include/fls/encoder/encoder.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_ENCODER_ENCODER_HPP
#define FLS_ENCODER_ENCODER_HPP

#include "fls/api/api.hpp"
#include "fls/common/alias.hpp"
#include "fls/std/filesystem.hpp"

namespace fastlanes {
/*--------------------------------------------------------------------------------------------------------------------*/
class Connection;
class File;
/*--------------------------------------------------------------------------------------------------------------------*/

class FLS_API Encoder {
public:
	static void encode(const Connection& connection, const path& file_path);
	static void encode(const Connection& connection, const path& file_path, n_t worker_count);

private:
	friend class Connection;
	static void write_file(Connection& connection, const path& file_path, n_t worker_count);
	static void encode(const Connection& connection, File& output, n_t worker_count);
};
} // namespace fastlanes

#endif // FLS_ENCODER_ENCODER_HPP
