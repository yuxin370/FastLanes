// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/include/fls/gpu/reader.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_READER_HPP
#define FLS_GPU_READER_HPP

#include "fls/gpu/options.hpp"
#include "fls/gpu/table.hpp"
#include <cstddef>
#include <filesystem>

namespace fastlanes::gpu {

class Reader {
public:
	explicit Reader(std::filesystem::path fls_path);
	~Reader();

	Reader(Reader&&) noexcept;
	Reader& operator=(Reader&&) noexcept;

	Reader(const Reader&)            = delete;
	Reader& operator=(const Reader&) = delete;

	[[nodiscard]] size_t                       rowgroup_count() const;
	[[nodiscard]] Table                        decompress(const DecompressOptions& options = {}) const;
	[[nodiscard]] const std::filesystem::path& path() const noexcept;

private:
	std::filesystem::path fls_path_;
};

} // namespace fastlanes::gpu

#endif // FLS_GPU_READER_HPP
