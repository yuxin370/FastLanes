// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/include/fls/reader/range_reader.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_READER_RANGE_READER_HPP
#define FLS_READER_RANGE_READER_HPP

#include "fls/common/alias.hpp"
#include "fls/io/file.hpp"
#include "fls/std/filesystem.hpp"
#include <cstddef>
#include <cstdint>

namespace fastlanes {

struct RangeReaderStats {
	uint64_t bytes_read  = 0U;
	uint64_t pread_count = 0U; // Successful nonempty range reads.
};

// Copies share the file handle but keep independent request counters.
class FLS_API RangeReader {
public:
	explicit RangeReader(const path& file_path);
	void Read(uint64_t file_offset, size_t size, std::byte* destination, size_t destination_capacity);
	[[nodiscard]] const RangeReaderStats& stats() const noexcept {
		return m_stats;
	}

private:
	sp<File>         m_file;
	RangeReaderStats m_stats;
};

} // namespace fastlanes

#endif // FLS_READER_RANGE_READER_HPP
