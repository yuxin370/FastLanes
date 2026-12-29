// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/reader/range_reader.cpp
// ────────────────────────────────────────────────────────
#include "fls/reader/range_reader.hpp"
#include "fls/io/file.hpp"
#include "fls/std/filesystem.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace fastlanes {

RangeReader::RangeReader(const path& file_path)
    : m_file(std::make_shared<File>(file_path)) {
}

void RangeReader::Read(const uint64_t   file_offset,
                       const size_t     size,
                       std::byte* const destination,
                       const size_t     destination_capacity) {
	if (destination == nullptr || size > destination_capacity) {
		throw std::invalid_argument("FastLanes range reader destination is null or too small");
	}
	const auto file_size = m_file->Size();
	if (file_offset > file_size || size > file_size - file_offset) {
		throw std::out_of_range("FastLanes range reader request exceeds file bounds");
	}
	if (size == 0) {
		return;
	}
	if (size > std::numeric_limits<uint64_t>::max() - m_stats.bytes_read) {
		throw std::overflow_error("FastLanes range reader byte counter overflow");
	}
	m_file->ReadRangeUnchecked(destination, file_offset, size);
	m_stats.bytes_read += size;
	++m_stats.pread_count;
}

} // namespace fastlanes
