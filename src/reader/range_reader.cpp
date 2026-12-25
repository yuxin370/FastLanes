#include "fls/reader/range_reader.hpp"
#include <limits>
#include <stdexcept>

namespace fastlanes {

RangeReader::RangeReader(const std::filesystem::path& path)
    : file_(std::make_shared<fastlanes::File>(path)) {
}

void RangeReader::Read(const uint64_t   file_offset,
                       const size_t     size,
                       std::byte* const destination,
                       const size_t     destination_capacity) {
	if (destination == nullptr || size > destination_capacity) {
		throw std::invalid_argument("FastLanes range reader destination is null or too small");
	}
	const auto file_size = file_->Size();
	if (file_offset > file_size || size > file_size - file_offset) {
		throw std::out_of_range("FastLanes range reader request exceeds file bounds");
	}
	if (size == 0) {
		return;
	}
	if (size > std::numeric_limits<uint64_t>::max() - stats_.bytes_read) {
		throw std::overflow_error("FastLanes range reader byte counter overflow");
	}
	file_->ReadRangeUnchecked(destination, file_offset, size);
	stats_.bytes_read += size;
	++stats_.pread_count;
}

} // namespace fastlanes
