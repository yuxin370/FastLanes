#ifndef FASTLENS_FORMAT_COMPACT_SHARD_READER_HPP
#define FASTLENS_FORMAT_COMPACT_SHARD_READER_HPP

#include "fls/reader/range_reader.hpp"
#include "fls/reader/vector_read_plan.hpp"
#include "format/compact_descriptor_v3.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace fastlens::format {

struct CompactRowgroupBacking {
	uint32_t               rowgroup_index = 0U;
	std::vector<std::byte> bytes;
};

struct CompactShardReadResult {
	std::vector<CompactRowgroupBacking> rowgroups;
	fastlanes::RangeReaderStats         io;
};

class CompactShardReader {
public:
	explicit CompactShardReader(const std::filesystem::path& shard_path);
	[[nodiscard]] const CompactDescriptorV3& descriptor() const noexcept {
		return descriptor_;
	}
	[[nodiscard]] fastlanes::VectorReadPlan Plan(const std::vector<uint32_t>&            rowgroups,
	                                             const std::vector<uint8_t>&             coefficients,
	                                             const fastlanes::VectorReadPlanOptions& options = {}) const;
	CompactShardReadResult                  Read(const fastlanes::VectorReadPlan& plan);

private:
	CompactDescriptorV3    descriptor_;
	fastlanes::RangeReader range_reader_;
};

} // namespace fastlens::format

#endif // FASTLENS_FORMAT_COMPACT_SHARD_READER_HPP
