// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// test/src/fls_reader_tests/file_range_test.cpp
// ────────────────────────────────────────────────────────
#include "data/test.hpp"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/verifier.h"
#include "fls/connection.hpp"
#include "fls/cor/lyt/buf.hpp"
#include "fls/file/file_header.hpp"
#include "fls/footer/table_descriptor.hpp"
#include "fls/io/io.hpp"
#include "fls/io/read_source.hpp"
#include "fls/reader/range_reader.hpp"
#include "fls/reader/vector_read_plan.hpp"
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace fastlanes {

TEST(ReadSourceTest, ColumnPlanCountsLogicalBytesAndDistinctPagesBeforeAndAfterCoalescing) {
	// Physical order is 2, 0. They share page 2, and group 1 has no payload.
	struct Source final : EncodedVectorSource {
		size_t rowgroup_count() const noexcept override {
			return 3;
		}
		size_t column_count() const noexcept override {
			return 4;
		}
		size_t descriptor_bytes() const noexcept override {
			return 0;
		}
		void release_resident_pages() const noexcept override {
		}
		bool supports_direct_rowgroup_geometry() const noexcept override {
			return false;
		}
		EncodedRowgroup decode_direct_rowgroup(size_t) const override {
			throw std::logic_error("unavailable");
		}
		EncodedPayloadRange payload(size_t index) const override {
			constexpr EncodedPayloadRange groups[] {{9216, 1536, 1024}, {0, 0, 1024}, {0, 9216, 1024}};
			return groups[index];
		}
		std::vector<EncodedColumnRange> column_ranges(size_t index) const override {
			if (index == 1) {
				return std::vector<EncodedColumnRange>(4);
			}
			return {
			    {0, 512}, {512, 512}, index == 0 ? EncodedColumnRange {1024, 512} : EncodedColumnRange {8192, 256}, {}};
		}
		std::unique_ptr<RowgroupDescriptorT> unpack_rowgroup(size_t) const override {
			auto group = std::make_unique<RowgroupDescriptorT>();
			for (size_t i = 0; i < column_count(); ++i) {
				auto column                           = std::make_unique<ColumnDescriptorT>();
				column->encoding_rpn                  = std::make_unique<RPNT>();
				column->encoding_rpn->operator_tokens = {OperatorToken::EXP_UNCOMPRESSED_I16};
				group->m_column_descriptors.push_back(std::move(column));
			}
			auto& alias           = *group->m_column_descriptors.back()->encoding_rpn;
			alias.operator_tokens = {OperatorToken::EXP_EQUAL};
			alias.operand_tokens  = {0};
			return group;
		}
	} source;
	std::vector<uint64_t> logical;
	for (bool coalesce : {true, false}) {
		const auto plan = compile_vector_read_plan(source, {2, 0, 1, 2}, {3, 2, 2}, {4096, coalesce}, &logical);
		EXPECT_EQ(logical, (std::vector<uint64_t> {1024, 0, 768}));
		EXPECT_EQ(plan.stats().logical_bytes, 1792U);
		EXPECT_EQ(plan.stats().read_bytes, coalesce ? 2304U : 1792U);
		EXPECT_EQ(plan.stats().physical_page_bytes, 2U * 4096U);
		EXPECT_EQ(plan.stats().full_physical_page_bytes, 3U * 4096U);
		ASSERT_EQ(plan.ranges().size(), coalesce ? 3U : 4U);
		EXPECT_EQ(plan.ranges().front().size, coalesce ? 1536U : 512U);
	}
}

TEST(ReadSourceTest, VerifiesDescriptorsBeyondTheDefaultTableBudget) {
	flatbuffers::FlatBufferBuilder                       builder;
	std::vector<flatbuffers::Offset<RowgroupDescriptor>> groups;
	const auto                                           count = flatbuffers::Verifier::Options {}.max_tables;
	groups.reserve(count);
	for (size_t i = 0; i < count; ++i) {
		groups.push_back(CreateRowgroupDescriptor(builder));
	}
	builder.Finish(CreateTableDescriptor(builder, builder.CreateVector(groups)));
	const auto*           data = builder.GetBufferPointer();
	flatbuffers::Verifier default_verifier(data, builder.GetSize());
	EXPECT_FALSE(VerifyTableDescriptorBuffer(default_verifier));
	vector<uint8_t> bytes(data, data + builder.GetSize());
	auto            handle = TableDescriptorHandle::FromBytes(bytes);
	ASSERT_EQ(handle->m_rowgroup_descriptors()->size(), count);
	bytes.at(0) = 0xff;
	EXPECT_THROW(TableDescriptorHandle::FromBytes(std::move(bytes)), std::runtime_error);
}

TEST(ReadSourceTest, FileAndMemoryShareCheckedRangeContract) {
	const path    filename(test_dataset::VALID_FLS);
	std::ifstream stream(filename, std::ios::binary);
	ASSERT_TRUE(stream);
	std::vector<char> bytes {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
	ASSERT_GE(bytes.size(), 9U);
	io file   = make_unique<File>(filename);
	io memory = make_unique<ExternalMemory>(std::as_writable_bytes(std::span(bytes)));
	{
		auto&                handle = *std::get<up<File>>(file);
		Buf                  buf(bytes.size());
		std::vector<uint8_t> dst(bytes.size() + 2, 0x7f);
		buf.Swap(dst.data() + 1);
		buf.SetSize(2);
		handle.ReadRange(buf, 3, 5);
		EXPECT_EQ(std::memcmp(dst.data() + 1, bytes.data() + 3, 5), 0);
		EXPECT_EQ(buf.Size(), 2U);
		handle.Read(buf);
		EXPECT_EQ(buf.data(), dst.data() + 1);
		EXPECT_EQ(buf.Size(), 2U);
		EXPECT_EQ(std::memcmp(dst.data() + 1, bytes.data(), bytes.size()), 0);
		EXPECT_EQ(dst.front(), 0x7f);
		EXPECT_EQ(dst.back(), 0x7f);
	}
	for (const io* input : {&file, &memory}) {
		EXPECT_EQ(IO::get_size(*input), bytes.size());
		Buf                  buf(bytes.size());
		std::vector<uint8_t> active(bytes.size() + 2, 0x7f);
		buf.Swap(active.data() + 1);
		buf.SetSize(2);
		IO::range_read(*input, buf, 3, 5);
		ASSERT_EQ(buf.Size(), 2U);
		EXPECT_EQ(buf.data(), active.data() + 1);
		EXPECT_EQ(std::memcmp(buf.data(), bytes.data() + 3, 5), 0);
		IO::read(*input, buf);
		EXPECT_EQ(buf.Size(), 2U);
		EXPECT_EQ(active.front(), 0x7f);
		EXPECT_EQ(active.back(), 0x7f);
		EXPECT_EQ(std::memcmp(buf.data(), bytes.data(), bytes.size()), 0);
		char dst {};
		IO::range_read(*input, &dst, 8, 1);
		EXPECT_EQ(dst, bytes[8]);
		EXPECT_THROW(IO::range_read(*input, &dst, bytes.size(), 1), std::runtime_error);
		EXPECT_THROW(IO::range_read(*input, &dst, 1, std::numeric_limits<n_t>::max()), std::runtime_error);
		EXPECT_THROW(IO::range_read(*input, nullptr, 0, 1), std::invalid_argument);
		EXPECT_NO_THROW(IO::range_read(*input, nullptr, bytes.size(), 0));
	}
	for (const auto source :
	     {ReadSource(*std::get<up<File>>(file)), ReadSource(*std::get<up<ExternalMemory>>(memory))}) {
		Buf owned(1);
		source.ReadRange(owned, 1, 8);
		ASSERT_EQ(owned.Size(), 8U);
		EXPECT_EQ(std::memcmp(owned.data(), bytes.data() + 1, 8), 0);
		Buf                    borrowed(4);
		std::array<uint8_t, 6> guards {9, 0, 0, 0, 0, 7};
		borrowed.Swap(guards.data() + 1);
		source.ReadRange(borrowed, 2, 4);
		EXPECT_EQ(borrowed.Size(), 4U);
		EXPECT_EQ(borrowed.data(), guards.data() + 1);
		EXPECT_THROW(source.ReadRange(borrowed, 0, 5), std::runtime_error);
		EXPECT_EQ(guards.front(), 9U);
		EXPECT_EQ(guards.back(), 7U);

		Buf   view(8);
		auto* owned_data = view.data();
		view.Swap(borrowed);
		ASSERT_EQ(view.Capacity(), borrowed.Capacity());
		source.ReadRange(view, 1, 4);
		EXPECT_THROW(source.ReadRange(view, 0, 5), std::runtime_error);
		EXPECT_EQ(view.Size(), 4U);
		EXPECT_EQ(view.data(), guards.data() + 1);
		EXPECT_EQ(std::memcmp(guards.data() + 1, bytes.data() + 1, 4), 0);
		EXPECT_EQ(guards.front(), 9U);
		EXPECT_EQ(guards.back(), 7U);
		view.Reset();
		EXPECT_EQ(view.Capacity(), 8U);
		EXPECT_EQ(view.data(), owned_data);
	}
}

namespace {
struct TempDirectory {
	path dir = fs::temp_directory_path() /
	           ("fls_read_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
	TempDirectory() {
		fs::create_directory(dir);
	}
	~TempDirectory() {
		std::error_code ec;
		fs::remove_all(dir, ec);
	}
};
std::vector<char> bytes_from(const path& name) {
	std::ifstream input(name, std::ios::binary);
	return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}
} // namespace

TEST(ReadSourceTest, ValidatesHeaderBeforeReadingEitherDescriptor) {
	TempDirectory                     temp;
	const std::array<int16_t, 4>      values {1, 2, 3, 4};
	const std::array<MemoryColumn, 1> columns {{{"value", std::span<const int16_t>(values)}}};
	const std::array<n_t, 2>          groups {2, 2};
	for (bool inlined : {false, true}) {
		SCOPED_TRACE(inlined);
		const auto name = temp.dir / (inlined ? "inline.fls" : "external.fls");
		Connection writer, reader;
		if (inlined)
			writer.inline_footer();
		writer.read_memory(columns, groups).to_fls(name);
		auto                      data = bytes_from(name);
		const auto                desc = inlined ? std::vector<char> {} : bytes_from(temp.dir / "table_descriptor.fbb");
		std::optional<ReadSource> external;
		if (!inlined)
			external.emplace(std::as_bytes(std::span(desc)));

		const ReadSource source(std::as_bytes(std::span(data)));
		ASSERT_TRUE(reader.verify_fls(name).success);
		ASSERT_TRUE(reader.verify_fls(source).success);
		ASSERT_EQ(reader.read_fls(name)->materialize()->m_rowgroups.size(), 2U);
		ASSERT_EQ(reader.read_fls(source, external)->materialize()->m_rowgroups.size(), 2U);

		for (const size_t offset : {offsetof(FileHeader, magic_bytes), offsetof(FileHeader, version)}) {
			data.at(offset) ^= 0x40;
			std::ofstream(name, std::ios::binary).write(data.data(), static_cast<std::streamsize>(data.size()));
			const auto code = offset == 0 ? Status::ErrorCode::ERR_5_INVALID_MAGIC_BYTES
			                              : Status::ErrorCode::ERR_6_INVALID_VERSION_BYTES;
			EXPECT_EQ(reader.verify_fls(name).code, code);
			EXPECT_EQ(reader.verify_fls(source).code, code);
			EXPECT_THROW(reader.read_fls(name), std::runtime_error);
			EXPECT_THROW(reader.read_fls(source, external), std::runtime_error);
			data.at(offset) ^= 0x40;
		}
	}
}

TEST(ReadSourceTest, RangeReaderTracksFileChangesAndNonemptyReads) {
	TempDirectory temp;
	const auto    name = temp.dir / "range.bin";
	std::ofstream(name, std::ios::binary) << "ab";
	RangeReader              reader(name);
	std::array<std::byte, 2> bytes {};
	reader.Read(2, 0, bytes.data(), bytes.size());
	EXPECT_EQ(reader.stats().pread_count, 0U);
	EXPECT_THROW(reader.Read(3, 0, bytes.data(), bytes.size()), std::out_of_range);
	reader.Read(0, 2, bytes.data(), bytes.size());
	std::ofstream(name, std::ios::binary | std::ios::app) << "cd";
	reader.Read(2, 2, bytes.data(), bytes.size());
	EXPECT_EQ(std::memcmp(bytes.data(), "cd", 2), 0);
	fs::resize_file(name, 1);
	EXPECT_THROW(reader.Read(0, 2, bytes.data(), bytes.size()), std::out_of_range);
	EXPECT_EQ(reader.stats().pread_count, 2U);
	EXPECT_EQ(reader.stats().bytes_read, 4U);
}

TEST(ReadSourceTest, SizeGrowthPartialEofAndSharedPositionalReads) {
	TempDirectory     temp;
	const auto        name = temp.dir / "data.bin";
	std::vector<char> data(2048);
	for (size_t i = 0; i < data.size(); ++i)
		data[i] = static_cast<char>(i % 251);
	std::ofstream(name, std::ios::binary).write(data.data(), 1024);
	File file(name);

	ASSERT_EQ(file.Size(), 1024U);
	std::array<char, 4> tail {0, 0, 7, 8};
	EXPECT_THROW(file.ReadRangeUnchecked(tail.data(), 1022, tail.size()), std::runtime_error);
	EXPECT_EQ(tail[0], data[1022]);
	EXPECT_EQ(tail[1], data[1023]);
	EXPECT_EQ(tail[2], 7);
	std::ofstream(name, std::ios::binary | std::ios::app).write(data.data() + 1024, 1024);
	ASSERT_EQ(file.Size(), 2048U);
	file.ReadRange(tail.data(), 1022, 4);
	EXPECT_EQ(std::memcmp(tail.data(), data.data() + 1022, 4), 0);
	EXPECT_THROW(file.ReadRangeUnchecked(tail.data(), std::numeric_limits<n_t>::max(), 1), std::overflow_error);
	std::vector<char>                  got(1400);
	std::vector<FileScatterReadTarget> parts;
	for (auto& c : got)
		parts.push_back({&c, 1});
	std::array<char, 256> other {};
	std::thread           reader([&] { file.ReadRange(other.data(), 7, other.size()); });
	auto                  count = file.ReadScatterUnchecked(parts, 13);
	reader.join();
	EXPECT_GT(count, 0U);
	EXPECT_EQ(std::memcmp(got.data(), data.data() + 13, got.size()), 0);
	EXPECT_EQ(std::memcmp(other.data(), data.data() + 7, other.size()), 0);
}

TEST(ReadSourceTest, BorrowedBufferWritesUseActiveCapacity) {
	const std::array<uint8_t, 8> data {1, 2, 3, 4, 5, 6, 7, 8};
	for (const n_t borrowed_capacity : {4U, 8U}) {
		Buf source(borrowed_capacity);
		Buf view(12 - borrowed_capacity);
		view.Swap(source);
		view.Append(data.data(), borrowed_capacity);
		EXPECT_EQ(view.Size(), borrowed_capacity);
		EXPECT_EQ(std::memcmp(source.data(), data.data(), borrowed_capacity), 0);
		EXPECT_THROW(view.Append(data.data(), 1), std::length_error);

		view.Swap(source);
		EXPECT_THROW(view.Append(data.data(), borrowed_capacity + 1), std::length_error);
		EXPECT_THROW(view.GetFixedSizeArray<i08_pt>(borrowed_capacity + 1), std::length_error);
		view.Advance(borrowed_capacity);
		EXPECT_THROW(view.Advance(1), std::length_error);
		EXPECT_EQ(view.Size(), borrowed_capacity);
	}
}

TEST(ReadSourceTest, BufferBoundsRejectOffsetsPastCapacity) {
	Buf           buf(4);
	const uint8_t value = 1;
	buf.UnsafeAdvance(5);
	EXPECT_THROW(buf.Append(&value, 1), std::length_error);
	EXPECT_THROW(buf.Advance(1), std::length_error);
	EXPECT_EQ(buf.Size(), 5U);
#ifndef NDEBUG
	EXPECT_DEATH(buf.UnsafeAppend(&value, 0), "Failed:");
	buf.Reset();
	buf.Advance(1);
	EXPECT_DEATH(buf.UnsafeAppend(&value, std::numeric_limits<n_t>::max()), "Failed:");
#endif
}

TEST(ReadSourceTest, EmptyBatchesDoNotOpenTheFile) {
	TempDirectory                            temp;
	File                                     file(temp.dir / "missing.bin");
	std::array<FileScatterReadTarget, 1>     scatter {{{nullptr, 0}}};
	const std::array<FileRangeReadTarget, 2> targets {{{nullptr, 7, 0}, {nullptr, 13, 0, scatter}}};
	EXPECT_NO_THROW(file.ReadRangesUnchecked({}));
	EXPECT_NO_THROW(file.ReadRangesUnchecked(targets));
	scatter.front().size = 1;
	EXPECT_THROW(file.ReadRangesUnchecked(targets), std::invalid_argument);
	const std::array<FileRangeReadTarget, 1> overflow {{{nullptr, std::numeric_limits<n_t>::max(), 0}}};
	EXPECT_THROW(file.ReadRangesUnchecked(overflow), std::overflow_error);
}

TEST(ReadSourceTest, BatchedRangesReuseBuffersAndHandleScatterLimits) {
	TempDirectory     temp;
	const auto        name = temp.dir / "batch.bin";
	std::vector<char> data(2048);
	for (size_t i = 0; i < data.size(); ++i) {
		data[i] = static_cast<char>(i % 251);
	}
	std::ofstream(name, std::ios::binary).write(data.data(), static_cast<std::streamsize>(data.size()));
	File                                 file(name);
	char                                 direct {}, last {};
	std::array<char, 2>                  first {};
	std::array<FileScatterReadTarget, 2> small_scatter {{{first.data(), first.size()}, {&last, 1}}};
	std::array<FileRangeReadTarget, 2>   ranges {{{&direct, 8, 1}, {nullptr, 0, 3, small_scatter}}};
	file.ReadRangesUnchecked(ranges);
	EXPECT_EQ(direct, data[8]);
	EXPECT_EQ(first[0], data[0]);
	EXPECT_EQ(first[1], data[1]);
	EXPECT_EQ(last, data[2]);
	ranges[1].size = 4;
	EXPECT_THROW(file.ReadRangesUnchecked(ranges), std::invalid_argument);

	std::array<char, 257>            result {};
	std::vector<FileRangeReadTarget> targets;
	for (size_t i = 0; i < result.size(); ++i) {
		targets.push_back({&result[i], i * 7 % data.size(), 1});
	}
	std::vector<char>                  scattered(1400);
	std::vector<FileScatterReadTarget> scatter {{nullptr, 0}};
	for (auto& c : scattered) {
		scatter.push_back({&c, 1});
	}
	scatter.push_back({nullptr, 0});
	targets.push_back({nullptr, 13, scattered.size(), scatter});
	targets.push_back({nullptr, 0, 0});
	EXPECT_NO_THROW(file.ReadRangesUnchecked({}));
	for (int iteration = 0; iteration < 2; ++iteration) {
		result.fill(0);
		file.ReadRangesUnchecked(targets);
		for (size_t i = 0; i < result.size(); ++i) {
			EXPECT_EQ(result[i], data[i * 7 % data.size()]);
		}
		EXPECT_EQ(std::memcmp(scattered.data(), data.data() + 13, scattered.size()), 0);
	}
	const std::array<FileRangeReadTarget, 1> overflow {{{result.data(), std::numeric_limits<n_t>::max(), 1}}};
	EXPECT_THROW(file.ReadRangesUnchecked(overflow), std::overflow_error);
	const std::array<FileRangeReadTarget, 1> invalid_scatter {{{nullptr, 0, scattered.size() + 1, scatter}}};
	EXPECT_THROW(file.ReadRangesUnchecked(invalid_scatter), std::invalid_argument);
	const std::array<FileRangeReadTarget, 1> past_eof {{{result.data(), data.size() - 2, result.size()}}};
	EXPECT_THROW(file.ReadRangesUnchecked(past_eof), std::runtime_error);
	EXPECT_NO_THROW(file.ReadRangesUnchecked(targets));
	EXPECT_EQ(result.front(), data.front());
}

TEST(ReadSourceTest, ChildOwnsPayloadAndDescriptorAfterBorrowedSourcesExpire) {
	TempDirectory temp;
	const auto    csv_dir = temp.dir / "input";
	fs::create_directory(csv_dir);
	std::ofstream(csv_dir / "schema.json") << R"({"columns":[{"name":"value","type":"FLS_I32"}]})";
	{
		std::ofstream csv(csv_dir / "values.csv");
		for (size_t i = 0; i < 2 * CFG::VEC_SZ; ++i)
			csv << i << '\n';
	}
	for (bool inlined : {false, true}) {
		const auto name = temp.dir / (inlined ? "inline.fls" : "external.fls");
		Config     config;
		config.n_vector_per_rowgroup = 1;
		config.inline_footer         = inlined ? FLS_TRUE : FLS_FALSE;
		Connection writer(config), reader;
		writer.read_csv(csv_dir).to_fls(name);
		auto               file_reader = reader.read_fls(name);
		auto               expected    = file_reader->materialize();
		up<RowgroupReader> child;
		{
			const auto data = bytes_from(name);
			ReadSource source(std::as_bytes(std::span(data)));
			ASSERT_TRUE(reader.verify_fls(source).success);
			up<TableReader> table;
			if (inlined)
				table = reader.read_fls(source);
			else {
				EXPECT_THROW(reader.read_fls(source), std::invalid_argument);
				const auto desc = bytes_from(temp.dir / "table_descriptor.fbb");
				table           = reader.read_fls(source, ReadSource(std::as_bytes(std::span(desc))));
			}
			for (const auto* input : {file_reader.get(), table.get()}) {
				EXPECT_THROW((void)input->get_rowgroup_reader(2), std::out_of_range);
				EXPECT_THROW((void)(*input)[n_t {1} << 32], std::out_of_range);
			}
			auto from_memory = table->materialize();
			EXPECT_TRUE((*expected == *from_memory).is_equal);
			child = table->get_rowgroup_reader(1);
		}
		EXPECT_TRUE((expected->GetRowgroup(1) == *child->materialize()).is_equal);
	}
}
} // namespace fastlanes
