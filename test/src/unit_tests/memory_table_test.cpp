// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// test/src/unit_tests/memory_table_test.cpp
// ────────────────────────────────────────────────────────
#include "fls/connection.hpp"
#include "fls/reader/rowgroup_reader.hpp"
#include "fls/reader/table_reader.hpp"
#include "fls/table/memory_table.hpp"
#include "fls/table/rowgroup.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

TEST(MemoryTable, RejectsUnsafeUint64UnderDefaultCast) {
	const std::array<uint64_t, 2> values {
	    0,
	    static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1U,
	};
	const std::array<fastlanes::MemoryColumn, 1> columns {
	    fastlanes::MemoryColumn {
	        "u64",
	        std::span<const uint64_t> {values},
	    },
	};

	fastlanes::Connection connection;

	EXPECT_THROW(connection.read_memory(columns), std::runtime_error);
}

TEST(MemoryTable, ForcedSchemaCannotBypassUnsignedRangeCheck) {
	fastlanes::Connection                        connection;
	std::array<uint64_t, 1>                      values {static_cast<uint64_t>(std::numeric_limits<int64_t>::max())};
	const std::array<fastlanes::MemoryColumn, 1> columns {{{"value", std::span<const uint64_t>(values)}}};
	connection.read_memory(columns);
	const auto* previous = connection.get_table().values<uint64_t>(0, 0).data();
	++values.front();
	connection.force_schema({fastlanes::OperatorToken::EXP_UNCOMPRESSED_I64});
	EXPECT_THROW(connection.read_memory(columns), std::runtime_error);
	EXPECT_EQ(connection.get_table().values<uint64_t>(0, 0).data(), previous);
}

void check_string_roundtrip(const std::vector<std::string>&                    values,
                            const std::vector<fastlanes::n_t>&                 groups,
                            const fastlanes::vector<fastlanes::OperatorToken>& schema) {
	const std::array<fastlanes::MemoryColumn, 1> columns {{{"text", std::span(values)}}};
	const auto                                   path =
	    std::filesystem::temp_directory_path() /
	    ("fls-string-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".fls");
	fastlanes::Connection writer;
	if (!schema.empty()) {
		writer.force_schema(schema);
	}
	writer.inline_footer().read_memory(columns, groups).to_fls(path);
	fastlanes::Connection reader;
	auto                  table = reader.read_fls(path)->materialize();
	size_t                row   = 0;
	for (const auto& group : table->m_rowgroups) {
		auto& column = *std::get<fastlanes::up<fastlanes::FLSStrColumn>>(group->internal_rowgroup.front());
		for (size_t i = 0; i < group->n_tup; ++i) {
			ASSERT_LT(row, values.size());
			EXPECT_EQ(std::string(reinterpret_cast<const char*>(column.str_p_arr[i]), column.length_arr[i]),
			          values[row++]);
			EXPECT_TRUE(column.null_map_arr.empty() || !column.null_map_arr[i]);
		}
	}
	EXPECT_EQ(row, values.size());
	std::filesystem::remove(path);
}

std::filesystem::path float_path() {
	return std::filesystem::temp_directory_path() /
	       ("fls-float-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".fls");
}

template <typename T>
void check_stored_float_bits(const fastlanes::Table& table, std::span<const T> input) {
	size_t offset = 0;
	for (const auto& group : table.m_rowgroups) {
		const auto& data = std::get<fastlanes::up<fastlanes::TypedCol<T>>>(group->internal_rowgroup.at(0))->data;
		ASSERT_LE(offset + group->n_tup, input.size());
		ASSERT_LE(group->n_tup, data.size());
		for (size_t i = 0; i < group->n_tup; ++i) {
			using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
			ASSERT_EQ(std::bit_cast<Bits>(data[i]), std::bit_cast<Bits>(input[offset + i])) << "row " << offset + i;
		}
		offset += group->n_tup;
	}
	EXPECT_EQ(offset, input.size());
}

template <typename T>
void check_float_bits(const std::vector<T>&                              input,
                      std::span<const fastlanes::n_t>                    groups,
                      size_t                                             workers,
                      bool                                               explicit_plan = false,
                      const fastlanes::vector<fastlanes::OperatorToken>& pool          = {}) {
	const auto                                   name = float_path();
	const std::array<fastlanes::MemoryColumn, 1> columns {{{"value", std::span(input)}}};
	fastlanes::Connection                        writer, reader;
	if (!pool.empty()) {
		writer.force_schema_pool(pool);
	}
	writer.read_memory(columns, groups).inline_footer();
	if (explicit_plan) {
		writer.spell();
	}
	writer.to_fls(name, workers);
	auto table = reader.read_fls(name)->materialize();
	std::filesystem::remove(name);
	check_stored_float_bits<T>(*table, input);
}

template <typename T>
void check_special_floats() {
	const T inf = std::numeric_limits<T>::infinity();
	const T nan = std::numeric_limits<T>::quiet_NaN();
	check_float_bits<T>({-inf, -inf}, {}, 1);
	check_float_bits<T>({T(0), -T(0)}, {}, 1);
	check_float_bits<T>({inf, inf}, {}, 1);
	check_float_bits<T>({nan, nan}, {}, 1);

	// A run of equal-looking zeros crosses a vector boundary in the second group.
	std::vector<T> input {T(1.25), T(2.5)};
	input.resize(1026, T(0));
	input.insert(input.end(), {-T(0), inf, -inf, nan, -nan, T(9), -T(0), -T(0)});
	const std::array<fastlanes::n_t, 4> groups {2, 1025, 5, 2};
	check_float_bits<T>(input, groups, 2);
}

TEST(MemoryTable, FloatBitsRoundTrip) {
	check_special_floats<float>();
}

TEST(MemoryTable, DoubleBitsRoundTrip) {
	check_special_floats<double>();
}

template <typename T>
void check_float_reload() {
	using Token                   = fastlanes::OperatorToken;
	using Bits                    = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
	constexpr bool         single = std::is_same_v<T, float>;
	constexpr auto         alp    = single ? Token::EXP_ALP_FLT : Token::EXP_ALP_DBL;
	constexpr auto         galp   = single ? Token::EXP_GALP_FLT : Token::EXP_GALP_DBL;
	constexpr auto         raw    = single ? Token::EXP_UNCOMPRESSED_FLT : Token::EXP_UNCOMPRESSED_DBL;
	constexpr auto         wrong  = single ? Token::EXP_GALP_DBL : Token::EXP_GALP_FLT;
	const auto             nan    = std::bit_cast<Bits>(std::numeric_limits<T>::quiet_NaN());
	const auto             inf    = std::numeric_limits<T>::infinity();
	const std::array<T, 6> values {
	    T(0), -T(0), inf, -inf, std::bit_cast<T>(nan | Bits(1)), std::bit_cast<T>(nan | Bits(2))};
	const std::array<fastlanes::MemoryColumn, 1> columns {{{"value", std::span(values)}}};
	const std::array<fastlanes::n_t, 2>          layout {4, 2};
	const auto                                   file = float_path();
	for (auto token : {alp, galp, raw}) {
		SCOPED_TRACE(static_cast<int>(token));
		fastlanes::Connection writer, reader;
		writer.inline_footer().force_schema({wrong}).read_memory(columns);
		EXPECT_THROW(writer.spell(), std::invalid_argument);
		for (bool pool : {false, true}) {
			if (pool) {
				writer.force_schema_pool({wrong, token}).read_memory(columns).spell();
			} else {
				writer.force_schema({token}).read_memory(columns, layout);
			}
			writer.to_fls(file);
			{
				auto source = reader.read_fls(file);
				auto table  = source->materialize();
				ASSERT_EQ(table->m_rowgroups.size(), pool ? 1U : layout.size());
				for (size_t i = 0; i < table->m_rowgroups.size(); ++i) {
					const auto  group = source->get_rowgroup_reader(i);
					const auto* col   = group->get_descriptor().m_column_descriptors()->Get(0);
					EXPECT_EQ(col->encoding_rpn()->operator_tokens()->Get(0), token);
				}
				check_stored_float_bits<T>(*table, values);
			}
			std::filesystem::remove(file);
		}
	}
}

TEST(MemoryTable, ReloadAfterWritingReplacesLayoutAndPreservesFloatingPointBits) {
	check_float_reload<float>();
	check_float_reload<double>();
}

template <typename T>
void check_float_plans() {
	using Token                   = fastlanes::OperatorToken;
	constexpr bool       single   = std::is_same_v<T, float>;
	constexpr auto       rle      = single ? Token::EXP_RLE_FLT_U16 : Token::EXP_RLE_DBL_U16;
	constexpr auto       cross    = single ? Token::EXP_CROSS_RLE_FLT : Token::EXP_CROSS_RLE_DBL;
	constexpr auto       constant = single ? Token::EXP_CONSTANT_FLT : Token::EXP_CONSTANT_DBL;
	constexpr auto       raw      = single ? Token::EXP_UNCOMPRESSED_FLT : Token::EXP_UNCOMPRESSED_DBL;
	const std::vector<T> zeros {T(1.5), T(0), -T(0), T(2.5)};
	const std::array<fastlanes::MemoryColumn, 1> columns {{{"value", std::span(zeros)}}};
	const std::array<fastlanes::n_t, 2>          groups {2, 2};
	for (bool explicit_plan : {false, true}) {
		SCOPED_TRACE(explicit_plan);
		check_float_bits<T>(zeros, {}, 1, explicit_plan);
		for (auto token : {rle, cross}) {
			const auto            path = float_path();
			fastlanes::Connection writer;
			writer.force_schema({token}).read_memory(columns).inline_footer();
			EXPECT_THROW((explicit_plan ? writer.spell() : writer).to_fls(path), std::invalid_argument);
			EXPECT_FALSE(std::filesystem::exists(path));
		}
		check_float_bits<T>({T(1.5), T(1.5)}, {}, 1, explicit_plan, {constant, raw});
		check_float_bits<T>({T(1.5), T(2.5)}, {}, 1, explicit_plan, {constant, raw});
		check_float_bits<T>({T(0), -T(0), T(1.5), T(2.5)}, groups, 2, explicit_plan, {constant, raw});
	}
	check_float_bits<T>({T(1.5), T(1.5), T(1.5), T(2.5)}, groups, 2, true, {constant, rle});

	const auto                                   path = float_path();
	const std::array<T, 4>                       mixed {T(1.5), T(1.5), T(1.5), T(2.5)};
	const std::array<fastlanes::MemoryColumn, 1> other {{{"value", std::span(mixed)}}};
	fastlanes::Connection                        writer;
	writer.read_memory(other, groups).inline_footer().spell().force_schema_pool({constant});
	EXPECT_THROW(writer.to_fls(path, 2), std::invalid_argument);
	EXPECT_FALSE(std::filesystem::exists(path));
	writer.force_schema_pool({raw}).spell().read_memory(columns).spell().force_schema({rle});
	EXPECT_THROW(writer.to_fls(path), std::invalid_argument);
	EXPECT_FALSE(std::filesystem::exists(path));
	writer.force_schema({raw}).spell().force_schema_pool({constant});
	EXPECT_THROW(writer.to_fls(path), std::invalid_argument);
	EXPECT_FALSE(std::filesystem::exists(path));
}

TEST(MemoryTable, FloatPlanningAndConstantPool) {
	check_float_plans<float>();
}

TEST(MemoryTable, DoublePlanningAndConstantPool) {
	check_float_plans<double>();
}

TEST(MemoryTable, InputViewsAreReadOnlyAndReloadReplacesThePlan) {
	std::array<double, 2>                        values {0.0, 0.0};
	const std::array<fastlanes::MemoryColumn, 1> columns {{{"d", std::span<const double>(values)}}};
	fastlanes::Connection                        writer, reader;
	writer.read_memory(columns).inline_footer();
	const auto view = writer.get_table();
	static_assert(std::is_same_v<decltype(view.values<double>(0, 0)[0]), const double&>);
	writer.spell();
	values[1] = -0.0;
	ASSERT_EQ(view.values<double>(0, 0).size(), values.size());
	EXPECT_EQ(std::bit_cast<uint64_t>(view.values<double>(0, 0)[1]), std::bit_cast<uint64_t>(0.0));
	for (const auto value : {-0.0, 2.5}) {
		values[1]       = value;
		const auto path = float_path();
		writer.read_memory(columns).spell().set_sample_size(1).to_fls(path);
		auto table = reader.read_fls(path)->materialize();
		std::filesystem::remove(path);
		const auto& data =
		    std::get<fastlanes::up<fastlanes::dbl_col_t>>(table->GetRowgroup(0).internal_rowgroup[0])->data;
		EXPECT_EQ(std::bit_cast<uint64_t>(data[1]), std::bit_cast<uint64_t>(value));
	}
}

TEST(MemoryTable, UnsupportedProjectionLeavesPreparedInputUnchanged) {
	const std::array<double, 2>                  values {1.5, 2.5};
	const std::array<fastlanes::MemoryColumn, 1> columns {{{"d", std::span(values)}}};
	fastlanes::Connection                        writer, reader;
	writer.read_memory(columns).inline_footer().spell();
	EXPECT_THROW(writer.project({0}), std::runtime_error);
	const auto path = float_path();
	writer.to_fls(path);
	EXPECT_TRUE((writer.get_table() == *reader.read_fls(path)->materialize()).is_equal);
	std::filesystem::remove(path);
}

TEST(MemoryTable, MixedPoolFiltersEachNonconstantColumnRegardlessOfOrder) {
	using Token = fastlanes::OperatorToken;
	const std::array<double, 2>                  values {1.5, 2.5};
	const std::array<int64_t, 2>                 integers {7, 9};
	const std::array<fastlanes::MemoryColumn, 2> columns {{{"d", std::span(values)}, {"i", std::span(integers)}}};
	for (const fastlanes::vector<Token>& pool :
	     {fastlanes::vector<Token> {Token::EXP_UNCOMPRESSED_DBL, Token::EXP_UNCOMPRESSED_I64},
	      fastlanes::vector<Token> {Token::EXP_UNCOMPRESSED_I64, Token::EXP_UNCOMPRESSED_DBL},
	      fastlanes::vector<Token> {Token::EXP_CONSTANT_I64,
	                                Token::EXP_UNCOMPRESSED_DBL,
	                                Token::EXP_CONSTANT_DBL,
	                                Token::EXP_UNCOMPRESSED_I64}}) {
		const auto            path = float_path();
		fastlanes::Connection writer, reader;
		writer.force_schema_pool(pool).read_memory(columns).inline_footer().spell().to_fls(path);
		auto table = reader.read_fls(path)->materialize();
		std::filesystem::remove(path);
		EXPECT_TRUE((writer.get_table() == *table).is_equal);
	}
}

TEST(MemoryTable, WrongTokenFailsDuringPlanningAndCanBeCorrectedAtSamePath) {
	using Token = fastlanes::OperatorToken;
	const std::array<double, 2>                  values {1.5, 2.5};
	const std::array<fastlanes::MemoryColumn, 1> columns {{{"price", std::span(values)}}};
	const auto                                   path = float_path();
	fastlanes::Connection                        writer, reader;
	writer.read_memory(columns).inline_footer();
	writer.force_schema_pool({Token::EXP_UNCOMPRESSED_I64});
	EXPECT_THROW(writer.to_fls(path), std::invalid_argument);
	EXPECT_FALSE(std::filesystem::exists(path));
	writer.force_schema({Token::EXP_UNCOMPRESSED_I64});
	try {
		writer.spell();
		FAIL() << "Accepted an integer encoding for a double column";
	} catch (const std::invalid_argument& error) {
		const std::string message = error.what();
		EXPECT_NE(message.find("price"), std::string::npos);
		EXPECT_NE(message.find("EXP_UNCOMPRESSED_I64"), std::string::npos);
	}
	EXPECT_THROW(writer.to_fls(path), std::invalid_argument);
	EXPECT_FALSE(std::filesystem::exists(path));
	writer.force_schema({Token::EXP_UNCOMPRESSED_DBL}).to_fls(path);
	auto table = reader.read_fls(path)->materialize();
	std::filesystem::remove(path);
	EXPECT_TRUE((writer.get_table() == *table).is_equal);
}

TEST(MemoryTable, ReplanningRejectsIncompatiblePhysicalTypesBeforeWriting) {
	using Token                                       = fastlanes::OperatorToken;
	const auto                                   path = float_path();
	const std::array<int16_t, 2>                 small {1, 2};
	const std::array<fastlanes::MemoryColumn, 1> integers {{{"i", std::span(small)}}};
	fastlanes::Connection                        writer;
	writer.read_memory(integers).inline_footer().spell().force_schema({Token::EXP_UNCOMPRESSED_I16});
	EXPECT_THROW(writer.to_fls(path), std::invalid_argument);
	EXPECT_FALSE(std::filesystem::exists(path));

	const std::array<double, 2>                  values {1.5, 1.5};
	const std::array<fastlanes::MemoryColumn, 1> doubles {{{"d", std::span(values)}}};
	writer.read_memory(doubles);
	for (auto token : {Token::EXP_CONSTANT_FLT, Token::EXP_CONSTANT_I64}) {
		writer.force_schema({token});
		EXPECT_THROW(writer.to_fls(path), std::invalid_argument);
		EXPECT_FALSE(std::filesystem::exists(path));
	}
	writer.force_schema({Token::EXP_CONSTANT_DBL}).spell().to_fls(path);
	fastlanes::Connection reader;
	auto                  table = reader.read_fls(path)->materialize();
	std::filesystem::remove(path);
	EXPECT_EQ(std::get<fastlanes::up<fastlanes::dbl_col_t>>(table->GetRowgroup(0).internal_rowgroup[0])->data[0], 1.5);
}

TEST(MemoryTable, ParallelPlanningRejectsNonconstantSecondGroupAndCanReplan) {
	using Token                                       = fastlanes::OperatorToken;
	const auto                                   path = float_path();
	const std::array<double, 4>                  values {1.5, 1.5, 2.0, 3.0};
	const std::array<fastlanes::MemoryColumn, 1> columns {{{"d", std::span(values)}}};
	const std::array<fastlanes::n_t, 2>          groups {2, 2};
	fastlanes::Connection                        writer, reader;
	writer.read_memory(columns, groups).inline_footer().force_schema_pool({Token::EXP_CONSTANT_DBL});
	EXPECT_THROW(writer.to_fls(path, 2), std::invalid_argument);
	EXPECT_FALSE(std::filesystem::exists(path));

	writer.force_schema_pool({Token::EXP_CONSTANT_DBL, Token::EXP_UNCOMPRESSED_DBL}).to_fls(path, 2);
	EXPECT_TRUE((writer.get_table() == *reader.read_fls(path)->materialize()).is_equal);
	std::filesystem::remove(path);
}

TEST(MemoryTable, ConstantPoolChecksEachColumnsTypeAndValues) {
	using Token                                       = fastlanes::OperatorToken;
	const auto                                   path = float_path();
	const std::array<double, 2>                  values {1.5, 2.5};
	const std::array<int64_t, 2>                 integers {7, 7};
	const std::array<fastlanes::MemoryColumn, 2> columns {{{"d", std::span(values)}, {"i", std::span(integers)}}};
	fastlanes::Connection                        writer, reader;
	writer.force_schema_pool({Token::EXP_CONSTANT_I64, Token::EXP_CONSTANT_DBL, Token::EXP_UNCOMPRESSED_DBL})
	    .read_memory(columns)
	    .inline_footer()
	    .spell()
	    .to_fls(path);
	auto table = reader.read_fls(path)->materialize();
	std::filesystem::remove(path);
	const auto& group = table->GetRowgroup(0).internal_rowgroup;
	for (size_t i = 0; i < values.size(); ++i) {
		EXPECT_EQ(std::get<fastlanes::up<fastlanes::dbl_col_t>>(group[0])->data[i], values[i]);
		EXPECT_EQ(std::get<fastlanes::up<fastlanes::TypedCol<int64_t>>>(group[1])->data[i], integers[i]);
	}
}

TEST(MemoryTable, RejectsMissingOrWrongSizeConstantPayload) {
	const std::array<double, 1>                  values {1.5};
	const std::array<fastlanes::MemoryColumn, 1> columns {{{"value", std::span(values)}}};
	fastlanes::Connection                        reader;
	const auto                                   path = float_path();
	reader.read_memory(columns).inline_footer().to_fls(path);
	auto table = fastlanes::make_table_descriptor(*reader.read_fls(path)->materialize());
	std::filesystem::remove(path);
	auto& group                       = *table->m_rowgroup_descriptors.front();
	group.m_size                      = 0;
	auto& col                         = *group.m_column_descriptors.front();
	col.encoding_rpn->operator_tokens = {fastlanes::OperatorToken::EXP_CONSTANT_DBL};
	const fastlanes::ReadSource empty {std::span<const std::byte> {}};
	const auto                  check = [&] {
        const auto  descriptor = fastlanes::TableDescriptorHandle::FromNative(*table);
        const auto& rowgroup   = *descriptor->m_rowgroup_descriptors()->Get(0);
        EXPECT_THROW(fastlanes::RowgroupReader(empty, rowgroup, reader), std::runtime_error);
	};
	col.max->binary_data.resize(sizeof(float));
	check();
	col.max->binary_data.clear();
	check();
	col.max.reset();
	check();
}

TEST(MemoryTable, SignedZeroColumnsAreDistinctAndUnsafeForcedEncodingsFailBeforeWriting) {
	using Token = fastlanes::OperatorToken;
	const std::array<double, 3>                  negative {1.5, -0.0, 0.0};
	const std::array<double, 3>                  positive {1.5, 0.0, 0.0};
	const std::array<fastlanes::MemoryColumn, 2> columns {
	    {{"a", std::span<const double>(negative)}, {"b", std::span<const double>(positive)}}};
	const auto path =
	    std::filesystem::temp_directory_path() /
	    ("fls-zeros-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".fls");
	fastlanes::Connection forced, pool;
	forced.force_schema({Token::EXP_RLE_DBL_U16, Token::EXP_UNCOMPRESSED_DBL}).read_memory(columns);
	EXPECT_THROW(forced.inline_footer().to_fls(path), std::invalid_argument);
	EXPECT_FALSE(std::filesystem::exists(path));
	pool.force_schema_pool({Token::EXP_RLE_DBL_U16}).read_memory(columns);
	EXPECT_THROW(pool.inline_footer().to_fls(path), std::invalid_argument);
	EXPECT_FALSE(std::filesystem::exists(path));

	fastlanes::Connection writer, reader;
	writer.read_memory(columns).inline_footer().to_fls(path);
	auto table = reader.read_fls(path)->materialize();
	std::filesystem::remove(path);
	const auto& decoded = table->m_rowgroups.at(0)->internal_rowgroup;
	for (size_t i = 0; i < columns.size(); ++i) {
		const auto& data = std::get<fastlanes::up<fastlanes::TypedCol<double>>>(decoded.at(i))->data;
		EXPECT_EQ(std::bit_cast<uint64_t>(data.at(1)), std::bit_cast<uint64_t>(i == 0 ? -0.0 : 0.0));
	}
}

TEST(MemoryTable, EmptyStringsRoundTrip) {
	using Token = fastlanes::OperatorToken;
	const std::vector<std::vector<std::string>> inputs {
	    {{""}}, {"", "", ""}, {"one", "", "three", ""}, {"", "", "abc", ""}};
	for (const auto& values : inputs) {
		std::vector<fastlanes::n_t> groups {values.size()};
		if (values.size() > 1) {
			groups = {1, values.size() - 1};
		}
		check_string_roundtrip(values, groups, {});
		for (const auto token : {Token::EXP_UNCOMPRESSED_STR,
		                         Token::EXP_FSST,
		                         Token::EXP_FSST12,
		                         Token::EXP_FSST_DICT_STR_FFOR_U08,
		                         Token::EXP_FSST12_DICT_STR_FFOR_U08}) {
			SCOPED_TRACE(::testing::Message() << "rows=" << values.size() << " token=" << static_cast<int>(token));
			check_string_roundtrip(values, groups, {token});
		}
	}
}

TEST(MemoryTable, ForcedStringConstantRoundTrips) {
	check_string_roundtrip({"", "", "same", "same"}, {2, 2}, {fastlanes::OperatorToken::EXP_CONSTANT_STR});
}

TEST(MemoryTable, DictionaryBeyondInitialSegmentCapacityRoundTrips) {
	std::vector<std::string> values;
	for (unsigned i = 0; i < 96; ++i) {
		values.push_back(std::string(1024, static_cast<char>('a' + i % 26)) + std::to_string(i));
	}
	for (const auto token : {fastlanes::OperatorToken::EXP_FSST_DICT_STR_FFOR_U08,
	                         fastlanes::OperatorToken::EXP_FSST12_DICT_STR_FFOR_U08}) {
		check_string_roundtrip(values, {values.size()}, {token});
	}
}

TEST(MemoryTable, UncompressedIntegersAcrossVectorBoundary) {
	std::vector<int32_t> values(fastlanes::CFG::VEC_SZ + 1, -1);
	values.front() = std::numeric_limits<int32_t>::min();
	values.back()  = std::numeric_limits<int32_t>::max();
	const std::array<fastlanes::MemoryColumn, 1> columns {{{"value", std::span<const int32_t>(values)}}};
	const auto                                   file =
	    std::filesystem::temp_directory_path() /
	    ("fls-int-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".fls");
	fastlanes::Connection writer, reader;
	writer.force_schema({fastlanes::OperatorToken::EXP_UNCOMPRESSED_I32})
	    .read_memory(columns)
	    .inline_footer()
	    .to_fls(file);
	auto table = reader.read_fls(file)->materialize();
	std::filesystem::remove(file);
	const auto& group = table->GetRowgroup(0);
	const auto& data  = std::get<fastlanes::up<fastlanes::col_i32>>(group.internal_rowgroup.front())->data;
	ASSERT_EQ(group.n_tup, values.size());
	ASSERT_GE(data.size(), values.size());
	EXPECT_TRUE(std::equal(values.begin(), values.end(), data.begin()));
}

TEST(MemoryTable, UncompressedStringsAcrossVectorBoundary) {
	std::vector<std::string> values(fastlanes::CFG::VEC_SZ + 3);
	// An odd byte count leaves the following length segment unaligned.
	values.front()                 = "abc";
	values[fastlanes::CFG::VEC_SZ] = "xy";
	check_string_roundtrip(values, {values.size() - 1, 1}, {fastlanes::OperatorToken::EXP_UNCOMPRESSED_STR});
}

TEST(MemoryTable, AcceptsUint16Columns) {
	const std::array<uint16_t, 3>                values {0, 1024, 65535};
	const std::array<fastlanes::MemoryColumn, 1> columns {
	    fastlanes::MemoryColumn {
	        "u16",
	        std::span<const uint16_t> {values},
	    },
	};

	fastlanes::Connection connection;

	EXPECT_NO_THROW(connection.read_memory(columns));
}

TEST(MemoryTable, UsesExplicitRowgroupTupleCounts) {
	const std::array<int32_t, 5>                 values {1, 2, 3, 4, 5};
	const std::array<fastlanes::MemoryColumn, 1> columns {
	    fastlanes::MemoryColumn {
	        "i32",
	        std::span<const int32_t> {values},
	    },
	};
	const std::array<fastlanes::n_t, 3> rowgroups {2, 1, 2};

	fastlanes::Connection connection;
	connection.read_memory(columns, rowgroups);

	const auto table = connection.get_table();
	ASSERT_EQ(table.get_n_rowgroups(), rowgroups.size());
	for (size_t rowgroup_idx = 0; rowgroup_idx < rowgroups.size(); ++rowgroup_idx) {
		EXPECT_EQ(table.row_count(rowgroup_idx), rowgroups[rowgroup_idx]);
	}
}

TEST(MemoryTable, RejectsExplicitRowgroupTupleCountMismatch) {
	const std::array<int32_t, 3>                 values {1, 2, 3};
	const std::array<fastlanes::MemoryColumn, 1> columns {
	    fastlanes::MemoryColumn {
	        "i32",
	        std::span<const int32_t> {values},
	    },
	};
	const std::array<fastlanes::n_t, 2> rowgroups {1, 1};

	fastlanes::Connection connection;
	EXPECT_THROW(connection.read_memory(columns, rowgroups), std::runtime_error);
}

TEST(MemoryTable, InvalidSizesPreserveThePreviouslyLoadedTable) {
	const std::array<int32_t, 1>                 value {42};
	const std::array<fastlanes::MemoryColumn, 1> columns {{{"value", std::span<const int32_t>(value)}}};

	fastlanes::Connection connection;
	connection.read_memory(columns);
	const auto* original = connection.get_table().values<int32_t>(0, 0).data();

	connection.set_n_vectors_per_rowgroup(std::numeric_limits<fastlanes::n_t>::max());
	EXPECT_THROW(connection.read_memory(columns), std::overflow_error);
	connection.set_n_vectors_per_rowgroup(1);
	const std::array<fastlanes::n_t, 2> sizes {std::numeric_limits<fastlanes::n_t>::max(), 2};
	EXPECT_THROW(connection.read_memory(columns, sizes), std::runtime_error);
	EXPECT_EQ(connection.get_table().values<int32_t>(0, 0).data(), original);
}

TEST(MemoryTable, CopyFailurePreservesTableAndSchema) {
	const std::array<int32_t, 1>                      values {42};
	const std::array<fastlanes::MemoryColumn, 1>      original {{{"value", std::span(values)}}};
	const fastlanes::vector<fastlanes::OperatorToken> schema {fastlanes::OperatorToken::EXP_UNCOMPRESSED_I32};
	fastlanes::Connection                             connection;
	connection.force_schema(schema).read_memory(original);
	const auto*                                  previous = connection.get_table().values<int32_t>(0, 0).data();
	const std::array<std::string, 2>             strings {"valid",
                                              std::string(fastlanes::CFG::String::max_bytes_per_string + 1, 'x')};
	const std::array<fastlanes::MemoryColumn, 1> replacement {{{"s", std::span(strings)}}};
	const std::array<fastlanes::n_t, 2>          counts {1, 1};
	EXPECT_THROW(connection.read_memory(replacement, counts), std::runtime_error);
	EXPECT_EQ(connection.get_table().values<int32_t>(0, 0).data(), previous);
	EXPECT_EQ(connection.get_forced_schema(), schema);
	EXPECT_TRUE(connection.is_forced_schema());
}

TEST(MemoryTable, ReusesConnectionGroupingAndSchemaAcrossLoads) {
	const fastlanes::n_t                              rows = fastlanes::CFG::VEC_SZ + 1;
	const std::vector<int64_t>                        values(rows, 42);
	const std::array<fastlanes::MemoryColumn, 1>      columns {{{"value", std::span(values)}}};
	const fastlanes::vector<fastlanes::OperatorToken> schema {fastlanes::OperatorToken::EXP_UNCOMPRESSED_I64};
	fastlanes::Connection                             connection;
	connection.set_n_vectors_per_rowgroup(1).force_schema_pool(schema).read_memory(columns);
	ASSERT_EQ(connection.get_table().get_n_rowgroups(), 2U);
	ASSERT_TRUE(connection.is_forced_schema_pool());
	EXPECT_EQ(connection.get_forced_schema_pool(), schema);
	connection.force_schema(schema);
	const std::array<fastlanes::n_t, 1> layout {rows};
	connection.read_memory(columns, layout);
	ASSERT_EQ(connection.get_table().get_n_rowgroups(), 1U);
	EXPECT_EQ(connection.get_table().row_count(0), rows);
	connection.read_memory(columns);
	EXPECT_EQ(connection.get_table().get_n_rowgroups(), 2U);
	EXPECT_TRUE(connection.is_forced_schema());
	EXPECT_EQ(connection.get_forced_schema(), schema);
	EXPECT_TRUE(connection.is_forced_schema_pool());
	EXPECT_EQ(connection.get_forced_schema_pool(), schema);
}

TEST(MemoryTable, MissingNullMapRemainsValidBeyondLegacy64VectorBoundary) {
	constexpr size_t     row_count = 65U * fastlanes::CFG::VEC_SZ + 17U;
	std::vector<int16_t> values(row_count);
	for (size_t row = 0; row < values.size(); ++row) {
		values[row] = static_cast<int16_t>(static_cast<int>((row * 17U) % 257U) - 128);
	}
	const std::array<fastlanes::MemoryColumn, 1> columns {
	    fastlanes::MemoryColumn {
	        "i16",
	        std::span<const int16_t> {values},
	    },
	};
	const std::array<fastlanes::n_t, 1> rowgroups {row_count};
	fastlanes::Connection               writer;
	writer.set_n_vectors_per_rowgroup(66)
	    .force_schema({fastlanes::OperatorToken::EXP_FFOR_I16})
	    .read_memory(columns, rowgroups);
	ASSERT_EQ(writer.get_table().get_n_rowgroups(), 1U);
	auto null_map = writer.get_table().null_map(0, 0);
	null_map.PointTo(0);
	const auto* first_zero_vector = null_map.NullMap();
	null_map.PointTo(64);
	const auto* boundary_zero_vector = null_map.NullMap();
	EXPECT_EQ(boundary_zero_vector, first_zero_vector);
	for (size_t row = 0; row < fastlanes::CFG::VEC_SZ; ++row) {
		ASSERT_EQ(boundary_zero_vector[row], 0U);
	}

	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto path   = std::filesystem::temp_directory_path() /
	                  ("fastlanes_memory_table_large_rowgroup_" + std::to_string(suffix) + ".fls");
	writer.inline_footer().to_fls(path);

	fastlanes::Connection reader_connection;
	auto                  decoded = reader_connection.read_fls(path)->materialize();
	const auto&           decoded_column =
	    std::get<fastlanes::up<fastlanes::col_i16>>(decoded->GetRowgroup(0).internal_rowgroup.front());
	ASSERT_NE(decoded_column, nullptr);
	ASSERT_GE(decoded_column->data.size(), values.size());
	EXPECT_TRUE(std::equal(values.begin(), values.end(), decoded_column->data.begin()));

	std::filesystem::remove(path);
}

TEST(MemoryTable, DefaultWizardRoundTripsFastLensRowgroupBoundaries) {
	for (const fastlanes::n_t vectors : {64U, 128U, 256U}) {
		const fastlanes::n_t                large_group = vectors * fastlanes::CFG::VEC_SZ;
		const std::array<fastlanes::n_t, 2> groups {large_group, 3};
		std::vector<int16_t>                values(large_group + 3);
		for (size_t i = 0; i < values.size(); ++i)
			values[i] = static_cast<int16_t>(static_cast<int>(i % 29) + 1000);
		const std::array<fastlanes::MemoryColumn, 1> cols {{{"dct", std::span<const int16_t>(values)}}};
		const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
		const auto file =
		    std::filesystem::temp_directory_path() / ("fls_default_large_" + std::to_string(stamp) + ".fls");
		fastlanes::Connection writer, reader;
		writer.set_n_vectors_per_rowgroup(vectors).read_memory(cols, groups).inline_footer().to_fls(file);
		auto table = reader.read_fls(file)->materialize();
		ASSERT_EQ(table->m_rowgroups.size(), 2U);
		size_t offset = 0;
		for (size_t i = 0; i < groups.size(); ++i) {
			const auto& group = *table->m_rowgroups[i];
			ASSERT_EQ(group.n_tup, groups[i]);
			const auto& actual = std::get<fastlanes::up<fastlanes::col_i16>>(group.internal_rowgroup.at(0))->data;
			ASSERT_GE(actual.size(), groups[i]);
			const auto expected = std::span(values).subspan(offset, groups[i]);
			EXPECT_TRUE(std::equal(expected.begin(), expected.end(), actual.begin()));
			offset += groups[i];
		}
		std::filesystem::remove(file);
	}
}

} // namespace
