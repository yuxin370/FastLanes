// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// test/src/unit_tests/csv_reader_test.cpp
// ────────────────────────────────────────────────────────
#include "fls/common/alias.hpp"
#include "fls/common/assert.hpp"
#include "fls/connection.hpp"
#include "fls/csv/csv-parser/parser.hpp"
#include "fls/csv/csv.hpp"
#include "gtest/gtest.h"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>

namespace fastlanes {
class Dir;

class CsvTester : public ::testing::Test {};

TEST_F(CsvTester, TEST_LAST_COLUMN_EMPTY) {
	std::istringstream   csv_stream {"|||\n"};
	constexpr char       DELIMITER  = '|';
	constexpr char       TERMINATOR = '\n';
	aria::csv::CsvParser parser     = aria::csv::CsvParser(csv_stream).delimiter(DELIMITER).terminator(TERMINATOR);

	for (auto& tuple : parser) {
		ASSERT_EQ(tuple.size(), 4);
	}
}

TEST_F(CsvTester, FsstDecodesScannedAndDeltaOffsetsInRowOrder) {
	const auto dir = fs::temp_directory_path() /
	                 ("fls-fsst-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
	fs::create_directory(dir);
	std::ofstream(dir / "schema.json") << R"({"columns":[{"name":"text","type":"FLS_STR"}]})";
	const auto value = [](size_t row) {
		return "text_" + std::to_string(row % 97);
	};
	{
		std::ofstream csv(dir / "data.csv");
		for (size_t i = 0; i < CFG::VEC_SZ; ++i) {
			csv << value(i) << '\n';
		}
	}
	for (const auto token : {OperatorToken::EXP_FSST,
	                         OperatorToken::EXP_FSST12,
	                         OperatorToken::EXP_FSST_DELTA,
	                         OperatorToken::EXP_FSST12_DELTA}) {
		SCOPED_TRACE(static_cast<int>(token));
		const auto file = dir / (std::to_string(static_cast<int>(token)) + ".fls");
		Connection writer, reader;
		writer.inline_footer().read_csv(dir).force_schema({token}).to_fls(file);
		auto table = reader.read_fls(file)->materialize();
		ASSERT_EQ(table->m_rowgroups.size(), 1U);
		const auto& group = *table->m_rowgroups.front();
		ASSERT_EQ(group.n_tup, CFG::VEC_SZ);
		const auto& col = *std::get<up<FLSStrColumn>>(group.internal_rowgroup.front());
		for (size_t i = 0; i < group.n_tup; ++i) {
			EXPECT_EQ(std::string(reinterpret_cast<const char*>(col.str_p_arr[i]), col.length_arr[i]), value(i));
		}
	}
	fs::remove_all(dir);
}

TEST_F(CsvTester, SignedZerosSurviveAutomaticEncoding) {
	const auto dir = fs::temp_directory_path() /
	                 ("fls-zero-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
	fs::create_directory(dir);
	std::ofstream(dir / "schema.json") << R"({"columns":[{"name":"value","type":"FLS_DBL"}]})";
	std::ofstream(dir / "data.csv") << "0.0\n-0.0\n";
	Connection writer, reader;
	const auto file = dir / "zeros.fls";
	writer.inline_footer().read_csv(dir).to_fls(file);
	auto        table  = reader.read_fls(file)->materialize();
	const auto& values = std::get<up<dbl_col_t>>(table->GetRowgroup(0).internal_rowgroup.at(0))->data;
	EXPECT_EQ(values.at(0), 0.0);
	EXPECT_EQ(values.at(1), 0.0);
	EXPECT_FALSE(std::signbit(values[0]));
	EXPECT_TRUE(std::signbit(values[1]));
	fs::remove_all(dir);
}

// Test case for reading CSV data from a file.
// Disable csv reader test for now
// TODO fix this
// TEST_F(CsvTester, read) {
// 	const std::string file_path = FLS_CMAKE_SOURCE_DIR "/test/csv/extracted_columns_subarrays.csv";
// 	std::ifstream     file_stream(file_path);
//
// 	constexpr char DELIMITER  = '|';
// 	constexpr char TERMINATOR = '\n';
//
// 	aria::csv::CsvParser parser = aria::csv::CsvParser(file_stream).delimiter(DELIMITER).terminator(TERMINATOR);
//
// 	// Iterate through parsed rows and verify the column count.
// 	n_t n_lines {0};
// 	for (auto& tuple : parser) {
// 		std::cout << n_lines << "|";
// 		for (auto& val : tuple) {
// 			std::cout << val << "|";
// 		}
// 		std::cout << std::endl;
// 		ASSERT_LE(n_lines, 1024) << n_lines; // Adjust this as per your test data expectations.
// 		n_lines++;
// 	}
//
// 	std::cout << n_lines;
//
// 	file_stream.close(); // Close the file stream after usage.
// }

} // namespace fastlanes
