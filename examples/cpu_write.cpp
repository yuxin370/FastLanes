#include <fls/connection.hpp>
#include <fls/reader/range_reader.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <span>

int main() {
    std::array<int16_t, 2048> values{};
    for (int i = 0; i < 2048; ++i)
        values[i] = static_cast<int16_t>(i % 601 - 300);
    const std::array<fastlanes::MemoryColumn, 1> columns{{
        {"signal", std::span<const int16_t>(values)}
    }};
    const std::array<fastlanes::n_t, 2> groups{1024, 1024};
    fastlanes::Connection writer;
    writer.force_schema({fastlanes::OperatorToken::EXP_FFOR_I16})
          .read_memory(columns, groups).inline_footer().to_fls("signal.fls", 2);

    fastlanes::RangeReader file("signal.fls");
    std::array<std::byte, 16> bytes{};
    file.Read(0, bytes.size(), bytes.data(), bytes.size());
    if (file.stats().bytes_read != bytes.size()) return 1;

    fastlanes::Connection reader;
    auto table = reader.read_fls("signal.fls")->materialize();
    size_t offset = 0;
    for (const auto& group : table->m_rowgroups) {
        const auto& col = *std::get<fastlanes::up<fastlanes::col_i16>>(
            group->internal_rowgroup.at(0));
        if (group->n_tup != 1024 || offset + group->n_tup > values.size()) return 2;
        if (!std::equal(col.data.begin(), col.data.begin() + group->n_tup,
                        values.begin() + offset)) return 3;
        offset += group->n_tup;
    }
    std::cout << "CPU rows " << offset << ", first " << values.front() << '\n';
    return offset == values.size() ? 0 : 4;
}
