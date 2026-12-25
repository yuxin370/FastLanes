#include <fastlens/stable.hpp>
#include <cstdint>
#include <iostream>

int main() {
    fastlens::Reader reader("signal.fls");
    auto table = reader.decompress();
    auto values = table.rowgroup(0).column(0).values<int16_t>();
    std::cout << "FastLens groups " << table.rowgroup_count()
              << ", first " << values.front() << '\n';
    return table.rowgroup_count() == 2 && values.size() == 1024
           && values.front() == -300 ? 0 : 1;
}
