#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "sampler.hpp"

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "ok    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

std::vector<std::size_t> histogram(const std::vector<std::int32_t>& table, std::size_t words) {
    std::vector<std::size_t> h(words, 0);
    for (auto id : table)
        if (id >= 0 && static_cast<std::size_t>(id) < words) ++h[static_cast<std::size_t>(id)];
    return h;
}

// Cada palabra debe ocupar su parte exacta de la tabla, con una casilla de margen.
bool shares_match(const std::vector<std::uint64_t>& counts, const std::vector<bool>& connector, std::size_t size) {
    const auto table = build_negative_table(counts, connector, size);
    if (table.size() != size) return false;
    double sum = 0;
    for (std::size_t i = 0; i < counts.size(); ++i)
        if (!connector[i]) sum += std::pow(static_cast<double>(counts[i]), 0.75);
    const auto h = histogram(table, counts.size());
    std::size_t seen = 0;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        const double w = connector[i] ? 0.0 : std::pow(static_cast<double>(counts[i]), 0.75);
        if (std::abs(static_cast<double>(h[i]) - w / sum * static_cast<double>(size)) > 1.0) return false;
        seen += h[i];
    }
    return seen == size;
}

bool throws(const std::vector<std::uint64_t>& counts, const std::vector<bool>& connector, std::size_t size) {
    try {
        build_negative_table(counts, connector, size);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

int main() {
    check(shares_match({8, 1, 1}, {false, false, false}, 10000), "shares follow count^0.75 (8,1,1)");
    check(shares_match({1, 1, 1, 1}, {false, false, false, false}, 1000), "equal counts, equal shares");
    check(shares_match({100, 5, 5}, {true, false, false}, 1000), "connectors never appear");
    check(shares_match({0, 7, 3}, {false, false, false}, 1000), "zero count never appears");

    std::vector<std::uint64_t> many(50000);
    std::vector<bool> conn(50000, false);
    for (std::size_t i = 0; i < many.size(); ++i) many[i] = 1 + i * 37 % 100000;
    check(shares_match(many, conn, 1000000), "50000 words");

    check(throws({5, 5}, {true, true}, 100), "all connectors throws");
    check(throws({0, 0}, {false, false}, 100), "all zero throws");
    check(throws({1, 2}, {false, false}, 0), "size 0 throws");
    check(throws({1, 2}, {false}, 100), "different lengths throws");

    return failures == 0 ? 0 : 1;
}
