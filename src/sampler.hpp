#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

inline std::vector<std::int32_t> build_negative_table(
        const std::vector<std::uint64_t>& counts,
        const std::vector<bool>& is_connector,
        std::size_t size) {
    if (counts.size() != is_connector.size()) {
        throw std::invalid_argument("counts and is_connector have different sizes");
    }
    if (size == 0) {
        throw std::invalid_argument("negative table size must be greater than zero");
    }
    if (counts.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1) {
        throw std::invalid_argument("too many words for an int32 negative table");
    }

    std::vector<double> weights(counts.size(), 0.0);
    double total_weight = 0.0;

    for (std::size_t i = 0; i < counts.size(); ++i) {
        if (!is_connector[i] && counts[i] != 0) {
            weights[i] = std::pow(static_cast<double>(counts[i]), 0.75);
            if (!std::isfinite(weights[i])) {
                throw std::invalid_argument("invalid word weight");
            }
            total_weight += weights[i];
            if (!std::isfinite(total_weight)) {
                throw std::invalid_argument("invalid total word weight");
            }
        }
    }

    if (total_weight <= 0.0) {
        throw std::invalid_argument("no non-connector words with positive weight");
    }

    std::vector<std::int32_t> table(size);
    std::size_t word = 0;
    double cumulative = 0.0;

    while (word < weights.size() && weights[word] == 0.0) {
        ++word;
    }

    for (std::size_t i = 0; i < size; ++i) {
        const double target = (static_cast<double>(i) + 0.5) * total_weight /
                              static_cast<double>(size);

        while (word + 1 < weights.size() && target >= cumulative + weights[word]) {
            std::size_t next = word + 1;
            while (next < weights.size() && weights[next] == 0.0) {
                ++next;
            }
            if (next == weights.size()) {
                break;
            }
            cumulative += weights[word];
            word = next;
        }

        table[i] = static_cast<std::int32_t>(word);
    }

    return table;
}
