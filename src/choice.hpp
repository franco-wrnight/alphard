#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

// P(i) = exp(score_i / T) / suma. Se resta el máximo antes de exp para no desbordar:
// softmax(x) = softmax(x - c) para cualquier c.
inline std::vector<double> softmax(const std::vector<double>& scores, double temperature) {
    if (!(temperature > 0.0)) throw std::invalid_argument("softmax: temperature must be positive");
    if (scores.empty()) throw std::invalid_argument("softmax: no scores");
    const double top = *std::max_element(scores.begin(), scores.end());
    std::vector<double> p(scores.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        p[i] = std::exp((scores[i] - top) / temperature);
        sum += p[i];
    }
    for (double& x : p) x /= sum;
    return p;
}

// El primer índice cuya suma acumulada supera u (u en [0, suma)).
inline std::size_t sample_index(const std::vector<double>& probs, double u) {
    double acc = 0.0;
    std::size_t last = 0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] <= 0.0) continue;
        acc += probs[i];
        last = i;
        if (u < acc) return i;
    }
    return last;   // u en el borde por redondeo
}

// k índices distintos; cada uno se elige según lo que queda, y luego sale del sorteo.
inline std::vector<std::size_t> sample_without_replacement(std::vector<double> probs, std::size_t k,
                                                           std::mt19937& gen) {
    std::vector<std::size_t> out;
    while (out.size() < k) {
        double sum = 0.0;
        for (double x : probs) sum += std::max(0.0, x);
        if (!(sum > 0.0)) break;
        const double u = std::uniform_real_distribution<double>(0.0, sum)(gen);
        const std::size_t i = sample_index(probs, u);
        out.push_back(i);
        probs[i] = 0.0;
    }
    return out;
}
