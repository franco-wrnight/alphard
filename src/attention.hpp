#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
#include <numeric>

using Matrix = std::vector<std::vector<double>>;

struct Attention {
    Matrix weights;
    Matrix output;
};

inline Matrix positional_encoding(std::size_t n, std::size_t d) {
    Matrix mat(n, std::vector<double>(d, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < d / 2; ++k) {
            double angle = static_cast<double>(i) /
                           std::pow(10000.0, 2.0 * static_cast<double>(k) /
                                                 static_cast<double>(d));
            mat[i][2 * k] = std::sin(angle);
            mat[i][2 * k + 1] = std::cos(angle);
        }
        if (d % 2 != 0) {
            std::size_t k = d / 2;
            double angle = static_cast<double>(i) /
                           std::pow(10000.0, 2.0 * static_cast<double>(k) /
                                                 static_cast<double>(d));
            mat[i][2 * k] = std::sin(angle);
        }
    }
    return mat;
}

inline Matrix project(const Matrix& x, const Matrix& w) {
    if(w.empty()) return x;

    const std::size_t d_in = w.size();
    const std::size_t d_out = w[0].size();
    for (const auto& row : w) {
        if (row.size() != d_out)
            throw std::invalid_argument("project: rows of w have different lengths");
    }
    for (const auto& row : x) {
        if (row.size() != d_in)
            throw std::invalid_argument("project: columns of x do not match rows of w");
    }

    Matrix result(x.size(), std::vector<double>(d_out, 0.0));
    for (std::size_t i = 0; i < x.size(); ++i) {
        for (std::size_t t = 0; t < d_in; ++t) {
            const double xit = x[i][t];
            for (std::size_t j = 0; j < d_out; ++j)
                result[i][j] += xit * w[t][j];
        }
    }
    return result;
}

inline Attention scaled_dot_attention(const Matrix& q, const Matrix& k,
                                      const Matrix& v, double tau) {

    if (tau <= 0.0)
        throw std::invalid_argument("attention: temperature must be > 0");
    if (q.empty() || k.empty() || v.empty())
        throw std::invalid_argument("attention: q, k or v is empty");

    const std::size_t d_k = q[0].size();
    for (const auto& row : q) {
        if (row.size() != d_k)
            throw std::invalid_argument("attention: q and k have different columns");
    }
    for (const auto& row : k) {
        if (row.size() != d_k)
            throw std::invalid_argument("attention: q and k have different columns");
    }
    if (k.size() != v.size())
        throw std::invalid_argument("attention: k and v have different rows");

    const std::size_t m = q.size();
    const std::size_t n = k.size();
    const double divisor = std::sqrt(static_cast<double>(d_k)) * tau;

    Matrix scores(m, std::vector<double>(n, 0.0));   // S
    Matrix weights(m, std::vector<double>(n, 0.0));  // A
    Matrix output;                                   // Y

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const double dot =
                std::inner_product(q[i].begin(), q[i].end(), k[j].begin(), 0.0);
            scores[i][j] = dot / divisor;
        }
    }

    for (std::size_t i = 0; i < m; ++i) {
        const double max_score = *std::max_element(scores[i].begin(), scores[i].end());
        double sum = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            weights[i][j] = std::exp(scores[i][j] - max_score);
            sum += weights[i][j];
        }
        for (double& w : weights[i])
            w /= sum;
    }

    output = project(weights, v);

    return {weights, output};
}

inline std::vector<double> column_importance(const Matrix& weights) {
    if (weights.empty())
        return {};

    const std::size_t cols = weights[0].size();
    std::vector<double> importance(cols, 0.0);
    for (const auto& row : weights) {
        if (row.size() != cols)
            throw std::invalid_argument("column_importance: rows have different lengths");
        for (std::size_t j = 0; j < cols; ++j)
            importance[j] += row[j];
    }

    const double rows = static_cast<double>(weights.size());
    for (double& c : importance)
        c /= rows;
    return importance;
}

inline std::vector<double> combine_heads(const std::vector<double>& c,
                                         const std::vector<double>& b) {
    if (c.size() != b.size())
        throw std::invalid_argument("combine_heads: c and b have different lengths");
    if (c.empty())
        return {};

    std::vector<double> combined(c.size());
    double sum = 0.0;
    for (std::size_t j = 0; j < c.size(); ++j) {
        combined[j] = c[j] * b[j];
        sum += combined[j];
    }

    if (sum <= 0.0) {
        const double uniform = 1.0 / static_cast<double>(c.size());
        std::fill(combined.begin(), combined.end(), uniform);
        return combined;
    }
    for (double& w : combined)
        w /= sum;
    return combined;
}
