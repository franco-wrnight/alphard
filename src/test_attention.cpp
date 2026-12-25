// Prueba la atención: posición, proyección, producto punto escalado y las dos cabezas.
#include <cmath>
#include <iostream>
#include <stdexcept>
#include "attention.hpp"

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "ok    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

bool near(double x, double y, double tol = 1e-9) { return std::abs(x - y) < tol; }

template <class F>
bool throws(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

double row_sum(const std::vector<double>& r) {
    double s = 0.0;
    for (double x : r) s += x;
    return s;
}

int main() {
    const Matrix I{{1, 0}, {0, 1}};

    // Codificación de posición
    {
        const Matrix p = positional_encoding(3, 4);
        check(p.size() == 3 && p[0].size() == 4, "positional_encoding: n×d");
        check(near(p[0][0], 0) && near(p[0][1], 1) && near(p[0][2], 0) && near(p[0][3], 1),
              "position 0 is (sin 0, cos 0, ...) = (0, 1, 0, 1)");
        check(near(p[1][0], std::sin(1.0)) && near(p[1][1], std::cos(1.0)) && near(p[1][2], std::sin(0.01)) &&
                  near(p[1][3], std::cos(0.01)),
              "columns 2k and 2k+1 share the angle i / 10000^(2k/d)");
    }
    {
        bool all = true;
        for (const auto& row : positional_encoding(7, 100)) {
            double s = 0.0;
            for (double x : row) s += x * x;
            all = all && near(std::sqrt(s), std::sqrt(50.0));
        }
        check(all, "every row measures sqrt(d/2)");
    }
    {
        const Matrix p = positional_encoding(2, 5);
        check(p[1].size() == 5 && near(p[1][4], std::sin(1.0 / std::pow(10000.0, 0.8))),
              "odd d: the last column gets only the sine");
    }

    // Proyección
    {
        const Matrix r = project({{1, 2}, {3, 4}}, {{1, 0, 1}, {0, 1, 1}});
        check(r == Matrix{{1, 2, 3}, {3, 4, 7}}, "project: x·W, 2×2 by 2×3");
        check(project(I, {}) == I, "project: empty W is the identity");
        check(throws([] { project({{1, 2, 3}}, {{1}, {1}}); }), "project: columns of x must match rows of W");
        check(throws([] { project({{1, 2}}, {{1, 0}, {1}}); }), "project: rows of W must have the same length");
    }

    // Producto punto escalado
    {
        const Attention a = scaled_dot_attention(I, I, I, 1.0);
        const double e = std::exp(1.0 / std::sqrt(2.0));
        check(near(a.weights[0][0], e / (e + 1)) && near(a.weights[0][1], 1 / (e + 1)),
              "weights: softmax of q·k / sqrt(d_k)");
        check(near(row_sum(a.weights[0]), 1) && near(row_sum(a.weights[1]), 1), "every row of weights adds up to 1");
        check(a.output == a.weights, "with V = I the output is the weights");
    }
    {
        const double rest = scaled_dot_attention(I, I, I, 1.0).weights[0][0];
        const double sharp = scaled_dot_attention(I, I, I, 0.25).weights[0][0];
        const double diffuse = scaled_dot_attention(I, I, I, 4.0).weights[0][0];
        check(sharp > rest && rest > diffuse && diffuse > 0.5, "a low tau sharpens the focus, a high one spreads it");
    }
    {
        const Matrix big{{1000, 0}, {0, 1000}};
        const Attention a = scaled_dot_attention(big, big, big, 1.0);
        check(near(a.weights[0][0], 1) && near(a.weights[0][1], 0), "huge scores do not overflow");
    }
    {
        const Attention a = scaled_dot_attention({{1, 0}}, I, {{1, 2, 3}, {4, 5, 6}}, 1.0);
        check(a.weights.size() == 1 && a.weights[0].size() == 2 && a.output.size() == 1 && a.output[0].size() == 3,
              "one question against n words: weights 1×n, output 1×d_v");
        check(near(a.output[0][0], a.weights[0][0] * 1 + a.weights[0][1] * 4), "output mixes the values with the weights");
    }
    check(throws([&] { scaled_dot_attention(I, I, I, 0.0); }) && throws([&] { scaled_dot_attention(I, I, I, -1.0); }),
          "tau must be positive");
    check(throws([&] { scaled_dot_attention({}, I, I, 1.0); }) && throws([&] { scaled_dot_attention(I, I, {}, 1.0); }),
          "empty matrices are rejected");
    check(throws([&] { scaled_dot_attention({{1, 0, 0}}, I, I, 1.0); }), "q and k must have the same columns");
    check(throws([&] { scaled_dot_attention(I, I, {{1, 0}}, 1.0); }), "k and v must have the same rows");

    // Las dos cabezas
    {
        const auto c = column_importance({{0.5, 0.5}, {0.2, 0.8}});
        check(near(c[0], 0.35) && near(c[1], 0.65), "column_importance: mean of each column");
        check(column_importance({}).empty(), "column_importance: empty in, empty out");
    }
    {
        const auto w = combine_heads({0.5, 0.5}, {0.78, 0.22});
        check(near(w[0], 0.78) && near(w[1], 0.22), "combine_heads: with an even head 1, head 2 decides");
        const auto both = combine_heads({0.8, 0.2}, {0.5, 0.5});
        check(near(both[0], 0.8) && near(row_sum(both), 1), "combine_heads: product, normalized to 1");
        const auto none = combine_heads({1, 0}, {0, 1});
        check(near(none[0], 0.5) && near(none[1], 0.5), "combine_heads: no common word spreads evenly");
        check(throws([] { combine_heads({1}, {0.5, 0.5}); }), "combine_heads: c and b must have the same length");
    }

    return failures == 0 ? 0 : 1;
}
