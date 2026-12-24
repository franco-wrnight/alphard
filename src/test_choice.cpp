#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>
#include "choice.hpp"

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "ok    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

bool near(double x, double y, double tol = 1e-12) { return std::abs(x - y) < tol; }

bool throws(const std::vector<double>& scores, double t) {
    try {
        softmax(scores, t);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

int main() {
    const auto p = softmax({0.84, 0.80, 0.78}, 0.4);
    check(near(p[0] + p[1] + p[2], 1.0) && p[0] > p[1] && p[1] > p[2], "sums to one, keeps the order");

    const auto u = softmax({3, 3, 3, 3}, 1.0);
    check(std::all_of(u.begin(), u.end(), [](double x) { return near(x, 0.25); }), "equal scores are uniform");

    const double e = std::exp(1.0);
    const auto k = softmax({1, 0}, 1.0);
    check(near(k[0], e / (e + 1)) && near(k[1], 1 / (e + 1)), "known values e/(e+1), 1/(e+1)");

    check(softmax({0.84, 0.80}, 0.001)[0] > 0.999, "cold temperature picks the best");

    const auto big = softmax({1000, 999}, 1.0);
    check(std::isfinite(big[0]) && near(big[0], e / (e + 1)), "no overflow with scores of 1000");

    check(throws({1, 2}, 0.0) && throws({1, 2}, -1.0) && throws({}, 1.0), "bad temperature or no scores throws");

    const std::vector<double> q{0.2, 0.5, 0.3};
    check(sample_index(q, 0.0) == 0 && sample_index(q, 0.2) == 1 && sample_index(q, 0.69) == 1 &&
              sample_index(q, 0.7) == 2 && sample_index(q, 0.999) == 2,
          "sample_index edges");

    std::mt19937 gen(1);
    const auto few = sample_without_replacement({0.5, 0.0, 0.3, 0.2}, 8, gen);
    check(few.size() == 3 && std::set<std::size_t>(few.begin(), few.end()).size() == 3 &&
              std::find(few.begin(), few.end(), 1) == few.end(),
          "asking for 8 of 3 possible gives 3 distinct, never the zero");

    // Con probabilidades 0.9 / 0.1, el primero debe salir primero ~90 % de las veces.
    int first = 0;
    for (int i = 0; i < 20000; ++i) first += sample_without_replacement({0.9, 0.1}, 1, gen)[0] == 0;
    check(std::abs(first / 20000.0 - 0.9) < 0.01, "draws follow the probabilities");

    return failures == 0 ? 0 : 1;
}
