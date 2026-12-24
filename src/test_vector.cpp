#include <cmath>
#include <iostream>
#include <stdexcept>
#include "vector.hpp"

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "ok    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

bool near(double x, double y) { return std::abs(x - y) < 1e-12; }

int main() {
    const Vector a({1, 2, 3}), b({4, 5, 6});

    check(a.dot(b) == 32, "(1,2,3) . (4,5,6) = 32");
    check(a.dot(b) == b.dot(a), "commutative");
    check(Vector({1, 0, 0}).dot(Vector({0, 1, 0})) == 0, "perpendicular = 0");
    check(Vector({1, 0, 0}).dot(Vector({-1, 0, 0})) == -1, "opposite < 0");

    bool threw = false;
    try {
        a.dot(Vector({1, 2}));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "different dimensions throw");

    const Vector zero({0, 0, 0});
    check(near(Vector({3, 4, 0}).norm(), 5), "norm (3,4,0) = 5");
    check(near(Vector({-1, -2, -2}).norm(), 3), "norm (-1,-2,-2) = 3");
    check(zero.norm() == 0, "norm of zero vector = 0");

    check(near(a.cosine(Vector({2, 4, 6})), 1), "cosine same direction = 1");
    check(near(Vector({1, 0, 0}).cosine(Vector({0, 5, 0})), 0), "cosine perpendicular = 0");
    check(near(a.cosine(Vector({-1, -2, -3})), -1), "cosine opposite = -1");

    threw = false;
    try {
        a.cosine(zero);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "cosine with zero vector throws");

    return failures == 0 ? 0 : 1;
}
