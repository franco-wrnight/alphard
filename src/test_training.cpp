#include <cmath>
#include <iostream>
#include <vector>
#include "training.hpp"
#include "vector.hpp"

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "ok    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

bool near(double x, double y, double tol) { return std::abs(x - y) < tol; }

double loss(const std::vector<double>& u, const std::vector<double>& v, bool together) {
    double x = 0.0;
    for (std::size_t i = 0; i < u.size(); ++i) x += u[i] * v[i];
    return pair_loss(x, together);
}

// Compara el paso de train_pair con la pendiente de la pérdida, medida
// moviendo cada coordenada un poquito a cada lado.
bool matches_numeric(bool together) {
    const std::vector<double> u{0.5, -0.3, 0.8}, v{0.2, 0.7, -0.4};
    std::vector<float> fu(u.begin(), u.end()), fv(v.begin(), v.end());
    train_pair(fu.data(), fv.data(), 3, together, 1.0f);

    const double h = 1e-5;
    for (std::size_t i = 0; i < 3; ++i) {
        auto up = u, um = u, vp = v, vm = v;
        up[i] += h; um[i] -= h; vp[i] += h; vm[i] -= h;
        const double gu = (loss(up, v, together) - loss(um, v, together)) / (2 * h);
        const double gv = (loss(u, vp, together) - loss(u, vm, together)) / (2 * h);
        if (!near(u[i] - fu[i], gu, 1e-5) || !near(v[i] - fv[i], gv, 1e-5)) return false;
    }
    return true;
}

double train_many(bool together) {
    std::vector<float> u{0.5f, -0.3f, 0.8f}, v{0.2f, 0.7f, -0.4f};
    for (int i = 0; i < 200; ++i) train_pair(u.data(), v.data(), 3, together, 0.1f);
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
}

int main() {
    check(near(sigmoid(0), 0.5, 1e-12), "sigmoid(0) = 0.5");
    check(near(pair_loss(0, true), std::log(2.0), 1e-12), "loss(0, together) = log 2");
    check(near(pair_loss(0, false), std::log(2.0), 1e-12), "loss(0, random) = log 2");
    check(near(pair_loss(5, true), 0.00671535, 1e-8), "loss(5, together)");
    check(near(pair_loss(5, false), 5.00671535, 1e-8), "loss(5, random)");
    check(near(pair_loss(-1000, true), 1000, 1e-9), "loss(-1000, together) = 1000");
    check(near(pair_loss(1000, false), 1000, 1e-9), "loss(1000, random) = 1000");

    check(matches_numeric(true), "gradient matches numeric (together)");
    check(matches_numeric(false), "gradient matches numeric (random)");
    check(train_many(true) > 2, "training together raises dot");
    check(train_many(false) < -2, "training random lowers dot");

    return failures == 0 ? 0 : 1;
}
