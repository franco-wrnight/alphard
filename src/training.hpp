#pragma once

#include <cstddef>
#include "vector.hpp"

inline void train_pair(float* u, float* v, std::size_t dim, bool together, float lr) {
    float x = 0.0f;
    for (std::size_t i = 0; i < dim; ++i)
        x += u[i] * v[i];

    const float y = together ? 1.0f : 0.0f;
    const float err = static_cast<float>(sigmoid(x)) - y;

    const float step = lr * err;
    for (std::size_t i = 0; i < dim; ++i) {
        const float uPreTraining = u[i];
        u[i] -= step * v[i];
        v[i] -= step * uPreTraining;
    }
}
