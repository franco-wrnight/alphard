#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

class Vector {
private:
    std::vector<double> data;

public:
    Vector() = default;
    explicit Vector(const std::vector<double>& other) : data(other) {}


    double& operator[](std::size_t index) { return data[index]; }
    const double& operator[](std::size_t index) const { return data[index]; }

    std::size_t size() const { return data.size(); }
    void push_back(double value) { data.push_back(value); }
    void pop_back() { data.pop_back(); }
    void clear() { data.clear(); }

    // Dot product implementation
    double dot(const Vector& other) const {
        if (size() != other.size())
            throw std::invalid_argument("dot: different dimensions");
        double sum = 0.0;
        for (std::size_t i = 0; i < size(); ++i)
            sum += data[i] * other.data[i];
        return sum;
    }

    // Vector norm implementation
    double norm() const {
        double sum = 0.0;
        for (double val : data)
            sum += val * val;
        return std::sqrt(sum);
    }
    // Cosine implementation
    double cosine(const Vector& other) const {
        const double norms = norm() * other.norm();
        if (norms == 0.0)
            throw std::invalid_argument("cosine: zero vector");
        return dot(other) / norms;
    }

};

// Sigmoid function implementation
inline double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// Loss function implementation
inline double pair_loss(double x, bool together){
    double lossValue = 0;
    int y = 0;
    if(together == true){
        y = 1;
    }else{
        y = 0;
    }

    if(x>=0){
        lossValue = x - x*y + std::log1p(std::exp(-x));
    }
    if(x<0){
        lossValue = -x*y + std::log1p(std::exp(x));
    }

    return lossValue;
}
