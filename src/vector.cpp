#include "vector.hpp"

Vector::Vector() : data() {}

Vector::Vector(const std::vector<double>& other) : data(other) {}

Vector::Vector(const Vector& other) : data(other.data) {}

Vector& Vector::operator=(const Vector& other) {
    if (this != &other) {
        data = other.data;
    }
    return *this;
}

Vector::~Vector() {}

double& Vector::operator[](std::size_t index) {
    return data[index];
}

const double& Vector::operator[](std::size_t index) const {
    return data[index];
}

std::size_t Vector::size() const {
    return data.size();
}

void Vector::push_back(double value) {
    data.push_back(value);
}

void Vector::pop_back() {
    if (!data.empty()) {
        data.pop_back();
    }
}

void Vector::clear() {
    data.clear();
}
