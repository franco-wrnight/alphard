#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

class Neurotransmitter {
    double level;
    double baseline;
    double recovery;

public:
    Neurotransmitter(double baseline_ = 0.5, double recovery_ = 0.1)
        : level(std::clamp(baseline_, 0.0, 1.0)),
          baseline(std::clamp(baseline_, 0.0, 1.0)),
          recovery(std::clamp(recovery_, 0.0, 1.0)) {}

    void set(double v) {
        level = std::clamp(v, 0.0, 1.0);
    }

    void nudge(double delta) {
        set(level + delta);
    }

    void set_baseline(double b) {
        baseline = std::clamp(b, 0.0, 1.0);
    }

    void relax(double speed = 1.0) {
        level += (baseline - level) * std::min(1.0, recovery * speed);
    }

    double get() const { return level; }
    double get_baseline() const { return baseline; }
};

enum class Neuro : std::size_t {
    Dopamine = 0,
    Serotonin,
    Noradrenaline,
    Acetylcholine,
    Count
};

class Mood {
    std::array<Neurotransmitter, static_cast<std::size_t>(Neuro::Count)> levels;

    static constexpr std::size_t idx(Neuro n) {
        return static_cast<std::size_t>(n);
    }

public:
    Mood() : levels{{
        {0.5, 0.08}, // Dopamine
        {0.7, 0.05}, // Serotonin
        {0.3, 0.12}, // Noradrenaline
        {0.5, 0.10}  // Acetylcholine
    }} {}

    double get(Neuro n) const { return levels[idx(n)].get(); }
    void set(Neuro n, double v) { levels[idx(n)].set(v); }
    void nudge(Neuro n, double delta) { levels[idx(n)].nudge(delta); }

    void relax() {
        for (auto& nt : levels) nt.relax();
    }

    double temperature(double base_temp = 1.0) const {
        double na = get(Neuro::Noradrenaline);
        return std::max(0.2, base_temp * (1.2 - na * 0.8));
    }
};
