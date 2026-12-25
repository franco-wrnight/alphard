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

enum class Slow : std::size_t {
    Cortisol = 0,
    Oxytocin,
    Gaba,
    Melatonin,
    Count
};

// M[a][b]: cuánto empuja el desvío de b (sobre su base) al nivel de a en cada mensaje.
using Matrix4 = std::array<std::array<double, 4>, 4>;

class Mood {
    std::array<Neurotransmitter, static_cast<std::size_t>(Neuro::Count)> levels;
    std::array<Neurotransmitter, static_cast<std::size_t>(Slow::Count)> slow;
    Matrix4 interactions{};

    static constexpr std::size_t idx(Neuro n) { return static_cast<std::size_t>(n); }
    static constexpr std::size_t idx(Slow n) { return static_cast<std::size_t>(n); }

    // Bases serenas de los rápidos, antes de que el cortisol las mueva.
    static constexpr double kNoradrenalineBase = 0.3;
    static constexpr double kSerotoninBase = 0.7;
    static constexpr double kMelatoninPerMessage = 0.05;

public:
    Mood() : levels{{
        {0.5, 0.08}, // Dopamine
        {0.7, 0.05}, // Serotonin
        {0.3, 0.12}, // Noradrenaline
        {0.5, 0.10}  // Acetylcholine
    }}, slow{{
        {0.1, 0.01}, // Cortisol: estrés acumulado
        {0.2, 0.01}, // Oxytocin: apego
        {0.5, 0.01}, // Gaba: freno
        {0.0, 0.00}  // Melatonin: cansancio, solo baja al dormir
    }} {
        // Influencias en un solo sentido. Dos frenos cruzados (SER frena NA y NA frena SER)
        // forman un círculo vicioso: un desvío pequeño crece en cada mensaje.
        set_interaction(Neuro::Noradrenaline, Neuro::Serotonin, -0.3); // la serotonina calma
        set_interaction(Neuro::Acetylcholine, Neuro::Dopamine, 0.2);   // la recompensa abre la atención
        set_interaction(Neuro::Acetylcholine, Neuro::Noradrenaline, 0.1);
    }

    double get(Neuro n) const { return levels[idx(n)].get(); }
    double baseline(Neuro n) const { return levels[idx(n)].get_baseline(); }
    void set(Neuro n, double v) { levels[idx(n)].set(v); }
    // El GABA frena los empujones: con GABA 1 llega la mitad.
    void nudge(Neuro n, double delta) { levels[idx(n)].nudge(delta * (1.0 - 0.5 * get(Slow::Gaba))); }

    double get(Slow n) const { return slow[idx(n)].get(); }
    void set(Slow n, double v) { slow[idx(n)].set(v); }
    void nudge(Slow n, double delta) { slow[idx(n)].nudge(delta); }

    void set_interaction(Neuro to, Neuro from, double weight) { interactions[idx(to)][idx(from)] = weight; }

    void relax() {
        for (auto& nt : levels) nt.relax();
    }

    // Todos cambian a la vez, calculados desde los niveles anteriores.
    void interact() {
        std::array<double, 4> deviation{};
        for (std::size_t j = 0; j < 4; ++j) deviation[j] = levels[j].get() - levels[j].get_baseline();
        for (std::size_t i = 0; i < 4; ++i) {
            double push = 0.0;
            for (std::size_t j = 0; j < 4; ++j) push += interactions[i][j] * deviation[j];
            levels[i].nudge(push);
        }
    }

    // Un mensaje: bases según el cortisol, calma según la oxitocina, interacción,
    // calma de los lentos y un poco más de cansancio.
    void tick() {
        // Solo el estrés por encima (o debajo) de lo normal mueve las bases.
        const double stress = get(Slow::Cortisol) - slow[idx(Slow::Cortisol)].get_baseline();
        levels[idx(Neuro::Noradrenaline)].set_baseline(kNoradrenalineBase + 0.3 * stress);
        levels[idx(Neuro::Serotonin)].set_baseline(kSerotoninBase - 0.3 * stress);
        const double speed = 1.0 + get(Slow::Oxytocin);
        for (auto& nt : levels) nt.relax(speed);
        interact();
        for (auto& nt : slow) nt.relax();
        nudge(Slow::Melatonin, kMelatoninPerMessage);
    }

    bool sleepy() const { return get(Slow::Melatonin) >= 1.0 - 1e-9; }
    void sleep() { set(Slow::Melatonin, 0.0); }

    // Noradrenalina 0 -> 0.2 (asociaciones sueltas); 1 -> 0.02 (casi siempre la más obvia).
    double temperature(double base_temp = 1.0) const {
        return base_temp * 0.2 * std::pow(0.1, get(Neuro::Noradrenaline));
    }

    // Foco de la atención: τ = 2^(4·(0,5 − acetilcolina)).
    // Acetilcolina 0,5 -> 1; 1 -> 0,25 (foco agudo); 0 -> 4 (difuso).
    double attention_temperature() const {
        return std::pow(2.0, 4.0 * (0.5 - get(Neuro::Acetylcholine)));
    }
};
