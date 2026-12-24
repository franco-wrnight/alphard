#pragma once

#include <array>
#include <cstddef>
#include <iomanip>
#include <istream>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <variant>
#include "mood.hpp"

using AnyNeuro = std::variant<Neuro, Slow>;

// Nombres de los comandos: primero los rápidos y luego los lentos, en el orden de sus enum.
inline const std::array<const char*, 8> kNeuroNames{
    "dopamine", "serotonin", "noradrenaline", "acetylcholine",
    "cortisol", "oxytocin", "gaba", "melatonin"};

inline AnyNeuro neuro_at(std::size_t i) {
    constexpr std::size_t fast = static_cast<std::size_t>(Neuro::Count);
    if (i < fast) return static_cast<Neuro>(i);
    return static_cast<Slow>(i - fast);
}

inline std::optional<AnyNeuro> parse_neuro(const std::string& name) {
    for (std::size_t i = 0; i < kNeuroNames.size(); ++i)
        if (name == kNeuroNames[i]) return neuro_at(i);
    return std::nullopt;
}

inline double level_of(const Mood& mood, AnyNeuro n) {
    return std::visit([&](auto which) { return mood.get(which); }, n);
}

inline void set_level(Mood& mood, AnyNeuro n, double v) {
    std::visit([&](auto which) { mood.set(which, v); }, n);
}

// Una línea "nombre nivel" por neurotransmisor.
inline void save_mood(const Mood& mood, std::ostream& out) {
    for (std::size_t i = 0; i < kNeuroNames.size(); ++i)
        out << kNeuroNames[i] << ' ' << std::setprecision(17) << level_of(mood, neuro_at(i)) << '\n';
}

// Solo cambia el ánimo si el archivo entero es válido.
inline bool load_mood(Mood& mood, std::istream& in) {
    std::array<std::optional<double>, kNeuroNames.size()> read{};
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream s(line);
        std::string name, rest;
        double value;
        if (!(s >> name >> value) || (s >> rest)) return false;
        std::size_t i = 0;
        while (i < kNeuroNames.size() && name != kNeuroNames[i]) ++i;
        if (i == kNeuroNames.size() || !(value >= 0.0 && value <= 1.0)) return false;
        read[i] = value;
    }
    for (const auto& v : read)
        if (!v) return false;
    for (std::size_t i = 0; i < read.size(); ++i) set_level(mood, neuro_at(i), *read[i]);
    return true;
}
