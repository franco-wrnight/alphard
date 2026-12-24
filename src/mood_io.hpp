#pragma once

#include <array>
#include <cstddef>
#include <iomanip>
#include <istream>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include "mood.hpp"

// Nombres de los comandos, en el orden del enum Neuro.
inline const std::array<const char*, static_cast<std::size_t>(Neuro::Count)> kNeuroNames{
    "dopamine", "serotonin", "noradrenaline", "acetylcholine"};

inline std::optional<Neuro> parse_neuro(const std::string& name) {
    for (std::size_t i = 0; i < kNeuroNames.size(); ++i)
        if (name == kNeuroNames[i]) return static_cast<Neuro>(i);
    return std::nullopt;
}

// Una línea "nombre nivel" por neurotransmisor.
inline void save_mood(const Mood& mood, std::ostream& out) {
    for (std::size_t i = 0; i < kNeuroNames.size(); ++i)
        out << kNeuroNames[i] << ' ' << std::setprecision(17) << mood.get(static_cast<Neuro>(i)) << '\n';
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
        const auto n = parse_neuro(name);
        if (!n || !(value >= 0.0 && value <= 1.0)) return false;
        read[static_cast<std::size_t>(*n)] = value;
    }
    for (const auto& v : read)
        if (!v) return false;
    for (std::size_t i = 0; i < read.size(); ++i) mood.set(static_cast<Neuro>(i), *read[i]);
    return true;
}
