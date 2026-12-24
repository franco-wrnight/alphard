#pragma once

// Piezas de la conversación: leer un mensaje, sentir su tono, reaccionar,
// recordar y elegir cómo decir la respuesta según el ánimo.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <istream>
#include <map>
#include <ostream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include "mood.hpp"

// Minúsculas y solo letras. Las letras españolas con tilde viven en UTF-8 como
// C3 xx; sus mayúsculas (C3 80–9E, salvo ×) pasan a minúscula sumando 0x20.
inline std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> words;
    std::string current;
    auto flush = [&] {
        if (!current.empty()) words.push_back(current);
        current.clear();
    };
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            if (std::isalpha(c)) current += static_cast<char>(std::tolower(c));
            else flush();
        } else if (c == 0xC3 && i + 1 < text.size()) {
            auto next = static_cast<unsigned char>(text[++i]);
            if (next >= 0x80 && next <= 0x9E && next != 0x97) next = static_cast<unsigned char>(next + 0x20);
            current += static_cast<char>(c);
            current += static_cast<char>(next);
        } else {
            flush();   // ¡ ¿ « » … y otros símbolos
            while (i + 1 < text.size() && (static_cast<unsigned char>(text[i + 1]) & 0xC0) == 0x80) ++i;
        }
    }
    flush();
    return words;
}

// Tono de un mensaje: promedio de los puntajes de sus palabras, pesando más las
// palabras de tono fuerte (|z|) y las poco frecuentes (rareza). Así "hoy" o "día"
// no diluyen a "horrible".
inline double weighted_tone(const std::vector<double>& z, const std::vector<double>& rarity) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < z.size(); ++i) {
        const double w = std::abs(z[i]) * rarity[i];
        num += z[i] * w;
        den += w;
    }
    return den > 0.0 ? num / den : 0.0;
}

// Coseno entre el mensaje y lo que venían hablando -> sorpresa entre 0 y 1.
inline double surprise_from_cosine(double cosine) {
    return std::clamp((0.35 - cosine) / 0.35, 0.0, 1.0);
}

// Para responder sirven palabras de frecuencia media: rareza log(total/apariciones)
// entre 8 ("guitarra" 8,9) y 15,5 ("azaro" 16,9 es demasiado rara; "trabajo" 7,6, demasiado común),
// y no las formas conjugadas sueltas ("estás", "verlo").
inline bool good_reply_word(double rarity, bool inflected) {
    return !inflected && rarity > 8.0 && rarity < 15.5;
}

struct Tone {
    double valence = 0.0;   // positivo / negativo, en desviaciones típicas
    double alarm = 0.0;     // peligro / calma
};

// Cómo mueve un mensaje a sus neurotransmisores.
inline void react(Mood& mood, const Tone& tone, double surprise) {
    const double v = std::clamp(tone.valence / 2.0, -1.0, 1.0);
    const double a = std::clamp(tone.alarm / 2.0, -1.0, 1.0);
    mood.nudge(Neuro::Dopamine, 0.25 * v);
    mood.nudge(Neuro::Serotonin, 0.10 * v);
    mood.nudge(Neuro::Noradrenaline, 0.30 * a + 0.20 * std::clamp(surprise, 0.0, 1.0));
    mood.nudge(Slow::Cortisol, 0.05 * std::max(a, 0.0));
    mood.nudge(Slow::Oxytocin, 0.01);   // el apego crece con cada mensaje
}

// Dopamina como sorpresa de recompensa (Schultz): lo que importa es
// recompensa - lo esperado. Un elogio esperado casi no emociona.
class RewardTracker {
    double expected = 0.0;
    static constexpr double kRate = 0.3;

public:
    double feedback(double reward) {
        const double surprise = reward - expected;
        expected += kRate * surprise;
        return surprise;
    }
    double expectation() const { return expected; }
};

// Recuerdos: "cuando me dicen A, respondo B" con una fuerza que sube con "bien"
// y baja con "mal".
class Memory {
    std::map<std::pair<std::string, std::string>, double> links;

public:
    struct Consolidation {
        std::size_t kept = 0;
        std::size_t forgotten = 0;
    };

    void add(const std::string& cue, const std::string& answer, double delta) { links[{cue, answer}] += delta; }

    double strength(const std::string& cue, const std::string& answer) const {
        const auto it = links.find({cue, answer});
        return it == links.end() ? 0.0 : it->second;
    }

    std::vector<std::pair<std::string, double>> linked(const std::string& cue) const {
        std::vector<std::pair<std::string, double>> out;
        for (auto it = links.lower_bound({cue, ""}); it != links.end() && it->first.first == cue; ++it)
            out.emplace_back(it->first.second, it->second);
        return out;
    }

    std::size_t size() const { return links.size(); }

    // Los más fuertes, para mostrarlos.
    std::vector<std::pair<std::pair<std::string, std::string>, double>> strongest(std::size_t n) const {
        std::vector<std::pair<std::pair<std::string, std::string>, double>> all(links.begin(), links.end());
        std::sort(all.begin(), all.end(), [](const auto& x, const auto& y) { return std::abs(x.second) > std::abs(y.second); });
        if (all.size() > n) all.resize(n);
        return all;
    }

    // Dormir: lo fuerte se queda, lo débil se debilita a la mitad y lo casi borrado se olvida.
    Consolidation consolidate() {
        Consolidation result;
        for (auto it = links.begin(); it != links.end();) {
            if (std::abs(it->second) < 0.5) it->second *= 0.5;
            if (std::abs(it->second) < 0.1) {
                it = links.erase(it);
                ++result.forgotten;
            } else {
                ++it;
                ++result.kept;
            }
        }
        return result;
    }

    void save(std::ostream& out) const {
        for (const auto& [pair, s] : links) out << pair.first << '\t' << pair.second << '\t' << s << '\n';
    }

    // Solo reemplaza los recuerdos si el archivo entero es válido.
    bool load(std::istream& in) {
        std::map<std::pair<std::string, std::string>, double> read;
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            std::istringstream s(line);
            std::string cue, answer, rest;
            double value;
            if (!std::getline(s, cue, '\t') || !std::getline(s, answer, '\t') || !(s >> value) || (s >> rest) ||
                !std::isfinite(value))
                return false;
            read[{cue, answer}] = value;
        }
        links = std::move(read);
        return true;
    }
};

enum class MoodState { Serene, Happy, Sad, Alarmed, Tired };

inline MoodState classify(const Mood& m) {
    if (m.get(Slow::Melatonin) >= 0.75) return MoodState::Tired;
    if (m.get(Neuro::Noradrenaline) >= 0.5) return MoodState::Alarmed;
    if (m.get(Neuro::Dopamine) <= 0.4 || m.get(Neuro::Serotonin) <= 0.5) return MoodState::Sad;
    if (m.get(Neuro::Dopamine) >= 0.6) return MoodState::Happy;
    return MoodState::Serene;
}

inline std::string join_words(const std::vector<std::string>& w) {
    std::string out;
    for (std::size_t i = 0; i < w.size(); ++i) {
        if (i > 0) out += (i + 1 == w.size()) ? " y " : ", ";
        out += w[i];
    }
    return out;
}

// La plantilla depende del ánimo; las palabras las eligió el modelo.
inline std::string phrase(MoodState state, const std::vector<std::string>& words, bool surprised, std::mt19937& gen) {
    if (words.empty()) return "Mmm… no sé qué decir de eso.";
    const std::string all = join_words(words);
    const std::string first = words[0];
    std::vector<std::string> options;
    switch (state) {
        case MoodState::Serene:
            options = {"Mmm… me hace pensar en " + all + ".", "Lo que dices me lleva a " + all + ".",
                       "Entiendo. Pienso en " + all + "."};
            break;
        case MoodState::Happy:
            options = {"¡Qué bueno! Me vienen a la mente " + all + ".", "¡Me encanta! Pienso en " + all + ".",
                       "¡Sí! " + first + "… y también " + join_words({words.begin() + 1, words.end()}) + "."};
            break;
        case MoodState::Sad:
            options = {"Qué pena… me quedo pensando en " + all + ".", "Ay… " + all + ".",
                       "No sé… me recuerda a " + all + "."};
            break;
        case MoodState::Alarmed:
            options = {"¡Uf! " + all + ". Me pone alerta.", "Espera… " + all + ". ¿Está todo bien?",
                       "¡Ojo! Pienso en " + all + "."};
            break;
        case MoodState::Tired:
            options = {"Tengo sueño… " + all + "…", "Mmm… " + all + "… se me cierran los ojos."};
            break;
    }
    if (words.size() == 1 && state == MoodState::Happy) options.pop_back();
    std::string out = options[std::uniform_int_distribution<std::size_t>(0, options.size() - 1)(gen)];
    return surprised ? "¿Y eso? " + out : out;
}
