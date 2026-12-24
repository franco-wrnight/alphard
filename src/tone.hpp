#pragma once

// Siente el tono comparando cada palabra con dos grupos de palabras semilla:
// puntaje = coseno medio con el grupo A - coseno medio con el grupo B,
// normalizado (z) sobre todo el vocabulario.
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>
#include "conversation.hpp"
#include "model.hpp"

class ToneSense {
    std::vector<double> valence_z, alarm_z;

    static std::vector<double> seed_scores(const Model& m, const std::vector<std::string>& a,
                                           const std::vector<std::string>& b) {
        auto centroid = [&](const std::vector<std::string>& group) {
            std::vector<float> c(m.vecs[0].size(), 0.0f);
            std::size_t n = 0;
            for (const auto& w : group)
                if (auto it = m.index.find(w); it != m.index.end()) {
                    for (std::size_t k = 0; k < c.size(); ++k) c[k] += m.vecs[it->second][k];
                    ++n;
                }
            for (float& x : c) x /= static_cast<float>(std::max<std::size_t>(n, 1));
            return c;
        };
        // El coseno medio con un grupo es el producto punto con su centroide (vectores normalizados).
        const auto ca = centroid(a), cb = centroid(b);
        std::vector<double> s(m.vecs.size());
        double mean = 0;
        for (std::size_t i = 0; i < s.size(); ++i) mean += s[i] = dot(m.vecs[i], ca) - dot(m.vecs[i], cb);
        mean /= static_cast<double>(s.size());
        double var = 0;
        for (double x : s) var += (x - mean) * (x - mean);
        const double sd = std::sqrt(var / static_cast<double>(s.size()));
        for (double& x : s) x = (x - mean) / sd;
        return s;
    }

public:
    explicit ToneSense(const Model& m) {
        valence_z = seed_scores(m,
            {"alegre", "feliz", "bueno", "amor", "alegría", "éxito", "hermoso", "maravilloso", "agradable",
             "placer", "alegrar", "reír", "gustar", "celebrar", "amable", "lindo", "contento", "genial"},
            {"triste", "infeliz", "malo", "odio", "tristeza", "fracaso", "horrible", "terrible", "desagradable",
             "dolor", "entristecer", "llorar", "odiar", "lamentar", "cruel", "feo", "enojar", "pésimo"});
        alarm_z = seed_scores(m,
            {"peligro", "miedo", "amenaza", "pánico", "urgente", "ataque", "susto", "asustar", "angustia",
             "alarma", "nervioso", "preocupar"},
            {"tranquilidad", "calma", "paz", "seguridad", "descanso", "tranquilo", "relajado", "sereno", "calmar",
             "tranquilizar"});
    }

    double valence_of(std::size_t word) const { return valence_z[word]; }
    double alarm_of(std::size_t word) const { return alarm_z[word]; }

    Tone feel(const std::vector<std::size_t>& words, const Lexicon& lex) const {
        std::vector<double> v, a, r;
        for (std::size_t w : words) {
            v.push_back(valence_z[w]);
            a.push_back(alarm_z[w]);
            r.push_back(lex.rarity[w]);
        }
        return Tone{weighted_tone(v, r), weighted_tone(a, r)};
    }
};
