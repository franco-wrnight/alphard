#pragma once

// Vectores entrenados, cargados y normalizados (coseno = producto punto),
// y el léxico que lleva las formas escritas ("tuve") a su palabra ("tener").
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct Model {
    std::vector<std::string> words;
    std::vector<std::vector<float>> vecs;   // normalizados: coseno = producto punto
    std::unordered_map<std::string, std::size_t> index;
};

inline void normalize(std::vector<float>& v) {
    float n = 0;
    for (float x : v) n += x * x;
    n = std::sqrt(n);
    if (n > 0) for (float& x : v) x /= n;
}

inline float dot(const std::vector<float>& a, const std::vector<float>& b) {
    float s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

inline std::vector<std::pair<float, std::size_t>> nearest(const Model& m, const std::vector<float>& q,
                                                          const std::vector<std::size_t>& skip, std::size_t k) {
    std::vector<std::pair<float, std::size_t>> r;
    for (std::size_t i = 0; i < m.vecs.size(); ++i)
        if (std::find(skip.begin(), skip.end(), i) == skip.end()) r.emplace_back(dot(q, m.vecs[i]), i);
    k = std::min(k, r.size());
    std::partial_sort(r.begin(), r.begin() + static_cast<std::ptrdiff_t>(k), r.end(), std::greater<>());
    r.resize(k);
    return r;
}

// Devuelve false si el archivo no existe o no tiene vectores.
inline bool load_model(const std::string& path, Model& m) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string w;
        s >> w;
        std::vector<float> v;
        for (float x; s >> x;) v.push_back(x);
        if (w.empty() || v.empty()) continue;
        normalize(v);
        m.index[w] = m.words.size();
        m.words.push_back(w);
        m.vecs.push_back(std::move(v));
    }
    return !m.words.empty();
}

inline std::string directory_of(const std::string& path) {
    const auto slash = path.find_last_of('/');
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

// forms.tsv: forma -> id; vocab.tsv: id, palabra, apariciones, conector.
struct Lexicon {
    std::unordered_map<std::string, std::size_t> form_to_word;   // a índices del Model
    std::vector<double> rarity;                                  // log(total / apariciones)
    std::vector<bool> inflected;                                 // de inflected.txt: "estás", "verlo"

    // La palabra del modelo para una forma escrita, o -1 si no tiene vector (o es conector).
    long lookup(const Model& m, const std::string& form) const {
        if (auto it = form_to_word.find(form); it != form_to_word.end()) return static_cast<long>(it->second);
        if (auto it = m.index.find(form); it != m.index.end()) return static_cast<long>(it->second);
        return -1;
    }
};

inline Lexicon load_lexicon(const std::string& dir, const Model& m) {
    Lexicon lex;
    lex.rarity.assign(m.words.size(), 1.0);
    lex.inflected.assign(m.words.size(), false);
    if (std::ifstream f(dir + "/inflected.txt"); f)
        for (std::string w; f >> w;)
            if (auto it = m.index.find(w); it != m.index.end()) lex.inflected[it->second] = true;
    std::vector<std::string> by_id;
    std::vector<std::uint64_t> counts;
    double total = 0;
    {
        std::ifstream in(dir + "/vocab.tsv");
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream s(line);
            std::size_t id;
            std::string w;
            std::uint64_t n;
            if (!(s >> id >> w >> n)) continue;
            if (by_id.size() <= id) { by_id.resize(id + 1); counts.resize(id + 1); }
            by_id[id] = w;
            counts[id] = n;
            total += static_cast<double>(n);
        }
    }
    for (std::size_t id = 0; id < by_id.size(); ++id)
        if (auto it = m.index.find(by_id[id]); it != m.index.end() && counts[id] > 0)
            lex.rarity[it->second] = std::log(total / static_cast<double>(counts[id]));
    std::ifstream in(dir + "/forms.tsv");
    std::string form;
    std::size_t id;
    while (in >> form >> id)
        if (id < by_id.size())
            if (auto it = m.index.find(by_id[id]); it != m.index.end()) lex.form_to_word[form] = it->second;
    return lex;
}
