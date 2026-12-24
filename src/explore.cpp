// Explora vectores entrenados.
// Uso: ./explore vectors.txt [eval_pairs.txt eval_analogies.txt]
// Comandos: nearest A | analogy A B C  (A es a B como C es a ?) | cosine A B | exit
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

struct Model {
    std::vector<std::string> words;
    std::vector<std::vector<float>> vecs;   // normalizados: coseno = producto punto
    std::unordered_map<std::string, std::size_t> index;
};

void normalize(std::vector<float>& v) {
    float n = 0;
    for (float x : v) n += x * x;
    n = std::sqrt(n);
    if (n > 0) for (float& x : v) x /= n;
}

float dot(const std::vector<float>& a, const std::vector<float>& b) {
    float s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

std::vector<std::pair<float, std::size_t>> nearest(const Model& m, const std::vector<float>& q,
                                                   const std::vector<std::size_t>& skip, std::size_t k) {
    std::vector<std::pair<float, std::size_t>> r;
    for (std::size_t i = 0; i < m.vecs.size(); ++i)
        if (std::find(skip.begin(), skip.end(), i) == skip.end()) r.emplace_back(dot(q, m.vecs[i]), i);
    k = std::min(k, r.size());
    std::partial_sort(r.begin(), r.begin() + static_cast<std::ptrdiff_t>(k), r.end(), std::greater<>());
    r.resize(k);
    return r;
}

std::vector<float> analogy(const Model& m, std::size_t a, std::size_t b, std::size_t c) {
    std::vector<float> q(m.vecs[a].size());
    for (std::size_t i = 0; i < q.size(); ++i) q[i] = m.vecs[b][i] - m.vecs[a][i] + m.vecs[c][i];
    normalize(q);
    return q;
}

std::vector<std::vector<std::size_t>> load_eval(const Model& m, const std::string& path, std::size_t n, int& missing) {
    std::vector<std::vector<std::size_t>> rows;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        std::vector<std::size_t> row;
        std::string w;
        while (s >> w) if (auto it = m.index.find(w); it != m.index.end()) row.push_back(it->second);
        if (row.size() == n) rows.push_back(row); else ++missing;
    }
    return rows;
}

void evaluate(const Model& m, const char* name, const std::string& pairs, const std::string& analogies) {
    int mp = 0, ma = 0, top10 = 0, first = 0, five = 0;
    const auto ps = load_eval(m, pairs, 2, mp);
    const auto as = load_eval(m, analogies, 4, ma);
    float sum = 0;
    for (const auto& p : ps) {
        sum += dot(m.vecs[p[0]], m.vecs[p[1]]);
        for (auto [s, i] : nearest(m, m.vecs[p[0]], {p[0]}, 10)) if (i == p[1]) ++top10;
    }
    for (const auto& q : as) {
        const auto r = nearest(m, analogy(m, q[0], q[1], q[2]), {q[0], q[1], q[2]}, 5);
        if (r[0].second == q[3]) ++first;
        for (auto [s, i] : r) if (i == q[3]) ++five;
    }
    std::cout << name << ": coseno medio " << sum / static_cast<float>(ps.size()) << ", pareja entre 10 vecinos "
              << top10 << "/" << ps.size() << " (faltan " << mp << "), analogias primera " << first << "/" << as.size()
              << ", entre 5 " << five << "/" << as.size() << " (faltan " << ma << ")\n";
}

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Uso: ./explore vectors.txt [parejas analogias]\n"; return 1; }
    Model m;
    std::ifstream in(argv[1]);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string w;
        s >> w;
        std::vector<float> v;
        for (float x; s >> x;) v.push_back(x);
        normalize(v);
        m.index[w] = m.words.size();
        m.words.push_back(w);
        m.vecs.push_back(std::move(v));
    }
    if (m.words.empty()) { std::cerr << "No pude leer " << argv[1] << "\n"; return 1; }
    std::cout << m.words.size() << " palabras, " << m.vecs[0].size() << " dimensiones\n";

    if (argc > 3) {
        Model random = m;
        std::mt19937 gen(42);
        std::normal_distribution<float> d;
        for (auto& v : random.vecs) { for (float& x : v) x = d(gen); normalize(v); }
        evaluate(random, "azar     ", argv[2], argv[3]);
        evaluate(m, "entrenado", argv[2], argv[3]);
    }

    while (std::cout << "> " && std::getline(std::cin, line)) {
        std::istringstream s(line);
        std::string cmd, w;
        s >> cmd;
        if (cmd == "exit") break;
        std::vector<std::size_t> ids;
        bool ok = true;
        while (s >> w) {
            auto it = m.index.find(w);
            if (it == m.index.end()) { std::cout << "No está: " << w << "\n"; ok = false; break; }
            ids.push_back(it->second);
        }
        if (!ok) continue;
        if (cmd == "cosine" && ids.size() == 2) {
            std::cout << dot(m.vecs[ids[0]], m.vecs[ids[1]]) << "\n";
        } else if ((cmd == "nearest" && ids.size() == 1) || (cmd == "analogy" && ids.size() == 3)) {
            const auto q = ids.size() == 1 ? m.vecs[ids[0]] : analogy(m, ids[0], ids[1], ids[2]);
            std::cout << line << ":";
            for (auto [score, i] : nearest(m, q, ids, 8)) std::cout << " " << m.words[i] << "(" << std::round(score * 100) / 100 << ")";
            std::cout << "\n";
        } else {
            std::cout << "Comandos: nearest A | analogy A B C | cosine A B | exit\n";
        }
    }
}
