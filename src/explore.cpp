// Explora vectores entrenados.
// Uso: ./explore vectors.txt [eval_pairs.txt eval_analogies.txt]
// Comandos: nearest A | analogy A B C  (A es a B como C es a ?) | cosine A B
//           status | set NOMBRE VALOR | reset | exit
// El ánimo se guarda en mood.txt, junto al archivo de vectores.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "mood.hpp"
#include "mood_io.hpp"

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

// PROVISIONAL: aquí irá choice.hpp de Franco (Tarea 4).
std::vector<double> provisional_softmax(const std::vector<double>& scores, double temperature) {
    const double top = *std::max_element(scores.begin(), scores.end());
    std::vector<double> p(scores.size());
    double sum = 0;
    for (std::size_t i = 0; i < p.size(); ++i) sum += p[i] = std::exp((scores[i] - top) / temperature);
    for (double& x : p) x /= sum;
    return p;
}

// PROVISIONAL: aquí irá sample_without_replacement de Franco (Tarea 4).
std::vector<std::size_t> provisional_sample(std::vector<double> probs, std::size_t k, std::mt19937& gen) {
    std::vector<std::size_t> out;
    while (out.size() < k) {
        double sum = 0;
        for (double x : probs) sum += x;
        if (sum <= 0) break;
        double u = std::uniform_real_distribution<double>(0.0, sum)(gen);
        std::size_t i = 0;
        while (i + 1 < probs.size() && (u >= probs[i] || probs[i] == 0)) u -= probs[i++];
        out.push_back(i);
        probs[i] = 0;
    }
    return out;
}

void show_status(const Mood& mood) {
    for (std::size_t i = 0; i < kNeuroNames.size(); ++i) {
        const double v = mood.get(static_cast<Neuro>(i));
        const int bars = static_cast<int>(std::lround(v * 20));
        std::cout << "  " << std::left << std::setw(14) << kNeuroNames[i] << std::string(static_cast<std::size_t>(bars), '#')
                  << std::string(static_cast<std::size_t>(20 - bars), '.') << " " << std::fixed << std::setprecision(2) << v
                  << std::defaultfloat << "\n";
    }
    std::cout << "  temperatura   " << std::fixed << std::setprecision(2) << mood.temperature() << std::defaultfloat << std::setprecision(6) << "\n";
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

    const std::string arg1 = argv[1];
    const auto slash = arg1.find_last_of('/');
    const std::string mood_path = (slash == std::string::npos ? std::string(".") : arg1.substr(0, slash)) + "/mood.txt";
    Mood mood;
    if (std::ifstream f(mood_path); f) {
        if (load_mood(mood, f)) std::cout << "Ánimo recuperado de " << mood_path << "\n";
        else std::cout << "No pude leer " << mood_path << ": empiezo sereno.\n";
    }
    auto save = [&] {
        std::ofstream f(mood_path);
        save_mood(mood, f);
        if (!f) std::cerr << "No pude guardar " << mood_path << "\n";
    };
    std::mt19937 gen(std::random_device{}());

    while (std::cout << "> " && std::getline(std::cin, line)) {
        std::istringstream s(line);
        std::string cmd, w;
        s >> cmd;
        if (cmd.empty()) continue;
        if (cmd == "exit") break;
        mood.relax();   // PROVISIONAL: será mood.tick() (Tarea 3)
        if (cmd == "status") { show_status(mood); continue; }
        if (cmd == "reset") { mood = Mood{}; save(); std::cout << "Sereno otra vez.\n"; continue; }
        if (cmd == "set") {
            std::string name, extra;
            double value;
            const auto n = (s >> name) ? parse_neuro(name) : std::nullopt;
            if (!n) { std::cout << "Nombres: dopamine serotonin noradrenaline acetylcholine\n"; continue; }
            if (!(s >> value) || (s >> extra) || !(value >= 0.0 && value <= 1.0)) {
                std::cout << "El valor debe ser un número entre 0 y 1.\n";
                continue;
            }
            mood.set(*n, value);
            save();
            show_status(mood);
            continue;
        }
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
        } else if (cmd == "nearest" && ids.size() == 1) {
            // Los 30 más cercanos compiten; el ánimo decide cuán predecible es el sorteo.
            const auto top = nearest(m, m.vecs[ids[0]], ids, 30);
            std::vector<double> scores;
            for (auto [score, i] : top) scores.push_back(score);
            const auto picks = provisional_sample(provisional_softmax(scores, mood.temperature()), 8, gen);
            std::cout << line << ":";
            for (std::size_t k : picks) std::cout << " " << m.words[top[k].second] << "(" << std::round(top[k].first * 100) / 100 << ")";
            std::cout << "\n";
        } else if (cmd == "analogy" && ids.size() == 3) {
            const auto q = analogy(m, ids[0], ids[1], ids[2]);
            std::cout << line << ":";
            for (auto [score, i] : nearest(m, q, ids, 8)) std::cout << " " << m.words[i] << "(" << std::round(score * 100) / 100 << ")";
            std::cout << "\n";
        } else {
            std::cout << "Comandos: nearest A | analogy A B C | cosine A B | status | set NOMBRE VALOR | reset | exit\n";
        }
    }
    save();
}
