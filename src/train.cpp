// Entrena vectores con skip-gram y muestreo negativo usando train_pair.
// Uso: ./train DIR [dim=100] [epochs=5] [threads=10]
// Lee DIR/vocab.tsv y DIR/corpus.bin; escribe DIR/vectors.txt
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "training.hpp"

struct WordInfo {
    std::string word;
    std::uint64_t count = 0;
    bool is_connector = false;
};

constexpr int kWindow = 5;
constexpr int kNegatives = 5;
constexpr float kStartLr = 0.025f;
constexpr double kSubsample = 1e-4;

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Uso: ./train DIR [dim] [epochs] [threads]\n"; return 1; }
    const std::string dir = argv[1];
    const std::size_t dim = argc > 2 ? std::stoul(argv[2]) : 100;
    const int epochs = argc > 3 ? std::stoi(argv[3]) : 5;
    const std::size_t threads = argc > 4 ? std::stoul(argv[4]) : 10;

    std::vector<WordInfo> vocab;
    {
        std::ifstream in(dir + "/vocab.tsv");
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream s(line);
            std::size_t id;
            WordInfo w;
            int connector;
            s >> id >> w.word >> w.count >> connector;
            if (!s || id != vocab.size()) { std::cerr << "vocab.tsv inválido: " << line << "\n"; return 1; }
            w.is_connector = connector != 0;
            vocab.push_back(w);
        }
    }
    std::vector<std::int32_t> corpus;
    {
        std::ifstream in(dir + "/corpus.bin", std::ios::binary | std::ios::ate);
        if (!in || vocab.empty()) { std::cerr << "No pude leer " << dir << "\n"; return 1; }
        const auto bytes = in.tellg();
        corpus.resize(static_cast<std::size_t>(bytes) / 4);
        in.seekg(0);
        in.read(reinterpret_cast<char*>(corpus.data()), static_cast<std::streamsize>(corpus.size() * 4));
    }
    for (auto id : corpus)
        if (id < -1 || id >= static_cast<std::int32_t>(vocab.size())) { std::cerr << "corpus.bin inválido\n"; return 1; }

    double total = 0;
    for (const auto& w : vocab) if (!w.is_connector) total += static_cast<double>(w.count);

    // keep: probabilidad de conservar cada aparición (las muy frecuentes se saltan a menudo).
    // weights: probabilidad de salir como ejemplo negativo, count^0.75.
    std::vector<float> keep(vocab.size(), 0.0f);
    std::vector<double> weights(vocab.size(), 0.0);
    for (std::size_t i = 0; i < vocab.size(); ++i) {
        if (vocab[i].is_connector) continue;
        const double f = static_cast<double>(vocab[i].count) / total;
        keep[i] = static_cast<float>(std::min(1.0, std::sqrt(kSubsample / f) + kSubsample / f));
        weights[i] = std::pow(static_cast<double>(vocab[i].count), 0.75);
    }

    // PROVISIONAL: aquí irá la pieza de Franco (elegir palabras negativas).
    std::vector<std::int32_t> negatives(20'000'000);
    {
        double sum = 0, acc = 0;
        for (double w : weights) sum += w;
        std::size_t word = 0;
        acc = weights[0];
        for (std::size_t i = 0; i < negatives.size(); ++i) {
            const double at = (static_cast<double>(i) + 0.5) / static_cast<double>(negatives.size()) * sum;
            while (acc < at && word + 1 < weights.size()) acc += weights[++word];
            negatives[i] = static_cast<std::int32_t>(word);
        }
    }

    std::vector<float> center(vocab.size() * dim), context(vocab.size() * dim, 0.0f);
    {
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> d(-0.5f / static_cast<float>(dim), 0.5f / static_cast<float>(dim));
        for (float& x : center) x = d(gen);
    }

    // Los hilos comparten las matrices sin candados, como word2vec ("Hogwild"):
    // rara vez tocan la misma palabra a la vez y el ruido que añaden es pequeño.
    const auto start = std::chrono::steady_clock::now();
    auto worker = [&](std::size_t t) {
        std::mt19937 gen(static_cast<unsigned>(1000 + t));
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        std::uniform_int_distribution<int> span(1, kWindow);
        std::uniform_int_distribution<std::size_t> pick(0, negatives.size() - 1);
        const std::size_t begin = corpus.size() * t / threads, end = corpus.size() * (t + 1) / threads;
        std::vector<std::int32_t> sentence;
        for (int e = 0; e < epochs; ++e) {
            for (std::size_t p = begin; p < end; ++p) {
                const std::int32_t id = corpus[p];
                if (id >= 0) {
                    if (unit(gen) < keep[static_cast<std::size_t>(id)]) sentence.push_back(id);
                    continue;
                }
                const float progress = (static_cast<float>(e) + static_cast<float>(p - begin) / static_cast<float>(end - begin)) / static_cast<float>(epochs);
                const float lr = kStartLr * std::max(1e-3f, 1.0f - progress);
                const int n = static_cast<int>(sentence.size());
                for (int i = 0; i < n; ++i) {
                    float* u = &center[static_cast<std::size_t>(sentence[i]) * dim];
                    const int w = span(gen);
                    for (int j = std::max(0, i - w); j <= std::min(n - 1, i + w); ++j) {
                        if (j == i) continue;
                        train_pair(u, &context[static_cast<std::size_t>(sentence[j]) * dim], dim, true, lr);
                        for (int k = 0; k < kNegatives; ++k) {
                            const std::int32_t neg = negatives[pick(gen)];
                            if (neg != sentence[j])
                                train_pair(u, &context[static_cast<std::size_t>(neg) * dim], dim, false, lr);
                        }
                    }
                }
                sentence.clear();
            }
            if (t == 0) {
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                std::cout << "vuelta " << e + 1 << "/" << epochs << "  " << s << " s" << std::endl;
            }
        }
    };
    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < threads; ++t) pool.emplace_back(worker, t);
    for (auto& t : pool) t.join();

    std::ofstream out(dir + "/vectors.txt");
    for (std::size_t i = 0; i < vocab.size(); ++i) {
        if (vocab[i].is_connector) continue;
        out << vocab[i].word;
        for (std::size_t k = 0; k < dim; ++k) out << ' ' << center[i * dim + k];
        out << '\n';
    }
    out.close();
    if (!out) { std::cerr << "No pude escribir vectors.txt\n"; return 1; }
    std::cout << "Guardado en " << dir << "/vectors.txt\n";
}
