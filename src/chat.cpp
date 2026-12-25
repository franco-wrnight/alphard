// Conversa con el personaje.
// Uso: ./chat ../models/full/vectors.txt
// En la misma carpeta: vocab.tsv y forms.tsv (lectura), mood.txt y memories.tsv (se guardan solos).
// Escribe lo que quieras. "bien" o "mal" juzgan su última respuesta.
// Comandos: /status /set NOMBRE VALOR /memories /sleep /reset /debug /help /exit
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include "conversation.hpp"
#include "mind.hpp"
#include "model.hpp"
#include "mood.hpp"
#include "mood_io.hpp"

namespace {

void show_status(const Mind& mind) {
    const Mood& mood = mind.mood();
    for (std::size_t i = 0; i < kNeuroNames.size(); ++i) {
        if (i == static_cast<std::size_t>(Neuro::Count)) std::cout << "  -- lentos --\n";
        const double v = level_of(mood, neuro_at(i));
        const auto bars = static_cast<std::size_t>(std::lround(v * 20));
        std::cout << "  " << std::left << std::setw(14) << kNeuroNames[i] << std::string(bars, '#')
                  << std::string(20 - bars, '.') << ' ' << std::fixed << std::setprecision(2) << v << '\n';
    }
    std::cout << "  temperatura   " << mood.temperature() << "\n  espera elogio " << mind.expected_praise()
              << std::defaultfloat << std::setprecision(6) << '\n';
}

const char* state_name(MoodState s) {
    switch (s) {
        case MoodState::Serene: return "sereno";
        case MoodState::Happy: return "alegre";
        case MoodState::Sad: return "triste";
        case MoodState::Alarmed: return "alerta";
        case MoodState::Tired: return "cansado";
    }
    return "?";
}

void show_details(const Reply& r, const Mood& mood) {
    if (r.kind == Reply::Kind::Judged)
        std::cout << "  (sorpresa de recompensa " << std::showpos << r.reward_surprise << std::noshowpos << ")\n";
    if (r.kind != Reply::Kind::Answer) return;
    std::cout << std::fixed << std::setprecision(2) << "  (tono " << std::showpos << r.tone.valence << " alarma "
              << r.tone.alarm << std::noshowpos << " sorpresa " << r.surprise << " · " << state_name(r.state)
              << " · dop " << mood.get(Neuro::Dopamine) << " ser " << mood.get(Neuro::Serotonin) << " na "
              << mood.get(Neuro::Noradrenaline) << " T " << mood.temperature() << ")\n";
    if (r.attention.size() > 1) {
        std::cout << "  (atención τ " << mood.attention_temperature() << ":";
        for (const auto& [word, weight] : r.attention) std::cout << ' ' << word << ' ' << weight;
        std::cout << ")\n";
    }
    std::cout << std::defaultfloat << std::setprecision(6);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Uso: ./chat ../models/full/vectors.txt\n"; return 1; }
    Model m;
    if (!load_model(argv[1], m)) { std::cerr << "No pude leer " << argv[1] << "\n"; return 1; }
    const std::string dir = directory_of(argv[1]);
    const Lexicon lex = load_lexicon(dir, m);
    if (lex.form_to_word.empty()) std::cerr << "Aviso: sin " << dir << "/forms.tsv solo entiendo palabras exactas.\n";

    const std::string mood_path = dir + "/mood.txt", memory_path = dir + "/memories.tsv";
    Mood mood;
    if (std::ifstream f(mood_path); f && !load_mood(mood, f)) std::cout << "(no pude leer " << mood_path << ": empiezo sereno)\n";
    Memory memory;
    if (std::ifstream f(memory_path); f && !memory.load(f)) std::cout << "(no pude leer " << memory_path << ": empiezo sin recuerdos)\n";
    Mind mind(m, lex, mood, std::move(memory), std::random_device{}());
    auto save = [&] {
        std::ofstream fm(mood_path);
        save_mood(mind.mood(), fm);
        std::ofstream fr(memory_path);
        mind.memory().save(fr);
        if (!fm || !fr) std::cerr << "(no pude guardar en " << dir << ")\n";
    };

    bool debug = true;

    std::cout << "Hola. Escríbeme lo que quieras (/help para ver los comandos).\n";
    std::string line;
    while (std::cout << "\ntú> " && std::getline(std::cin, line)) {
        std::istringstream cmdline(line);
        std::string cmd;
        cmdline >> cmd;
        if (cmd.empty()) continue;

        if (cmd[0] == '/') {
            if (cmd == "/exit") break;
            if (cmd == "/help") {
                std::cout << "Escribe frases. \"bien\"/\"mal\" juzgan mi última respuesta.\n"
                             "/status /set NOMBRE VALOR /memories /sleep /reset /debug /exit\n";
            } else if (cmd == "/status") {
                show_status(mind);
            } else if (cmd == "/debug") {
                debug = !debug;
                std::cout << "(detalles " << (debug ? "visibles" : "ocultos") << ")\n";
            } else if (cmd == "/reset") {
                mind.mood() = Mood{};
                save();
                std::cout << "(sereno otra vez; los recuerdos siguen)\n";
            } else if (cmd == "/memories") {
                if (mind.memory().size() == 0) std::cout << "Todavía no tengo recuerdos.\n";
                for (const auto& [pair, s] : mind.memory().strongest(15))
                    std::cout << "  " << pair.first << " -> " << pair.second << "  " << std::showpos << std::fixed
                              << std::setprecision(2) << s << std::noshowpos << std::defaultfloat << '\n';
            } else if (cmd == "/sleep") {
                const auto c = mind.sleep();
                save();
                std::cout << "Zzz… (consolidé " << c.kept << " recuerdos y olvidé " << c.forgotten << ")\n"
                          << "Ya desperté. ¿Seguimos?\n";
            } else if (cmd == "/set") {
                std::string name, extra;
                double value;
                const auto n = (cmdline >> name) ? parse_neuro(name) : std::nullopt;
                if (!n || !(cmdline >> value) || (cmdline >> extra) || !(value >= 0.0 && value <= 1.0)) {
                    std::cout << "Uso: /set NOMBRE VALOR (entre 0 y 1). Nombres: dopamine serotonin noradrenaline "
                                 "acetylcholine cortisol oxytocin gaba melatonin\n";
                } else {
                    set_level(mind.mood(), *n, value);
                    save();
                    show_status(mind);
                }
            } else {
                std::cout << "No conozco ese comando. /help\n";
            }
            continue;
        }

        const Reply r = mind.hear(line);
        std::cout << (r.kind == Reply::Kind::Answer ? "él> " : "") << r.text << '\n';
        if (debug) show_details(r, mind.mood());
        if (r.kind == Reply::Kind::Answer && r.sleepy) std::cout << "  (bosteza… escribe /sleep para que duerma)\n";
        save();
    }
    save();
    std::cout << "¡Chao!\n";
}
