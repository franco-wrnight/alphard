// Conversa con el personaje.
// Uso: ./chat ../models/full/vectors.txt
// En la misma carpeta: vocab.tsv y forms.tsv (lectura), mood.txt y memories.tsv (se guardan solos).
// Escribe lo que quieras. "bien" o "mal" juzgan su última respuesta.
// Comandos: /status /set NOMBRE VALOR /memories /sleep /reset /debug /help /exit
#include <algorithm>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "choice.hpp"
#include "conversation.hpp"
#include "model.hpp"
#include "mood.hpp"
#include "mood_io.hpp"
#include "tone.hpp"

namespace {

constexpr std::size_t kCandidates = 12;   // con más, la temperatura los iguala y elige casi al azar
constexpr std::size_t kSearch = 400;   // vecinos revisados antes de filtrar
constexpr std::size_t kReplyWords = 3;
constexpr std::size_t kMaxContext = 5;

void show_status(const Mood& mood, const RewardTracker& reward) {
    for (std::size_t i = 0; i < kNeuroNames.size(); ++i) {
        if (i == static_cast<std::size_t>(Neuro::Count)) std::cout << "  -- lentos --\n";
        const double v = level_of(mood, neuro_at(i));
        const auto bars = static_cast<std::size_t>(std::lround(v * 20));
        std::cout << "  " << std::left << std::setw(14) << kNeuroNames[i] << std::string(bars, '#')
                  << std::string(20 - bars, '.') << ' ' << std::fixed << std::setprecision(2) << v << '\n';
    }
    std::cout << "  temperatura   " << mood.temperature() << "\n  espera elogio " << reward.expectation()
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

std::vector<float> centroid(const Model& m, const std::vector<std::size_t>& words, const Lexicon& lex) {
    std::vector<float> c(m.vecs[0].size(), 0.0f);
    for (std::size_t w : words) {
        // Peso parejo, salvo las muy comunes ("tener", "día"). Pesar más las raras favorecía
        // a verbos como "opinar" sobre el tema ("fútbol").
        const float weight = lex.rarity[w] > 7.5 ? 1.0f : 0.1f;
        for (std::size_t k = 0; k < c.size(); ++k) c[k] += weight * m.vecs[w][k];
    }
    normalize(c);
    return c;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Uso: ./chat ../models/full/vectors.txt\n"; return 1; }
    Model m;
    if (!load_model(argv[1], m)) { std::cerr << "No pude leer " << argv[1] << "\n"; return 1; }
    const std::string dir = directory_of(argv[1]);
    const Lexicon lex = load_lexicon(dir, m);
    if (lex.form_to_word.empty()) std::cerr << "Aviso: sin " << dir << "/forms.tsv solo entiendo palabras exactas.\n";
    const ToneSense tone_sense(m);

    const std::string mood_path = dir + "/mood.txt", memory_path = dir + "/memories.tsv";
    Mood mood;
    if (std::ifstream f(mood_path); f && !load_mood(mood, f)) std::cout << "(no pude leer " << mood_path << ": empiezo sereno)\n";
    Memory memory;
    if (std::ifstream f(memory_path); f && !memory.load(f)) std::cout << "(no pude leer " << memory_path << ": empiezo sin recuerdos)\n";
    auto save = [&] {
        std::ofstream fm(mood_path);
        save_mood(mood, fm);
        std::ofstream fr(memory_path);
        memory.save(fr);
        if (!fm || !fr) std::cerr << "(no pude guardar en " << dir << ")\n";
    };

    RewardTracker reward;
    std::mt19937 gen(std::random_device{}());
    std::deque<std::vector<float>> context;           // lo que venían hablando, el más nuevo primero
    std::vector<std::size_t> last_cues, last_reply;   // para "bien" y "mal"
    std::deque<std::size_t> recent_replies;           // para no repetirse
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
                show_status(mood, reward);
            } else if (cmd == "/debug") {
                debug = !debug;
                std::cout << "(detalles " << (debug ? "visibles" : "ocultos") << ")\n";
            } else if (cmd == "/reset") {
                mood = Mood{};
                save();
                std::cout << "(sereno otra vez; los recuerdos siguen)\n";
            } else if (cmd == "/memories") {
                if (memory.size() == 0) std::cout << "Todavía no tengo recuerdos.\n";
                for (const auto& [pair, s] : memory.strongest(15))
                    std::cout << "  " << pair.first << " -> " << pair.second << "  " << std::showpos << std::fixed
                              << std::setprecision(2) << s << std::noshowpos << std::defaultfloat << '\n';
            } else if (cmd == "/sleep") {
                const auto c = memory.consolidate();
                mood.sleep();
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
                    set_level(mood, *n, value);
                    save();
                    show_status(mood, reward);
                }
            } else {
                std::cout << "No conozco ese comando. /help\n";
            }
            continue;
        }

        const auto tokens = tokenize(line);
        mood.tick();

        // "bien" o "mal" sobre la última respuesta
        if (tokens.size() <= 2 && !tokens.empty() && (tokens.back() == "bien" || tokens.back() == "mal")) {
            if (last_reply.empty()) { std::cout << "¿Bien qué? Todavía no te he dicho nada.\n"; continue; }
            const double surprise = reward.feedback(tokens.back() == "bien" ? 1.0 : -1.0);
            mood.nudge(Neuro::Dopamine, 0.3 * surprise);
            for (std::size_t cue : last_cues)
                for (std::size_t ans : last_reply) memory.add(m.words[cue], m.words[ans], 0.5 * surprise);
            save();
            if (surprise > 0.5) std::cout << "¡Gracias! Lo voy a recordar.\n";
            else if (surprise > 0) std::cout << "Me alegra… aunque ya me lo esperaba.\n";
            else if (surprise > -0.5) std::cout << "Oh… está bien, lo tendré en cuenta.\n";
            else std::cout << "Ay… no me lo esperaba. Trataré de no repetirlo.\n";
            if (debug) std::cout << "  (sorpresa de recompensa " << std::showpos << surprise << std::noshowpos << ")\n";
            continue;
        }

        std::vector<std::size_t> words;
        for (const auto& t : tokens)
            if (const long w = lex.lookup(m, t); w >= 0 && std::find(words.begin(), words.end(), w) == words.end())
                words.push_back(static_cast<std::size_t>(w));
        if (words.empty()) {
            std::cout << "Mmm… no reconozco esas palabras.\n";
            continue;
        }

        // Sentir: tono y sorpresa respecto de lo que venían hablando
        const Tone tone = tone_sense.feel(words, lex);
        const auto message = centroid(m, words, lex);
        const double surprise = context.empty() ? 0.0 : surprise_from_cosine(dot(message, context.front()));
        react(mood, tone, surprise);

        // Pensar: la serotonina decide cuántos mensajes anteriores entran; cada uno pesa la mitad que el siguiente.
        const auto keep = static_cast<std::size_t>(1 + std::lround(mood.get(Neuro::Serotonin) * 4));
        std::vector<float> query = message;
        float weight_c = 0.3f;
        for (std::size_t c = 0; c < std::min(keep - 1, context.size()); ++c, weight_c *= 0.5f)
            for (std::size_t k = 0; k < query.size(); ++k) query[k] += weight_c * context[c][k];
        normalize(query);
        context.push_front(message);
        if (context.size() > kMaxContext) context.pop_back();

        std::vector<std::size_t> skip = words;
        skip.insert(skip.end(), recent_replies.begin(), recent_replies.end());
        std::vector<std::pair<float, std::size_t>> top;
        for (const auto& p : nearest(m, query, skip, kSearch))
            if (top.size() < kCandidates && good_reply_word(lex.rarity[p.second], lex.inflected[p.second])) top.push_back(p);
        if (top.empty()) top = nearest(m, query, skip, kCandidates);
        // Los recuerdos entran a competir; la acetilcolina y la dopamina deciden cuánto pesan.
        const double weight = 0.1 * (mood.get(Neuro::Acetylcholine) + mood.get(Neuro::Dopamine));
        std::vector<double> scores;
        for (const auto& [score, w] : top) scores.push_back(score);
        for (std::size_t cue : words)
            for (const auto& [answer, s] : memory.linked(m.words[cue])) {
                const auto it = m.index.find(answer);
                if (it == m.index.end() || std::find(skip.begin(), skip.end(), it->second) != skip.end()) continue;
                auto pos = std::find_if(top.begin(), top.end(), [&](const auto& p) { return p.second == it->second; });
                if (pos == top.end()) {
                    top.emplace_back(dot(query, m.vecs[it->second]), it->second);
                    scores.push_back(top.back().first);
                    pos = top.end() - 1;
                }
                scores[static_cast<std::size_t>(pos - top.begin())] += weight * s;
            }

        // Responder
        last_reply.clear();
        for (std::size_t k : sample_without_replacement(softmax(scores, mood.temperature()), kReplyWords, gen))
            last_reply.push_back(top[k].second);
        last_cues = words;
        for (std::size_t w : last_reply) recent_replies.push_front(w);
        while (recent_replies.size() > 3 * kReplyWords) recent_replies.pop_back();
        std::vector<std::string> reply;
        for (std::size_t w : last_reply) reply.push_back(m.words[w]);
        const MoodState state = classify(mood);
        std::cout << "él> " << phrase(state, reply, surprise > 0.5, gen) << '\n';
        if (debug)
            std::cout << std::fixed << std::setprecision(2) << "  (tono " << std::showpos << tone.valence << " alarma "
                      << tone.alarm << std::noshowpos << " sorpresa " << surprise << " · " << state_name(state)
                      << " · dop " << mood.get(Neuro::Dopamine) << " ser " << mood.get(Neuro::Serotonin) << " na "
                      << mood.get(Neuro::Noradrenaline) << " T " << mood.temperature() << ")\n"
                      << std::defaultfloat << std::setprecision(6);
        if (mood.sleepy()) std::cout << "  (bosteza… escribe /sleep para que duerma)\n";
        save();
    }
    save();
    std::cout << "¡Chao!\n";
}
