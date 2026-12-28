#pragma once

// La mente de Alphard: recibe un mensaje y decide qué siente y qué responde.
// Todo el turno de conversación vive aquí; chat.cpp solo lee, imprime y guarda.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "attention.hpp"
#include "choice.hpp"
#include "conversation.hpp"
#include "model.hpp"
#include "mood.hpp"
#include "tone.hpp"

struct Reply {
    enum class Kind {
        Answer,          // respondió con palabras del modelo
        Judged,          // le dijeron "bien" o "mal"
        NothingToJudge,  // "bien" o "mal", pero todavía no había respondido nada
        NotUnderstood    // no conoce ninguna palabra del mensaje
    };
    Kind kind = Kind::NotUnderstood;
    std::string text;
    std::vector<std::string> words;   // Answer: las palabras que eligió
    Tone tone;                        // Answer
    double surprise = 0.0;            // Answer: cambio de tema, entre 0 y 1
    std::vector<std::pair<std::string, double>> attention;   // Answer: cuánto pesó cada palabra (suman 1)
    double reward_surprise = 0.0;     // Judged: recompensa - lo esperado
    MoodState state = MoodState::Serene;
    bool sleepy = false;
};

class Mind {
    static constexpr std::size_t kCandidates = 12;   // con más, la temperatura los iguala y elige casi al azar
    static constexpr std::size_t kSearch = 400;      // vecinos revisados antes de filtrar
    static constexpr std::size_t kReplyWords = 3;
    static constexpr std::size_t kMaxContext = 5;

    const Model& model_;
    const Lexicon& lex_;
    ToneSense tone_sense_;
    Mood mood_;
    Memory memory_;
    RewardTracker reward_;
    std::mt19937 gen_;
    std::deque<std::vector<float>> context_;           // lo que venían hablando, el más nuevo primero
    std::vector<std::size_t> last_cues_, last_reply_;  // para "bien" y "mal"
    std::deque<std::size_t> recent_replies_;           // para no repetirse
    Matrix w_q_, w_k_, w_v_;                           // vacías = identidad, hasta que la red generativa las entrene

    Reply reply(Reply::Kind kind, std::string text) const {
        Reply r;
        r.kind = kind;
        r.text = std::move(text);
        r.state = classify(mood_);
        r.sleepy = mood_.sleepy();
        return r;
    }

    // Las palabras del mensaje que tienen vector, sin repetir.
    std::vector<std::size_t> understand(const std::vector<std::string>& tokens) const {
        std::vector<std::size_t> words;
        for (const auto& t : tokens)
            if (const long w = lex_.lookup(model_, t);
                w >= 0 && std::find(words.begin(), words.end(), static_cast<std::size_t>(w)) == words.end())
                words.push_back(static_cast<std::size_t>(w));
        return words;
    }

    // attention (opcional, uno por palabra) multiplica el peso de cada palabra.
    std::vector<float> centroid(const std::vector<std::size_t>& words,
                                const std::vector<double>& attention = {}) const {
        std::vector<float> c(model_.vecs[0].size(), 0.0f);
        for (std::size_t i = 0; i < words.size(); ++i) {
            const std::size_t w = words[i];
            // Peso parejo, salvo las muy comunes ("tener", "día"). Pesar más las raras favorecía
            // a verbos como "opinar" sobre el tema ("fútbol").
            float weight = lex_.rarity[w] > 7.5 ? 1.0f : 0.1f;
            if (i < attention.size()) weight *= static_cast<float>(attention[i]);
            for (std::size_t k = 0; k < c.size(); ++k) c[k] += weight * model_.vecs[w][k];
        }
        normalize(c);
        return c;
    }

    // Cuánto importa cada palabra del mensaje, en el orden de words; suman 1.
    // Diseño y ecuaciones: docs/diseno/2026-12-24-atencion-design.md
    std::vector<double> attend(const std::vector<std::size_t>& words, const std::vector<float>& meaning,
                               double surprise) const {
        const std::size_t n = words.size();
        const std::size_t d = model_.vecs[0].size();
        const double scale = std::sqrt(static_cast<double>(d));   // sin esto, √d aplana el softmax
        const double tau = mood_.attention_temperature();

        // Palabras escaladas a largo √d; la entrada de la cabeza 1 les suma la posición al 10 %.
        const Matrix position = positional_encoding(n, d);
        Matrix e(n, std::vector<double>(d)), x(n, std::vector<double>(d));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t k = 0; k < d; ++k) {
                e[i][k] = scale * static_cast<double>(model_.vecs[words[i]][k]);
                x[i][k] = e[i][k] + 0.1 * std::sqrt(2.0) * position[i][k];
            }

        // Cabeza 1, auto-atención: cuánto miran las demás a cada palabra.
        // Con W = identidad es casi pareja; distingue cuando la red generativa entrene las W.
        const Attention self = scaled_dot_attention(project(x, w_q_), project(x, w_k_), project(x, w_v_), tau);
        const std::vector<double> c = column_importance(self.weights);

        // Cabeza 2, pregunta externa: lo que venían hablando, mezclado con el mensaje.
        // La noradrenalina y la sorpresa rompen el hilo; la serotonina lo mantiene.
        std::vector<float> q = meaning;
        if (!context_.empty()) {
            const double lambda = std::clamp(
                0.5 + (mood_.get(Neuro::Noradrenaline) - mood_.baseline(Neuro::Noradrenaline)) -
                    (mood_.get(Neuro::Serotonin) - mood_.baseline(Neuro::Serotonin)) + 0.5 * surprise,
                0.0, 1.0);
            for (std::size_t k = 0; k < d; ++k)
                q[k] = static_cast<float>((1.0 - lambda) * context_.front()[k] + lambda * meaning[k]);
            normalize(q);
        }
        Matrix question(1, std::vector<double>(d));
        for (std::size_t k = 0; k < d; ++k) question[0][k] = scale * static_cast<double>(q[k]);
        const std::vector<double> b = scaled_dot_attention(question, e, e, tau).weights[0];

        return combine_heads(c, b);
    }

    // La serotonina decide cuántos mensajes anteriores entran; cada uno pesa la mitad que el siguiente.
    std::vector<float> with_context(std::vector<float> query) const {
        const auto keep = static_cast<std::size_t>(std::lround(mood_.get(Neuro::Serotonin) * 4));
        float weight = 0.3f;
        for (std::size_t c = 0; c < std::min(keep, context_.size()); ++c, weight *= 0.5f)
            for (std::size_t k = 0; k < query.size(); ++k) query[k] += weight * context_[c][k];
        normalize(query);
        return query;
    }

    // Las palabras cercanas a la pregunta compiten con los recuerdos, y sortea según la temperatura.
    std::vector<std::size_t> choose(const std::vector<float>& query, const std::vector<std::size_t>& cues) {
        std::vector<std::size_t> skip = cues;
        skip.insert(skip.end(), recent_replies_.begin(), recent_replies_.end());
        std::vector<std::pair<float, std::size_t>> top;
        for (const auto& p : nearest(model_, query, skip, kSearch))
            if (top.size() < kCandidates && good_reply_word(lex_.rarity[p.second], lex_.inflected[p.second]))
                top.push_back(p);
        if (top.empty()) top = nearest(model_, query, skip, kCandidates);
        std::vector<double> scores;
        for (const auto& p : top) scores.push_back(p.first);

        // La acetilcolina y la dopamina deciden cuánto pesan los recuerdos.
        const double weight = 0.1 * (mood_.get(Neuro::Acetylcholine) + mood_.get(Neuro::Dopamine));
        for (std::size_t cue : cues)
            for (const auto& [answer, strength] : memory_.linked(model_.words[cue])) {
                const auto it = model_.index.find(answer);
                if (it == model_.index.end()) continue;
                const std::size_t word = it->second;
                if (std::find(skip.begin(), skip.end(), word) != skip.end()) continue;
                auto pos = std::find_if(top.begin(), top.end(), [&](const auto& p) { return p.second == word; });
                if (pos == top.end()) {
                    top.emplace_back(dot(query, model_.vecs[word]), word);
                    scores.push_back(top.back().first);
                    pos = top.end() - 1;
                }
                scores[static_cast<std::size_t>(pos - top.begin())] += weight * strength;
            }

        std::vector<std::size_t> chosen;
        if (top.empty()) return chosen;
        for (std::size_t k : sample_without_replacement(softmax(scores, mood_.temperature()), kReplyWords, gen_))
            chosen.push_back(top[k].second);
        return chosen;
    }

public:
    // El modelo y el léxico no se copian: deben vivir más que la mente.
    Mind(const Model& model, const Lexicon& lex, Mood mood, Memory memory, unsigned seed)
        : model_(model), lex_(lex), tone_sense_(model), mood_(std::move(mood)), memory_(std::move(memory)), gen_(seed) {}

    // Un mensaje. "bien" o "mal", solos o con una palabra más, juzgan su última respuesta.
    Reply hear(const std::string& message) {
        const auto tokens = tokenize(message);
        if (!tokens.empty() && tokens.size() <= 2 && (tokens.back() == "bien" || tokens.back() == "mal"))
            return feedback(tokens.back() == "bien");

        mood_.tick();
        const auto words = understand(tokens);
        if (words.empty()) return reply(Reply::Kind::NotUnderstood, "Mmm… no reconozco esas palabras.");

        // Atender: qué palabras importan, considerando lo que venían hablando
        const auto first_meaning = centroid(words);
        const double surprise = context_.empty() ? 0.0 : surprise_from_cosine(dot(first_meaning, context_.front()));
        const std::vector<double> attention = attend(words, first_meaning, surprise);
        const auto meaning = centroid(words, attention);

        // Sentir: el tono escucha todas las palabras, sin atención. Si la atención entrara al tono,
        // "el partido estuvo horrible" dejaría a "horrible" fuera del tema (peso ≈ 0) y sonaría alegre.
        const Tone tone = tone_sense_.feel(words, lex_);
        react(mood_, tone, surprise);

        // Pensar
        last_reply_ = choose(with_context(meaning), words);
        last_cues_ = words;
        context_.push_front(meaning);
        if (context_.size() > kMaxContext) context_.pop_back();
        for (std::size_t w : last_reply_) recent_replies_.push_front(w);
        while (recent_replies_.size() > 3 * kReplyWords) recent_replies_.pop_back();

        // Responder
        std::vector<std::string> said;
        for (std::size_t w : last_reply_) said.push_back(model_.words[w]);
        Reply r = reply(Reply::Kind::Answer, phrase(classify(mood_), said, surprise > 0.5, gen_));
        r.words = std::move(said);
        r.tone = tone;
        r.surprise = surprise;
        for (std::size_t i = 0; i < words.size(); ++i) r.attention.emplace_back(model_.words[words[i]], attention[i]);
        return r;
    }

    Reply feedback(bool good) {
        mood_.tick();
        if (last_reply_.empty())
            return reply(Reply::Kind::NothingToJudge,
                         std::string("¿") + (good ? "Bien" : "Mal") + " qué? Todavía no te he dicho nada.");
        const double surprise = reward_.feedback(good ? 1.0 : -1.0);
        mood_.nudge(Neuro::Dopamine, 0.3 * surprise);
        for (std::size_t cue : last_cues_)
            for (std::size_t answer : last_reply_) memory_.add(model_.words[cue], model_.words[answer], 0.5 * surprise);
        Reply r = reply(Reply::Kind::Judged,
                        surprise > 0.5    ? "¡Gracias! Lo voy a recordar."
                        : surprise > 0    ? "Me alegra… aunque ya me lo esperaba."
                        : surprise > -0.5 ? "Oh… está bien, lo tendré en cuenta."
                                          : "Ay… no me lo esperaba. Trataré de no repetirlo.");
        r.reward_surprise = surprise;
        return r;
    }

    // Descansa y consolida: lo fuerte se queda, lo débil se olvida.
    Memory::Consolidation sleep() {
        mood_.sleep();
        return memory_.consolidate();
    }

    Mood& mood() { return mood_; }
    const Mood& mood() const { return mood_; }
    const Memory& memory() const { return memory_; }
    double expected_praise() const { return reward_.expectation(); }
};
