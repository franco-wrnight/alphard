// Prueba conversaciones completas con un modelo de juguete en R4:
// eje 0 = deporte, 1 = música, 2 = alegre/triste, 3 = peligro/calma.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <string>
#include <vector>
#include "mind.hpp"

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "ok    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

bool near(double x, double y, double tol = 1e-9) { return std::abs(x - y) < tol; }

const std::set<std::string> kSport{"fútbol", "gol", "estadio", "equipo", "jugador", "arquero", "cancha", "pelota"};
const std::set<std::string> kMusic{"guitarra", "canción", "piano", "concierto", "cantar", "violín", "melodía", "tambor"};

struct Toy {
    Model model;
    Lexicon lex;

    void add(const std::string& word, std::vector<float> v) {
        normalize(v);
        model.index[word] = model.words.size();
        model.words.push_back(word);
        model.vecs.push_back(std::move(v));
        lex.rarity.push_back(10.0);
        lex.inflected.push_back(false);
    }

    Toy() {
        float tilt = 0.0f;   // que no sean todas idénticas
        for (const auto& w : kSport) add(w, {1, 0, tilt += 0.01f, 0});
        for (const auto& w : kMusic) add(w, {0, 1, tilt -= 0.01f, 0});
        add("opinar", {1, 1, 0, 0});   // a medio camino entre los dos temas
        add("alegre", {0, 0, 1, 0});
        add("triste", {0, 0, -1, 0});
        add("horrible", {0, 0, -1, 0});
        add("peligro", {0, 0, 0, 1});
        add("incendio", {0, 0, 0, 1});
        add("calma", {0, 0, 0, -1});
        lex.form_to_word["goles"] = model.index["gol"];
    }
};

int main() {
    const Toy toy;
    auto fresh = [&](unsigned seed = 1) { return Mind(toy.model, toy.lex, Mood{}, Memory{}, seed); };
    // La temperatura deja escapar alguna palabra: de 300 (100 semillas), cuántas son de deporte.
    auto sport_words = [&](const char* message) {
        std::ptrdiff_t count = 0;
        for (unsigned seed = 0; seed < 100; ++seed)
            for (const auto& w : fresh(seed).hear(message).words) count += static_cast<std::ptrdiff_t>(kSport.count(w));
        return count;
    };

    // Responder
    {
        Mind mind = fresh();
        const Reply r = mind.hear("¿Te gusta el FÚTBOL?");
        check(r.kind == Reply::Kind::Answer && r.words.size() == 3, "answers with three words");
        check(sport_words("me gusta el fútbol") >= 285 && sport_words("guitarra") <= 15, "answers stay on the topic");
        check(std::set<std::string>(r.words.begin(), r.words.end()).size() == 3 &&
                  std::count(r.words.begin(), r.words.end(), "fútbol") == 0,
              "words are distinct and do not echo the message");
        check(r.text.find(r.words[0]) != std::string::npos, "the text says the chosen words");
        check(r.surprise == 0.0, "the first message is never a surprise");

        const Reply again = mind.hear("fútbol");
        bool repeated = false;
        for (const auto& w : again.words) repeated = repeated || std::count(r.words.begin(), r.words.end(), w) > 0;
        check(!repeated, "does not repeat the words of its last reply");
    }
    check(sport_words("goles") >= 285, "understands written forms (goles -> gol)");
    {
        Mind a = fresh(7), b = fresh(7);
        bool same = true;
        for (const char* text : {"fútbol", "bien", "guitarra", "horrible"}) same = same && a.hear(text).text == b.hear(text).text;
        check(same, "same seed, same conversation");
    }

    // Sentir
    {
        Mind mind = fresh();
        const double before = mind.mood().get(Neuro::Dopamine);
        const Reply r = mind.hear("horrible");
        check(r.tone.valence < 0 && mind.mood().get(Neuro::Dopamine) < before, "a sad message lowers dopamine");
    }
    {
        Mind mind = fresh();
        const double before = mind.mood().get(Neuro::Noradrenaline);
        const Reply r = mind.hear("incendio");
        check(r.tone.alarm > 0 && mind.mood().get(Neuro::Noradrenaline) > before, "a dangerous message raises noradrenaline");
        mind.hear("incendio");
        check(mind.hear("incendio").state == MoodState::Alarmed, "insisting on danger leaves it alarmed");
    }
    {
        Mind mind = fresh();
        mind.hear("fútbol");
        check(near(mind.hear("estadio").surprise, 0.0), "staying on topic is no surprise");
        const Reply r = mind.hear("guitarra");
        check(r.surprise > 0.9 && r.text.rfind("¿Y eso?", 0) == 0, "changing topic surprises it, and it says so");
    }

    // Seguir el hilo: la misma palabra ambigua se entiende según el contexto
    {
        // De 60 palabras (20 semillas), cuántas son de deporte al decir "opinar" después de un tema.
        auto sport_words_after = [&](const char* topic, double serotonin) {
            int count = 0;
            for (unsigned seed = 0; seed < 20; ++seed) {
                Mind mind = fresh(seed);
                mind.hear(topic);
                mind.mood().set(Neuro::Serotonin, serotonin);
                mind.mood().set(Neuro::Noradrenaline, 1.0);   // elige casi siempre lo más cercano
                for (const auto& w : mind.hear("opinar").words) count += static_cast<int>(kSport.count(w));
            }
            return count;
        };
        check(sport_words_after("fútbol", 1.0) >= 58 && sport_words_after("guitarra", 1.0) <= 2,
              "with serotonin, context decides what an ambiguous word means");
        const int lost = sport_words_after("guitarra", 0.0);
        check(lost > 15 && lost < 45, "without serotonin it loses the thread");
    }

    // Atender: qué palabras del mensaje importan, según lo que venían hablando
    {
        auto weight_of = [](const Reply& r, const std::string& word) {
            for (const auto& [w, x] : r.attention)
                if (w == word) return x;
            return -1.0;
        };
        auto heard_after = [&](const char* topic, const char* message, double acetylcholine = 0.5) {
            Mind mind = fresh();
            mind.hear(topic);
            mind.mood().set(Neuro::Acetylcholine, acetylcholine);
            return mind.hear(message);
        };

        const Reply alone = fresh().hear("opinar fútbol");
        check(alone.attention.size() == 2 && near(weight_of(alone, "opinar") + weight_of(alone, "fútbol"), 1.0),
              "one attention weight per word, adding up to 1");
        check(near(fresh().hear("fútbol").attention[0].second, 1.0), "a single word takes all the attention");

        const Reply sport = heard_after("estadio", "¿qué opinas del fútbol? opinar fútbol");
        check(weight_of(sport, "fútbol") > weight_of(sport, "opinar"),
              "after talking about sport, \"fútbol\" weighs more than \"opinar\"");
        const Reply music = heard_after("guitarra", "opinar fútbol");
        check(weight_of(music, "opinar") > weight_of(music, "fútbol"),
              "after talking about music, the same words weigh the other way");

        const double focused = weight_of(heard_after("estadio", "opinar fútbol", 1.0), "fútbol");
        const double diffuse = weight_of(heard_after("estadio", "opinar fútbol", 0.0), "fútbol");
        check(focused > weight_of(sport, "fútbol") && diffuse < weight_of(sport, "fútbol") && diffuse > 0.5,
              "acetylcholine sharpens the focus");

        const Reply sad = heard_after("estadio", "fútbol horrible", 1.0);
        check(weight_of(sad, "horrible") < 0.5 && sad.tone.valence < 0,
              "a sad word off the topic still sets the tone, even with sharp focus");
    }

    // Aprender de "bien" y "mal"
    {
        Mind mind = fresh();
        const Reply r = mind.hear("bien");
        check(r.kind == Reply::Kind::NothingToJudge && mind.memory().size() == 0, "praise before any reply teaches nothing");
    }
    {
        Mind mind = fresh();
        const Reply answer = mind.hear("fútbol");
        const Reply first = mind.hear("¡Muy bien!");
        check(first.kind == Reply::Kind::Judged && near(first.reward_surprise, 1.0), "the first praise is fully unexpected");
        check(mind.memory().size() == 3 && near(mind.memory().strength("fútbol", answer.words[0]), 0.5),
              "praise links what you said with what it answered");
        check(near(mind.hear("bien").reward_surprise, 0.7), "the second praise surprises less");
        check(mind.hear("mal").reward_surprise < -1.0, "a scolding hurts more when it expected praise");
    }
    {
        Mind by_text = fresh(3), by_call = fresh(3);
        by_text.hear("fútbol");
        by_call.hear("fútbol");
        check(by_text.hear("mal").text == by_call.feedback(false).text &&
                  near(by_text.mood().get(Neuro::Dopamine), by_call.mood().get(Neuro::Dopamine)),
              "feedback(false) is the same as saying \"mal\"");
    }
    {
        Mind mind = fresh();
        mind.hear("fútbol");
        check(mind.hear("el gol estuvo bien").kind == Reply::Kind::Answer, "\"bien\" inside a longer sentence is not a verdict");
    }
    {
        Memory memory;
        memory.add("fútbol", "piano", 20.0);
        Mind mind(toy.model, toy.lex, Mood{}, memory, 1);
        const Reply r = mind.hear("fútbol");
        check(std::count(r.words.begin(), r.words.end(), "piano") == 1, "a strong memory brings a word from another topic");
    }

    // No entender
    {
        Mind mind = fresh();
        mind.hear("fútbol");
        const Reply r = mind.hear("xqzt 123");
        check(r.kind == Reply::Kind::NotUnderstood && r.words.empty() && !r.text.empty(), "says so when it knows no word");
        check(mind.hear("bien").kind == Reply::Kind::Judged && mind.memory().linked("fútbol").size() == 3,
              "and the verdict still goes to its last real reply");
    }

    // Dormir
    {
        Memory memory;
        memory.add("fútbol", "gol", 2.0);
        memory.add("fútbol", "piano", 0.12);
        Mind mind(toy.model, toy.lex, Mood{}, memory, 1);
        Reply r;
        for (int i = 0; i < 20; ++i) r = mind.hear("fútbol");
        check(r.sleepy && r.state == MoodState::Tired, "twenty messages leave it sleepy");
        const auto c = mind.sleep();
        check(c.kept == 1 && c.forgotten == 1 && near(mind.mood().get(Slow::Melatonin), 0.0),
              "sleeping rests it, keeps strong memories and drops weak ones");
        check(!mind.hear("fútbol").sleepy, "wakes up rested");
    }

    return failures == 0 ? 0 : 1;
}
