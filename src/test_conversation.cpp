#include <cmath>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "conversation.hpp"

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "ok    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

bool near(double x, double y, double tol = 1e-9) { return std::abs(x - y) < tol; }

int main() {
    // Palabras de un mensaje
    check(tokenize("¡Hola, HOY tuve un DÍA horrible!") ==
              std::vector<std::string>{"hola", "hoy", "tuve", "un", "día", "horrible"},
          "tokenize lowercases, keeps accents, drops punctuation");
    check(tokenize("ÁÉÍÓÚÑÜ niño, ¿qué?") == std::vector<std::string>{"áéíóúñü", "niño", "qué"},
          "tokenize lowercases Spanish capitals");
    check(tokenize("3 gatos y 2 perros...") == std::vector<std::string>{"gatos", "y", "perros"},
          "tokenize drops numbers");
    check(tokenize("  ¡¿?! ").empty(), "tokenize of punctuation is empty");

    // Tono: las palabras fuertes y raras pesan más
    check(near(weighted_tone({}, {}), 0.0), "no words, neutral tone");
    check(near(weighted_tone({2.0, 0.0}, {1.0, 1.0}), 2.0), "a neutral word does not dilute a strong one");
    check(weighted_tone({-3.0, 1.0, 1.0}, {1.0, 1.0, 1.0}) < 0, "one strong negative beats two mild positives");
    check(weighted_tone({2.0, -2.0}, {3.0, 1.0}) > 0, "the rarer word wins a tie in strength");

    // Sorpresa: 0 si el mensaje sigue el tema, 1 si no tiene nada que ver
    check(surprise_from_cosine(0.8) == 0.0 && surprise_from_cosine(0.35) == 0.0, "on topic is no surprise");
    check(near(surprise_from_cosine(0.0), 1.0) && surprise_from_cosine(-0.5) == 1.0, "unrelated is full surprise");
    check(surprise_from_cosine(0.2) > 0.0 && surprise_from_cosine(0.2) < 1.0, "in between is partial");

    // Palabras que sirven para responder: ni tan comunes ("hoy") ni rarísimas ("azaro"), y no conjugadas
    check(good_reply_word(12.0, false) && !good_reply_word(12.0, true), "inflected forms are not replies");
    check(!good_reply_word(7.6, false) && !good_reply_word(16.9, false), "too common or too rare are not replies");
    check(good_reply_word(8.9, false) && good_reply_word(15.4, false), "guitarra and uncommon words are replies");

    // Reacción del ánimo al tono
    {
        Mood calm, happy;
        react(happy, Tone{2.0, 0.0}, 0.0);
        check(happy.get(Neuro::Dopamine) > calm.get(Neuro::Dopamine) &&
                  happy.get(Neuro::Serotonin) > calm.get(Neuro::Serotonin),
              "positive message raises dopamine and serotonin");
    }
    {
        Mood calm, scared;
        react(scared, Tone{-1.0, 2.0}, 0.0);
        check(scared.get(Neuro::Noradrenaline) > calm.get(Neuro::Noradrenaline) &&
                  scared.get(Slow::Cortisol) > calm.get(Slow::Cortisol) &&
                  scared.get(Neuro::Dopamine) < calm.get(Neuro::Dopamine),
              "alarming message raises noradrenaline and cortisol, lowers dopamine");
    }
    {
        Mood a, b;
        react(a, Tone{0.0, 0.0}, 0.0);
        react(b, Tone{0.0, 0.0}, 1.0);
        check(b.get(Neuro::Noradrenaline) > a.get(Neuro::Noradrenaline), "surprise raises noradrenaline");
        check(a.get(Slow::Oxytocin) > Mood{}.get(Slow::Oxytocin), "every message raises oxytocin a little");
    }
    {
        Mood m;
        react(m, Tone{1e9, -1e9}, 5.0);
        check(m.get(Neuro::Dopamine) <= 1.0 && m.get(Neuro::Noradrenaline) >= 0.0, "huge tones stay in range");
    }

    // Dopamina como sorpresa de recompensa
    {
        RewardTracker r;
        const double first = r.feedback(1.0);
        double later = first;
        for (int i = 0; i < 10; ++i) later = r.feedback(1.0);
        check(near(first, 1.0) && later > 0.0 && later < 0.1, "repeated praise surprises less and less");
        const double blame = r.feedback(-1.0);
        check(blame < -1.5, "blame after much praise is a big negative surprise");
    }

    // Recuerdos
    {
        Memory m;
        m.add("perro", "gato", 0.6);
        m.add("perro", "gato", 0.6);
        m.add("perro", "hueso", -0.3);
        check(near(m.strength("perro", "gato"), 1.2) && near(m.strength("perro", "hueso"), -0.3) &&
                  m.strength("gato", "perro") == 0.0,
              "add accumulates per pair, in one direction");
        const auto linked = m.linked("perro");
        check(linked.size() == 2, "linked lists what a word recalls");

        std::stringstream file;
        m.save(file);
        Memory copy;
        check(copy.load(file) && near(copy.strength("perro", "gato"), 1.2) && copy.size() == 2,
              "save then load keeps memories");

        Memory broken;
        broken.add("a", "b", 1.0);
        std::istringstream bad("perro\tgato\tmucho\n");
        check(!broken.load(bad) && near(broken.strength("a", "b"), 1.0), "a corrupt file changes nothing");

        m.add("sol", "luna", 0.05);
        const auto result = m.consolidate();
        check(near(m.strength("perro", "gato"), 1.2) && near(m.strength("perro", "hueso"), -0.15) &&
                  m.strength("sol", "luna") == 0.0 && result.kept == 2 && result.forgotten == 1,
              "sleep keeps strong memories, halves weak ones, forgets the faintest");
    }

    // Estado de ánimo y frases
    {
        Mood m;
        check(classify(m) == MoodState::Serene, "at rest it is serene");
        m.set(Neuro::Dopamine, 0.8);
        check(classify(m) == MoodState::Happy, "high dopamine is happy");
        m.set(Neuro::Noradrenaline, 0.7);
        check(classify(m) == MoodState::Alarmed, "alarm wins over happiness");
        m.set(Slow::Melatonin, 0.9);
        check(classify(m) == MoodState::Tired, "tiredness wins over everything");
        Mood sad;
        sad.set(Neuro::Dopamine, 0.3);
        check(classify(sad) == MoodState::Sad, "low dopamine is sad");
    }
    {
        std::mt19937 gen(3);
        bool all = true;
        for (MoodState s : {MoodState::Serene, MoodState::Happy, MoodState::Sad, MoodState::Alarmed,
                            MoodState::Tired}) {
            for (int i = 0; i < 20; ++i) {
                const std::string p = phrase(s, {"trono", "reina", "corona"}, i % 2 == 0, gen);
                all = all && p.find("trono") != std::string::npos && p.find("reina") != std::string::npos &&
                      p.find("corona") != std::string::npos;
            }
        }
        check(all, "every phrase mentions all chosen words");
        check(join_words({"a"}) == "a" && join_words({"a", "b"}) == "a y b" && join_words({"a", "b", "c"}) == "a, b y c",
              "join_words in Spanish");
        check(!phrase(MoodState::Serene, {}, false, gen).empty(), "no words still says something");
    }

    return failures == 0 ? 0 : 1;
}
