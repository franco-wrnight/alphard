// Piensa en voz alta: lee mensajes de stdin y escribe, por cada uno, una línea JSON con lo que
// pensó el Mind (ánimo, tono, atención, sorpresa y asociaciones). Es el puente hacia la voz.
//
//   ./think ../models/full/vectors.txt [--fresh] [--serene]
//
// Carga lo mismo que chat.cpp (vocab.tsv, forms.tsv, mood.txt y memories.tsv de la carpeta del
// modelo), pero nunca guarda nada.
//   --fresh   cada línea la escucha una mente nueva: para mensajes sueltos, no una conversación
//   --serene  ignora mood.txt y parte del ánimo sereno de diseño (para fabricar datos)
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include "conversation.hpp"
#include "json_out.hpp"
#include "mind.hpp"
#include "model.hpp"
#include "mood.hpp"
#include "mood_io.hpp"

namespace {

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

const char* kind_name(Reply::Kind k) {
    switch (k) {
        case Reply::Kind::Answer: return "answer";
        case Reply::Kind::Judged: return "judged";
        case Reply::Kind::NothingToJudge: return "nothing_to_judge";
        case Reply::Kind::NotUnderstood: return "not_understood";
    }
    return "not_understood";
}

// Una línea JSONL con lo que pensó el Mind al escuchar un mensaje.
void print_reply(std::ostream& out, const std::string& message, const Reply& r, const Mood& mood) {
    const auto key = [&out](const char* name) {
        json_string(out, name);
        out.put(':');
    };
    out.put('{');
    key("message");
    json_string(out, message);
    out.put(',');
    key("kind");
    json_string(out, kind_name(r.kind));
    out.put(',');
    key("text");
    json_string(out, r.text);
    out.put(',');
    key("state");
    json_string(out, state_name(r.state));

    out << ",\"neuro\":{";
    for (std::size_t i = 0; i < kNeuroNames.size(); ++i) {
        if (i) out.put(',');
        key(kNeuroNames[i]);
        json_number(out, level_of(mood, neuro_at(i)));
    }
    out << "},\"temperature\":";
    json_number(out, mood.temperature());
    out << ",\"tone\":{\"valence\":";
    json_number(out, r.tone.valence);
    out << ",\"alarm\":";
    json_number(out, r.tone.alarm);
    out << "},\"surprise\":";
    json_number(out, r.surprise);

    out << ",\"attention\":";
    json_array(out, r.attention, [](std::ostream& o, const auto& word_weight) {
        o.put('[');
        json_string(o, word_weight.first);
        o.put(',');
        json_number(o, word_weight.second);
        o.put(']');
    });
    out << ",\"words\":";
    json_array(out, r.words, [](std::ostream& o, const std::string& w) { json_string(o, w); });
    // Flush per line: the chat bridge keeps one think process and waits for each reply.
    out << "}\n" << std::flush;
}

struct Options {
    std::string vectors;
    bool fresh = false;
    bool serene = false;
};

std::optional<Options> parse_options(int argc, char** argv) {
    if (argc < 2) return std::nullopt;
    Options o{argv[1]};
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--fresh") o.fresh = true;
        else if (arg == "--serene") o.serene = true;
        else return std::nullopt;
    }
    return o;
}

Mood initial_mood(const std::string& path, bool serene) {
    Mood mood;
    if (serene) return mood;
    if (std::ifstream f(path); f && !load_mood(mood, f))
        std::cerr << "(no pude leer " << path << ": empiezo sereno)\n";
    return mood;
}

Memory initial_memory(const std::string& path) {
    Memory memory;
    if (std::ifstream f(path); f && !memory.load(f))
        std::cerr << "(no pude leer " << path << ": empiezo sin recuerdos)\n";
    return memory;
}

}  // namespace

int main(int argc, char** argv) {
    const auto options = parse_options(argc, argv);
    if (!options) {
        std::cerr << "Uso: ./think ../models/full/vectors.txt [--fresh] [--serene]\n";
        return 1;
    }

    Model m;
    if (!load_model(options->vectors, m)) {
        std::cerr << "No pude leer " << options->vectors << "\n";
        return 1;
    }
    const std::string dir = directory_of(options->vectors);
    const Lexicon lex = load_lexicon(dir, m);
    if (lex.form_to_word.empty())
        std::cerr << "Aviso: sin " << dir << "/forms.tsv solo entiendo palabras exactas.\n";
    const Mood mood = initial_mood(dir + "/mood.txt", options->serene);
    const Memory memory = initial_memory(dir + "/memories.tsv");

    // Mind guarda referencias al modelo y al léxico: para empezar de cero se reconstruye.
    // Reiniciar solo el ánimo no bastaría, porque el contexto y las últimas respuestas cambian la
    // sorpresa y la atención del mensaje siguiente.
    std::random_device seed;
    std::optional<Mind> mind;
    mind.emplace(m, lex, mood, memory, seed());

    std::string line;
    while (std::getline(std::cin, line)) {
        if (options->fresh) mind.emplace(m, lex, mood, memory, seed());
        print_reply(std::cout, line, mind->hear(line), mind->mood());
    }
    return 0;
}
