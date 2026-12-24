#include <iostream>
#include <sstream>
#include "mood_io.hpp"

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "ok    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

bool is_serene(const Mood& m) {
    return m.get(Neuro::Dopamine) == 0.5 && m.get(Neuro::Serotonin) == 0.7 &&
           m.get(Neuro::Noradrenaline) == 0.3 && m.get(Neuro::Acetylcholine) == 0.5;
}

bool rejects(const std::string& text) {
    Mood m;
    std::istringstream in(text);
    return !load_mood(m, in) && is_serene(m);
}

int main() {
    bool all = true;
    for (const char* n : {"dopamine", "serotonin", "noradrenaline", "acetylcholine",
                          "cortisol", "oxytocin", "gaba", "melatonin"}) all = all && parse_neuro(n);
    check(all, "parse_neuro knows the 8 names");
    check(*parse_neuro("gaba") == AnyNeuro{Slow::Gaba} && *parse_neuro("serotonin") == AnyNeuro{Neuro::Serotonin},
          "parse_neuro maps names to the right neurotransmitter");
    check(!parse_neuro("dopamina") && !parse_neuro("") && !parse_neuro("Dopamine"), "parse_neuro rejects others");

    Mood a;
    a.set(Neuro::Dopamine, 0.123456789);
    a.set(Neuro::Noradrenaline, 1.0);
    a.set(Slow::Melatonin, 0.35);
    std::stringstream file;
    save_mood(a, file);
    Mood b;
    check(load_mood(b, file) && b.get(Neuro::Dopamine) == 0.123456789 && b.get(Neuro::Noradrenaline) == 1.0 &&
              b.get(Neuro::Serotonin) == 0.7 && b.get(Slow::Melatonin) == 0.35,
          "save then load keeps every level");

    check(rejects(""), "empty file is rejected");
    check(rejects("dopamine 0.5\nserotonin 0.7\n"), "missing levels are rejected");
    check(rejects("dopamine 0.5\nserotonin 0.7\nnoradrenaline 0.3\nacetylcholine 0.5\n"),
          "old 4-level file is rejected");
    check(rejects("dopamine 1.5\nserotonin 0.7\nnoradrenaline 0.3\nacetylcholine 0.5\ncortisol 0.1\noxytocin 0.2\ngaba 0.5\nmelatonin 0\n"), "out of range is rejected");
    check(rejects("dopamine abc\nserotonin 0.7\nnoradrenaline 0.3\nacetylcholine 0.5\ncortisol 0.1\noxytocin 0.2\ngaba 0.5\nmelatonin 0\n"), "text is rejected");
    check(rejects("dopamine 0.5 extra\nserotonin 0.7\nnoradrenaline 0.3\nacetylcholine 0.5\ncortisol 0.1\noxytocin 0.2\ngaba 0.5\nmelatonin 0\n"), "extra words are rejected");
    check(rejects("dopamine nan\nserotonin 0.7\nnoradrenaline 0.3\nacetylcholine 0.5\ncortisol 0.1\noxytocin 0.2\ngaba 0.5\nmelatonin 0\n"), "nan is rejected");

    return failures == 0 ? 0 : 1;
}
