#include <cmath>
#include <iostream>
#include "mood.hpp"

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "ok    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

bool near(double x, double y) { return std::abs(x - y) < 1e-12; }

int main() {
    // Tarea 1: neurotransmisor con base ajustable
    {
        Neurotransmitter n(0.3, 0.12);
        n.set(1.0);
        n.relax();
        check(near(n.get(), 0.916), "relax: 1.0 -> 0.916 (base 0.3, rate 0.12)");
    }
    {
        Neurotransmitter n(0.3, 0.12);
        n.set(1.0);
        n.relax(2.0);
        check(near(n.get(), 0.832), "relax(2.0): twice as fast -> 0.832");
        n.set(1.0);
        n.relax(100.0);
        check(near(n.get(), 0.3), "relax(100.0): never overshoots, lands on 0.3");
    }
    {
        Neurotransmitter n(0.3, 0.12);
        n.set(1.0);
        for (int i = 0; i < 5; ++i) n.relax();
        const bool after5 = (n.get() - 0.3) / 0.7 > 0.5;
        n.relax();
        const bool after6 = (n.get() - 0.3) / 0.7 < 0.5;
        check(after5 && after6, "half life of rate 0.12 is between 5 and 6 messages");
    }
    {
        const Mood m;
        check(m.get(Neuro::Dopamine) == 0.5 && m.get(Neuro::Serotonin) == 0.7 &&
              m.get(Neuro::Noradrenaline) == 0.3 && m.get(Neuro::Acetylcholine) == 0.5,
              "serene baselines 0.5 / 0.7 / 0.3 / 0.5");
    }
    {
        Neurotransmitter n(0.5, 0.1);
        n.set_baseline(1.7);
        const bool high = n.get_baseline() == 1.0;
        n.set_baseline(-0.4);
        check(high && n.get_baseline() == 0.0, "set_baseline clamps to [0, 1]");
    }

    return failures == 0 ? 0 : 1;
}
