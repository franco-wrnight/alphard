#include <cmath>
#include <random>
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

    // Tarea 2: matriz de interacción
    {
        Mood m;
        m.interact();
        check(m.get(Neuro::Dopamine) == 0.5 && m.get(Neuro::Serotonin) == 0.7 &&
              m.get(Neuro::Noradrenaline) == 0.3 && m.get(Neuro::Acetylcholine) == 0.5,
              "interact at rest changes nothing");
    }
    {
        Mood m;
        m.set(Neuro::Noradrenaline, 0.8);
        m.set(Neuro::Serotonin, 0.9);
        m.interact();
        // NA: 0.8 - 0.3*(0.9-0.7) ; SER no recibe influencias ; ACH: 0.5 + 0.1*(0.8-0.3)
        check(near(m.get(Neuro::Noradrenaline), 0.74) && near(m.get(Neuro::Serotonin), 0.9) &&
              near(m.get(Neuro::Acetylcholine), 0.55),
              "serotonin calms noradrenaline: 0.74 / 0.9 / 0.55");
    }
    {
        Mood m;
        m.set_interaction(Neuro::Noradrenaline, Neuro::Serotonin, -0.5);
        m.set_interaction(Neuro::Serotonin, Neuro::Noradrenaline, -0.5);
        m.set(Neuro::Noradrenaline, 0.9);
        m.set(Neuro::Serotonin, 0.9);
        m.interact();
        // Desde los niveles anteriores: NA 0.9 - 0.5*0.2 = 0.8 ; SER 0.9 - 0.5*0.6 = 0.6
        check(near(m.get(Neuro::Noradrenaline), 0.8) && near(m.get(Neuro::Serotonin), 0.6),
              "interact uses previous levels for everyone");
    }
    {
        Mood m;
        m.set_interaction(Neuro::Acetylcholine, Neuro::Dopamine, 10.0);
        m.set(Neuro::Dopamine, 1.0);
        m.interact();
        check(m.get(Neuro::Acetylcholine) == 1.0, "interact clamps to [0, 1]");
    }

    // Tarea 3: neurotransmisores lentos y tick()
    {
        const Mood m;
        check(m.get(Slow::Cortisol) == 0.1 && m.get(Slow::Oxytocin) == 0.2 && m.get(Slow::Gaba) == 0.5 &&
              m.get(Slow::Melatonin) == 0.0,
              "slow baselines 0.1 / 0.2 / 0.5 / 0.0");
    }
    {
        Mood m;
        m.set(Slow::Cortisol, 1.0);
        m.tick();
        // El cortisol mueve las bases según cuánto se aleja de su propia base, 0.1.
        check(near(m.baseline(Neuro::Noradrenaline), 0.57) && near(m.baseline(Neuro::Serotonin), 0.43),
              "cortisol 1 moves baselines: NA 0.57, SER 0.43");
        for (int i = 0; i < 400; ++i) {
            m.set(Slow::Cortisol, 1.0);
            m.tick();
        }
        check(std::abs(m.get(Neuro::Noradrenaline) - 0.57) < 0.01 && std::abs(m.get(Neuro::Serotonin) - 0.43) < 0.01,
              "chronic cortisol: NA tends to 0.57 and SER to 0.43");
    }
    {
        Mood calm, attached;
        calm.set(Slow::Oxytocin, 0.0);
        attached.set(Slow::Oxytocin, 1.0);
        calm.set(Neuro::Noradrenaline, 1.0);
        attached.set(Neuro::Noradrenaline, 1.0);
        calm.tick();
        attached.tick();
        check(attached.get(Neuro::Noradrenaline) < calm.get(Neuro::Noradrenaline), "oxytocin calms faster");
    }
    {
        Mood m;
        m.set(Slow::Gaba, 1.0);
        m.nudge(Neuro::Noradrenaline, 0.4);
        const bool full = near(m.get(Neuro::Noradrenaline), 0.5);
        Mood n;
        n.set(Slow::Gaba, 0.0);
        n.nudge(Neuro::Noradrenaline, 0.4);
        check(full && near(n.get(Neuro::Noradrenaline), 0.7), "gaba damps nudges: +0.4 -> +0.2 with gaba 1");
    }
    {
        Mood m;
        for (int i = 0; i < 19; ++i) m.tick();
        const bool awake = !m.sleepy();
        m.tick();
        const bool tired = m.sleepy();
        m.sleep();
        check(awake && tired && m.get(Slow::Melatonin) == 0.0, "sleepy after 20 messages, sleep resets melatonin");
    }
    {
        Mood m;
        std::mt19937 gen(7);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        const Neuro fast[] = {Neuro::Dopamine, Neuro::Serotonin, Neuro::Noradrenaline, Neuro::Acetylcholine};
        for (Neuro a : fast)
            for (Neuro b : fast) m.set_interaction(a, b, u(gen) < 0.5 ? -5.0 : 5.0);
        bool inside = true;
        for (int i = 0; i < 1000; ++i) {
            for (Neuro a : fast) m.nudge(a, u(gen) * 4 - 2);
            m.set(Slow::Cortisol, u(gen));
            m.tick();
            for (Neuro a : fast) inside = inside && m.get(a) >= 0.0 && m.get(a) <= 1.0;
            for (Slow b : {Slow::Cortisol, Slow::Oxytocin, Slow::Gaba, Slow::Melatonin})
                inside = inside && m.get(b) >= 0.0 && m.get(b) <= 1.0;
        }
        check(inside, "1000 extreme messages keep the 8 levels in [0, 1]");
    }

    // Estabilidad: sin empujones, vuelve a la calma y se queda ahí.
    {
        Mood m;
        for (int i = 0; i < 500; ++i) m.tick();
        check(near(m.get(Neuro::Dopamine), 0.5) && near(m.get(Neuro::Serotonin), 0.7) &&
              near(m.get(Neuro::Noradrenaline), 0.3) && near(m.get(Neuro::Acetylcholine), 0.5),
              "500 quiet messages: still serene");
    }
    {
        Mood m;
        m.set(Neuro::Dopamine, 0.0);
        m.set(Neuro::Serotonin, 0.1);
        m.set(Neuro::Noradrenaline, 1.0);
        m.set(Neuro::Acetylcholine, 1.0);
        for (int i = 0; i < 300; ++i) m.tick();
        check(std::abs(m.get(Neuro::Dopamine) - 0.5) < 0.01 && std::abs(m.get(Neuro::Serotonin) - 0.7) < 0.01 &&
              std::abs(m.get(Neuro::Noradrenaline) - 0.3) < 0.01 && std::abs(m.get(Neuro::Acetylcholine) - 0.5) < 0.01,
              "after a big shock, 300 messages bring it back to serene");
    }

    // Tarea 5: temperatura según la noradrenalina
    {
        Mood m;
        bool decreasing = true;
        double last = 1e9;
        for (int i = 0; i <= 10; ++i) {
            m.set(Neuro::Noradrenaline, i / 10.0);
            const double t = m.temperature();
            decreasing = decreasing && t > 0 && t < last;
            last = t;
        }
        m.set(Neuro::Noradrenaline, 0.0);
        const double hot = m.temperature();
        m.set(Neuro::Noradrenaline, 1.0);
        check(decreasing && near(hot, 0.2) && near(m.temperature(), 0.02),
              "temperature falls from 0.2 (NA 0) to 0.02 (NA 1)");
    }

    // Foco de la atención según la acetilcolina
    {
        Mood m;
        const double rest = m.attention_temperature();
        m.set(Neuro::Acetylcholine, 1.0);
        const double sharp = m.attention_temperature();
        m.set(Neuro::Acetylcholine, 0.0);
        check(near(rest, 1.0) && near(sharp, 0.25) && near(m.attention_temperature(), 4.0),
              "attention focus: ACh 0.5 -> 1, 1 -> 0.25, 0 -> 4");
    }

    return failures == 0 ? 0 : 1;
}
