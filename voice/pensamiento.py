"""El pensamiento de Alphard en texto: lo que el Mind de C++ siente y nota, para que la voz lo lea.

`src/think` imprime una línea JSON por mensaje (ánimo, neurotransmisores, tono, atención,
asociaciones, sorpresa). Aquí se convierte en un bloque corto que va antes de la pregunta:

  <pensamiento>
  ánimo: triste · dopamina 0.31 · serotonina 0.42 · …
  atención: trabajo 0.45, horrible 0.30
  asociaciones: cansancio, oficina
  sorpresa: 0.12
  </pensamiento>

Lo usan gen_dialogos.py (para fabricar datos) y el modelo al conversar: el formato tiene que ser
el mismo en los dos lados, por eso vive en un solo lugar.
"""

import json
import subprocess

MOODS = ["sereno", "alegre", "triste", "alerta", "cansado"]
# src/think usa los nombres del código (en inglés); la voz los lee en español.
NAMES = {"dopamine": "dopamina", "serotonin": "serotonina", "noradrenaline": "noradrenalina",
         "acetylcholine": "acetilcolina", "cortisol": "cortisol", "oxytocin": "oxitocina",
         "gaba": "GABA", "melatonin": "melatonina", "valence": "valencia", "alarm": "alarma"}


def think(binary, vectors, messages, fresh=True, serene=True):
    """Corre src/think sobre varios mensajes y devuelve un dict por mensaje (o None si no entendió).
    fresh: cada mensaje lo escucha una mente nueva. serene: parte del ánimo de diseño, no de mood.txt."""
    args = [binary, vectors] + (["--fresh"] if fresh else []) + (["--serene"] if serene else [])
    stdin = "\n".join(m.replace("\n", " ") for m in messages) + "\n"
    out = subprocess.run(args, input=stdin, capture_output=True, text=True, check=True).stdout
    rows = [json.loads(line) for line in out.splitlines() if line.strip().startswith("{")]
    if len(rows) != len(messages):
        raise RuntimeError(f"think devolvió {len(rows)} líneas para {len(messages)} mensajes")
    return [r if r.get("kind") == "answer" else None for r in rows]


def _num(v):
    return f"{v:.2f}" if isinstance(v, (int, float)) else str(v)


def _levels(pairs, sep):
    return sep.join(f"{NAMES.get(k.lower(), k)} {_num(v)}" for k, v in pairs)


def block(thought, mood=None, gate=None, technical=False):
    """El bloque <pensamiento>. thought: dict de think (puede ser None); mood: fuerza el ánimo.
    gate: la Gate de deliberacion.py, agrega la línea de deliberación al final. technical: omite las
    asociaciones, que en lo técnico solo meten ruido."""
    t = thought or {}
    state = mood or t.get("state") or "sereno"
    # Un ánimo forzado (datos sintéticos) distinto del que calculó el Mind contradiría sus niveles:
    # entonces queda solo el nombre del ánimo.
    neuro = (t.get("neuro") or {}) if mood in (None, t.get("state")) else {}
    lines = ["ánimo: " + " · ".join([state] + ([_levels(neuro.items(), " · ")] if neuro else []))]
    tone = t.get("tone")
    if isinstance(tone, dict) and tone:
        lines.append("tono del mensaje: " + _levels(tone.items(), ", "))
    attention = t.get("attention") or []
    if attention:
        top = sorted(attention, key=lambda p: -p[1])[:5]
        lines.append("atención: " + ", ".join(f"{w} {_num(p)}" for w, p in top))
    words = t.get("words") or []
    if words and not technical:
        lines.append("asociaciones: " + ", ".join(words[:6]))
    if "surprise" in t:
        lines.append("sorpresa: " + _num(t["surprise"]))
    if gate is not None:
        lines.append(f"deliberación: sí · {gate.budget} tokens" if gate.think else "deliberación: no")
    return "<pensamiento>\n" + "\n".join(lines) + "\n</pensamiento>"
