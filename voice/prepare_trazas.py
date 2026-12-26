"""Primera versión de la deliberación: razonamientos ya hechos (en inglés) de open-r1/Mixture-of-Thoughts.

Toma problemas de matemáticas y de código con su <think> de DeepSeek R1, solo los que caben en la T4
(num_tokens ≤ --max-tokens), y los escribe en el formato de qwen35/data.py: el razonamiento va en
"reasoning", la respuesta en "content", y el <pensamiento> lleva un ánimo sorteado y la línea de
deliberación con el tramo justo superior al largo del razonamiento. Un 15 % va sin deliberar.
En matemáticas van primero los de cálculo en varias variables y álgebra lineal (fuentes.TOPIC).

La versión en español (gen_tecnico.py) reemplaza a esta cuando esté lista.

Uso (en Colab, escribe a Drive):
  python prepare_trazas.py --out /content/drive/MyDrive/alphard-qwen/trazas --math 2000 --code 2000
"""

import argparse
import json
import os
import random
import re

from deliberacion import budget_bucket
from fuentes import TOPIC
from gen_tecnico import NO_THINK, mood_thought

THINK = re.compile(r"^\s*<think>\s*(.*?)\s*</think>\s*(.*)$", re.S)


def split_answer(text):
    """(razonamiento, respuesta) de una respuesta de R1, o None si no trae un <think> completo."""
    m = THINK.match(text)
    if not m or not m.group(1).strip() or not m.group(2).strip():
        return None
    return m.group(1).strip(), m.group(2).strip()


def to_row(source, task, user, reasoning, answer, n_reasoning, rng):
    think_it = rng.random() >= NO_THINK
    assistant = {"role": "assistant", "content": answer}
    if think_it:
        assistant["reasoning"] = reasoning
    return {"source": source, "category": task, "task": task, "thought": mood_thought(rng),
            "gate": {"think": think_it, "budget": budget_bucket(n_reasoning) if think_it else 0},
            "messages": [{"role": "user", "content": user}, assistant]}


def collect(config, n, max_tokens, count, rng, prefer=None):
    from datasets import load_dataset
    task = "matematica" if config == "math" else "codigo"
    first, rest = [], []
    for r in load_dataset("open-r1/Mixture-of-Thoughts", config, split="train", streaming=True):
        if r["num_tokens"] > max_tokens or len(r["messages"]) != 2:
            continue
        user, reply = r["messages"][0]["content"], r["messages"][1]["content"]
        parts = split_answer(reply)
        if not parts:
            continue
        n_reasoning = count(parts[0])
        if n_reasoning > 3072:
            continue
        row = to_row(r["source"], task, user, parts[0], parts[1], n_reasoning, rng)
        (first if prefer and prefer.search(user) else rest).append(row)
        if len(first) >= n or len(first) + len(rest) >= 3 * n:
            break
    rng.shuffle(rest)
    return (first + rest)[:n]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--math", type=int, default=2000)
    p.add_argument("--code", type=int, default=2000)
    p.add_argument("--max-tokens", type=int, default=3500, help="razonamiento + respuesta, en tokens de R1")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    from gen_tecnico import _tokenizer
    count, rng = _tokenizer(), random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    topic = re.compile("|".join(f"(?:{t.pattern})" for t in TOPIC.values()), re.I)
    for config, n, prefer in (("math", a.math, topic), ("code", a.code, None)):
        rows = collect(config, n, a.max_tokens, count, rng, prefer)
        path = os.path.join(a.out, f"{config}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        budgets = {}
        for r in rows:
            budgets[r["gate"]["budget"]] = budgets.get(r["gate"]["budget"], 0) + 1
        print(f"{path}: {len(rows)} filas · presupuestos {dict(sorted(budgets.items()))}", flush=True)


if __name__ == "__main__":
    main()
