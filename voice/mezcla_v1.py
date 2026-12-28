"""Builds the LoRA v1 data folder (uploaded as a private Kaggle dataset).

  python mezcla_v1.py --out DIR [--nemotron ../data/gen/nemotron_es.jsonl] [--sft ../data/gen/sft]

DIR gets:
  nemotron.jsonl      Spanish math/code/CLI, English R1 reasoning (prepare_nemotron.py), minus val
  propios.jsonl       own verified traces, Spanish reasoning (gen_tecnico.py, gen_cli.py)
  pensar_es.jsonl     HuggingFaceH4/Multilingual-Thinking, Spanish reasoning rows
  sft.jsonl           Spanish chat (prepare_sft.py)
  val.jsonl           held-out Nemotron + SFT rows
  mezcla.json         weights for lora_qwen35.py --data, counts and the commit
"""

import argparse
import json
import os
import random
import subprocess

from gen_tecnico import mood_thought

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "..", "data", "gen")
OWN = ["tecnico_algebra_lineal.jsonl", "tecnico_calculo_multivariable.jsonl", "tecnico_competitiva.jsonl",
       "cli.jsonl"]
# Weight = times each row is seen per epoch.
WEIGHTS = {"nemotron.jsonl": 1, "propios.jsonl": 5, "pensar_es.jsonl": 1, "sft.jsonl": 0.2}
VAL_NEMOTRON, VAL_SFT = 150, 150


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def multilingual_thinking(rng):
    """Spanish-reasoning rows; the developer prompt is dropped (it names a persona that is not Alphard)."""
    from datasets import load_dataset
    rows = []
    for r in load_dataset("HuggingFaceH4/Multilingual-Thinking", split="train"):
        if r["reasoning_language"] != "Spanish":
            continue
        rows.append({"source": "multilingual-thinking", "task": "charla", "thought": mood_thought(rng),
                     "messages": [{"role": "user", "content": r["user"]},
                                  {"role": "assistant", "content": r["final"], "reasoning": r["analysis"]}]})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--nemotron", default=os.path.join(GEN, "nemotron_es.jsonl"))
    p.add_argument("--sft", default=os.path.join(GEN, "sft"))
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)

    nem = read(a.nemotron)
    rng.shuffle(nem)
    sft_val = read(os.path.join(a.sft, "val.jsonl"))[:VAL_SFT]
    files = {
        "nemotron.jsonl": nem[VAL_NEMOTRON:],
        "propios.jsonl": [r for f in OWN for r in read(os.path.join(GEN, f))],
        "pensar_es.jsonl": multilingual_thinking(rng),
        "sft.jsonl": read(os.path.join(a.sft, "train.jsonl")),
        "val.jsonl": nem[:VAL_NEMOTRON] + sft_val,
    }
    for name, rows in files.items():
        write(os.path.join(a.out, name), rows)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    info = {"commit": commit, "seed": a.seed, "weights": WEIGHTS,
            "rows": {k: len(v) for k, v in files.items()},
            "per_epoch": {k: round(len(files[k]) * w) for k, w in WEIGHTS.items()}}
    with open(os.path.join(a.out, "mezcla.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
