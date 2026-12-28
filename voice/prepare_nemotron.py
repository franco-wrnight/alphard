"""Nemotron-Post-Training-Dataset-v2, split multilingual_es, in the format of qwen35/data.py.

The question and the answer are in Spanish; the <think> is DeepSeek-R1's, in English. Rows are kept
only when the reasoning fits the largest budget (3072 tokens) and the whole turn fits --max-len, and
only for math, code and CLI (deliberacion.detect_task on the question). "reasoning_lang" marks the
English reasoning so the mix can weigh it or replace it later.

  python prepare_nemotron.py --shards DIR/multilingual_es-*.parquet --out OUT.jsonl --n 6000
"""

import argparse
import json
import random

from deliberacion import BUDGETS, detect_task
from prepare_trazas import split_answer, to_row

KEEP = ("matematica", "codigo", "cli")


def convert(record, count, rng, max_len):
    """One row for data.py, or (None, reason)."""
    msgs = [m for m in record["messages"] if m["role"] != "system" or m["content"].strip()]
    if len(msgs) != 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
        return None, "turnos"
    user = msgs[0]["content"].strip()
    task = detect_task(user)
    if task not in KEEP:
        return None, "tema"
    parts = split_answer(msgs[1]["content"])
    if not parts:
        return None, "sin_think"
    reasoning, answer = parts
    n = count(reasoning)
    if n > BUDGETS[-1]:
        return None, "razonamiento_largo"
    if n + count(user) + count(answer) + 200 > max_len:  # 200: template and <pensamiento>
        return None, "largo"
    row = to_row("nemotron-" + record["uuid"][:12], task, user, reasoning, answer, n, rng)
    row["reasoning_lang"] = "en"
    return row, "ok"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shards", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    import pyarrow.parquet as pq
    from gen_tecnico import _tokenizer
    count, rng = _tokenizer(), random.Random(a.seed)
    rows, why = [], {}
    for shard in a.shards:
        for record in pq.read_table(shard, columns=["uuid", "messages"]).to_pylist():
            row, reason = convert(record, count, rng, a.max_len)
            why[reason] = why.get(reason, 0) + 1
            if row:
                rows.append(row)
        if len(rows) >= a.n:
            break
    rng.shuffle(rows)
    rows = rows[:a.n]
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tasks, budgets = {}, {}
    for r in rows:
        tasks[r["task"]] = tasks.get(r["task"], 0) + 1
        budgets[r["gate"]["budget"]] = budgets.get(r["gate"]["budget"], 0) + 1
    print(f"{a.out}: {len(rows)} filas · {tasks} · presupuestos {dict(sorted(budgets.items()))} · vistas {why}")


if __name__ == "__main__":
    main()
