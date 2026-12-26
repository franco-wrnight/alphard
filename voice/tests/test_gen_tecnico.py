import random

from deliberacion import BUDGETS
from gen_tecnico import code_block, make_row, mood_thought
from qwen35.data import chat

ITEM = {"id": "x1", "area": "algebra_lineal", "problem": "Calcula el determinante de [[2, 0], [0, 3]].",
        "answer": "6", "lang": "es"}
GOOD = ("Primero veo que la matriz es diagonal, entonces el determinante es el producto de la diagonal: "
        "dos por tres, que da seis.")


def solver(answer):
    return lambda system, problem: (GOOD, f"Ya, al tiro: es el producto de la diagonal. \\boxed{{{answer}}}")


def run(item=ITEM, answer="6", seed=0, bench=()):
    rng = random.Random(seed)
    return make_row(item, mood_thought(rng), solver(answer), lambda t: len(t.split()) * 2, list(bench), rng)


def test_row_format_and_gate():
    rows = [run(seed=s)[0] for s in range(40)]
    assert all(rows)
    for row in rows:
        assert row["task"] == "matematica" and row["gate"]["budget"] in (0,) + BUDGETS
        assert ("reasoning" in row["messages"][1]) == row["gate"]["think"]
        msgs = chat(row)
        last = msgs[0]["content"].split("</pensamiento>")[0].splitlines()[-1]
        assert last.startswith("deliberación: ")
    assert 2 <= sum(not r["gate"]["think"] for r in rows) <= 12      # ~15 % sin deliberar


def test_rejects_wrong_answer_and_benchmark_overlap():
    assert run(answer="5") == (None, "incorrecto")
    assert run(bench=[ITEM["problem"] + " y explica"]) == (None, "benchmark")


def test_code_block_takes_last_of_language():
    text = "```python\nprint(1)\n```\ntexto\n```cpp\nint main(){}\n```\n```python\nprint(2)\n```"
    assert code_block(text, "python") == "print(2)\n" and code_block(text, "cpp") == "int main(){}\n"


def test_mood_keeps_mind_attention():
    t = mood_thought(random.Random(3), {"attention": [["matriz", 0.7]], "words": ["ruido"], "state": "triste"})
    assert t["attention"] == [["matriz", 0.7]] and "words" not in t and t["state"] in (
        "sereno", "alegre", "triste", "alerta", "cansado")


def test_rejects_meta_reasoning():
    meta = GOOD + " Debo razonar siempre en español, como indica el system prompt."
    rng = random.Random(0)
    row = make_row(ITEM, mood_thought(rng), lambda s, p: (meta, "Ya, al tiro: es el producto de la diagonal. \\boxed{6}"),
                   lambda t: 10, [], rng)
    assert row == (None, "meta")
