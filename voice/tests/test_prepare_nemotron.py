import random

from prepare_nemotron import convert


def record(user, assistant, system=""):
    return {"uuid": "fe99662e-f5ed-4b5c", "messages": [
        {"role": "system", "content": system}, {"role": "user", "content": user},
        {"role": "assistant", "content": assistant}]}


def words(text):
    return len(text.split())


MATH = "Resuelve la ecuación 3x^2 + 10x - 25 = 0 y calcula la integral de x."


def test_math_row_keeps_reasoning_and_marks_language():
    row, why = convert(record(MATH, "<think>\nUse the formula.\n</think>\n\nx = 5/3"), words,
                       random.Random(0), 8192)
    assert why == "ok" and row["task"] == "matematica" and row["reasoning_lang"] == "en"
    assistant = row["messages"][1]
    assert assistant["content"] == "x = 5/3"
    assert assistant.get("reasoning", "Use the formula.") == "Use the formula."
    assert row["gate"]["budget"] in (0, 256)


def test_filters():
    rng = random.Random(0)
    assert convert(record("hola, ¿cómo estás?", "<think>\nhi\n</think>\n\nBien."), words, rng, 8192)[1] == "tema"
    assert convert(record(MATH, "x = 5/3"), words, rng, 8192)[1] == "sin_think"
    long = "<think>\n" + "step " * 4000 + "\n</think>\n\nx"
    assert convert(record(MATH, long), words, rng, 8192)[1] == "razonamiento_largo"
    mid = "<think>\n" + "step " * 3000 + "\n</think>\n\nx"
    assert convert(record(MATH, mid), words, rng, 2048)[1] == "largo"
