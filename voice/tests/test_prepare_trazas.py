import random

from prepare_trazas import split_answer, to_row
from qwen35.data import chat


def test_split_answer():
    assert split_answer("<think>\nI add.\n</think>\n\nIt is 4.") == ("I add.", "It is 4.")
    assert split_answer("<think>sin cerrar") is None and split_answer("<think></think> x") is None


def test_to_row_renders_with_gate():
    row = to_row("s", "codigo", "Solve it.", "I add.", "```cpp\nint main(){}\n```", 300, random.Random(1))
    assert row["gate"]["budget"] in (0, 512)
    assert chat(row)[0]["content"].split("</pensamiento>")[0].splitlines()[-1].startswith("deliberación:")
