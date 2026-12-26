import json
import os

import pytest
from conftest import ROOT

from deliberacion import BUDGETS, TASKS, Gate, budget_bucket, detect_task, gate


def mind(state="sereno", ach=0.5, na=0.3, surprise=0.0):
    return {"state": state, "surprise": surprise,
            "neuro": {"acetylcholine": ach, "noradrenaline": na, "melatonin": 0.05}}


def test_gate_technical_budget():
    assert gate(mind(ach=0.5), "codigo") == Gate(True, 2048)
    assert gate(mind(ach=1.0), "matematica") == Gate(True, 3072)
    assert gate(mind("cansado", ach=0.0), "cli") == Gate(True, 512)
    assert gate(mind(ach=0.0), "codigo") == Gate(True, 1024)


def test_gate_chat():
    assert gate(mind(na=0.3, surprise=0.1), "charla") == Gate(False, 0)
    assert gate(mind(na=0.6), "charla") == Gate(True, 256)
    assert gate(mind(surprise=0.5), "charla") == Gate(True, 256)


def test_gate_without_mind_is_serene():
    assert gate(None, "codigo") == Gate(True, 2048)
    assert gate(None, "charla") == Gate(False, 0)


def test_budget_bucket():
    assert [budget_bucket(n) for n in (1, 256, 257, 3072)] == [256, 256, 512, 3072]
    assert BUDGETS == (256, 512, 1024, 2048, 3072)
    with pytest.raises(ValueError):
        budget_bucket(3073)


def test_detector_accuracy():
    with open(os.path.join(ROOT, "data", "tareas_etiquetadas.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) >= 100 and {r["task"] for r in rows} == set(TASKS)
    wrong = [(r["text"], r["task"], detect_task(r["text"])) for r in rows if detect_task(r["text"]) != r["task"]]
    assert len(wrong) <= 0.1 * len(rows), wrong
