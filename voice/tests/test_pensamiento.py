from deliberacion import Gate
from pensamiento import block

T = {"state": "sereno", "neuro": {"dopamine": 0.5}, "surprise": 0.1,
     "attention": [["integral", 0.6]], "words": ["cálculo", "área"]}
TODAY = ("<pensamiento>\nánimo: sereno · dopamina 0.50\natención: integral 0.60\n"
         "asociaciones: cálculo, área\nsorpresa: 0.10\n</pensamiento>")


def test_block_unchanged_without_gate():
    assert block(T) == TODAY


def test_block_deliberation_line():
    lines = block(T, gate=Gate(True, 1024)).splitlines()
    assert lines[-2] == "deliberación: sí · 1024 tokens" and lines[-1] == "</pensamiento>"
    assert block(T, gate=Gate(False, 0)).splitlines()[-2] == "deliberación: no"


def test_block_technical_omits_associations():
    text = block(T, gate=Gate(True, 512), technical=True)
    assert "asociaciones" not in text and "atención: integral" in text
