import json

from chilenismos import agree, key, merge

E = {"significado": "¿entiendes?", "registro": "coloquial", "ejemplo": "Es fácil, ¿cachai?",
     "frecuencia": "muy común", "tema": "muletillas"}


def test_merge_dedupes_and_validates(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps(dict(E, expresion="Cachai")) + "\n" + json.dumps({"expresion": "po"}) + "\n")
    b.write_text(json.dumps(dict(E, expresion="¿cachai?")) + "\nno es json\n")
    out = merge([str(a), str(b)])
    assert [e["expresion"] for e in out] == ["Cachai"]
    assert key("¿Cachái?") == key("cachai")


def test_agree_uses_injected_judge():
    calls = []

    def ask(prompt):
        calls.append(prompt)
        return "Significa '¿entiendes?'." if len(calls) == 1 else "SI"

    assert agree(dict(E, expresion="cachai"), ask)
    assert "¿entiendes?" not in calls[0]          # la primera pregunta no muestra el significado
    assert agree(dict(E, expresion="xyz"), lambda p: "NO_CONOZCO") is False
