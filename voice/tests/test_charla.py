"""Chat bridge against a scripted fake llama-server (no network, no GPU)."""
import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
transformers = pytest.importorskip("transformers")

import charla
from charla import Bridge, Completion, choose_gate, parse_tool_calls
from deliberacion import Gate


class FakeServer:
    """Replays one scripted Completion per call and records what it was asked."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, prompt, n_predict, stop, on_piece=None, **sampling):
        self.calls.append(dict(prompt=prompt, n_predict=n_predict, stop=stop))
        reply = self.replies.pop(0)
        if on_piece:
            on_piece(reply.text)
        return reply


@pytest.fixture(scope="module")
def tok():
    return transformers.AutoTokenizer.from_pretrained(charla.TOKENIZER)


def bridge(tok, server, answers=(), ran=None):
    """A bridge whose confirmations come from `answers` and whose shell records commands."""
    answers = list(answers)

    def shell(command):
        ran.append(command)
        return "salida"

    return Bridge(server, tok, mind=None, confirm=lambda _call: answers.pop(0),
                  shell=shell if ran is not None else None, out=lambda *_: None)


CALL = ("<tool_call>\n<function=run_command>\n<parameter=command>\nls -la\n</parameter>\n"
        "<parameter=why>\nver archivos\n</parameter>\n</function>\n</tool_call>")


def test_budget_cut_closes_think(tok):
    server = FakeServer(Completion("pienso y pienso", 512, hit_limit=True), Completion("Es 4.", 3))
    turn = bridge(tok, server).turn("¿Cuánto es 2+2?", Gate(True, 512))
    think, answer = server.calls
    assert think["n_predict"] == 512 and think["prompt"].endswith("<think>\n")
    assert answer["prompt"].endswith("<think>\npienso y pienso\n</think>\n\n")
    assert turn.cut and turn.content == "Es 4." and turn.reasoning_tokens == 512


def test_no_reasoning_uses_empty_think(tok):
    server = FakeServer(Completion("¡Hola!", 2))
    bridge(tok, server).turn("hola", Gate(False, 0))
    (answer,) = server.calls
    assert answer["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_parse_tool_calls():
    assert parse_tool_calls("Veamos.\n" + CALL) == [
        {"name": "run_command", "arguments": {"command": "ls -la", "why": "ver archivos"}}]
    assert parse_tool_calls("sin llamadas") == []


@pytest.mark.parametrize("answer", ["", "n", "si", "S ", "sí", "yes"])
def test_no_execution_without_s(tok, answer):
    ran = []
    server = FakeServer(Completion(CALL, 40), Completion("No lo ejecuté.", 4))
    turn = bridge(tok, server, answers=[answer], ran=ran).turn("lista los archivos", Gate(False, 0))
    assert ran == []
    assert "El usuario no ejecutó el comando." in server.calls[1]["prompt"]
    assert turn.content == "No lo ejecuté."


def test_execution_only_with_s(tok):
    ran = []
    server = FakeServer(Completion(CALL, 40), Completion("Hay un archivo.", 4))
    bridge(tok, server, answers=["s"], ran=ran).turn("lista los archivos", Gate(False, 0))
    assert ran == ["ls -la"]
    assert "<tool_response>\nsalida\n</tool_response>" in server.calls[1]["prompt"]


def test_bad_tool_call_not_executed(tok):
    ran = []
    bad = "<tool_call>\n<function=rm_everything>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>"
    server = FakeServer(Completion(bad, 20), Completion("Perdón.", 2))
    bridge(tok, server, answers=["s"], ran=ran).turn("borra todo", Gate(False, 0))
    assert ran == []
    assert "no es válida" in server.calls[1]["prompt"]


def test_each_step_gets_its_own_budget(tok):
    server = FakeServer(Completion("uso ls", 3), Completion(CALL, 40),
                        Completion("ya vi la salida", 4), Completion("Listo.", 2))
    bridge(tok, server, answers=["s"], ran=[]).turn("lista", Gate(True, 256))
    assert [c["n_predict"] for c in server.calls[::2]] == [256, 256]


def test_tools_only_for_terminal_tasks(tok):
    server = FakeServer(Completion("Es 2x.", 3), Completion("Uso ls.", 3))
    b = bridge(tok, server)
    b.turn("calcula la derivada de x^2", Gate(False, 0))
    b.history = []
    b.turn("lista los archivos de la carpeta con ls", Gate(False, 0))
    assert "run_command" not in server.calls[0]["prompt"]
    assert "run_command" in server.calls[1]["prompt"]


def test_deliberar_flags():
    technical = {"state": "sereno", "neuro": {"acetylcholine": 0.5}}
    assert choose_gate("nunca", technical, "calcula el gradiente de x^2") == Gate(False, 0)
    assert choose_gate("siempre", None, "hola") == Gate(True, 3072)
    assert choose_gate("mind", technical, "calcula el gradiente de x^2") == Gate(True, 2048)
    assert choose_gate("mind", technical, "hola, cómo estás") == Gate(False, 0)


def test_repeated_declined_command_ends_turn(tok):
    ran = []
    server = FakeServer(Completion(CALL, 40), Completion(CALL, 40), Completion("nunca", 1))
    turn = bridge(tok, server, answers=["n"], ran=ran).turn("lista los archivos", Gate(False, 0))
    assert ran == [] and len(server.calls) == 2
    assert "rechazaste" in turn.content
