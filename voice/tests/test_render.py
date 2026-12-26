"""El render de entrenamiento contra la plantilla oficial de Qwen3.5 (tokenizer en caché, sin red)."""
import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
transformers = pytest.importorskip("transformers")

from deliberacion import TOOLS
from qwen35.data import END, chat, encode, render


@pytest.fixture(scope="module")
def tok():
    return transformers.AutoTokenizer.from_pretrained("coder3101/Qwen3.5-4B-heretic")


def official(tok, msgs, tools=None):
    """La plantilla tal cual, sobre los mensajes que entrega chat()."""
    return tok.apply_chat_template(msgs, tools=tools, tokenize=False, enable_thinking=True)


GATE = {"think": True, "budget": 512}
MATH = {"task": "matematica", "gate": GATE, "thought": {"state": "sereno", "words": ["x"]},
        "messages": [{"role": "user", "content": "¿Cuánto es 2+2?"},
                     {"role": "assistant", "reasoning": "Sumo 2 y 2: da 4.", "content": "Es 4."}]}
CLI = {"task": "cli", "gate": GATE, "tools": TOOLS,
       "messages": [{"role": "user", "content": "lista los archivos"},
                    {"role": "assistant", "reasoning": "Uso ls.", "content": "",
                     "tool_calls": [{"name": "run_command", "arguments": {"command": "ls", "why": "ver"}}]},
                    {"role": "tool", "content": "a.txt"},
                    {"role": "assistant", "reasoning": "Ya vi la salida.", "content": "Hay un archivo: a.txt."}]}


def masked(tok, ex):
    return tok.decode([i for i, m in zip(ex.ids, ex.mask) if m])


def test_render_with_reasoning(tok):
    msgs = chat(MATH)
    text = render(tok, msgs)
    assert text == official(tok, msgs)
    assert text.endswith("<think>\nSumo 2 y 2: da 4.\n</think>\n\nEs 4.<|im_end|>\n")
    assert "deliberación: sí · 512 tokens" in text and "asociaciones" not in text


def test_render_no_reasoning_keeps_empty_think(tok):
    row = {"messages": [{"role": "user", "content": "hola"}, {"role": "assistant", "content": "¡Hola!"}]}
    text = render(tok, chat(row))
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n¡Hola!<|im_end|>\n")
    ex = encode(tok, row, 512, "bloque")
    assert masked(tok, ex) == "¡Hola!" + END and ex.nbytes == len("¡Hola!".encode())


def test_render_tool_session(tok):
    msgs = chat(CLI)
    text = render(tok, msgs, tools=CLI["tools"])
    assert text == official(tok, msgs, CLI["tools"])
    assert "<parameter=command>\nls\n</parameter>" in text and "<tool_response>\na.txt\n</tool_response>" in text
    assert text.count("<think>\nUso ls.\n</think>") == 1


def test_mask_covers_reasoning_and_answer(tok):
    ex = encode(tok, CLI, 2048, "bloque")
    got = masked(tok, ex)
    assert "Uso ls." in got and "Ya vi la salida." in got and "Hay un archivo: a.txt." in got
    assert "<parameter=command>" in got and "a.txt\n</tool_response>" not in got
    assert "lista los archivos" not in got and got.endswith(END)
