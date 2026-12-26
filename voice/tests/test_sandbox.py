"""El sandbox de las sesiones de terminal (se salta sin podman o sin la imagen)."""
import os
import random
import shutil
import subprocess

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from gen_cli import make_row
from sandbox import Sandbox
from verificar import IMAGE

pytestmark = pytest.mark.skipif(
    not shutil.which("podman") or subprocess.run(["podman", "image", "exists", IMAGE]).returncode != 0,
    reason="no hay podman o la imagen del sandbox")


@pytest.fixture(scope="module")
def box():
    with Sandbox() as b:
        yield b


def test_sandbox_has_no_network(box):
    assert box.run("getent hosts example.com")["code"] != 0


def test_sandbox_no_home_mount(box):
    assert box.run("test -e /home/franco")["code"] != 0


def test_timeout_kills_command_not_container(box):
    assert box.run("sleep 30", timeout_s=1)["code"] == 124
    assert box.run("echo sigue")["stdout"] == "sigue\n"


def test_output_truncated_and_background_survives(box):
    assert len(box.run("head -c 100000 /dev/zero | tr '\\0' a")["stdout"]) == 4000
    assert box.run("sleep 77 &", timeout_s=3)["code"] == 0
    assert box.check("pgrep -f 'sleep 77'") and not box.check("pgrep -f no-existe-este-proceso")


def test_session_row_format():
    transformers = pytest.importorskip("transformers")
    from qwen35.data import chat, render

    item = {"id": "cli-x", "task": "Crea el archivo /tmp/hola.txt con la palabra hola.", "setup": "true",
            "check": "grep -qx hola /tmp/hola.txt"}
    script = iter([
        '<razonamiento>Tengo que crear el archivo con la palabra, así que uso echo y lo reviso después.'
        '</razonamiento>\n<comando why="crear el archivo">echo hola > /tmp/hola.txt && cat /tmp/hola.txt'
        '</comando>\nsalida inventada',
        "<razonamiento>El comando salió bien y el archivo ya tiene la palabra que se pide.</razonamiento>\n"
        "<respuesta>Listo: el archivo quedó en /tmp y lo revisé con cat para ver que está la palabra."
        "</respuesta>",
    ])
    row, why = make_row(item, lambda messages: next(script), lambda t: len(t.split()) * 2, random.Random(0))
    assert why == "ok"
    assert [m["role"] for m in row["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert row["messages"][2]["content"] == "hola\ncódigo de salida: 0"
    assert row["gate"] == {"think": True, "budget": 256} and row["task"] == "cli"

    tok = transformers.AutoTokenizer.from_pretrained("coder3101/Qwen3.5-4B-heretic")
    text = render(tok, chat(row), tools=row["tools"])
    assert "<tool_call>" in text and "<tool_response>" in text and "salida inventada" not in text
