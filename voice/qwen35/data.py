"""Conversaciones a tokens con la plantilla de Qwen3.5, el <pensamiento> en su lugar.

Lee el JSONL de prepare_sft.py, {"source", "messages": [{"role", "content"}]}, con campos opcionales:
  "thought"   el bloque <pensamiento> de pensamiento.py (texto o el dict de src/think)
  "mood"      si no hay "thought", se arma uno con ese ánimo
  "system"    un mensaje de sistema
  "task", "gate"  la tarea y la Gate de deliberacion.py: agregan la línea de deliberación al
              <pensamiento> (en lo técnico, sin asociaciones)
  "tools"     las herramientas (deliberacion.TOOLS) de una sesión de terminal
y en cada mensaje del asistente "reasoning" (lo que va en <think>) y "tool_calls"
([{"name", "arguments"}]); las salidas de los comandos van como mensajes "tool".
Un "thought" dentro de un mensaje del usuario va antes de ese mensaje. También lee el formato de
data/ejemplos_alphard.jsonl: {"mood", "user", "assistant"}.

Sin razonamiento, la última respuesta lleva un <think> vacío delante, igual que el prompt que arma
llama-server --reasoning off:
  <|im_start|>user\\n<pensamiento>…</pensamiento>\\n\\npregunta<|im_end|>\\n
  <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\nrespuesta<|im_end|>\\n
Con razonamiento va dentro: <think>\\nrazonamiento\\n</think>\\n\\nrespuesta. Como la plantilla oficial,
el razonamiento de los turnos anteriores al último mensaje del usuario se borra.
La loss cuenta en lo que escribe el asistente (razonamiento, respuesta, llamadas y su <|im_end|>),
no en el <think> vacío ni en las salidas de los comandos.
"""

import json
import os
import random
import re
from dataclasses import dataclass

from deliberacion import TECHNICAL, Gate
from pensamiento import block

END = "<|im_end|>"


@dataclass
class Example:
    ids: list
    mask: list    # 1 donde cuenta la loss
    nbytes: int   # bytes UTF-8 de las respuestas, para los bits por byte


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def thought_text(thought, mood=None, gate=None, technical=False):
    """El bloque <pensamiento> a partir de texto, del dict de src/think o de solo un ánimo."""
    if isinstance(thought, str):
        thought = thought.strip()
        return thought if thought.startswith("<pensamiento>") else f"<pensamiento>\n{thought}\n</pensamiento>"
    return block(thought, mood, gate=gate, technical=technical)


def _gate(row):
    g = row.get("gate")
    return Gate(bool(g["think"]), int(g["budget"])) if g else None


def _message(m):
    out = dict(role=m["role"], content=m["content"].strip())
    if m.get("reasoning"):
        out["reasoning_content"] = m["reasoning"].strip()
    if m.get("tool_calls"):
        out["tool_calls"] = [dict(type="function", function=dict(name=c["name"], arguments=c["arguments"]))
                             for c in m["tool_calls"]]
    return out


def read_thought(path):
    """Un <pensamiento> guardado en un archivo, como texto o como la línea JSON de src/think."""
    text = open(path, encoding="utf-8").read().strip()
    return thought_text(json.loads(text) if text.startswith("{") else text)


def chat(row, thought_as="bloque"):
    """Los mensajes que van a la plantilla, con el pensamiento y el sistema en su lugar."""
    if "messages" not in row and "user" in row:
        row = dict(row, messages=[dict(role="user", content=row["user"]),
                                  dict(role="assistant", content=row["assistant"])])
    gate, technical = _gate(row), row.get("task") in TECHNICAL
    msgs = []
    for m in row["messages"]:
        msg = _message(m)
        if m["role"] == "user" and m.get("thought"):
            msg["content"] = thought_text(m["thought"]) + "\n\n" + msg["content"]
        msgs.append(msg)

    thought = row.get("thought")
    if not thought and (row.get("mood") or gate):
        thought = {"state": row["mood"]} if row.get("mood") else {}
    system = (row.get("system") or "").strip()
    if thought is not None and (thought or gate):
        thought = thought_text(thought, gate=gate, technical=technical)
        if thought_as == "sistema":
            system = (system + "\n\n" + thought).strip()
        else:
            first = next(i for i, m in enumerate(msgs) if m["role"] == "user")
            msgs[first]["content"] = thought + "\n\n" + msgs[first]["content"]
    if system:
        msgs.insert(0, dict(role="system", content=system))
    return msgs


def render(tok, msgs, tools=None, **kw):
    thinking = any(m.get("reasoning_content") for m in msgs)
    return tok.apply_chat_template(msgs, tools=tools, tokenize=False, enable_thinking=thinking, **kw)


HEAD = "<|im_start|>assistant\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def answer_spans(text, msgs):
    """Lo que escribe cada respuesta del asistente, hasta su <|im_end|> incluido.

    Con razonamiento empieza después de "<think>\\n" (en la conversación real, el prompt termina ahí);
    con un <think> vacío, después de él."""
    spans, cursor = [], 0
    for m in msgs:
        if m["role"] != "assistant":
            continue
        start = text.index(HEAD, cursor) + len(HEAD)
        if text.startswith(EMPTY_THINK, start):
            start += len(EMPTY_THINK)
        elif text.startswith("<think>\n", start):
            start += len("<think>\n")
        end = text.index(END, start)
        if m["content"] and m["content"] not in text[start:end]:
            raise ValueError(f"la plantilla cambió una respuesta: {m['content'][:60]!r}")
        spans.append((start, end + len(END)))
        cursor = end
    return spans


def encode(tok, row, max_len, thought_as):
    """Un Example, o None si la conversación no cabe en max_len tokens."""
    msgs = chat(row, thought_as)
    text = render(tok, msgs, tools=row.get("tools"))
    spans = answer_spans(text, msgs)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if len(enc["input_ids"]) > max_len:
        return None
    mask = [int(any(s <= a < e for s, e in spans)) for a, _ in enc["offset_mapping"]]
    nbytes = sum(len(text[s:e - len(END)].encode()) for s, e in spans)
    return Example(enc["input_ids"], mask, nbytes)


def parse_data(specs):
    """'ruta[:peso]' -> (ruta, peso). Una carpeta quiere decir su train.jsonl."""
    out = []
    for spec in specs:
        m = re.fullmatch(r"(.+):(\d*\.?\d+)", spec)
        path, weight = (m.group(1), float(m.group(2))) if m else (spec, 1.0)
        if os.path.isdir(path):
            path = os.path.join(path, "train.jsonl")
        out.append((path, weight))
    return out


def load_mix(tok, specs, max_len, thought_as):
    """Todas las conversaciones y, por archivo, (sus índices, su peso)."""
    examples, pools, dropped = [], [], 0
    for path, weight in parse_data(specs):
        encoded = [encode(tok, r, max_len, thought_as) for r in read_jsonl(path)]
        kept = [e for e in encoded if e]
        dropped += len(encoded) - len(kept)
        pools.append((list(range(len(examples), len(examples) + len(kept))), weight))
        examples += kept
        print(f"{path}: {len(kept)} conversaciones × {weight}")
    return examples, pools, dropped


def epoch_order(rng, pools):
    """Índices de una época: cada archivo entra peso × sus conversaciones (la fracción, al azar)."""
    order = []
    for idx, weight in pools:
        whole, frac = int(weight), weight - int(weight)
        order += idx * whole + rng.sample(idx, round(frac * len(idx)))
    return order


def batches(seed, examples, pools, size):
    """Lotes sin fin, siempre en el mismo orden para una semilla: así se puede reanudar.

    Dentro de cada grupo de 64 lotes se juntan conversaciones de largo parecido (menos relleno), y los
    lotes salen en orden al azar.
    """
    rng = random.Random(seed)
    group = size * 64
    while True:
        order = epoch_order(rng, pools)
        rng.shuffle(order)
        for g in range(0, len(order), group):
            chunk = sorted(order[g:g + group], key=lambda i: len(examples[i].ids))
            bs = [chunk[i:i + size] for i in range(0, len(chunk), size)]
            rng.shuffle(bs)
            yield from bs
