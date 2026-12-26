"""Conversaciones a tokens con la plantilla de Qwen3.5, el <pensamiento> en su lugar.

Lee el JSONL de prepare_sft.py, {"source", "messages": [{"role", "content"}]}, con campos opcionales:
  "thought"   el bloque <pensamiento> de pensamiento.py (texto o el dict de src/think)
  "mood"      si no hay "thought", se arma uno con ese ánimo
  "system"    un mensaje de sistema
Un "thought" dentro de un mensaje del usuario va antes de ese mensaje. También lee el formato de
data/ejemplos_alphard.jsonl: {"mood", "user", "assistant"}.

La plantilla va con enable_thinking=False: la última respuesta lleva un <think> vacío delante, igual
que el prompt que arma llama-server --reasoning off al conversar:
  <|im_start|>user\\n<pensamiento>…</pensamiento>\\n\\npregunta<|im_end|>\\n
  <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\nrespuesta<|im_end|>\\n
La loss cuenta solo en las respuestas y su <|im_end|>.
"""

import json
import os
import random
import re
from dataclasses import dataclass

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


def thought_text(thought, mood=None):
    """El bloque <pensamiento> a partir de texto, del dict de src/think o de solo un ánimo."""
    if isinstance(thought, str):
        thought = thought.strip()
        return thought if thought.startswith("<pensamiento>") else f"<pensamiento>\n{thought}\n</pensamiento>"
    return block(thought, mood)


def read_thought(path):
    """Un <pensamiento> guardado en un archivo, como texto o como la línea JSON de src/think."""
    text = open(path, encoding="utf-8").read().strip()
    return thought_text(json.loads(text) if text.startswith("{") else text)


def chat(row, thought_as="bloque"):
    """Los mensajes que van a la plantilla, con el pensamiento y el sistema en su lugar."""
    if "messages" not in row and "user" in row:
        row = dict(row, messages=[dict(role="user", content=row["user"]),
                                  dict(role="assistant", content=row["assistant"])])
    msgs = []
    for m in row["messages"]:
        content = m["content"].strip()
        if m["role"] == "user" and m.get("thought"):
            content = thought_text(m["thought"]) + "\n\n" + content
        msgs.append(dict(role=m["role"], content=content))

    thought = row.get("thought") or (thought_text(None, row["mood"]) if row.get("mood") else None)
    system = (row.get("system") or "").strip()
    if thought:
        thought = thought_text(thought)
        if thought_as == "sistema":
            system = (system + "\n\n" + thought).strip()
        else:
            first = next(i for i, m in enumerate(msgs) if m["role"] == "user")
            msgs[first]["content"] = thought + "\n\n" + msgs[first]["content"]
    if system:
        msgs.insert(0, dict(role="system", content=system))
    return msgs


def render(tok, msgs, **kw):
    return tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False, **kw)


def answer_spans(text, msgs):
    """Dónde cae cada respuesta en el texto: de su primer carácter hasta su <|im_end|>, incluido."""
    spans, cursor = [], 0
    for m in msgs:
        if m["role"] != "assistant":
            continue
        head = text.index("<|im_start|>assistant\n", cursor)
        start = text.index(m["content"], head)
        end = start + len(m["content"])
        if not text.startswith(END, end):
            raise ValueError(f"la plantilla cambió una respuesta: {m['content'][:60]!r}")
        spans.append((start, end + len(END)))
        cursor = end
    return spans


def encode(tok, row, max_len, thought_as):
    """Un Example, o None si la conversación no cabe en max_len tokens."""
    msgs = chat(row, thought_as)
    text = render(tok, msgs)
    spans = answer_spans(text, msgs)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if len(enc["input_ids"]) > max_len:
        return None
    mask = [int(any(s <= a < e for s, e in spans)) for a, _ in enc["offset_mapping"]]
    nbytes = sum(len(m["content"].encode()) for m in msgs if m["role"] == "assistant")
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
