"""Prepara los datos de instrucciones (SFT) en español para la voz de Alphard.

Fuentes (todas en Hugging Face):
  - oasst2: bertin-project/oasst2_es_instruct_hf  (16 K, escritas por personas, varios turnos, Apache 2.0)
  - aya:    CohereLabs/aya_dataset, solo español  (~3,9 K, escritas por personas, Apache 2.0)
  - alpaca: somosnlp/somos-clean-alpaca-es        (52 K, Alpaca traducido; solo las que su clasificador
                                                   marca ALL GOOD; Alpaca original es CC BY-NC)
  - hermes: Iker/OpenHermes-2.5-Spanish           (1 M, GPT-4 traducido, Apache 2.0; se toma una muestra)

Sin capa de seguridad: no se agregan rechazos, y se quitan los que ya traen los datos
("como modelo de lenguaje no puedo…"), que en un modelo chico solo enseñan a no responder.

Formato de una conversación, con los tokens que prepare_data.py reservó:
  <|tú|>pregunta<|él|>respuesta<|tú|>otra pregunta<|él|>otra respuesta<|endoftext|>
La loss cuenta solo en las respuestas (y en el token que las cierra): el modelo aprende a
responder, no a escribir preguntas.

Escribe en OUT:
  train.jsonl, val.jsonl    {"source", "messages": [{"role": "user"|"assistant", "content"}]}
  stats.json
y, con --tokenizer (el tokenizer.json de prepare_data.py):
  train.bin, val.bin        tokens uint16, conversación tras conversación
  train.mask, val.mask      uint8: 1 donde la loss cuenta
  train.idx, val.idx        int64: dónde empieza cada conversación
  train.kept.json, …        qué líneas del .jsonl caben en el contexto

Uso:
  python prepare_sft.py --out SFT --tokenizer DATA/tokenizer.json
  python prepare_sft.py --out /tmp/sft --tokenizer /tmp/voz/tokenizer.json --small
"""

import argparse
import json
import os
import random
import re
import unicodedata

import numpy as np

REFUSAL = re.compile(
    r"como (un |una )?(modelo de (lenguaje|ia|inteligencia artificial)|asistente (virtual|de ia)|ia\b)"
    r"|soy (un |una )?(modelo de lenguaje|inteligencia artificial|ia\b)"
    r"|lo siento,? (pero )?no (puedo|me es posible)"
    r"|no puedo (ayudarte|proporcionar|cumplir|ofrecer|generar|crear) (con )?(eso|esto|ese|este|contenido|información)",
    re.I,
)


def tidy(text):
    text = unicodedata.normalize("NFC", text or "").replace("\r", "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def conversation(source, messages):
    """Valida y limpia una conversación: turnos alternados que empiezan en el usuario."""
    msgs = [dict(role=m["role"], content=tidy(m["content"])) for m in messages if m["role"] != "system"]
    if len(msgs) < 2 or len(msgs) % 2:
        msgs = msgs[: len(msgs) // 2 * 2]
    if not msgs:
        return None
    for i, m in enumerate(msgs):
        if m["role"] != ("user" if i % 2 == 0 else "assistant") or not m["content"]:
            return None
        if m["role"] == "assistant" and REFUSAL.search(m["content"]):
            return None
    return dict(source=source, messages=msgs)


def load_oasst2(limit):
    from datasets import load_dataset

    for row in load_dataset("bertin-project/oasst2_es_instruct_hf", split="train"):
        yield conversation("oasst2", row["instruction"])


def load_aya(limit):
    from datasets import load_dataset

    ds = load_dataset("CohereLabs/aya_dataset", split="train").filter(lambda r: r["language"] == "Spanish")
    for row in ds:
        yield conversation("aya", [dict(role="user", content=row["inputs"]), dict(role="assistant", content=row["targets"])])


def load_alpaca(limit):
    from datasets import load_dataset

    for row in load_dataset("somosnlp/somos-clean-alpaca-es", split="train"):
        pred = max(row["prediction"] or [], key=lambda p: p["score"], default=None)
        if pred is None or pred["label"] != "ALL GOOD":
            continue
        inp = row["inputs"]
        question = inp["1-instruction"] + (f"\n\n{inp['2-input']}" if inp.get("2-input") else "")
        yield conversation("alpaca", [dict(role="user", content=question), dict(role="assistant", content=inp["3-output"])])


def load_hermes(limit):
    from datasets import load_dataset

    roles = {"human": "user", "gpt": "assistant", "system": "system"}
    ds = load_dataset("Iker/OpenHermes-2.5-Spanish", split="train", streaming=True).shuffle(seed=1, buffer_size=10_000)
    for row in ds:
        msgs = [dict(role=roles.get(m["from"], "x"), content=m["value"]) for m in row["conversations"]]
        if any("```" in m["content"] for m in msgs):
            continue  # el tokenizador es de prosa en español: el código se parte en pedazos inútiles
        yield conversation("hermes", msgs)


SOURCES = {"oasst2": load_oasst2, "aya": load_aya, "alpaca": load_alpaca, "hermes": load_hermes}


def collect(limits, max_chars):
    seen, convs, stats = set(), [], {}
    for source, limit in limits.items():
        kept = dropped = 0
        for conv in SOURCES[source](limit):
            if kept >= limit:
                break
            if conv is None or sum(len(m["content"]) for m in conv["messages"]) > max_chars:
                dropped += 1
                continue
            key = re.sub(r"\W+", " ", conv["messages"][0]["content"].lower()).strip()[:200]
            if key in seen:  # la misma pregunta en dos fuentes (Alpaca aparece traducido varias veces)
                dropped += 1
                continue
            seen.add(key)
            convs.append(conv)
            kept += 1
        stats[source] = dict(kept=kept, dropped=dropped)
        print(f"[{source}] {kept} conversaciones ({dropped} descartadas)")
    return convs, stats


def encode(convs, tok, ctx):
    """Tokens, máscara de loss e índice de inicio; descarta las que no caben en el contexto."""
    ids = {name: tok.token_to_id(name) for name in ("<|endoftext|>", "<|tú|>", "<|él|>")}
    assert None not in ids.values(), "el tokenizador no tiene los tokens reservados de prepare_data.py"
    eot, user, bot = ids["<|endoftext|>"], ids["<|tú|>"], ids["<|él|>"]
    tokens, mask, starts, kept, too_long = [], [], [], [], 0
    for n, conv in enumerate(convs):
        t, m = [], []
        for msg in conv["messages"]:
            piece = tok.encode(msg["content"]).ids
            if msg["role"] == "user":
                t += [user] + piece + [bot]
                m += [0] * (len(piece) + 2)
            else:
                t += piece
                m += [1] * len(piece)
        t.append(eot)
        m.append(1)  # el modelo aprende a terminar
        # Al final de cada respuesta que sigue otra pregunta, <|tú|> cierra el turno: también cuenta.
        for i in range(1, len(t)):
            if t[i] == user and m[i - 1] == 1:
                m[i] = 1
        if len(t) > ctx + 1:
            too_long += 1
            continue
        starts.append(len(tokens))
        kept.append(n)
        tokens += t
        mask += m
    return np.array(tokens, np.uint16), np.array(mask, np.uint8), np.array(starts, np.int64), kept, too_long


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", help="tokenizer.json de prepare_data.py; sin esto solo escribe los .jsonl")
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--oasst2", type=int, default=100_000, help="máximo por fuente (oasst2 y aya: todas)")
    p.add_argument("--aya", type=int, default=100_000)
    p.add_argument("--alpaca", type=int, default=50_000)
    p.add_argument("--hermes", type=int, default=120_000)
    p.add_argument("--max-chars", type=int, default=2500, help="más largo no cabe en 512 tokens")
    p.add_argument("--val", type=int, default=600, help="conversaciones de validación, de oasst2 y aya")
    p.add_argument("--small", action="store_true", help="prueba: 300 por fuente")
    a = p.parse_args()
    if a.small:
        a.oasst2 = a.aya = a.alpaca = a.hermes = 300
        a.val = 50
    os.makedirs(a.out, exist_ok=True)

    limits = dict(oasst2=a.oasst2, aya=a.aya, alpaca=a.alpaca, hermes=a.hermes)
    convs, stats = collect(limits, a.max_chars)
    rng = random.Random(1)
    rng.shuffle(convs)
    # Validación solo con conversaciones escritas por personas: mide lo que nos importa.
    human = [i for i, c in enumerate(convs) if c["source"] in ("oasst2", "aya")]
    val_ids = set(human[: a.val])
    splits = {"val": [c for i, c in enumerate(convs) if i in val_ids],
              "train": [c for i, c in enumerate(convs) if i not in val_ids]}
    for name, rows in splits.items():
        with open(os.path.join(a.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for c in rows:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    stats["split"] = {k: len(v) for k, v in splits.items()}

    if a.tokenizer:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(a.tokenizer)
        for name, rows in splits.items():
            t, m, s, kept, too_long = encode(rows, tok, a.ctx)
            # Qué líneas del .jsonl entraron: la comparación con otros modelos usa las mismas.
            json.dump(kept, open(os.path.join(a.out, f"{name}.kept.json"), "w"))
            t.tofile(os.path.join(a.out, f"{name}.bin"))
            m.tofile(os.path.join(a.out, f"{name}.mask"))
            s.tofile(os.path.join(a.out, f"{name}.idx"))
            stats[f"{name}_tokens"] = dict(tokens=int(len(t)), loss_tokens=int(m.sum()),
                                           conversations=int(len(s)), too_long=too_long)
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
