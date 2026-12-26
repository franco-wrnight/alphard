"""Prepara el corpus de la voz de Alphard: descarga, limpia, entrena el tokenizador y tokeniza.

Fuentes (en streaming desde Hugging Face, sin bajar los datasets completos):
  - wiki:  Wikipedia en español (wikimedia/wikipedia, 20231101.es)   -> conocimiento general
  - web:   FineWeb-2 en español (HuggingFaceFW/fineweb-2, spa_Latn)  -> redacción moderna y variada
  - books: Project Gutenberg en español (manu/project_gutenberg, es) -> redacción literaria
  - webhq: FineWeb2-HQ en español (epfml/FineWeb2-HQ, spa_Latn)     -> el 10 % mejor de FineWeb-2 según
           un clasificador de calidad. Opcional (--webhq-mb): para comparar contra "web".

Escribe en OUT:
  raw/<fuente>.jsonl   documentos limpios
  tokenizer.json       BPE a nivel de bytes
  train.bin, val.bin   tokens uint16, documentos separados por <|endoftext|>
  meta.json            tamaños y conteos

Uso:
  python prepare_data.py --out /content/drive/MyDrive/alphard-voice/data
  python prepare_data.py --out /tmp/voz --small      # prueba rápida, unos MB
"""

import argparse
import json
import os
import random
import re
import time
import unicodedata

import numpy as np

EOT = "<|endoftext|>"
# Reservados para cuando Alphard le hable a su voz: ánimo y turnos de conversación.
# Reservarlos ahora evita cambiar el tamaño del vocabulario al ajustar el modelo después.
SPECIAL = [EOT, "<|sereno|>", "<|alegre|>", "<|triste|>", "<|alerta|>", "<|cansado|>", "<|tú|>", "<|él|>"]

# shuffle: mezcla en streaming. FineWeb-2 no: son 146 archivos de 4,85 GB y mezclar salta entre
# ellos al azar (en Colab bajó 11 MB en 9 minutos; sin mezclar, 1 GB en 2). Se toma 1 de cada `stride`.
SOURCES = {
    "wiki": dict(path="wikimedia/wikipedia", name="20231101.es", split="train", shuffle=True, stride=1),
    "web": dict(path="HuggingFaceFW/fineweb-2", name="spa_Latn", split="train", shuffle=False, stride=3),
    "books": dict(path="manu/project_gutenberg", name=None, split="es", shuffle=True, stride=1),
    # Cada fila trae embeddings de 768 números: se piden solo las columnas que se usan.
    "webhq": dict(path="epfml/FineWeb2-HQ", name="spa_Latn", split="train", shuffle=False, stride=3,
                  columns=["text", "language_score"]),
}

# ---------------------------------------------------------------- limpieza

WIKI_TAIL = re.compile(
    r"\n(Referencias|Véase también|Enlaces externos|Bibliografía|Notas|Notas y referencias|Fuentes)\s*\n",
)


def tidy(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_wiki(row):
    text = row["text"]
    if (cut := WIKI_TAIL.search(text)) is not None:
        text = text[: cut.start()]  # sin referencias ni enlaces: solo prosa
    text = tidy(text)
    if len(text) < 1500:  # esbozos y desambiguaciones
        return None
    return row["title"].strip() + "\n\n" + text


def clean_web(row):
    if row.get("language_score", 1.0) < 0.9:
        return None
    text = tidy(row["text"])
    if not 500 <= len(text) <= 30000:
        return None
    lines = text.split("\n")
    # Menús, listas de enlaces y fichas de producto: muchas líneas cortas.
    if sum(len(line) < 40 for line in lines) > 0.5 * len(lines):
        return None
    return text


GUTENBERG_START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n", re.I)
GUTENBERG_END = re.compile(r"\n[^\n]*\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", re.I)


def clean_book(row):
    text = row["text"].replace("\r", "")
    if (start := GUTENBERG_START.search(text)) is not None:
        text = text[start.end():]
    if (end := GUTENBERG_END.search(text)) is not None:
        text = text[: end.start()]
    # Gutenberg corta las líneas a ~70 caracteres: se unen dentro de cada párrafo.
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    text = tidy("\n\n".join(p for p in paragraphs if p))
    if len(text) < 5000:
        return None
    return text


CLEAN = {"wiki": clean_wiki, "web": clean_web, "books": clean_book, "webhq": clean_web}

# ---------------------------------------------------------------- pasos


def download(out, budgets, seed):
    from datasets import load_dataset

    os.makedirs(os.path.join(out, "raw"), exist_ok=True)
    stats = {}
    for source, budget_mb in budgets.items():
        path = os.path.join(out, "raw", f"{source}.jsonl")
        budget = budget_mb * 1_000_000
        if os.path.exists(path + ".done"):
            print(f"[{source}] ya descargado")
            stats[source] = json.load(open(path + ".done"))
            continue
        spec = SOURCES[source]
        extra = dict(columns=spec["columns"]) if "columns" in spec else {}
        ds = load_dataset(spec["path"], spec["name"], split=spec["split"], streaming=True, **extra)
        if spec["shuffle"]:
            ds = ds.shuffle(seed=seed, buffer_size=2_000)  # que no sean solo los primeros artículos
        size = kept = seen = 0
        t0 = time.time()
        with open(path, "w", encoding="utf-8") as f:
            for row in ds:
                seen += 1
                if seen % spec["stride"]:
                    continue
                text = CLEAN[source](row)
                if text is None:
                    continue
                f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                size += len(text.encode("utf-8"))
                kept += 1
                if kept % 2000 == 0:
                    print(f"[{source}] {size / 1e6:7.1f} / {budget_mb} MB  ({kept} docs, {time.time() - t0:.0f} s)")
                if size >= budget:
                    break
        stats[source] = dict(mb=round(size / 1e6, 1), docs=kept, seen=seen)
        json.dump(stats[source], open(path + ".done", "w"))
        print(f"[{source}] listo: {stats[source]}")
    return stats


def read_docs(out, sources):
    for source in sources:
        with open(os.path.join(out, "raw", f"{source}.jsonl"), encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)["text"]


def train_tokenizer(out, sources, vocab_size):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    path = os.path.join(out, "tokenizer.json")
    if os.path.exists(path):
        print("tokenizador ya entrenado")
        return Tokenizer.from_file(path)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    t0 = time.time()
    tok.train_from_iterator(read_docs(out, sources), trainer=trainer)
    tok.save(path)
    print(f"tokenizador: {tok.get_vocab_size()} piezas en {time.time() - t0:.0f} s")
    return tok


def encode(out, sources, tok, val_frac, seed):
    eot = tok.token_to_id(EOT)
    assert tok.get_vocab_size() <= 65536, "uint16 no alcanza"
    rng = random.Random(seed)
    counts = {"train": 0, "val": 0}
    files = {split: open(os.path.join(out, f"{split}.bin.tmp"), "wb") for split in counts}
    batch = []

    def flush():
        for text, enc in zip(batch, tok.encode_batch(batch)):
            split = "val" if rng.random() < val_frac else "train"
            ids = np.array(enc.ids + [eot], dtype=np.uint16)
            files[split].write(ids.tobytes())
            counts[split] += len(ids)
        batch.clear()

    t0 = time.time()
    for text in read_docs(out, sources):
        batch.append(text)
        if len(batch) == 1000:
            flush()
            print(f"  {counts['train'] / 1e6:.1f} M tokens ({time.time() - t0:.0f} s)", end="\r")
    flush()
    for split, f in files.items():
        f.close()
        os.replace(os.path.join(out, f"{split}.bin.tmp"), os.path.join(out, f"{split}.bin"))
    print(f"\ntokens: {counts}")
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--wiki-mb", type=int, default=500)
    p.add_argument("--web-mb", type=int, default=450)
    p.add_argument("--books-mb", type=int, default=320)  # todo Gutenberg en español
    p.add_argument("--webhq-mb", type=int, default=0, help="FineWeb2-HQ; con --web-mb 0 reemplaza a FineWeb-2")
    p.add_argument("--vocab", type=int, default=16384)
    p.add_argument("--val-frac", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--small", action="store_true", help="prueba: 2 MB por fuente y vocabulario de 2048")
    a = p.parse_args()
    if a.small:
        # 2 MB por fuente; las apagadas (0) siguen apagadas.
        for name in ("wiki_mb", "web_mb", "books_mb", "webhq_mb"):
            setattr(a, name, 2 if getattr(a, name) else 0)
        a.vocab, a.val_frac = 2048, 0.05

    budgets = {"wiki": a.wiki_mb, "web": a.web_mb, "books": a.books_mb, "webhq": a.webhq_mb}
    budgets = {k: v for k, v in budgets.items() if v > 0}
    stats = download(a.out, budgets, a.seed)
    tok = train_tokenizer(a.out, list(budgets), a.vocab)
    counts = encode(a.out, list(budgets), tok, a.val_frac, a.seed)
    meta = dict(vocab_size=tok.get_vocab_size(), eot_id=tok.token_to_id(EOT), special=SPECIAL,
                sources=stats, tokens=counts)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
