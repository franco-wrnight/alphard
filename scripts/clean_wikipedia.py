#!/usr/bin/env python3
"""Limpia el volcado de Wikipedia sin descomprimirlo en disco.

Salida: DIR/part-NNNNN.txt.gz (una frase por línea, minúsculas) y DIR/counts.tsv
Uso: clean_wikipedia.py VOLCADO DIR [--sample-mb N] [--jobs N]
"""
import argparse, bz2, collections, gzip, html, multiprocessing, os, re, sys

MAGIC = b"BZh91AY&SY"
CHUNK = 8 << 20
PAGE = re.compile(r"<page>(.*?)</page>", re.S)
TEXT = re.compile(r"<text[^>]*>(.*?)</text>", re.S)
COMMENT = re.compile(r"<!--.*?-->", re.S)
REF = re.compile(r"<ref[^>/]*/>|<(ref|math|gallery|timeline|syntaxhighlight|score|code)\b[^>]*>.*?</\1>", re.S | re.I)
TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
TABLE = re.compile(r"\{\|(?:(?!\{\||\|\}).)*\|\}", re.S)
LINK = re.compile(r"\[\[([^\[\]]*)\]\]")
URL = re.compile(r"\[(?:https?:)?//\S+\s*([^\]]*)\]|https?://\S+")
TAG = re.compile(r"<[^>]*>")
TAIL = re.compile(r"^==+\s*(?:referencias|enlaces externos|bibliografía|véase también|notas|fuentes)\b.*",
                  re.S | re.M | re.I)
SENTENCE = re.compile(r"[.!?]\s+|\n+")
WORD = re.compile(r"[^\W\d_ºª²³¹]+")


def link_text(m):
    body = m.group(1)
    head = body.split("|", 1)[0]
    if ":" in head and not head.startswith(":"):
        return ""                       # Archivo:, Categoría:, otros idiomas
    return body.rsplit("|", 1)[-1]


def repeat(pattern, repl, text, times=12):
    for _ in range(times):
        text, n = pattern.subn(repl, text)
        if not n:
            break
    return text


def sentences(raw):
    text = html.unescape(raw)
    text = REF.sub(" ", COMMENT.sub("", text))
    text = repeat(TEMPLATE, " ", text)
    text = repeat(TABLE, " ", text)
    text = TAIL.sub("", text)
    text = repeat(LINK, link_text, text)
    text = TAG.sub(" ", URL.sub(r"\1", text))
    text = html.unescape(text).replace("'''", "").replace("''", "")
    for s in SENTENCE.split(text.lower()):
        words = WORD.findall(s)
        if len(words) >= 3:
            yield words


def streams(path, start, end):
    """Bloques bz2 independientes que empiezan dentro de [start, end)."""
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start + len(MAGIC) - 1)
        at = data.find(MAGIC)
        while at >= 0:
            nxt = data.find(MAGIC, at + 1)
            d = bz2.BZ2Decompressor()
            out = [d.decompress(data[at:nxt] if nxt >= 0 else data[at:])]
            if nxt < 0:
                f.seek(start + len(data))
                while not d.eof:
                    more = f.read(1 << 20)
                    if not more:
                        return          # descarga incompleta
                    out.append(d.decompress(more))
            yield b"".join(out).decode("utf-8", "replace")
            at = nxt


def work(job):
    path, out, i, start, end = job
    counts, pages = collections.Counter(), 0
    name = os.path.join(out, f"part-{i:05d}.txt.gz")
    with gzip.open(name + ".tmp", "wt", encoding="utf-8", compresslevel=3) as f:
        for xml in streams(path, start, end):
            for page in PAGE.findall(xml):
                if "<ns>0</ns>" not in page or "<redirect " in page:
                    continue
                m = TEXT.search(page)
                if not m:
                    continue
                pages += 1
                for words in sentences(m.group(1)):
                    counts.update(words)
                    f.write(" ".join(words) + "\n")
    os.replace(name + ".tmp", name)
    return pages, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("out")
    ap.add_argument("--sample-mb", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    size = os.path.getsize(a.dump)
    jobs = [(a.dump, a.out, i, s, min(s + CHUNK, size)) for i, s in enumerate(range(0, size, CHUNK))]
    if a.sample_mb:
        n = max(1, a.sample_mb * (1 << 20) // CHUNK)
        jobs = jobs[::max(1, len(jobs) // n)][:n]
    total, pages = collections.Counter(), 0
    with multiprocessing.Pool(a.jobs) as pool:
        for done, (p, c) in enumerate(pool.imap_unordered(work, jobs), 1):
            pages += p
            total.update(c)
            print(f"{done}/{len(jobs)} articulos={pages} palabras={sum(total.values())}", flush=True)
    with open(os.path.join(a.out, "counts.tsv"), "w", encoding="utf-8") as f:
        for w, n in total.most_common():
            f.write(f"{w}\t{n}\n")


if __name__ == "__main__":
    main()
