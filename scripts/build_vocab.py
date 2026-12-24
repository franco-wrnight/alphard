#!/usr/bin/env python3
"""Une cada forma con su base y arma el vocabulario.

Uso: build_vocab.py COUNTS LEMAS PALABRAS CONECTORES DIR [--min-count 20] [--extra-min 1000]
Las palabras fuera de PALABRAS entran si aparecen al menos --extra-min veces,
salvo números romanos, letras sueltas y las de excluded.txt.
Salida: DIR/vocab.tsv (id, palabra, apariciones, is_connector) y DIR/forms.tsv (forma, id)
"""
import argparse, collections, os, re

ROMAN = re.compile(r"(?=.)m{0,3}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})")


def load_lemmas(path):
    table = collections.defaultdict(set)
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                table[parts[1].lower()].add(parts[0].lower())
    return table


def is_extra(form, n, minimum, excluded):
    """Palabra frecuente que no está en la lista (nombres propios, sobre todo)."""
    return n >= minimum and len(form) > 1 and form not in excluded and not ROMAN.fullmatch(form)


def base_form(form, words, connectors, lemmas, counts):
    """Conector > palabra exacta de la lista > base más frecuente en el texto."""
    if form in connectors or form in words:
        return form
    options = [w for w in lemmas.get(form, ()) if w in words and w not in connectors]
    return max(options, key=lambda w: (counts.get(w, 0), w)) if options else None


def main():
    ap = argparse.ArgumentParser()
    for name in ("counts", "lemmas", "words", "connectors", "out"):
        ap.add_argument(name)
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--extra-min", type=int, default=1000)
    ap.add_argument("--excluded", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "excluded.txt"))
    ap.add_argument("--keep", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "keep_forms.txt"))
    a = ap.parse_args()

    counts = {}
    with open(a.counts, encoding="utf-8") as f:
        for line in f:
            w, n = line.rstrip("\n").split("\t")
            counts[w] = int(n)
    with open(a.words, encoding="utf-8") as f:
        words = {line.split()[0] for line in f if line.strip()}
    with open(a.keep, encoding="utf-8") as f:
        words |= {w for line in f if not line.startswith("#") for w in line.split()}
    with open(a.connectors, encoding="utf-8") as f:
        connectors = {w for line in f if not line.startswith("#") for w in line.split()}
    with open(a.excluded, encoding="utf-8") as f:
        excluded = {w for line in f if not line.startswith("#") for w in line.split()}
    lemmas = load_lemmas(a.lemmas)

    forms, total, extra = {}, collections.Counter(), set()
    for form, n in counts.items():
        base = base_form(form, words, connectors, lemmas, counts)
        if base is None and is_extra(form, n, a.extra_min, excluded):
            base = form
            extra.add(form)
        if base:
            forms[form] = base
            total[base] += n

    kept = [(w, n) for w, n in total.most_common() if n >= a.min_count or w in connectors]
    ids = {w: i for i, (w, _) in enumerate(kept)}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "vocab.tsv"), "w", encoding="utf-8") as f:
        for w, n in kept:
            f.write(f"{ids[w]}\t{w}\t{n}\t{int(w in connectors)}\n")
    with open(os.path.join(a.out, "forms.tsv"), "w", encoding="utf-8") as f:
        for form, base in forms.items():
            if base in ids:
                f.write(f"{form}\t{ids[base]}\n")

    everything = sum(counts.values())
    conn = sum(n for w, n in kept if w in connectors)
    content = sum(n for w, n in kept if w not in connectors)
    print(f"palabras leidas      {everything}")
    print(f"conectores           {conn} ({100 * conn / everything:.1f}%)")
    print(f"para entrenar        {content} ({100 * content / everything:.1f}%)")
    added = [w for w, _ in kept if w in extra]
    print(f"de la lista          {sum(w in words and w not in connectors for w, _ in kept)} de {len(words)}")
    print(f"agregadas            {len(added)}")
    print(f"vocabulario entrenable {sum(w not in connectors for w, _ in kept)}")
    print("agregadas, mas frecuentes:", " ".join(added[:60]))
    print("agregadas, menos frecuentes:", " ".join(added[-60:]))
    lost = [(w, n) for w, n in sorted(counts.items(), key=lambda x: -x[1]) if w not in forms][:40]
    print("fuera de la lista, mas frecuentes:", " ".join(f"{w}:{n}" for w, n in lost))


if __name__ == "__main__":
    main()
