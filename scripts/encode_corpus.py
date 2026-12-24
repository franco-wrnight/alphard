#!/usr/bin/env python3
"""Cuenta y codifica bloques limpios.

  encode_corpus.py count  SALIDA.tsv PARTES...
  encode_corpus.py encode DIR PARTES...      (DIR contiene vocab.tsv y forms.tsv)

corpus.bin: int32 little-endian, un id por palabra y -1 al final de cada frase.
Los conectores conservan su id: es el entrenamiento quien los salta.
"""
import array, collections, gzip, multiprocessing, os, shutil, sys

FORMS = {}


def lines(paths):
    for p in paths:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                yield line.split()


def encode(sentences, forms):
    for words in sentences:
        ids = [forms[w] for w in words if w in forms]
        if len(ids) > 1:
            ids.append(-1)
            yield ids


def encode_part(job):
    part, target = job
    total = 0
    with open(target, "wb") as f:
        for ids in encode(lines([part]), FORMS):
            array.array("i", ids).tofile(f)
            total += len(ids) - 1
    return target, total


def main():
    mode, out, parts = sys.argv[1], sys.argv[2], sys.argv[3:]
    if mode == "count":
        c = collections.Counter()
        for words in lines(parts):
            c.update(words)
        with open(out, "w", encoding="utf-8") as f:
            f.writelines(f"{w}\t{n}\n" for w, n in c.most_common())
    else:
        with open(os.path.join(out, "forms.tsv"), encoding="utf-8") as f:
            FORMS.update((w, int(i)) for w, i in (line.rstrip("\n").split("\t") for line in f))
        # Un proceso por bloque; los resultados se unen en el orden original.
        jobs = [(p, os.path.join(out, f"tmp-{i:05d}.bin")) for i, p in enumerate(parts)]
        total, final = 0, os.path.join(out, "corpus.bin")
        with multiprocessing.get_context("fork").Pool(4) as pool, open(final + ".tmp", "wb") as f:
            for done, (target, n) in enumerate(pool.imap(encode_part, jobs), 1):
                with open(target, "rb") as g:
                    shutil.copyfileobj(g, f)
                os.remove(target)
                total += n
                if done % 20 == 0:
                    print(f"{done}/{len(jobs)}", flush=True)
        os.replace(final + ".tmp", final)
        print("codificadas", total)


if __name__ == "__main__":
    main()
