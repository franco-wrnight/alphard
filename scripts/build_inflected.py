#!/usr/bin/env python3
"""Lista las formas verbales sueltas del vocabulario, que chat no usa al responder.

Uso: build_inflected.py VOCAB LEMAS CONECTORES SALIDA
Incluye conjugaciones ("estás"), verbos con pronombre ("verlo") y conmigo/contigo/consigo.
Una conjugación solo cuenta si su verbo es conector o al menos la mitad de frecuente que
ella: así "parís" no se toma por una forma de "parir".
"""
import re, sys

VERB = re.compile(r"(ar|er|ir|ír)$")
CLITIC = re.compile(r"^(.+?(?:ar|er|ir|ír))(?:me|te|se|lo|la|le|nos|os|los|las|les)+$")


def main():
    vocab_path, lemmas_path, connectors_path, out_path = sys.argv[1:5]
    lemmas, forms = set(), {}
    with open(lemmas_path, encoding="utf-8-sig") as f:
        for line in f:
            p = line.strip().split("\t")
            if len(p) == 2:
                lemmas.add(p[0].lower())
                forms.setdefault(p[1].lower(), set()).add(p[0].lower())
    count, connectors, words = {}, set(), []
    with open(vocab_path, encoding="utf-8") as f:
        for line in f:
            _, w, n, c = line.rstrip("\n").split("\t")
            count[w] = int(n)
            if c == "1":
                connectors.add(w)
            else:
                words.append(w)
    with open(connectors_path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                connectors.update(line.split())

    def is_inflected(w):
        if w in ("conmigo", "contigo", "consigo"):
            return True
        if w in lemmas:
            return False
        if any(VERB.search(b) and (b in connectors or count.get(b, 0) * 2 >= count[w])
               for b in forms.get(w, set()) - {w}):
            return True
        m = CLITIC.match(w)
        return bool(m) and m.group(1) in count

    out = [w for w in words if is_inflected(w)]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(len(out), "formas")


if __name__ == "__main__":
    main()
