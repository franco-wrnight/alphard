"""Base de chilenismos para la personalidad de Alphard y los diálogos sintéticos.

Junta los JSONL que escribieron los agentes de opencode (uno por tema), quita duplicados y deja solo
las expresiones que un segundo modelo reconoce con el mismo significado: Nemotron Lightning dice qué
significa la expresión sin ver la definición, y después juzga si las dos definiciones coinciden.

Cada entrada: {"expresion", "significado", "registro", "ejemplo", "frecuencia", "tema"}.

Uso:
  python chilenismos.py --in DIR_O_ARCHIVO... --out ../data/chilenismos.jsonl
"""

import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import threading
import unicodedata

from nim import ASKER
from nim import ask as nim_ask

KEYS = ("expresion", "significado", "registro", "ejemplo", "frecuencia", "tema")
REGISTROS = {"formal", "coloquial", "vulgar"}


def key(expr):
    """La expresión normalizada para comparar: minúsculas, sin tildes ni signos en los bordes."""
    text = unicodedata.normalize("NFD", expr.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"^[\W_]+|[\W_]+$", "", text).strip()


def merge(paths):
    """Las entradas válidas de todos los archivos, la primera de cada expresión."""
    seen, out = set(), []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(e, dict) or not all(isinstance(e.get(k), str) and e[k].strip() for k in KEYS):
                    continue
                if e["registro"] not in REGISTROS or key(e["expresion"]) in seen:
                    continue
                seen.add(key(e["expresion"]))
                out.append({k: e[k].strip() for k in KEYS})
    return out


def agree(entry, ask):
    """True si otro modelo, sin ver la definición, le da el mismo significado. ask: prompt -> texto."""
    guess = ask(f"En el español de Chile, ¿qué significa «{entry['expresion']}»? Ejemplo de uso: "
                f"«{entry['ejemplo']}». Responde en una frase. Si no la conoces o no se usa en Chile, "
                "responde solo NO_CONOZCO.")
    if "NO_CONOZCO" in guess:
        return False
    verdict = ask(f"¿Estas dos definiciones de la expresión chilena «{entry['expresion']}» dicen "
                  f"esencialmente lo mismo?\nA: {entry['significado']}\nB: {guess}\nResponde solo SI o NO.")
    return verdict.strip().upper().startswith("SI")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inputs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--model", default=ASKER, help='"openrouter:<id>" va por OpenRouter')
    a = p.parse_args()
    paths = []
    for x in a.inputs:
        paths += sorted(glob.glob(os.path.join(x, "**", "*.jsonl"), recursive=True)) if os.path.isdir(x) else [x]
    entries = merge(paths)
    tried_path = a.out + ".probados"
    tried = set(open(tried_path, encoding="utf-8").read().splitlines()) if os.path.exists(tried_path) else set()
    todo = [e for e in entries if key(e["expresion"]) not in tried]
    lock = threading.Lock()

    def ask(prompt):
        return nim_ask(a.model, [{"role": "user", "content": prompt}], 200, 0.2)

    def one(e):
        try:
            ok = agree(e, ask)
        except Exception as err:  # el límite de la API: queda sin probar y se reintenta en la próxima corrida
            print("sin respuesta:", e["expresion"], type(err).__name__, flush=True)
            return
        with lock:
            with open(tried_path, "a", encoding="utf-8") as f:
                f.write(key(e["expresion"]) + "\n")
            if ok:
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")

    with cf.ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, todo))
    kept = sum(1 for _ in open(a.out, encoding="utf-8")) if os.path.exists(a.out) else 0
    print(f"{len(paths)} archivos · {len(entries)} expresiones distintas · {kept} confirmadas → {a.out}")


if __name__ == "__main__":
    main()
