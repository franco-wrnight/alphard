"""Fabrica diálogos de Alphard con NVIDIA NIM: el Mind de C++ piensa, Nemotron escribe como Alphard.

Por cada diálogo:
  1. Nemotron Lightning (30B, rápido) inventa mensajes de usuario de una categoría
     (charla, emociones, instrucciones, código, matemáticas, terminal).
  2. src/think (el Mind de C++) los escucha y devuelve su pensamiento: tono, atención, asociaciones,
     sorpresa. El ánimo se sortea entre sereno, alegre, triste, alerta y cansado, para que haya de todos.
  3. Nemotron Super (120B) lee data/personalidad.md, tus ejemplos (data/ejemplos_alphard.jsonl),
     el <pensamiento> y el mensaje, y escribe la respuesta de Alphard.

Escribe JSONL con el formato de prepare_sft.py más los campos thought, mood y category:
  {"source": "nim", "category": ..., "mood": ..., "thought": "<pensamiento>…", "messages": [...]}
Se puede cortar y volver a correr: sigue donde quedó.

Requiere NVIDIA_API_KEY en el entorno.

Uso:
  python gen_dialogos.py --out ../data/sinteticos.jsonl --n 2000
  python gen_dialogos.py --out /tmp/prueba.jsonl --n 6 --no-think      # sin el Mind de C++
"""

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from functools import partial

from pensamiento import MOODS, block, think

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
URL = "https://integrate.api.nvidia.com/v1/chat/completions"
WRITER = "nvidia/nemotron-3.5-super-vl-120b-a12b"
ASKER = "nvidia/nemotron-3.5-lightning-30b-a3b"

# Categoría -> (peso, qué tipo de mensajes inventar)
CATEGORIES = {
    "charla": (3, "conversación casual: saludos, cómo estuvo el día, comida, fútbol, música, series, planes"),
    "emociones": (2, "algo personal: estrés de la universidad, un mal día, una buena noticia, una duda de la vida"),
    "instrucciones": (2, "pedidos generales: explicar un concepto, resumir, traducir, escribir un texto corto, dar consejos"),
    "codigo": (2, "programación en C, C++ o Python: escribir una función, explicar un error de compilación, revisar código corto"),
    "matematicas": (2, "matemáticas de universidad: cálculo, álgebra lineal, probabilidades, un ejercicio con números"),
    "terminal": (2, "la terminal de Linux (Fedora, zsh): comandos, git, permisos, procesos, redes, scripts de bash"),
}


def nim(model, messages, max_tokens, temperature, retries=6):
    body = json.dumps(dict(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature,
                           chat_template_kwargs=dict(enable_thinking=False))).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json",
                                             "Authorization": "Bearer " + os.environ["NVIDIA_API_KEY"]})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)["choices"][0]["message"]["content"] or ""
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            code = getattr(e, "code", None)
            if code not in (None, 429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            time.sleep(2 ** attempt + random.random())  # límite de la API gratuita: esperar y reintentar


def ask_messages(category, n):
    """n mensajes de usuario de una categoría, como los escribiría alguien de verdad."""
    prompt = (f"Inventa {n} mensajes distintos que una persona joven de Chile le escribiría a un asistente "
              f"conversacional. Tema: {CATEGORIES[category][1]}. Varía el largo (de 3 palabras a 4 oraciones), "
              "el registro (con y sin tildes, con chilenismos, con errores de tipeo a veces) y el contenido. "
              "Si piden código o comandos, que sean pedidos concretos y realistas. "
              "Devuelve SOLO una lista JSON de strings, sin nada más.")
    text = nim(ASKER, [{"role": "user", "content": prompt}], 2000, 1.0)
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [s.strip() for s in items if isinstance(s, str) and 2 < len(s.strip()) < 800]


def writer_system(personality, examples):
    shots = "\n\n".join(f"[ánimo: {e['mood']}]\nUsuario: {e['user']}\nAlphard: {e['assistant']}" for e in examples)
    return (personality + "\n\n## Ejemplos escritos por Franco (imita este estilo)\n\n" + shots +
            "\n\n## Tu tarea\nEscribe SOLO la respuesta de Alphard al mensaje, sin prefijos ni comillas. "
            "El bloque <pensamiento> es lo que su mente siente y nota: úsalo para el tono, no lo cites.")


def write_answer(system, category, mood, message, thought):
    """Un diálogo listo para el JSONL, o None si Nemotron no respondió."""
    thought_text = block(thought, mood)
    answer = nim(WRITER, [{"role": "system", "content": system},
                          {"role": "user", "content": thought_text + "\n\n" + message}], 1500, 0.8).strip()
    if not answer:
        return None
    return dict(source="nim", category=category, mood=mood, thought=thought_text,
                messages=[dict(role="user", content=message), dict(role="assistant", content=answer)])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=1000, help="diálogos en total (cuenta los que ya están)")
    p.add_argument("--personality", default=os.path.join(ROOT, "data", "personalidad.md"))
    p.add_argument("--examples", default=os.path.join(ROOT, "data", "ejemplos_alphard.jsonl"))
    p.add_argument("--think", default=os.path.join(ROOT, "src", "think"), help="binario de src/think")
    p.add_argument("--vectors", default=os.path.join(ROOT, "models", "full", "vectors.txt"))
    p.add_argument("--no-think", action="store_true", help="sin el Mind de C++: solo el ánimo sorteado")
    p.add_argument("--workers", type=int, default=4, help="pedidos en paralelo a NIM")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    if "NVIDIA_API_KEY" not in os.environ:
        raise SystemExit("Falta NVIDIA_API_KEY en el entorno")
    if not a.no_think and not os.path.exists(a.think):
        raise SystemExit(f"No encuentro {a.think}: compílalo (ver src/think.cpp) o usa --no-think")
    return a


def main():
    a = parse_args()
    personality = open(a.personality, encoding="utf-8").read()
    examples = [json.loads(l) for l in open(a.examples, encoding="utf-8") if l.strip()]
    system = writer_system(personality, examples)
    done = sum(1 for _ in open(a.out, encoding="utf-8")) if os.path.exists(a.out) else 0
    rng = random.Random(a.seed + done)
    names = list(CATEGORIES)
    weights = [CATEGORIES[c][0] for c in names]
    print(f"ya hay {done}; faltan {max(0, a.n - done)}")

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as pool, open(a.out, "a", encoding="utf-8") as f:
        while done < a.n:
            category = rng.choices(names, weights)[0]
            batch = ask_messages(category, min(20, a.n - done))[:a.n - done]
            if not batch:
                continue
            thoughts = [None] * len(batch) if a.no_think else think(a.think, a.vectors, batch)
            moods = [rng.choice(MOODS) for _ in batch]
            rows = pool.map(partial(write_answer, system, category), moods, batch, thoughts)
            for row in filter(None, rows):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                done += 1
            print(f"{done}/{a.n} · {category} · {time.time() - t0:.0f} s")

if __name__ == "__main__":
    main()
