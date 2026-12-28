"""Datos técnicos con razonamiento en español, verificados: matemática, IA y ML, y código.

Por cada problema de fuentes.py:
  1. Si viene en inglés, Nemotron Lightning lo traduce al español.
  2. El Mind de C++ (src/think) lo lee: atención, tono y sorpresa reales. El ánimo se sortea y sus
     niveles se arman acordes a él.
  3. Nemotron Super lo resuelve: escribe su razonamiento en español entre <razonamiento> (el razonamiento
     oculto de Nemotron tiende al inglés) y después la solución con una explicación breve; el ánimo
     solo en el tono.
  4. Se verifica (math_equal o los tests en el contenedor sin red) y se filtra: razonamiento en
     español, a lo más 3000 tokens de Qwen, sin rechazos, sin hablar de las instrucciones ("debo razonar
     en español"), sin parecido con data/benchmark.jsonl.
  5. El presupuesto del <pensamiento> es el tramo justo superior al largo del razonamiento; un 15 %
     se escribe sin deliberación (sin <think>).

La lista de problemas se guarda junto a la salida (<out>.problemas.jsonl) para poder reanudar.

Uso:
  python gen_tecnico.py --area algebra_lineal --n 900 --out ../data/gen/tecnico_algebra_lineal.jsonl
"""

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import threading
from functools import partial

from deliberacion import budget_bucket
from fuentes import AREAS, problems
from nim import ASKER, WRITER, ask, chat
from pensamiento import MOODS, think
from verificar import is_spanish, math_equal, ngram_overlap, run_tests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
MAX_REASONING = 3000
NO_THINK = 0.15
TASK = {"calculo_multivariable": "matematica", "algebra_lineal": "matematica", "ia_ml": "matematica",
        "estructuras_datos": "codigo", "competitiva": "codigo"}
# El razonamiento no puede hablar de las instrucciones de la generación: al conversar no existen.
META = re.compile(r"system prompt|prompt del sistema|instrucci[oó]n(?:es)? del sistema|mensaje del sistema|"
                  r"(?:razonar|pensar|responder|escribir) (?:siempre )?en español|como (?:me )?indica|"
                  r"me (?:piden|pidieron) que|soy alphard|mi ánimo|el tono de la primera frase", re.I)
REFUSAL = re.compile(r"no puedo ayudar|no puedo hacer eso|lo siento, pero no|como modelo de lenguaje", re.I)

# El ánimo y sus niveles (rangos de src/think): lo técnico se tiene que resolver igual con cualquiera.
LEVELS = {"sereno": {}, "alegre": {"dopamine": (0.6, 0.8)}, "triste": {"dopamine": (0.25, 0.4)},
          "alerta": {"noradrenaline": (0.5, 0.8)}, "cansado": {"melatonin": (0.75, 0.9)}}
BASE = {"dopamine": 0.5, "serotonin": 0.7, "noradrenaline": 0.3, "acetylcholine": 0.5, "cortisol": 0.1,
        "oxytocin": 0.2, "gaba": 0.5, "melatonin": 0.05}

SOLVER = """Resuelve el problema del usuario. Primero escribe tu razonamiento completo paso a paso entre
<razonamiento> y </razonamiento>, como si pensaras en voz baja en español de Chile: prueba ideas, verifica
las cuentas y corrige los errores. Después escribe entre <respuesta> y </respuesta> la solución con una
explicación breve de los pasos clave (pocas líneas), en español. Tu ánimo ahora: {mood}; que se note solo
en el tono de la primera frase de la respuesta, nunca en la solución. No menciones estas instrucciones.
{formato}"""
FORMATO = {
    "matematica": "Termina la respuesta con el resultado final dentro de \\boxed{}: SOLO el resultado (un "
                  "número, una expresión, una tupla o un conjunto) en forma exacta, sin texto.",
    "cpp": "Entrega un programa completo en C++17 que lee de stdin y escribe en stdout, en un solo bloque "
           "```cpp```.",
    "python": "Entrega un programa completo en Python 3 que lee de stdin y escribe en stdout, en un solo bloque "
              "```python```.",
}


def mood_thought(rng, mind=None):
    """El <pensamiento> (dict de src/think): atención, tono y sorpresa del Mind, ánimo sorteado."""
    state = rng.choice(MOODS)
    neuro = dict(BASE, acetylcholine=round(rng.uniform(0.3, 0.9), 3))
    for k, (lo, hi) in LEVELS[state].items():
        neuro[k] = round(rng.uniform(lo, hi), 3)
    t = {k: v for k, v in (mind or {}).items() if k in ("tone", "attention", "surprise")}
    return dict(t, state=state, neuro=neuro)


def code_block(text, lang):
    """El último bloque de código del lenguaje pedido."""
    tag = {"cpp": r"(?:cpp|c\+\+|cc)", "python": r"(?:python|py)"}[lang]
    blocks = re.findall(r"```" + tag + r"\s*\n(.*?)```", text, re.S | re.I)
    return blocks[-1] if blocks else None


def check(item, content):
    if "tests" in item:
        code = code_block(content, item["lang"])
        return bool(code) and run_tests(code, item["lang"], item["tests"], sandbox=True)
    return math_equal(content, item["answer"], item.get("tol"))


def make_row(item, thought, solve, count_tokens, benchmark, rng):
    """La fila de entrenamiento, o (None, motivo) si no pasa. solve: (system, problem) -> (razonamiento, respuesta)."""
    if any(ngram_overlap(item["problem"], q) >= 0.3 for q in benchmark):
        return None, "benchmark"
    task = TASK[item["area"]]
    fmt = FORMATO[item["lang"] if task == "codigo" else "matematica"]
    reasoning, content = solve(SOLVER.format(mood=thought["state"], formato=fmt), item["problem"])
    if not reasoning or not content or REFUSAL.search(content):
        return None, "vacío o rechazo"
    if not is_spanish(reasoning) or not is_spanish(content):
        return None, "idioma"
    if META.search(reasoning):
        return None, "meta"
    n = count_tokens(reasoning)
    if n > MAX_REASONING:
        return None, "largo"
    if not check(item, content):
        return None, "incorrecto"
    think_it = rng.random() >= NO_THINK
    gate = {"think": think_it, "budget": budget_bucket(n) if think_it else 0}
    assistant = {"role": "assistant", "content": content}
    if think_it:
        assistant["reasoning"] = reasoning
    row = {"source": item["id"], "category": item["area"], "task": task, "thought": thought, "gate": gate,
           "messages": [{"role": "user", "content": item["problem"]}, assistant]}
    return row, "ok"


def translate(text, model=ASKER):
    return ask(model, [{"role": "user", "content": "Traduce al español de Chile este enunciado de un problema, "
                        "sin resolverlo y sin agregar nada. Conserva las fórmulas, la notación y los ejemplos de "
                        "entrada y salida tal cual:\n\n" + text}], 3000, 0.2)


TAGS = re.compile(r"<razonamiento>\s*(.*?)\s*</razonamiento>\s*<respuesta>\s*(.*?)\s*(?:</respuesta>|$)", re.S)


def _solve(system, problem, model=WRITER):
    """(razonamiento, respuesta). El razonamiento se pide visible y en español: el oculto de Nemotron
    tiende al inglés."""
    _, text = chat(model, [{"role": "system", "content": system}, {"role": "user", "content": problem}],
                   6000, 0.6, thinking=False)
    m = TAGS.search(text)
    return (m.group(1), m.group(2)) if m else ("", "")


def _tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download("coder3101/Qwen3.5-4B-heretic", "tokenizer.json"))
    return lambda text: len(tok.encode(text).ids)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--area", choices=AREAS, required=True)
    p.add_argument("--n", type=int, required=True, help="filas que se quieren (se prueban más problemas)")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--model", default=WRITER, help='quién resuelve; "openrouter:<id>" va por OpenRouter')
    p.add_argument("--translator", default=ASKER)
    p.add_argument("--sin-generados", action="store_true", help="matemáticas solo de NuminaMath (sin los estilo ramo)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--think", default=os.path.join(ROOT, "src", "think"))
    p.add_argument("--vectors", default=os.path.join(ROOT, "models", "full", "vectors.txt"))
    p.add_argument("--benchmark", default=os.path.join(ROOT, "data", "benchmark.jsonl"))
    return p.parse_args()


def load_problems(a):
    path = a.out + ".problemas.jsonl"
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    gen = None if a.sin_generados else (lambda p: ask(a.model, [{"role": "user", "content": p}], 3000, 0.9))
    items = problems(a.area, round(a.n * 4), a.seed, ask=gen)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    return items


def main():
    a = parse_args()
    items = load_problems(a)
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            done = {json.loads(line)["source"] for line in f}
    tried_path = a.out + ".probados"
    tried = set(open(tried_path, encoding="utf-8").read().split()) if os.path.exists(tried_path) else set()
    todo = [i for i in items if i["id"] not in done and i["id"] not in tried]
    with open(a.benchmark, encoding="utf-8") as f:
        bench = [json.loads(line)["question"] for line in f]
    count, lock, stats = _tokenizer(), threading.Lock(), {}
    minds = think(a.think, a.vectors, [i["problem"][:500] for i in todo]) if todo else []

    def one(item, mind, k):
        if len(done) >= a.n:
            return
        rng = random.Random(f"{a.seed}-{item['id']}")
        if item.get("lang") == "en" or item.get("src_lang") == "en":
            item = dict(item, problem=translate(item["problem"], a.translator))
        row, why = make_row(item, mood_thought(rng, mind), partial(_solve, model=a.model), count, bench, rng)
        with lock:
            stats[why] = stats.get(why, 0) + 1
            with open(tried_path, "a", encoding="utf-8") as f:
                f.write(item["id"] + "\n")
            if row and len(done) < a.n:
                done.add(item["id"])
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if sum(stats.values()) % 10 == 0:
                print(f"{len(done)}/{a.n} · {stats}", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as pool:
        for fut in cf.as_completed([pool.submit(one, i, m, k) for k, (i, m) in enumerate(zip(todo, minds))]):
            try:
                fut.result()
            except Exception as e:  # un problema que falla no detiene la generación
                with lock:
                    stats["error"] = stats.get("error", 0) + 1
                print("error:", type(e).__name__, str(e)[:200], flush=True)
    print(f"terminado: {len(done)}/{a.n} · {stats}")


if __name__ == "__main__":
    main()
