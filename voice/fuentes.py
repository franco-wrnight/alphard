"""De dónde salen los problemas técnicos, por área. Cada uno: {"id", "area", "problem", "lang"} más
"answer" (y "tol") en matemáticas o "tests" ([{"input", "output"}]) en código.

  calculo_multivariable, algebra_lineal   NuminaMath-1.5 filtrado por tema, más problemas estilo
                                          ramo que escribe Nemotron con un script de sympy
  ia_ml                                   generados por Nemotron, con un script que calcula la respuesta
  estructuras_datos, competitiva          open-r1/codeforces (verifiable), con sus tests oficiales

Los scripts que escribe Nemotron corren dentro del contenedor sin red (verificar.SANDBOX).
"""

import concurrent.futures as cf
import hashlib
import json
import random
import re
import subprocess
import tempfile

AREAS = ("calculo_multivariable", "algebra_lineal", "ia_ml", "estructuras_datos", "competitiva")

TOPIC = {
    "calculo_multivariable": re.compile(
        r"partial derivative|\\partial|gradient|double integral|triple integral|\\iint|\\iiint|lagrange multiplier|"
        r"jacobian|directional derivative|hessian|saddle point|f\s*\(\s*x\s*,\s*y|spherical coordinates|"
        r"cylindrical coordinates|line integral|surface integral|divergence|green's theorem|stokes", re.I),
    "algebra_lineal": re.compile(
        r"matri(?:x|ces)|determinant|eigen(?:value|vector)|rank of (?:the|a|this) matrix|linearly (?:in)?dependent|vector space|"
        r"basis of|orthogonal matri|orthonormal|\\begin\{[pbv]matrix\}|trace of|null ?space|kernel of|gram-schmidt|"
        r"diagonaliz", re.I),
}
DS_TAGS = {"data structures", "dsu", "trees", "graphs", "shortest paths", "dfs and similar", "hashing"}

# Pedidos a Nemotron para los problemas generados: el script imprime la respuesta exacta.
GEN = {
    "calculo_multivariable": "un ejercicio de certamen de Cálculo en varias variables de la UTFSM (derivadas "
                             "parciales, gradiente, extremos con y sin restricciones, integrales dobles y triples, "
                             "cambios de variable, integrales de línea)",
    "algebra_lineal": "un ejercicio de certamen de Álgebra Lineal de la UTFSM (sistemas, determinantes, rango, "
                      "espacios vectoriales, bases, valores y vectores propios, diagonalización, ortogonalidad)",
    "ia_ml": "un ejercicio numérico de un ramo universitario de Inteligencia Artificial o Machine Learning "
             "(descenso de gradiente, regresión, softmax y entropía cruzada, métricas de clasificación, "
             "probabilidades y Bayes, k-means, árboles de decisión y entropía, backpropagation en una red chica)",
}


def _numina(area, rng, n):
    from datasets import load_dataset
    pat, out = TOPIC[area], []
    for r in load_dataset("project-numina/NuminaMath-1.5", split="train", streaming=True):
        if (r["question_type"] == "math-word-problem" and r["answer"] and r["answer"] not in ("proof", "notfound")
                and r["problem_is_valid"] == "Yes" and r["solution_is_valid"] == "Yes" and pat.search(r["problem"])
                and len(r["problem"]) < 1500):
            out.append({"id": "numina-" + hashlib.sha1(r["problem"].encode()).hexdigest()[:12], "area": area,
                        "problem": r["problem"], "answer": r["answer"], "lang": "en"})
            if len(out) >= 4 * n:
                break
    rng.shuffle(out)
    return out[:n]


def _codeforces(area, rng, n):
    from datasets import load_dataset
    out = []
    for r in load_dataset("open-r1/codeforces", "verifiable", split="train"):
        tags = set(r["tags"] or [])
        is_ds = bool(tags & DS_TAGS)
        if (area == "estructuras_datos") != is_ds or r["input_mode"] != "stdio" or r["generated_checker"]:
            continue
        if not (r["executable"] and r["official_tests_complete"] and r["official_tests"]):
            continue
        if not r["rating"] or r["rating"] > (1900 if is_ds else 2000):
            continue
        statement = "\n\n".join(x for x in (r["description"], "Entrada:\n" + (r["input_format"] or ""),
                                            "Salida:\n" + (r["output_format"] or ""), r["note"] or "") if x)
        tests = [{"input": t["input"], "output": t["output"]} for t in r["official_tests"][:12]]
        lang = "python" if is_ds and rng.random() < 0.4 else "cpp"
        out.append({"id": f"cf-{r['id']}", "area": area, "problem": f"{r['title']}\n\n{statement}",
                    "tests": tests, "lang": lang, "src_lang": "en"})
    rng.shuffle(out)
    return out[:n]


def run_script(script, timeout_s=60):
    """Corre un script de Python de Nemotron en el contenedor sin red; su stdout (o None si falla)."""
    from verificar import IMAGE, SANDBOX
    with tempfile.TemporaryDirectory(prefix="script-") as d:
        with open(f"{d}/s.py", "w", encoding="utf-8") as f:
            f.write(script)
        try:
            r = subprocess.run(SANDBOX + ["-v", f"{d}:/w:Z", "-w", "/w", IMAGE, "python3", "-I", "s.py"],
                               capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return None
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def _one_generated(area, ask, run, seed, k):
    rng = random.Random(f"{seed}-{k}")
    nivel = rng.choice(["fácil", "medio", "difícil"])
    text = ask(f"Escribe {GEN[area]}, de dificultad {nivel}, con UNA respuesta final exacta (un número, una "
               "expresión, una tupla o un conjunto). Devuelve SOLO un JSON con dos claves: \"problem\" (el "
               "enunciado en español de Chile, claro y completo) y \"script\" (un programa de Python con "
               "sympy o numpy que calcula la respuesta y la imprime con print, en una línea, en sintaxis de "
               "sympy). Semilla de variedad: " + str(rng.randint(1, 10**6)))
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        d = None
    if not isinstance(d, dict) or not d.get("problem") or not d.get("script"):
        return None
    answer = run(d["script"])
    if answer is None or len(answer) > 200:
        return None
    tol = 1e-4 if re.fullmatch(r"-?\d+\.\d+", answer) else None
    return {"id": f"gen-{area}-{seed}-{k}", "area": area, "problem": d["problem"].strip(), "answer": answer,
            "tol": tol, "lang": "es"}


def generated(area, n, ask, run=run_script, seed=0, workers=3):
    """n problemas nuevos en español, cada uno con la respuesta que imprime su script.
    ask: prompt -> texto (Nemotron); run: script -> stdout o None."""
    out, k = [], 0
    with cf.ThreadPoolExecutor(workers) as pool:
        while len(out) < n and k < 3 * n:
            batch = range(k, k + max(1, min(3 * n - k, 2 * (n - len(out)))))
            k = batch.stop
            for item in pool.map(lambda j: _safe(_one_generated, area, ask, run, seed, j), batch):
                if item and len(out) < n:
                    out.append(item)
    return out


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception:  # un pedido que falla no detiene la lista
        return None


def problems(area, n, seed=0, ask=None):
    """Los problemas de un área (en matemáticas, un tercio generado estilo ramo)."""
    rng = random.Random(seed)
    if area in ("estructuras_datos", "competitiva"):
        return _codeforces(area, rng, n)
    if area == "ia_ml":
        return generated(area, n, ask, seed=seed)
    n_gen = n // 3 if ask else 0  # sin ask, solo NuminaMath
    return _numina(area, rng, n - n_gen) + (generated(area, n_gen, ask, seed=seed) if n_gen else [])
