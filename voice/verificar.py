"""Verificadores de los datos técnicos: solo se entrena con razonamientos que llegan a lo correcto.

math_equal   la respuesta final (el último \\boxed{}) vale lo mismo que la esperada (sympy)
run_tests    el código compila y pasa los tests de stdin/stdout, con tiempo límite
is_spanish   el razonamiento está en español, sin tramos en inglés
ngram_overlap  cuánto de un texto aparece en otro (para no entrenar con el benchmark)
"""

import os
import re
import subprocess
import tempfile

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


def _braced(text, i):
    """El contenido entre la llave que abre en text[i] y la que la cierra."""
    depth = 0
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i + 1:j], j + 1
    raise ValueError("llaves sin cerrar")


def final_answer(text):
    """Lo del último \\boxed{…}; si no hay, la última línea no vacía."""
    k = text.rfind("\\boxed{")
    if k >= 0:
        try:
            return _braced(text, k + len("\\boxed"))[0].strip()
        except ValueError:
            pass
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _latex_to_python(s):
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace("\\!", "")
    s = s.replace("\\{", "{").replace("\\}", "}").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\pi", " pi ").replace("π", " pi ").replace("\\ln", "log").replace("\\log", "log")
    s = s.replace("\\exp", "exp").replace("\\infty", "oo").replace("−", "-").replace("$", "")
    for _ in range(20):  # \frac{a}{b} y \sqrt{a}, de adentro hacia afuera
        m = re.search(r"\\[dt]?frac\{", s)
        if m:
            num, j = _braced(s, m.end() - 1)
            den, k = _braced(s, j)
            s = s[:m.start()] + f"(({num})/({den}))" + s[k:]
            continue
        m = re.search(r"\\sqrt\{", s)
        if m:
            arg, j = _braced(s, m.end() - 1)
            s = s[:m.start()] + f"sqrt({arg})" + s[j:]
            continue
        break
    s = re.sub(r"\^\{([^{}]*)\}", r"**(\1)", s).replace("^", "**")
    s = re.sub(r"\\[a-zA-Z]+", " ", s).strip().rstrip(".")  # lo que quede de LaTeX (\quad, \text…)
    if s.startswith("{") and s.endswith("}"):                 # un conjunto: sus llaves se quedan
        return "{" + s[1:-1].replace("{", "(").replace("}", ")") + "}"
    return s.replace("{", "(").replace("}", ")")


def _parse(s):
    """Un valor de sympy, una tupla o un conjunto de ellos."""
    s = _latex_to_python(s)
    if s.startswith("{") and s.endswith("}"):
        return frozenset(_parse(x) for x in s[1:-1].split(",") if x.strip())
    if s.startswith("(") and s.endswith(")") and "," in s and s.count("(") == 1:
        return tuple(_parse(x) for x in s[1:-1].split(","))
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)  # coma decimal
    return parse_expr(s, transformations=TRANSFORMS, local_dict={"e": sympy.E, "pi": sympy.pi})


def _same(a, b, tol):
    if isinstance(a, tuple) or isinstance(b, tuple):
        return isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) and all(
            _same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, frozenset) or isinstance(b, frozenset):
        return (isinstance(a, frozenset) and isinstance(b, frozenset) and len(a) == len(b)
                and all(any(_same(x, y, tol) for y in b) for x in a))
    if tol:
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
    return sympy.simplify(a - b) == 0


def math_equal(pred_text, gold, tol=None):
    """True si la respuesta final de pred_text vale gold. tol: tolerancia relativa (None: exacto)."""
    try:
        return bool(_same(_parse(final_answer(pred_text)), _parse(gold), tol))
    except Exception:
        return False


SANDBOX = ["podman", "run", "--rm", "-i", "--network", "none", "--memory", "1g", "--pids-limit", "256"]
IMAGE = "alphard-sandbox"


def _cmd(argv, d, sandbox):
    """El comando, directo o dentro del contenedor sin red con la carpeta d montada en /w."""
    if not sandbox:
        return argv
    return SANDBOX + ["-v", f"{d}:/w:Z", "-w", "/w", IMAGE] + [a.replace(d, "/w") for a in argv]


def run_tests(code, lang, tests, timeout_s=5, sandbox=False):
    """True si el programa (lang "cpp" o "python") pasa todos los tests {"input", "output"}.
    sandbox: compila y ejecuta dentro de podman, sin red (para código que escribió un modelo)."""
    if sandbox:
        timeout_s += 3  # lo que tarda en arrancar el contenedor
    with tempfile.TemporaryDirectory(prefix="verificar-") as d:
        if lang == "cpp":
            src, exe = os.path.join(d, "main.cpp"), os.path.join(d, "main")
            with open(src, "w", encoding="utf-8") as f:
                f.write(code)
            try:
                subprocess.run(_cmd(["g++", "-std=c++17", "-O2", "-o", exe, src], d, sandbox), cwd=d,
                               capture_output=True, timeout=90, check=True)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                return False
            cmd = _cmd([exe], d, sandbox)
        elif lang == "python":
            src = os.path.join(d, "main.py")
            with open(src, "w", encoding="utf-8") as f:
                f.write(code)
            cmd = _cmd(["python3", "-I", src], d, sandbox)
        else:
            raise ValueError(f"lenguaje desconocido: {lang}")
        for t in tests:
            try:
                r = subprocess.run(cmd, input=t["input"], cwd=d, capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                return False
            if r.returncode != 0 or r.stdout.split() != t["output"].split():
                return False
    return True


ES = set("el la los las un una de del que y en por para con se es son está están no lo al como pero más "
         "si su sus le les este esta esto ese esa hay ya entonces luego porque cuando donde también así "
         "tiene tenemos podemos vamos usamos queda primero después hacer cada".split())
EN = set("the of and to in is that for it with as are this be on by an we then so if not or from "
         "which can at have has was use let first now next because when where also there its".split())


def is_spanish(text, min_ratio=0.8):
    """Mira las palabras funcionales: casi todas tienen que ser del español."""
    words = re.findall(r"[a-záéíóúñü]+", text.lower())
    es = sum(w in ES for w in words)
    en = sum(w in EN for w in words)
    return es >= 3 and es / (es + en) >= min_ratio


def ngram_overlap(a, b, n=8):
    """Fracción de los n-gramas de palabras de a que aparecen en b."""
    wa, wb = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower())
    n = max(1, min(n, len(wa)))
    grams = {tuple(wa[i:i + n]) for i in range(len(wa) - n + 1)}
    other = {tuple(wb[i:i + n]) for i in range(len(wb) - n + 1)}
    return len(grams & other) / len(grams) if grams else 0.0
