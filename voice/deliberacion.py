"""Deliberación modulada: el Mind decide si la voz razona (<think>) y cuántos tokens.

detect_task clasifica el mensaje (código, terminal, matemática o charla) con reglas, sin GPU.
gate convierte el estado del Mind y la tarea en una Gate:
  técnica: siempre razona, presupuesto clip(round(2048 · (0,5 + ACh) · (1 − 0,5·cansado)), 256, 3072)
  charla:  razona solo con alerta (NA ≥ 0,5) o sorpresa ≥ 0,5, con 256 tokens
El núcleo del Mind (src/) no se toca: esto vive en el puente.
"""

import re
from dataclasses import dataclass

TASKS = ("codigo", "cli", "matematica", "charla")
TECHNICAL = ("codigo", "cli", "matematica")
BUDGETS = (256, 512, 1024, 2048, 3072)

# La única herramienta: la voz propone un comando y la persona confirma.
TOOLS = [{
    "type": "function",
    "function": {
        "name": "run_command",
        "description": "Propone un comando de shell. Solo se ejecuta si la persona lo confirma.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "el comando, tal cual se escribiría en la terminal"},
                "why": {"type": "string", "description": "para qué sirve, en una frase"},
            },
            "required": ["command", "why"],
        },
    },
}]


def _words(*ws):
    return re.compile(r"(?<!\w)(?:" + "|".join(ws) + r")(?!\w)", re.IGNORECASE)


# Señales por tarea; el mensaje va a la que junta más (en empate: cli, código, matemática).
SIGNALS = {
    "cli": [
        _words(r"terminal", r"comando", r"shell", r"bash", r"zsh", r"git", r"commits?", r"rebase", r"push",
               r"ramas?", r"puertos?", r"procesos?", r"journalctl", r"systemd", r"servicio", r"sed", r"awk",
               r"grep", r"find", r"xargs", r"tar(?:\.gz)?", r"cron", r"alias", r"permisos?",
               r"permission denied", r"chmod", r"chown", r"dueño", r"ss", r"ip", r"montar|monto", r"usb",
               r"disco", r"carpetas?", r"archivos?", r"logs?", r"fedora", r"linux", r"sudo", r"ssh", r"csv"),
        re.compile(r"(?:^|\s)\./\S+|\s-{1,2}[a-z]"),
    ],
    "codigo": [
        _words(r"c\+\+", r"python", r"pytorch", r"numpy", r"código", r"programa(?:r)?", r"compila\w*",
               r"funci[oó]n", r"implement\w*", r"algoritmo", r"complejidad", r"heap", r"trie", r"avl",
               r"segment tree", r"union-find", r"dijkstra", r"dfs", r"bfs", r"grafos?", r"vector",
               r"lista enlazada", r"stack", r"quicksort", r"dp", r"mochila", r"codeforces", r"tle",
               r"wrong answer", r"segfault", r"\w*error", r"std::\w+", r"unordered_map", r"map",
               r"operador", r"referencia", r"refactoriza\w*", r"red neuronal", r"loss", r"k-means",
               r"regresi[oó]n", r"overfitting", r"underfitting", r"entrenamiento", r"input", r"competitiva",
               r"árbol", r"bits?"),
        re.compile(r"```|[{};]\s*$|#include|\bdef \w+\("),
    ],
    "matematica": [
        _words(r"gradiente", r"deriva\w*", r"integral\w*", r"jacobiano", r"hessiano", r"matriz", r"matrices",
               r"determinante", r"valores propios", r"vectores propios", r"diagonaliza\w*", r"rango", r"traza",
               r"svd", r"gram-schmidt", r"ortonormal", r"base", r"linealmente", r"lagrange", r"extremos",
               r"teorema", r"demuestra", r"norma", r"producto cruz", r"probabilidad", r"esperanza",
               r"sistema", r"ecuaci[oó]n\w*", r"cálculo", r"coordenadas", r"cambio de variable", r"entropía",
               r"convexa", r"límite", r"volumen", r"calcula"),
        re.compile(r"[∫∂∇∑√]|\$[^$]+\$|\b[a-z]\s*\(\s*x\s*,\s*y|\^[0-9{]|\[\[|=\s*\d"),
    ],
}


def detect_task(text: str) -> str:
    """La tarea del mensaje. Lo técnico gana a lo emocional ("me frustra que no compile")."""
    scores = {t: sum(len(p.findall(text)) for p in pats) for t, pats in SIGNALS.items()}
    priority = {"cli": 3, "codigo": 2, "matematica": 1}
    best = max(scores, key=lambda t: (scores[t], priority[t]))
    return best if scores[best] else "charla"


@dataclass(frozen=True)
class Gate:
    think: bool
    budget: int


def gate(thought, task: str) -> Gate:
    """Gate a partir del dict de src/think (None = sereno, ACh 0,5, NA 0,3, sin sorpresa)."""
    t = thought or {}
    neuro = t.get("neuro") or {}
    ach = neuro.get("acetylcholine", 0.5)
    na = neuro.get("noradrenaline", 0.3)
    surprise = t.get("surprise") or 0.0
    if task in TECHNICAL:
        tired = 1 if t.get("state") == "cansado" else 0
        return Gate(True, min(3072, max(256, round(2048 * (0.5 + ach) * (1 - 0.5 * tired)))))
    if na >= 0.5 or surprise >= 0.5:
        return Gate(True, 256)
    return Gate(False, 0)


def budget_bucket(n_tokens: int) -> int:
    """El menor presupuesto que alcanza para una traza de n_tokens."""
    for b in BUDGETS:
        if n_tokens <= b:
            return b
    raise ValueError(f"una traza de {n_tokens} tokens no cabe en ningún presupuesto")
