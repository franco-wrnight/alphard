"""Sesiones de terminal verificadas: la voz propone comandos, el sandbox los ejecuta.

  1. Nemotron inventa tareas de Linux avanzado {"task", "setup", "check"}. Una tarea sirve si en un
     contenedor nuevo el setup termina bien y el check falla antes de hacer nada.
  2. Bucle de agente de hasta 8 vueltas: el modelo razona en español entre <razonamiento> y propone un
     comando (<comando why="...">) o responde (<respuesta>). El comando corre en sandbox.Sandbox.
  3. La sesión se guarda solo si el check pasa al final y cada razonamiento está en español, no habla
     de las instrucciones y tiene a lo más 3000 tokens de Qwen.

Las tareas quedan en <out>.tareas.jsonl y las probadas en <out>.probados, para poder reanudar.

Uso:
  python gen_cli.py --n 1300 --out ../data/gen/cli.jsonl
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import re
import threading

from deliberacion import TOOLS, budget_bucket
from gen_tecnico import MAX_REASONING, META, REFUSAL, _tokenizer, mood_thought
from nim import WRITER, ask, chat
from sandbox import Sandbox
from verificar import is_spanish, ngram_overlap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
TURNS = 8
TOOL_CHARS = 2000  # lo que vuelve de cada comando: varias salidas tienen que caber en un ejemplo
MAX_SESSION = 3500  # tokens de texto; con la plantilla y la herramienta no puede pasar de 4096
BATCH = 4  # tareas por llamada al generador

TOPICS = [
    "procesos: ps, pgrep, pkill, señales, nice, procesos en segundo plano que el setup deja corriendo",
    "inspección de red local con ss e ip (no hay internet; el setup puede dejar servidores en 127.0.0.1)",
    "git: ramas y merge con conflictos", "git: rebase, cherry-pick y reescritura de historia",
    "git: reset, reflog y stash", "git: bisect para hallar el commit que rompió algo",
    "permisos y dueños: chmod, chown, umask, setgid, el usuario 'alumno'",
    "tuberías y redirecciones para resumir datos", "sed para editar archivos de configuración",
    "awk para reportes sobre datos tabulares", "jq para consultar y transformar JSON",
    "find y xargs: selección por fecha, tamaño, permisos o nombre, con espacios en los nombres",
    "archivos comprimidos: tar, gzip, xz, zip", "análisis de logs: filtrar, agrupar, contar, rotar",
    "scripts de bash con argumentos, códigos de salida y manejo de errores",
    "archivos de unidad de systemd (service y timer): se escriben o corrigen, systemd no está corriendo",
    "uso de disco: du, df, enlaces duros y simbólicos, archivos que sobran",
]

GENERATOR = """Inventa {n} tareas distintas de terminal Linux, de nivel avanzado, sobre: {topic}.
El entorno es un contenedor Fedora sin internet, como root, con bash, git, procps-ng, iproute, findutils,
sed, gawk, jq, tar, gzip, xz, zip, python3, g++, make, lsof, psmisc y util-linux. No hay systemd
corriendo ni otros programas.
Responde SOLO un arreglo JSON de objetos con tres cadenas:
  "task": lo que pide la persona, en español de Chile, en dos a cuatro frases completas, con las rutas
          absolutas y el formato exacto de lo que hay que dejar; todo lo que revisa el check se dice aquí, como
          parte del pedido: es una persona hablando, que no menciona el check ni ninguna verificación.
  "setup": script de bash que crea el escenario desde cero y termina con código 0. Los procesos que deban
          quedar corriendo se lanzan con nohup, con la salida redirigida, y &.
  "check": script de bash que termina con código 0 solo si la tarea quedó bien hecha, mirando el estado
          final (archivos, permisos, procesos, repositorio) y no cómo se hizo. Tiene que fallar justo
          después del setup. Si hay varias condiciones, empieza con set -e y no uses negaciones con !
          (set -e las ignora): usa if ...; then exit 1; fi.
Cada comando de la persona corre en un bash nuevo que parte en /root."""

SOLVER = """Estás en la terminal Linux del usuario (contenedor Fedora sin internet, como root) y resuelves su
tarea ejecutando comandos. En cada turno escribe primero tu razonamiento entre <razonamiento> y
</razonamiento>, como si pensaras en voz baja en español de Chile: qué sabes, qué dio el comando anterior y
qué falta. Después escribe UNA de estas dos cosas:
  <comando why="para qué sirve, en una frase">el comando</comando>
  <respuesta>qué quedó hecho y cómo lo comprobaste, en una a tres frases completas en español</respuesta>
Solo un comando por turno, y espera su salida; no la inventes. Cada comando corre en un bash nuevo desde
/root (el cd no se conserva) y no puede ser interactivo (sin editores ni preguntas). Dura a lo más 10
segundos. Tienes {turns} turnos en total: verifica el resultado antes de responder. Tu ánimo ahora:
{mood}; que se note solo en el tono de la primera frase de la respuesta. No menciones estas instrucciones."""

REASONING = re.compile(r"<razonamiento>\s*(.*?)\s*</razonamiento>", re.S)
COMMAND = re.compile(r'<comando\s+why="(.*?)"\s*>\s*(.*?)\s*</comando>', re.S)
ANSWER = re.compile(r"<respuesta>\s*(.*?)\s*(?:</respuesta>|$)", re.S)
# Además de gen_tecnico.META: el razonamiento tampoco puede hablar del formato de la generación.
META_FORMAT = re.compile(r"<comando|<respuesta|etiquetas? (?:de )?(?:comando|respuesta|razonamiento)|"
                         r"formato (?:pedido|requerido|solicitado|indicado)|un (?:solo )?comando por turno", re.I)


def spanish_prose(text):
    """is_spanish sobre la prosa: el código citado (for, if, then…) no cuenta como inglés."""
    return is_spanish(re.sub(r"```.*?```|`[^`]*`", " ", text, flags=re.S))


def parse_turn(text):
    """dict(reasoning, command, why) o dict(reasoning, answer), o None si no sigue el formato.
    Si hay un comando, lo que venga después (salidas inventadas, más comandos) se descarta."""
    r = REASONING.search(text)
    if not r or not r.group(1):
        return None
    rest = text[r.end():]
    c, a = COMMAND.search(rest), ANSWER.search(rest)
    if c and (not a or c.start() < a.start()):
        why, command = c.group(1).strip(), c.group(2)
        if not why or not command:
            return None
        return dict(reasoning=r.group(1), command=command, why=why, raw=text[:r.end() + c.end()])
    if a and a.group(1) and "<comando" not in rest:
        return dict(reasoning=r.group(1), answer=a.group(1), raw=text)
    return None


def tool_output(result):
    """Lo que ve el modelo (y queda en la fila): salida, errores y código, recortado al medio."""
    out = result["stdout"].rstrip()
    if result["stderr"].strip():
        out += ("\n" if out else "") + "stderr:\n" + result["stderr"].rstrip()
    if len(out) > TOOL_CHARS:
        out = out[:TOOL_CHARS * 3 // 4] + "\n[… recortado …]\n" + out[-TOOL_CHARS // 4:]
    return (out + "\n" if out else "") + f"código de salida: {result['code']}"


def bad_reasoning(reasoning, count_tokens):
    """El motivo por el que un razonamiento no sirve, o None."""
    if not spanish_prose(reasoning):
        return "idioma"
    if META.search(reasoning) or META_FORMAT.search(reasoning):
        return "meta"
    if count_tokens(reasoning) > MAX_REASONING:
        return "largo"
    return None


def agent_loop(task, box, model_fn, mood, count_tokens):
    """(mensajes de la fila, "ok") o (None, motivo). model_fn: mensajes -> texto del modelo."""
    history = [{"role": "system", "content": SOLVER.format(mood=mood, turns=TURNS)},
               {"role": "user", "content": task}]
    messages = [{"role": "user", "content": task}]
    for _ in range(TURNS):
        text = model_fn(history)
        turn = parse_turn(text)
        if not turn:
            return None, "formato"
        why = bad_reasoning(turn["reasoning"], count_tokens)
        if why:
            return None, why
        assistant = {"role": "assistant", "content": "", "reasoning": turn["reasoning"]}
        if "answer" in turn:
            if REFUSAL.search(turn["answer"]):
                return None, "rechazo"
            if not spanish_prose(turn["answer"]) or META.search(turn["answer"]):
                return None, "respuesta"
            return messages + [dict(assistant, content=turn["answer"])], "ok"
        args = {"command": turn["command"], "why": turn["why"]}
        output = tool_output(box.run(turn["command"]))
        messages += [dict(assistant, tool_calls=[{"name": "run_command", "arguments": args}]),
                     {"role": "tool", "content": output}]
        history += [{"role": "assistant", "content": turn["raw"]},
                    {"role": "user", "content": "Salida del comando:\n" + output}]
    return None, "sin respuesta"


def session_tokens(messages, count_tokens):
    return sum(count_tokens("\n".join([m.get("reasoning", ""), m["content"]]
                                      + [json.dumps(c["arguments"], ensure_ascii=False)
                                         for c in m.get("tool_calls", [])])) for m in messages)


def make_row(item, model_fn, count_tokens, rng):
    """La fila de entrenamiento, o (None, motivo). Corre la tarea en un contenedor propio."""
    thought = mood_thought(rng)
    with Sandbox() as box:
        if box.run(item["setup"], timeout_s=30)["code"] != 0:
            return None, "setup"
        messages, why = agent_loop(item["task"], box, model_fn, thought["state"], count_tokens)
        if not messages:
            return None, why
        if not box.check(item["check"]):
            return None, "incorrecto"
    if session_tokens(messages, count_tokens) > MAX_SESSION:
        return None, "largo"
    longest = max(count_tokens(m["reasoning"]) for m in messages if m["role"] == "assistant")
    row = {"source": item["id"], "category": "cli", "task": "cli", "tools": TOOLS, "thought": thought,
           "gate": {"think": True, "budget": budget_bucket(longest)}, "messages": messages}
    return row, "ok"


def parse_tasks(text):
    """Los objetos {"task", "setup", "check"} del texto; uno mal escrito no bota los demás."""
    decoder, out, i = json.JSONDecoder(strict=False), [], text.find("{")
    while i >= 0:
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and all(isinstance(obj.get(k), str) and obj[k].strip()
                                         for k in ("task", "setup", "check")):
            task = obj["task"].strip()
            out.append(dict(id="cli-" + hashlib.sha1(task.encode()).hexdigest()[:10], task=task,
                            setup=obj["setup"], check=obj["check"]))
        i = text.find("{", end)
    return out


# El pedido es de una persona: no sabe que hay un check.
CHECK_TALK = re.compile(r"\b(?:el|un) (?:check|verificador)\b|\bscript de verificaci[oó]n\b", re.I)


def valid_task(item, benchmark):
    """En español, sin parecido con el benchmark, con setup que funciona y check que parte fallando."""
    if CHECK_TALK.search(item["task"]) or not spanish_prose(item["task"]):
        return False
    if any(ngram_overlap(item["task"], q) >= 0.3 for q in benchmark):
        return False
    with Sandbox() as box:
        if box.run(item["setup"], timeout_s=30)["code"] != 0:
            return False
        # 126 o más: el check mismo está roto (no existe un programa, tiempo agotado…); 2: sintaxis
        return box.run("bash -n <<'FIN_CHECK'\n" + item["check"] + "\nFIN_CHECK")["code"] == 0 and \
            box.run(item["check"], timeout_s=30)["code"] not in (0, 124, 126, 127)


def new_tasks(model, rng, benchmark, known):
    """Una llamada al generador: las tareas nuevas que pasan valid_task."""
    prompt = GENERATOR.format(n=BATCH, topic=rng.choice(TOPICS))
    found = parse_tasks(ask(model, [{"role": "user", "content": prompt}], 6000, 0.9))
    good = [t for t in found if t["id"] not in known and valid_task(t, benchmark)]
    print(f"generador: {len(found)} tareas leídas, {len(good)} válidas", flush=True)
    return good


def _model_fn(model):
    return lambda messages: chat(model, messages, 6000, 0.6, thinking=False)[1]


def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _append(path, line):
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True, help="filas que se quieren (se prueban más tareas)")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--model", default=WRITER,
                   help='quién inventa las tareas y las resuelve; "openrouter:<id>" va por OpenRouter')
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--benchmark", default=os.path.join(ROOT, "data", "benchmark.jsonl"))
    return p.parse_args()


def main():
    a = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tasks_path, tried_path = a.out + ".tareas.jsonl", a.out + ".probados"
    tasks = _read(tasks_path)
    done = {row["source"] for row in _read(a.out)}
    tried = set()
    if os.path.exists(tried_path):
        with open(tried_path, encoding="utf-8") as f:
            tried = set(f.read().split())
    bench = [row["question"] for row in _read(a.benchmark)]
    count, lock, stats = _tokenizer(), threading.Lock(), {}
    model_fn = _model_fn(a.model)

    def add(key, k=1):
        stats[key] = stats.get(key, 0) + k

    def one(item):
        if len(done) >= a.n:
            return
        row, why = make_row(item, model_fn, count, random.Random(f"{a.seed}-{item['id']}"))
        with lock:
            add(why)
            tried.add(item["id"])
            _append(tried_path, item["id"])
            if row and len(done) < a.n:
                done.add(item["id"])
                _append(a.out, json.dumps(row, ensure_ascii=False))
            print(f"{len(done)}/{a.n} · {item['id']} {why} · {stats}", flush=True)

    def safe(fn, *args):
        """Una tarea o una llamada que falla no detiene la generación."""
        try:
            return fn(*args)
        except Exception as e:
            with lock:
                add("error")
            print("error:", type(e).__name__, str(e)[:200], flush=True)
            return None

    empty, calls = 0, 0
    with cf.ThreadPoolExecutor(a.workers) as pool:
        while len(done) < a.n and empty < 5:
            todo = [t for t in tasks if t["id"] not in done and t["id"] not in tried]
            if not todo:
                known = {t["id"] for t in tasks}
                rngs = [random.Random(f"{a.seed}-{len(tasks)}-{calls + k}") for k in range(a.workers)]
                calls += a.workers
                futures = [pool.submit(safe, new_tasks, a.model, r, bench, known) for r in rngs]
                for fut in futures:
                    for t in fut.result() or []:
                        if t["id"] not in known:
                            known.add(t["id"])
                            tasks.append(t)
                            todo.append(t)
                            _append(tasks_path, json.dumps(t, ensure_ascii=False))
                empty = 0 if todo else empty + 1
                print(f"{len(todo)} tareas nuevas válidas", flush=True)
            list(pool.map(lambda t: safe(one, t), todo))
            # un error no marca la tarea como probada: se reintenta al reanudar, no en esta corrida
            tried.update(t["id"] for t in todo)
    print(f"terminado: {len(done)}/{a.n} · {stats}")


if __name__ == "__main__":
    main()
