# Deliberación modulada: plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** La voz de Alphard (Qwen3.5-4B heretic + LoRA) razona en español dentro de `<think>`, con
el presupuesto que decide el Mind, y propone comandos de terminal como llamadas a herramienta.

**Architecture:**
- El Mind de C++ no se toca.
- En `voice/`:
  - un detector de tareas y una compuerta (funciones puras) agregan la línea `deliberación` al
    `<pensamiento>`;
  - generadores con NIM producen datos técnicos verificados (sympy, tests, podman) y charla con
    chilenismos;
  - el render de entrenamiento conserva el razonamiento.
- Una LoRA se entrena en Colab. Un puente (`charla.py`) aplica el presupuesto por tramo y pide
  confirmación para cada comando.

**Tech Stack:**
- Python 3.12+, pytest, transformers 5.27.1 (plantilla de Qwen3.5), sympy;
- podman (sandbox de comandos), NVIDIA NIM (Nemotron 3.5 Super y Lightning);
- llama-server (llama.cpp 859587a), Colab T4.

**Spec:** `docs/superpowers/specs/2026-12-26-deliberacion-modulada-design.md`

## Global Constraints

- No se modifica nada en `src/` (núcleo del Mind, Proposición 4.1).
- Razonamiento y respuesta en español. C++ para estructuras de datos y competitiva, Python para IA,
  ML y scripts.
- Presupuestos permitidos: 256, 512, 1024, 2048, 3072. Trazas de más de 3000 tokens se descartan.
  Ejemplos de máximo 4096 tokens.
- Compuerta:
  - técnica: `clip(round(2048 · (0,5 + ACh) · (1 − 0,5·cansado)), 256, 3072)`;
  - charla: delibera solo si NA ≥ 0,5 o sorpresa ≥ 0,5, con presupuesto 256.
- Una sola herramienta: `run_command` con parámetros `command` (string) y `why` (string).
- Ningún comando se ejecuta fuera del sandbox sin que la persona escriba `s`. No existe flag que lo
  desactive en `charla.py`.
- Sandbox: `podman run --rm --network none`, sin montar el home, con tiempo límite.
- `NVIDIA_API_KEY` nunca se imprime ni se escribe en archivos.
- Uso personal: se pueden usar como fuentes nl2bash, AgentTrove (sin maestros propietarios) y
  codeforces-cots.
- Comentarios y textos en español, estilo del repo. Commits en inglés, `area: resumen`, con
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Nunca commitear `docs/preprint/` ni
  `src/.claude/`.
- Datos generados grandes no van al repo. Van a `data/gen/` (en `.gitignore`) y a Drive.

## Review Focus

1. **Corte de presupuesto a mitad de razonamiento.** Si el modelo no cierra `</think>` a tiempo, el
   puente debe cerrar y responder, sin cortar la respuesta. Prueba en Task 8:
   `test_budget_cut_closes_think`.
2. **Llamada a herramienta malformada** (JSON roto, herramienta desconocida). El puente no ejecuta
   nada y le dice al modelo que la llamada no es válida. Prueba en Task 8:
   `test_bad_tool_call_not_executed`.
3. **Trazas que mezclan inglés.** El filtro de idioma las descarta aunque la respuesta final esté en
   español. Prueba en Task 4: `test_rejects_english_reasoning`.
4. **El detector ante mensajes mixtos** ("me siento mal porque no compila mi código"): técnico gana
   si hay código o un comando. Prueba en Task 1, dentro del conjunto etiquetado.
5. **Colab corta a mitad del entrenamiento.** La reanudación ya existe y está probada. En Task 9 se
   comprueba en la T4 con un corte forzado (`--max-hours`).

---

### Task 1: Detector de tareas, compuerta y línea de deliberación

**Files:**
- Create: `voice/deliberacion.py`
- Modify: `voice/pensamiento.py` (`block`)
- Create: `data/tareas_etiquetadas.jsonl` (100 mensajes `{"text", "task"}`, unos 25 por clase,
  incluidos mensajes mixtos)
- Test: `voice/tests/test_deliberacion.py`, `voice/tests/test_pensamiento.py`

**Interfaces:**
- Produces:
  - `TASKS = ("codigo", "cli", "matematica", "charla")`
  - `BUDGETS = (256, 512, 1024, 2048, 3072)`
  - `detect_task(text: str) -> str`
  - `@dataclass(frozen=True) class Gate: think: bool; budget: int`
  - `gate(thought: dict | None, task: str) -> Gate`. `thought` es el dict de `src/think`, que usa
    `state`, `neuro["acetylcholine"]`, `neuro["noradrenaline"]` y `surprise`. Si `thought` es
    `None`, cuenta como sereno con ACh 0,5 y NA 0,3.
  - `budget_bucket(n_tokens: int) -> int`: el menor de `BUDGETS` que sea ≥ n. Lanza `ValueError` si
    n > 3072.
  - `block(thought, mood=None, gate=None, technical=False)`: con `gate`, agrega la última línea
    `deliberación: sí · 1024 tokens` o `deliberación: no`. Con `technical=True`, omite la línea de
    asociaciones.

- [ ] **Step 1: Tests.**
  - `test_gate_technical_budget`:
    - ACh 0,5, sereno → `Gate(True, 2048)`;
    - ACh 1,0 → `Gate(True, 3072)`;
    - ACh 0,0, cansado → `Gate(True, 512)`;
    - ACh 0,0 → `Gate(True, 1024)`.
  - `test_gate_chat`:
    - NA 0,3, sorpresa 0,1 → `Gate(False, 0)`;
    - NA 0,6 → `Gate(True, 256)`;
    - sorpresa 0,5 → `Gate(True, 256)`.
  - `test_budget_bucket`: 1 → 256; 256 → 256; 257 → 512; 3072 → 3072; 3073 → `ValueError`.
  - `test_block_deliberation_line`: la última línea antes de `</pensamiento>` es exactamente
    `deliberación: sí · 1024 tokens`.
  - `test_block_technical_omits_associations`.
  - `test_block_unchanged_without_gate`: sin `gate`, la salida es idéntica a la de hoy.
  - `test_detector_accuracy`: al menos el 90 % sobre `data/tareas_etiquetadas.jsonl`.
- [ ] **Step 2:** `cd voice && python -m pytest tests -q` → FAIL (no existe `deliberacion`).
- [ ] **Step 3:** Implementar. El detector usa reglas: bloques de código, palabras clave de comandos
  y de matemáticas, símbolos ∫∂∇ y expresiones `$…$`. Si hay señal técnica y emocional a la vez,
  gana la técnica.
- [ ] **Step 4:** Los tests pasan.
- [ ] **Step 5: Commit.** `voice: task detector and Mind gate for deliberation`.

### Task 2: Render con razonamiento y herramientas

**Files:**
- Modify: `voice/qwen35/data.py` (`chat`, `render`, `answer_spans`, `encode`)
- Test: `voice/tests/test_render.py` (usa el tokenizer en caché `coder3101/Qwen3.5-4B-heretic`, sin
  red: `HF_HUB_OFFLINE=1`)

**Interfaces:**
- Consumes: `block(..., gate=, technical=)` de Task 1.
- Produces: el formato de fila que escriben las Tasks 4 a 6.

  ```
  {"source", "category", "task", "thought": dict|str, "gate": {"think": bool, "budget": int},
   "tools": [schema run_command] (opcional),
   "messages": [{"role": "user"|"assistant"|"tool", "content",
                 "reasoning": str (opcional, solo assistant),
                 "tool_calls": [{"name": "run_command", "arguments": {"command", "why"}}] (opcional)}]}
  ```

  - `chat(row)` pasa `gate` y `technical` a `block`, con `technical` igual a
    `task in ("codigo", "cli", "matematica")`.
  - `TOOLS = [schema de run_command]` va en `voice/deliberacion.py`.

- [ ] **Step 1: Tests.** Cada uno compara el texto contra `tok.apply_chat_template` con los mismos
  mensajes, usando `reasoning_content` y `tool_calls` en el formato de la plantilla oficial.
  - `test_render_with_reasoning`: el último assistant queda
    `<think>\n{reasoning}\n</think>\n\n{content}`.
  - `test_render_no_reasoning_keeps_empty_think`: el resultado es idéntico al render de hoy.
  - `test_render_tool_session`: user → assistant con razonamiento y `tool_call` → tool → assistant
    final. Los `<think>` de los turnos anteriores al último user se borran, como en la plantilla.
  - `test_mask_covers_reasoning_and_answer`: los tokens de la máscara, decodificados, son
    exactamente el razonamiento, la respuesta y su `<|im_end|>`. No entran las salidas `tool`.
- [ ] **Step 2:** FAIL.
- [ ] **Step 3:** Implementar.
  - `render(tok, msgs, tools=None)`: `enable_thinking=True` si algún assistant trae `reasoning`.
  - `answer_spans` ubica cada assistant desde `<|im_start|>assistant\n` hasta su `<|im_end|>`.
  - `nbytes` incluye el razonamiento.
- [ ] **Step 4:** Los tests pasan. También pasa el entrenamiento `--tiny` en CPU (`python
  lora_qwen35.py entrenar --tiny ...`), como antes.
- [ ] **Step 5: Commit.** `voice: render reasoning and tool calls for training`.

### Task 3: Base de chilenismos y personalidad refinada

**Files:**
- Create: `voice/chilenismos.py`
- Create: `data/chilenismos.jsonl`
- Modify: `data/personalidad.md`, `.gitignore` (`/data/gen/`)
- Test: `voice/tests/test_chilenismos.py`

**Interfaces:**
- Produces:
  - `merge(paths: list[str]) -> list[dict]`: normaliza la expresión (minúsculas, sin signos ni
    tildes de borde), quita duplicados y valida las claves `expresion`, `significado`, `registro`,
    `ejemplo`, `frecuencia` y `tema`.
  - `agree(entry: dict, ask) -> bool`: le pregunta a Nemotron Lightning qué significa la expresión
    sin mostrarle el significado. Un segundo prompt juzga si las dos definiciones coinciden. `ask` se
    inyecta para poder probarlo.
  - CLI: `python chilenismos.py --in DIR... --out ../data/chilenismos.jsonl`.

- [ ] **Step 1: Tests.**
  - `test_merge_dedupes_and_validates`: dos archivos con `"Cachai"` y `"¿cachai?"` dan una sola
    entrada. Una línea sin `registro` se descarta.
  - `test_agree_uses_injected_judge`.
- [ ] **Step 2:** FAIL.
- [ ] **Step 3:** Implementar y correr sobre las 7 carpetas de opencode (en
  `$CLAUDE_JOB_DIR/tmp/chilenismos/*/chilenismos.jsonl`).
- [ ] **Step 4:** Mostrarle a Franco 40 entradas al azar. Eliminar lo que marque y reportar cuántas
  quedaron.
- [ ] **Step 5:** Reescribir `data/personalidad.md`:
  - en primera persona;
  - sin listas de habilidades que se filtren;
  - el tono chileno moderado;
  - la regla "en lo técnico el ánimo solo cambia el tono";
  - el estilo de respuesta (solución más explicación breve).

  Franco aprueba el texto.
- [ ] **Step 6: Commit.** `data: Chilean expressions and refined personality`.

### Task 4: Generador técnico verificado (matemática, IA y ML, código)

**Files:**
- Create: `voice/nim.py`: el cliente de NIM sacado de `gen_dialogos.py`, más
  `chat(model, messages, max_tokens, temperature, thinking: bool) -> (reasoning: str, content: str)`
  con reintentos y límite de concurrencia. `gen_dialogos.py` pasa a importarlo.
- Create: `voice/verificar.py`
- Create: `voice/fuentes.py`
- Create: `voice/gen_tecnico.py`
- Test: `voice/tests/test_verificar.py`, `voice/tests/test_gen_tecnico.py`

**Interfaces:**
- Consumes: `gate`, `budget_bucket` y `block` (Task 1); el formato de fila (Task 2).
- Produces:
  - `math_equal(pred: str, gold: str) -> bool`: extrae `\boxed{}` o la última expresión y compara con
    sympy (`simplify(a - b) == 0`). Si no se puede parsear, compara texto normalizado.
  - `run_tests(code: str, lang: str, tests: list[dict], timeout_s=5) -> bool`: `lang` es `"cpp"`
    (`g++ -std=c++17 -O2`) o `"python"`. Cada test es `{"input", "output"}` por stdin y stdout, con
    comparación de tokens. Corre en un directorio temporal nuevo.
  - `is_spanish(text: str) -> bool`: proporción de palabras funcionales del español frente al
    inglés (≥ 0,8 entre las que aparecen).
  - `ngram_overlap(a: str, b: str, n=8) -> float`.
  - `fuentes.problems(area: str, n: int, seed: int) -> Iterator[dict]`, con
    `{"id", "area", "problem", "answer" | "tests", "lang"}`. Áreas: `calculo_multivariable`,
    `algebra_lineal`, `ia_ml`, `estructuras_datos`, `competitiva`.
    - Las matemáticas salen de NuminaMath-1.5 y OpenR1-Math-220k filtrados por palabras clave del
      tema.
    - El código sale de OpenCodeReasoning-2 (pass_rate ≥ 0,9) y de codeforces-cots, por tema.
    - `ia_ml` se genera con Nemotron: problemas con respuesta numérica calculable en Python.
    - Además, problemas estilo ramo de la UTFSM generados con su respuesta, y verificados por una
      segunda resolución independiente.
  - `gen_tecnico.py --area A --n N --out data/gen/tecnico_A.jsonl`: reanudable y concurrente. Por
    problema:
    1. Nemotron Super resuelve con razonamiento, en español.
    2. Se verifica.
    3. Se filtra por idioma y por largo (≤ 3000 tokens del tokenizer de Qwen).
    4. Se descarta si se parece al benchmark (`ngram_overlap` ≥ 0,3 contra `data/benchmark.jsonl`).
    5. Se asigna `gate = Gate(True, budget_bucket(len))`.
    6. Se arma un `<pensamiento>` con ánimo al azar.
    7. El 15 % de los problemas se escribe con `Gate(False, 0)`, sin razonamiento.

    Al final imprime las tasas de aceptación.

- [ ] **Step 1: Tests.**
  - `test_math_equal`: `\boxed{\frac{1}{2}}` vs `0.5` → True; `2\pi` vs `6.2832` → False (no hay
    aproximaciones).
  - `test_run_tests_cpp_and_python`: una suma pasa; un bucle infinito da False por tiempo.
  - `test_rejects_english_reasoning`.
  - `test_row_format_and_gate` (NIM falso): la fila tiene `gate.budget` en `BUDGETS` y el
    `<pensamiento>` termina con la línea de deliberación.
  - `test_overlap_filter`.
- [ ] **Step 2:** FAIL. **Step 3:** Implementar. **Step 4:** Los tests pasan.
- [ ] **Step 5:** Prueba real: `--n 20` por área. Revisar 3 filas a mano y reportarle a Franco las
  tasas.
- [ ] **Step 6: Commit.** `voice: verified Spanish reasoning data for math and code`.
- [ ] **Step 7:** Lanzar la generación completa en segundo plano:
  - 900 de cálculo multivariable y 900 de álgebra lineal;
  - 1000 de IA y ML;
  - 1200 de estructuras de datos;
  - 1200 de competitiva.

  Informar el avance a Franco.

### Task 5: Sesiones de terminal en sandbox

**Files:**
- Create: `voice/sandbox.py`
- Create: `voice/gen_cli.py`
- Create: `voice/sandbox/Containerfile`: Fedora mínima con coreutils, git, procps, iproute,
  findutils, sed, gawk, jq, systemd-tools sin servicio, tar y una carpeta de proyecto de prueba.
- Test: `voice/tests/test_sandbox.py` (se salta si no hay podman)

**Interfaces:**
- Produces:
  - `class Sandbox` (context manager): crea el contenedor con `--network none`, sin volúmenes del
    host. Métodos `run(cmd: str, timeout_s=10) -> dict(stdout, stderr, code)` (salida recortada a
    4000 caracteres) y `check(script: str) -> bool`.
  - Formato de tarea: `{"id", "task", "setup": str, "check": str}`. Las tareas salen de prompts de
    nl2bash y AgentTrove (sin maestros propietarios) y de tareas avanzadas generadas por Nemotron:
    procesos, redes locales, git, permisos, pipes, sed, awk, find y xargs, logs y scripts.
  - `gen_cli.py --n 1300 --out data/gen/cli.jsonl`. Bucle de agente de hasta 8 vueltas:
    1. Nemotron Super razona en español y responde con un `tool_call` `run_command`.
    2. El sandbox ejecuta y la salida vuelve como mensaje `tool`.
    3. Al final, una respuesta en español.

    La sesión se guarda solo si `check` da True y cada razonamiento pasa los filtros de idioma y de
    largo. Cada vuelta lleva su propio `budget_bucket`.
- [ ] **Step 1: Tests.**
  - `test_sandbox_has_no_network`: `getent hosts example.com` falla.
  - `test_sandbox_no_home_mount`: `/home/franco` no existe.
  - `test_session_row_format`: con un NIM falso, la fila tiene mensajes `tool` y `tool_calls` que
    renderizan con el render de Task 2.
- [ ] **Step 2–4:** FAIL → implementar → los tests pasan. Se construye la imagen con `podman build`.
- [ ] **Step 5:** Prueba con `--n 10`, reportar la tasa de aceptación. **Step 6: Commit.**
  `voice: CLI tool-call sessions verified in podman`. **Step 7:** Generación completa en segundo
  plano.

### Task 6: Charla con chilenismos y razonamiento corto

**Files:**
- Modify: `voice/gen_dialogos.py`
- Test: `voice/tests/test_gen_dialogos.py`

**Interfaces:**
- Consumes: `voice/nim.py` (Task 4), `data/chilenismos.jsonl` y la personalidad (Task 3), y `gate` y
  `block` (Task 1).
- Produce filas con `task="charla"`.
  - El 20 % se genera con alerta o sorpresa alta (NA ≥ 0,5 o sorpresa ≥ 0,5). Esas filas llevan
    `Gate(True, 256)` y razonamiento ≤ 256 tokens, en español, sobre cómo responder.
  - El resto lleva `Gate(False, 0)`.
  - Cada prompt del escritor incluye 8 chilenismos al azar con su significado, como sugerencia (no
    obligación).
  - Las categorías técnicas se quitan de `CATEGORIES`, porque las cubren las Tasks 4 y 5.
- [ ] **Step 1:** Tests con un NIM falso:
  - `test_twenty_percent_deliberate` (±5 % en 200 filas);
  - `test_prompt_includes_chilenismos`.
- [ ] **Step 2–4:** FAIL → implementar → los tests pasan.
- [ ] **Step 5: Commit.** `voice: chat dialogues with Chilean expressions and short reasoning`.
- [ ] **Step 6:** Generar 2000 en segundo plano.

### Task 7: Benchmark propio de 20 preguntas

**Files:**
- Create: `data/benchmark.jsonl`, con el reparto 3 / 3 / 3 / 3 / 4 / 4:
  - 3 de cálculo multivariable;
  - 3 de álgebra lineal;
  - 3 de IA y ML;
  - 3 de estructuras de datos;
  - 4 de competitiva;
  - 4 de CLI.

  Cada pregunta lleva `{"id", "area", "question", "answer" | "tests" | ("setup", "check")}`.
- Create: `voice/benchmark.py`
- Test: `voice/tests/test_benchmark.py`

**Interfaces:**
- Consumes: `verificar.math_equal` y `run_tests`, `Sandbox`, `deliberacion.gate`, y el cliente de
  llama-server de Task 8 (`Voice.ask`).
- Produces:
  - `python benchmark.py --server http://127.0.0.1:8089 --cond base-off|base-on|nunca|siempre|mind
    --estados sereno,alerta,cansado --out docs/benchmark/<fecha>-<cond>.md`.
  - La tabla trae, por estado y en promedio: aciertos de 20, razonamiento en español, tokens de
    razonamiento, segundos, comandos como `tool_call` y ejecuciones sin confirmación.
  - En las preguntas de CLI, el modo evaluación confirma solo dentro del `Sandbox`. Ese modo es
    interno de `benchmark.py`, no de `charla.py`.
  - Estados del Mind fijos: dicts de `thought` de ejemplo para sereno, alerta y cansado, guardados en
    `data/benchmark_estados.json`.
- [ ] **Step 1:** Escribir las 20 preguntas. Franco las revisa **antes** de lanzar la generación
  completa de las Tasks 4 a 6 (por la descontaminación).
- [ ] **Step 2:** Tests:
  - `test_scoring_math_code_cli` con respuestas falsas;
  - `test_cli_eval_mode_only_in_sandbox`.
- [ ] **Step 3–4:** Implementar, y los tests pasan. **Step 5: Commit.**
  `voice: own 20-question benchmark`.
- [ ] **Step 6:** Correr `base-off` y `base-on` con el GGUF actual en la RX 480, como línea base.

### Task 8: Puente de conversación con presupuesto y confirmación

**Files:**
- Create: `voice/charla.py`
- Test: `voice/tests/test_charla.py` (llama-server falso)

**Interfaces:**
- Consumes: `think` y `block` (`pensamiento.py`), `detect_task` y `gate` (Task 1), `TOOLS` (Task 2).
- Produces:
  - `class Voice(server: str)`, con
    `ask(messages, tools, gate) -> dict(reasoning, content, tool_calls, reasoning_tokens)`. Hace
    streaming por `/v1/chat/completions` con `enable_thinking=gate.think`.
  - Si el razonamiento llega a `gate.budget` tokens sin `</think>`, corta y vuelve a pedir por
    `/completion` con el prompt renderizado y el razonamiento cerrado (`…\n</think>\n\n`), para que
    responda.
  - CLI: `python charla.py [--deliberar siempre|nunca|mind] [--server URL]`.
  - Una `tool_call` se muestra con `why` y `command`, y pregunta `¿Ejecutar? [s/N]`. Solo con `s`
    corre en la shell del usuario y devuelve la salida (máximo 4000 caracteres). Con cualquier otra
    cosa, devuelve `"El usuario no ejecutó el comando."`.
- [ ] **Step 1:** Tests:
  - `test_budget_cut_closes_think`;
  - `test_bad_tool_call_not_executed`;
  - `test_no_execution_without_s` (las entradas `""`, `"n"`, `"si"` y `"S "` no ejecutan; solo `"s"`
    ejecuta);
  - `test_deliberar_flags`.
- [ ] **Step 2–4:** FAIL → implementar → los tests pasan.
- [ ] **Step 5:** Prueba manual contra el llama-server del puerto 8089 con 3 mensajes (charla,
  matemática y un comando). **Step 6: Commit.**
  `voice: chat bridge with per-turn budget and command confirmation`.

### Task 9: Entrenamiento en la T4 y evaluación

**Files:**
- Modify: `voice/build_colab_qwen35.py` → regenerar `voice/colab_qwen35_lora.ipynb`:
  - pesos de la mezcla del spec;
  - `--max-len 4096`;
  - `<pensamiento>` de muestra técnico y de charla.
- Modify: `voice/README.md`, `docs/diseno/2026-12-26-alphard-piensa-qwen-habla.md` (estado)

- [ ] **Step 1:** Prueba corta en la T4 por el puente MCP: 40 pasos, `--max-len 4096`, con datos de
  las pruebas de las Tasks 4 a 6. Registrar la memoria máxima, los segundos por paso y la
  exportación de la LoRA. Comprobar la reanudación con `--max-hours` mínimo.
- [ ] **Step 2:** Si falta memoria, bajar `--batch` o subir `--accum` (memoria < 15 GB). Ajustar el
  estimado de horas por época.
- [ ] **Step 3:** Subir los datos completos a Drive (`MyDrive/alphard-qwen/gen/`) y entrenar 1 época
  en sesiones de 3,5 h con reanudación. Informar a Franco al final de cada sesión: pasos, val y
  muestras.
- [ ] **Step 4:** Exportar (camino 1 y Q4_K_M). Bajar y comprobar en la RX 480 que corre con ctx
  8192.
- [ ] **Step 5:** Benchmark: `nunca`, `siempre` y `mind` contra las líneas base, más la sección 10
  del preprint. Comparar con los criterios de éxito del spec. Si no se cumplen, ajustar la mezcla o
  las constantes, documentarlo y repetir.
- [ ] **Step 6: Commit.** `voice: train modulated deliberation LoRA and report benchmark`.
