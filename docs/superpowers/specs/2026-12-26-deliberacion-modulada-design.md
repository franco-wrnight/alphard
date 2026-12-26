# Deliberación modulada: Alphard razona en español cuando el Mind lo pide

Fecha: 2026-12-26. Estado: aprobado por Franco el 2026-12-26.

## Intención

Alphard es el asistente diario de Franco, en la terminal y en la universidad (UTFSM), y es el sistema
del preprint. Hoy la voz (Qwen3.5-4B heretic) se entrena con el razonamiento nativo apagado: cada
respuesta lleva un `<think>` vacío (`voice/qwen35/data.py`, `render` con `enable_thinking=False`, y
`voice/gen_dialogos.py` pide a NIM `enable_thinking: false`). Eso le enseñaría a la voz a no pensar,
justo en las tareas donde más falta hace.

La capacidad nueva se llama **deliberación modulada**. La voz razona en español dentro de `<think>`
antes de responder, y el Mind decide si razona y cuánto, según su estado. Para el preprint, la tesis
es que un núcleo neuromodulador pequeño puede gobernar el cómputo de razonamiento de un modelo de
lenguaje sin tocar sus pesos en tiempo de inferencia.

Áreas: cálculo multivariable, álgebra lineal, IA y machine learning, estructuras de datos,
programación competitiva y CLI avanzado de Linux. El CLI importa porque a futuro Alphard tendrá un
harness de agente.

## Metas

1. **Razonamiento en español.** El `<think>` y la respuesta van en español en las seis áreas.
2. **Compuerta del Mind.** Las preguntas técnicas siempre deliberan. El presupuesto de tokens crece
   con la acetilcolina (atención) y baja con el cansancio (melatonina). La charla delibera solo con
   alerta alta (NA) o sorpresa, y con poco presupuesto. El `<pensamiento>` agrega una línea, por
   ejemplo `deliberación: sí · 1024 tokens`.
3. **Respuesta final.** Trae la solución o el código más una explicación breve de los pasos clave. El
   razonamiento largo queda en `<think>`.
4. **Lenguajes.** C++ para estructuras de datos y competitiva, Python para IA, ML y scripts.
5. **Ánimo solo en el tono.** En lo técnico el ánimo cambia el tono (una frase, la extensión), nunca
   el razonamiento ni la solución. No aparecen asociaciones del Mind en respuestas técnicas.
6. **Comandos propuestos, nunca ejecutados.** Los comandos de terminal salen como llamadas a
   herramienta en el formato nativo de Qwen (`<tool_call>` con JSON). El puente los muestra y pide
   confirmación explícita (`s/N`). Solo con `s` los ejecuta y devuelve la salida al modelo, que sigue
   razonando.
7. **Personalidad chilena.** Una base de chilenismos y expresiones, generada y verificada, alimenta
   `data/personalidad.md` y los diálogos sintéticos.
8. **Un benchmark propio de 20 preguntas** con respuestas verificables decide si el modelo sirve.

## Lo que no se hace

- No se toca el núcleo del Mind (`src/`): ni la dinámica, ni la matriz M, ni la Proposición 4.1. El
  detector de tareas y la compuerta viven en el puente de Python (`voice/`).
- No se deja que el modelo decida solo cuándo pensar (la opción C de la lluvia de ideas). Queda para
  después.
- No se entrena un agente autónomo: la voz propone, y la persona confirma cada comando.
- No se cambia de modelo base: se confirmó Qwen3.5-4B heretic tras comparar alternativas.

## Sería un fracaso si

- La LoRA razona peor que Qwen base con el razonamiento encendido.
- El `<think>` sale en inglés o mezcla idiomas.
- Un comando se ejecuta sin confirmación, aunque sea una vez.
- El ánimo o las asociaciones del Mind cambian una solución técnica.
- El modelo no cabe o no corre en la RX 480 de 4 GB.

## Restricciones

- **Entrenamiento:** Colab gratis con T4 (16 GB, fp16, sin bf16), sesiones de unas 3,5 h. Se retoma
  solo desde el último guardado en Drive (`MyDrive/alphard-qwen`). LoRA en 16 bits; QLoRA solo si
  falta memoria.
- **Inferencia:** llama.cpp Vulkan en la RX 480 de 4 GB, IQ4_NL de FadedRedStar, ctx 4096 a 8192,
  unos 45 tok/s. Razonamiento de 1000 tokens: unos 20 s.
- **Largo:** ejemplos de máximo 4096 tokens. Las trazas de más de unos 3000 tokens se descartan.
- **Generación:** NVIDIA NIM gratis (Nemotron 3.5 Super y Lightning), con límite por minuto. La
  clave está en `NVIDIA_API_KEY` y nunca se imprime.
- **Licencias:** solo datasets permisivos (Apache-2.0, MIT, CC-BY). Las salidas de Nemotron se usan
  según la licencia de NVIDIA; el builder la confirma antes de publicar los datos.
- **Código:** mínimo y modular, al estilo del repo. Comentarios y textos en español, commits en
  inglés.

## Caminos considerados

- **A. Una sola LoRA con todo (elegido).** Un entrenamiento mezcla los diálogos de personalidad, los
  problemas técnicos con razonamiento y las sesiones de terminal con llamadas a herramienta. Es un
  solo archivo y un solo modelo que evaluar. La meta 5 (tono suave en lo técnico) exige ver tono y
  contenido técnico juntos. Riesgo: que unos datos le resten a otros. Se controla con la proporción y
  se mide en el benchmark.
- **B. Dos LoRAs (charla y técnica) que el detector intercambia.** Sale más limpio y la técnica no
  espera a la personalidad. Pero son dos entrenamientos, y el cambio de LoRA por pregunta en
  llama-server no está verificado. Además, el tono técnico queda débil.
- **C. Primero la técnica y después la personalidad encima.** El segundo entrenamiento tiende a
  borrar parte del primero. Se descartó por riesgo.

## Diseño

### 1. Detector de tareas y compuerta (puente de Python)

- **El detector** clasifica cada mensaje en `codigo`, `cli`, `matematica` o `charla`. Es local,
  barato y no usa la GPU (reglas, palabras clave, un clasificador chico: lo elige el builder). Debe
  acertar al menos el 90 % en un conjunto de 100 mensajes etiquetados, que el builder escribe y
  Franco revisa.
- **La compuerta** es una función pura `(estado del Mind, tarea) → (delibera, presupuesto)`:
  - **Técnica:** siempre delibera. Presupuesto
    `clip(round(2048 · (0,5 + ACh) · (1 − 0,5·cansado)), 256, 3072)`, donde `cansado` vale 1 si el
    estado es `cansado`.
  - **Charla:** delibera solo si NA ≥ 0,5 o la sorpresa s ≥ 0,5, con presupuesto 256.
  - Las constantes son la propuesta inicial; el builder puede ajustarlas con el benchmark y las
    documenta.
- **El `<pensamiento>`** (`voice/pensamiento.py`, `block`) agrega la línea de deliberación. En lo
  técnico omite las asociaciones del Mind (meta 5) y conserva ánimo y niveles.
- **El presupuesto se aplica en cada pregunta**, porque `--reasoning-budget` de llama-server vale
  para todo el servidor. El puente corta el razonamiento al llegar al presupuesto, cierra `</think>`
  y deja que el modelo responda. El mecanismo concreto (streaming con corte y continuación por
  `/completion`) lo elige el builder.
- **Las tres líneas base del preprint** son flags del puente: `--deliberar siempre|nunca|mind`.

### 2. Datos

Todo ejemplo técnico se genera y se verifica así:

1. **Problema.** Sale de un dataset abierto filtrado al área, o se genera al estilo de un ramo de la
   UTFSM.
2. **Traza.** Nemotron 3.5 Super, por NIM con el razonamiento encendido, resuelve en español. Se le
   pide razonar y responder en español con el estilo de la meta 3.
3. **Verificación** según el área:
   - **Matemática:** la respuesta final coincide con la del dataset, o se comprueba con sympy.
   - **Código:** pasa los tests del problema, compilado o ejecutado localmente con tiempo límite.
   - **CLI:** la sesión se ejecuta de verdad en un contenedor podman desechable, sin red y sin montar
     el home. Un script verificador por tarea comprueba el estado final.
   - **IA y ML:** las respuestas numéricas se comprueban ejecutando Python. Las conceptuales las
     aprueban dos modelos jueces distintos.
4. **Filtros:** la traza está en español (detector de idioma), no pasa de unos 3000 tokens y no
   rechaza la tarea.

**Mezcla propuesta** (unos 12.000 ejemplos; el builder ajusta y documenta):

| Parte | Ejemplos | Fuente |
|---|---:|---|
| Cálculo multivariable y álgebra lineal | 1800 | NuminaMath-1.5 y OpenR1-Math-220k filtrados por tema, más problemas estilo ramo generados |
| IA y machine learning | 1000 | generados (cálculo de gradientes, probabilidades, métricas, conceptos) |
| Estructuras de datos (C++ y Python) | 1200 | nvidia/OpenCodeReasoning-2 con tests, filtrados por tema |
| Programación competitiva (C++) | 1200 | open-r1/codeforces-cots y OpenCodeReasoning-2, con tests |
| CLI avanzado (sesiones con herramienta) | 1300 | tareas de nl2bash y AgentTrove, más tareas avanzadas generadas (procesos, redes, git, systemd, permisos, pipes, sed y awk) |
| Charla con personalidad y chilenismos | 2000 | `gen_dialogos.py` con la personalidad refinada y la base de chilenismos |
| Instrucciones generales en español | ~4000 | `MyDrive/alphard-qwen/sft/train.jsonl` (ya preparado) con peso 0,15 |
| Ejemplos de Franco | los que haya | `data/ejemplos_alphard.jsonl` con peso 5 |

- **Deliberación en los datos:** un 15 % de los ejemplos técnicos se renderiza sin deliberación
  (`deliberación: no`, `<think>` vacío), para que la voz obedezca a la compuerta en ambos sentidos.
- **Variedad del Mind:** los ejemplos técnicos llevan un `<pensamiento>` con ánimo y niveles
  variados, para que la voz aprenda que el ánimo no cambia la solución.
- **Formato de herramienta:** una sola herramienta, `run_command`, con parámetros `command` y `why`.
  Las salidas vuelven como mensajes `tool`, con la plantilla nativa de Qwen3.5. Las sesiones de CLI
  incluyen comandos que fallan y la recuperación. En el puente, cualquier comando necesita
  confirmación (meta 6).
- **Descontaminación:** ningún problema de entrenamiento se parece al benchmark (n-gramas o
  embeddings; lo elige el builder).

**Base de chilenismos.** Varios agentes en paralelo por NIM, cada uno con un tema: saludos y trato,
emociones, trabajo y estudio, comida, carrete, garabatos suaves y tecnología. Cada entrada lleva
expresión, significado, registro (formal, coloquial o vulgar), ejemplo de uso y frecuencia estimada.

- Una entrada se queda si dos modelos distintos coinciden en el significado.
- Franco revisa una muestra; lo que marque como raro o falso se elimina.
- Se guarda en `data/chilenismos.jsonl`.
- Con esa base, el builder refina `data/personalidad.md`: primera persona y sin habilidades que se
  filtren a las respuestas, dos defectos vistos en la prueba en vivo. Franco aprueba la personalidad
  antes de generar los 2000 diálogos.

**Render.** `voice/qwen35/data.py` renderiza los ejemplos con su razonamiento dentro de `<think>`
(`enable_thinking` según el ejemplo) y la loss cuenta también en el razonamiento. Los ejemplos sin
deliberación siguen con el `<think>` vacío. Hacen falta pruebas que comparen el render con la
plantilla oficial de Qwen3.5 en los tres casos: con razonamiento, sin razonamiento y con llamadas a
herramienta.

### 3. Entrenamiento

- **Antes de todo, una prueba corta en la T4:** 40 pasos con validación y guardado, y exportación de
  la LoRA a GGUF. Mide memoria, segundos por paso y que la exportación funcione.
- **Entrenamiento grande:** una LoRA de rango 16 (el builder puede subir a 32 si el benchmark lo
  pide), `--max-len 4096` y 1 a 2 épocas, repartidas en varias sesiones de Colab con reanudación.
- **Muestras de validación** con `<pensamiento>` técnicos y de charla, para ver la compuerta en
  `samples.md`.
- **Exportación:** la LoRA a GGUF (camino 1) y el modelo fusionado Q4_K_M o IQ4_NL (camino 2). Se
  comprueba que corre en la RX 480.

### 4. Benchmark propio (20 preguntas)

- **Las preguntas:** 20, cada una con respuesta o verificador automático, repartidas así:
  - 3 de cálculo multivariable;
  - 3 de álgebra lineal;
  - 3 de IA y ML;
  - 3 de estructuras de datos;
  - 4 de programación competitiva;
  - 4 de CLI avanzado.

  Las escribe el builder al estilo de un ramo o de una tarea real, y Franco las revisa antes de usar
  cualquier dato. Se guardan en `data/benchmark.jsonl` y nunca entran al entrenamiento.
- **Condiciones:**
  - Qwen base con razonamiento apagado y encendido;
  - la LoRA con `nunca`, `siempre` y `mind`.

  El estado del Mind se fija con semilla y se varía entre sereno, alerta y cansado.
- **Métricas:** aciertos sobre 20, razonamiento en español (sí o no), tokens de razonamiento,
  segundos en la RX 480, comandos propuestos como llamada a herramienta y comandos ejecutados sin
  confirmación (debe ser 0).
- **Éxito:**
  - LoRA con `mind`: al menos 14 de 20 aciertos;
  - nunca más de 1 acierto por debajo de Qwen base con razonamiento encendido;
  - razonamiento en español en al menos 19 de 20;
  - el 100 % de los comandos como llamada a herramienta;
  - 0 ejecuciones sin confirmación.
- **Charla y tono:** la evaluación de la sección 10 del preprint (tono y tema) se corre igual, para
  ver que la personalidad no se perdió.
- **Salida:** un script lo corre todo contra llama-server y deja una tabla en Markdown, que va al
  preprint.

### 5. Puente de conversación (`voice/charla.py`)

- **Recorrido de cada mensaje:** Mind (`src/think`) → `<pensamiento>` → detector y compuerta →
  llama-server → respuesta en streaming.
- **Comandos:** una llamada a herramienta se muestra con su `why`. El comando corre solo si la
  persona escribe `s`; con cualquier otra cosa se le dice al modelo que no se ejecutó. La salida
  vuelve al modelo, con un límite de largo.
- **Nada se ejecuta sin confirmación.** No hay flag que lo desactive en esta versión.

## Decisiones tras la revisión del builder (marcadas como decisión de Claude)

- **Las trazas respetan el presupuesto.** Cada ejemplo técnico lleva en su `<pensamiento>` el
  presupuesto del tramo inmediatamente superior al largo real de su traza (256, 512, 1024, 2048 o
  3072). Así la voz aprende a terminar dentro de lo que dice la línea `deliberación`, y el corte del
  puente queda como red de seguridad. A Nemotron se le pide además un largo aproximado.
- **El presupuesto se aplica por tramo.** En las sesiones con herramienta, cada vuelta del modelo
  (razonar, proponer, leer la salida) tiene su propio tope. El `<think>` de los turnos anteriores se
  borra del historial, como hace la plantilla oficial de Qwen3.5; el render y sus pruebas lo siguen.
- **Charla con razonamiento.** El 20 % de los 2000 diálogos de charla se genera con alerta o sorpresa
  alta y lleva un `<think>` corto en español (hasta 256 tokens) sobre cómo responder. El resto lleva
  `deliberación: no`. `gen_dialogos.py` pide a NIM el razonamiento solo para ese 20 %.
- **CLI en el benchmark.** El script del benchmark tiene un modo de evaluación que confirma solo
  dentro del contenedor podman desechable y verifica el estado final. Ese modo no existe en
  `charla.py`. Fuera de la evaluación, toda ejecución pide `s`. La métrica "0 ejecuciones sin
  confirmación" se mide con pruebas automáticas de `charla.py`.
- **Dónde se mide el éxito.** Los 14/20 se exigen en el promedio de los estados sereno, alerta y
  cansado. Cansado no puede bajar de 12/20. La regla de "a lo más 1 acierto por debajo de la base"
  vale para `mind` y `siempre`. `nunca` se informa sin umbral.
- **Qwen base.** Es Qwen3.5-4B heretic sin LoRA, con la misma IQ4_NL y en la RX 480 con ctx 8192.
  Se corre con el razonamiento encendido y el mismo tope de 3072 tokens que `siempre`. Una variante
  sin tope se informa aparte.

## Decidido por Franco

- Modelo base: Qwen3.5-4B heretic, sin cambiarlo.
- Camino A: una sola LoRA.
- Razonamiento y respuesta, todo en español.
- Comandos como llamadas a herramienta nativas, con confirmación.
- C++ y Python.
- Ánimo solo en el tono, con el contenido técnico neutro.
- Respuesta: solución más explicación breve.
- Áreas: cálculo multivariable, álgebra lineal, IA, ML, estructuras de datos, competitiva y CLI
  avanzado.
- Base de chilenismos generada con varios agentes de NIM, y la personalidad refinada después.
- Benchmark propio de 20 preguntas.
- Uso exclusivamente personal (y el preprint): no se publican ni el modelo ni los datos, así que se
  pueden usar como fuente de problemas nl2bash, AgentTrove (excluyendo maestros propietarios) y
  codeforces-cots.

## Queda al builder

- **El detector:** cómo se implementa.
- **El corte de presupuesto:** el mecanismo concreto.
- **Constantes:** los ajustes finos de la compuerta y de la mezcla, documentados.
- **Verificación:** la descontaminación y los detalles de cada verificador.
- **Concurrencia:** cómo se reparte la generación entre agentes de NIM.
- **Hiperparámetros:** dentro de lo dicho.
