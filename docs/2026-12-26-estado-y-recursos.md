# Estado de Alphard, recursos disponibles y cómo seguir (26-12-2026)

## 1. Qué hay en el repo

| Parte | Estado | Comprobado hoy |
|---|---|---|
| `src/` (C++17): embeddings, ánimo con 8 neurotransmisores, `Mind`, atención de dos cabezas, `chat` | Etapas 0–2 hechas | Las 9 pruebas `test_*.cpp` compilan y pasan |
| `voice/` (PyTorch): GPT línea base (`train.py`) y versión 2 (`train_v2.py`: RoPE, QK-norm, ReLU², Muon, WSD) | Probado en Colab | `prepare_data.py --small` y `train_v2.py --tiny` corren de punta a punta en este PC |
| `models/full/` | Vectores de Wikipedia, ánimo y recuerdos | 3,8 GB de `corpus.bin` (los vectores ocupan 56 MB) |

### La corrida anterior en Colab (`MyDrive/alphard-voice/run1`)

- Línea base (`train.py`), **quedó en el paso 1.000 de 10.000** (~33 M de 328 M tokens), val 4,648.
- Velocidad en la T4: **~12.000 tok/s** → los 10.000 pasos tomarían ~7,5 h de T4 (3 sesiones de `--max-hours 3.5`).
- El `ckpt.pt` (330 MB) está en Drive: se puede reanudar tal cual.
- `run2` (versión 2) nunca se empezó.
- Las muestras del paso 1.000 ya tienen gramática local ("La lucha contra la defensa de los nazis…") pero
  saltan de tema en cada oración: es lo esperable al 10 % del entrenamiento.

## 2. Hardware de este computador

| Recurso | Valor | Para qué sirve |
|---|---|---|
| CPU | Ryzen 5 5600G, 6 núcleos / 12 hilos | Preparar datos, tokenizar, pruebas `--tiny`, C++ |
| RAM | 15 GiB (+8 GiB swap) | Suficiente para todo el pipeline de datos |
| GPU dedicada | **AMD RX 480, 4 GB, gfx803 (Polaris)** | **No sirve para entrenar con PyTorch** (ver abajo); sí para inferencia por Vulkan |
| GPU integrada | Vega del 5600G (gfx90c) | Tampoco tiene soporte oficial en ROCm |
| Disco | 30 GB libres en `/home` (79 % usado) | Alcanza para el corpus de 1,3 GB y sus tokens |

### Por qué la RX 480 no entrena

PyTorch para AMD usa ROCm. ROCm dejó de soportar Polaris (gfx803) hace años, y el rocBLAS de Fedora 44
se compila solo para gfx900 en adelante (gfx900, gfx906, gfx1010, gfx1030, gfx1100…). Las wheels
oficiales de PyTorch ROCm tampoco incluyen gfx803. Los trucos con `HSA_OVERRIDE_GFX_VERSION` no
sirven aquí porque no existe un objetivo compatible cercano.

La tarjeta **sí funciona con Vulkan** (`RADV POLARIS10`, Vulkan 1.4). Eso permite:

- Correr modelos ya entrenados con **llama.cpp (backend Vulkan)** si exportamos la voz a GGUF.
- Escribir kernels propios en Vulkan compute para el motor C++, si algún día se quiere.

### Medición en CPU (hoy)

| Modelo | tok/s en CPU | 328 M tokens tomarían |
|---|---|---|
| `--tiny` (2 capas, 64) | 31.000 | — |
| Versión 2 real (6 capas, 512) | **~1.600** | **~57 horas** |

Conclusión: este PC prepara los datos y prueba el código; el entrenamiento de verdad va en una GPU
NVIDIA en la nube.

## 3. Red

- LAN `192.168.1.0/24`, este PC es `192.168.1.11` (cable, `enp5s0`). No escaneé la red local.
- **Tailscale** con tres equipos:

| Nombre | IP Tailscale | Estado |
|---|---|---|
| `fedora` | 100.112.50.112 | este PC |
| `debian` | 100.95.132.52 | responde; SSH rechaza la llave de este PC (`publickey`) |
| `franco` | 100.110.155.41 | responde al ping; el puerto 22 está cerrado |

Si `debian` es el servidor T450, sirve para descargar y limpiar datos 24/7 (el `ROADMAP` ya lo
planeaba: "descargarla en el servidor"), y para dejar el bot `chat` corriendo. Ninguno de los tres
tiene GPU NVIDIA que yo haya visto.

## 4. Dónde entrenar

| Opción | GPU | Costo | Comentario |
|---|---|---|---|
| Google Colab gratis | T4 16 GB | gratis, sesiones de ~3–4 h | Lo que ya está montado. Sin bf16: usa fp16 + GradScaler |
| **Kaggle Notebooks** | 2× T4 o P100 | gratis, **30 h/semana**, sesiones de 12 h | Mejor que Colab gratis para terminar los 10.000 pasos de una vez |
| Colab Pro / RunPod / Vast.ai | L4, A10, 3090, 4090 | ~0,2–0,8 USD/h | Una 3090/4090 alquilada hace la versión 2 completa en <1 h |
| Este PC (CPU) | — | gratis | Solo pruebas `--tiny` y preparar datos |

## 5. Datasets recomendados

### Modelo general (preentrenamiento en español)

| Dataset | Tamaño en español | Licencia | Comentario |
|---|---|---|---|
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) `spa_Latn` | ~329 B tokens | ODC-By | Ya en uso. Filtrado y deduplicado; la mejor relación calidad/esfuerzo |
| [HPLT 3.0](https://arxiv.org/abs/2511.01066) español | ~658 B tokens | permisiva | El más grande hoy. Útil si se quiere más variedad que FineWeb-2 |
| [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) `es` | ~1,5 GB limpio | CC BY-SA | Ya en uso: conocimiento enciclopédico |
| [Project Gutenberg](https://huggingface.co/datasets/manu/project_gutenberg) `es` | ~320 MB | dominio público | Ya en uso: prosa literaria (castellano antiguo: "vió", "á") |

Para un modelo de 20–35 M parámetros, 0,3–1 B tokens es lo razonable (la regla de Chinchilla da
~20 tokens por parámetro: 400–700 M). No hace falta más que una fracción de FineWeb-2; lo que más
rinde es **mejor mezcla y limpieza**, no más volumen.

### Modelos especializados (ajuste fino sobre el general)

| Especialidad | Dataset | Comentario |
|---|---|---|
| Conversación casual | [OpenSubtitles (OPUS)](https://opus.nlpl.eu/OpenSubtitles/corpus/version/OpenSubtitles) `es` | Diálogos reales, el paso 3 del `ROADMAP`. Mucho volumen, ruidoso: filtrar duplicados y líneas de 1–2 palabras |
| Seguir instrucciones | [somos-clean-alpaca-es](https://huggingface.co/datasets/somosnlp/somos-clean-alpaca-es) (~45 K) | Alpaca traducido y revisado por la comunidad SomosNLP |
| Seguir instrucciones | [alpaca-cleaned-es](https://huggingface.co/datasets/pinzhenchen/alpaca-cleaned-es) (~52 K) | Traducción automática; CC BY-NC |
| Chat con turnos | [OpenAssistant oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) (filtrar `lang=es`) | Conversaciones humanas con varios turnos |
| Chat multilingüe | [Aya dataset](https://huggingface.co/datasets/CohereForAI/aya_dataset) (filtrar español) | Escrito por personas, no traducido |
| Cultura hispana | [ALIA cultural heritage instructions](https://huggingface.co/SINAI/ALIA-es-cultural-heritage-7B-Instruct) | 272 K instrucciones sintéticas; grande para un modelo chico |
| Ánimo / tono | **Propio**: etiquetar diálogos con `<|alegre|>`, `<|triste|>`… usando el `Mind` de C++ | Lo único que conecta la voz con el ánimo; no existe hecho |

## 6. Cosas interesantes en la implementación

1. **Los tokens de ánimo ya están reservados** (`<|alegre|>`, `<|triste|>`, `<|tú|>`, `<|él|>`…) en el
   tokenizador. Eso permite ajustar la voz con ánimo sin cambiar el tamaño del vocabulario ni
   reentrenar desde cero. Buena decisión.
2. **Se cuelan "Referencias" de Wikipedia.** En la muestra del paso 750 aparece `Referencias Paral:
   "James"…`. `WIKI_TAIL` exige un salto de línea *después* del título, así que no corta cuando
   "Referencias" es la última línea o va seguida de texto en la misma línea. Arreglo simple: aceptar
   fin de texto (`(\n|$)`).
3. **WSD y `--max-hours`.** El calendario baja la tasa en el último 20 % de `--max-iters`. Si se corta
   por tiempo y no se reanuda, el modelo nunca recibe la bajada y queda peor de lo que debería.
   Hay que reanudar hasta el final.
4. **En la T4, Muon ortogonaliza en fp32** (la T4 no tiene bf16): correcto pero algo más lento; en una
   GPU Ampere (A10, 3090, L4) usa bf16 solo.
5. **12.000 tok/s en la T4 es bajo** para un modelo de 27 M. La línea base no usa `torch.compile`; la
   versión 2 sí, y debería ir bastante más rápido. Vale la pena medirlo en los primeros 100 pasos.
6. **`generate` recalcula todo el contexto en cada token** (no hay caché de K y V). Da igual para las
   muestras, pero importa cuando la voz hable dentro de `chat`.
7. **Duplicación de datos en disco**: `models/test1` y `models/full` tienen cada uno su `corpus.bin`;
   el de `full` ocupa 3,8 GB y solo se usa para reentrenar los vectores.

## 7. Cómo seguir (propuesta)

1. **Terminar un modelo general**: la versión 2 completa (10.000 pasos) en Kaggle o en una GPU
   alquilada. Comparar contra la línea base en el mismo paso.
2. **Primer especializado: conversación.** Ajustar el general con subtítulos (paso 3 del `ROADMAP`) y
   medir si responde como en un diálogo.
3. **Segundo especializado: instrucciones**, con somos-clean-alpaca-es + oasst2 en español.
4. **Ánimo**: etiquetar los diálogos con los tokens de ánimo y ver si `<|triste|>Hoy` escribe triste.
5. **Inferencia local**: exportar a GGUF y correrla en la RX 480 con llama.cpp/Vulkan, o en CPU dentro
   del motor C++.

## Fuentes

- [HPLT 3.0 (arXiv 2511.01066)](https://arxiv.org/pdf/2511.01066)
- [HPLT 2.0 (ACL 2025)](https://aclanthology.org/2025.acl-long.854)
- [La Leaderboard: evaluación de LLM en español](https://arxiv.org/html/2507.00999v1)
- [#Somos600M](https://arxiv.org/pdf/2407.17479)
- [alpaca-cleaned-es](https://huggingface.co/datasets/pinzhenchen/alpaca-cleaned-es/blob/main/README.md)
- [RigoChat 2 (arXiv 2503.08188)](https://arxiv.org/pdf/2503.08188)
