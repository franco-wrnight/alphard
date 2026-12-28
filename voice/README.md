# La voz de Alphard

Un GPT pequeño (~27 M de parámetros) que aprende a escribir en español. Más adelante,
el ánimo de Alphard (`src/mind.hpp`) le dirá de qué hablar y con qué tono, usando los
tokens reservados `<|alegre|>`, `<|triste|>`, `<|alerta|>`, `<|sereno|>`, `<|cansado|>`, `<|tú|>` y `<|él|>`.

| Archivo | Qué hace |
|---|---|
| `prepare_data.py` | descarga, limpia, entrena el tokenizador BPE y tokeniza |
| `model.py` | el GPT: atención causal de varias cabezas, la misma idea que `src/attention.hpp` |
| `train.py` | entrena con checkpoints reanudables, `log.csv` y `samples.md` |
| `sample.py` | escribe con un checkpoint (línea base o versión 2) |
| `model_v2.py`, `muon.py`, `train_v2.py` | versión 2: RoPE, QK-norm, ReLU², Muon + AdamW y calendario WSD |
| `alphard_voice.ipynb` | todo lo anterior en Google Colab |
| `kaggle/` | notebook y `kernel-metadata.json` para entrenar la versión 2 en Kaggle (`kaggle kernels push -p kaggle`) |
| `prepare_sft.py` | instrucciones en español (oasst2, Aya, Alpaca de SomosNLP, OpenHermes): `<|tú|>…<|él|>…` con máscara de loss |
| `sft.py` | ajusta un checkpoint de la versión 2 para seguir instrucciones; mide bits por byte |
| `chat_voice.py` | conversar en la terminal con el modelo ajustado |
| `lora_baseline.py` | el rival: Qwen3-0.6B-Base con LoRA, mismos datos y misma medida |
| `lora_qwen35.py` | la voz de Alphard en Qwen3.5-4B heretic: LoRA que lee el `<pensamiento>`, y su exportación a GGUF |
| `qwen35/` | el código de lo anterior: `data.py` (plantilla y máscara), `model.py` (LoRA y loss), `train.py`, `export.py` |
| `pensamiento.py` | el bloque `<pensamiento>` a partir de la salida de `src/think` |
| `gen_dialogos.py` | diálogos sintéticos: el Mind piensa y Nemotron (NVIDIA NIM) escribe como Alphard |
| `colab_qwen35_lora.ipynb` | lo anterior en una T4 de Colab, de los datos al GGUF en Drive (lo escribe `build_colab_qwen35.py`) |

`prepare_data.py --web-mb 0 --webhq-mb 450` cambia FineWeb-2 por FineWeb2-HQ (el 10 % de mejor calidad):
ver `docs/diseno/2026-12-26-multiplicadores-de-computo.md`.

## Qwen3.5-4B con LoRA

El diseño está en `docs/diseno/2026-12-26-alphard-piensa-qwen-habla.md`. `lora_qwen35.py entrenar` mezcla
varios JSONL con pesos (`--data sft/train.jsonl:0.15 sinteticos.jsonl:1`), usa la plantilla de Qwen3.5
sin `<think>` y se reanuda solo. `lora_qwen35.py exportar` deja la LoRA en GGUF (para
`llama-server --lora`, encima del IQ4_NL de siempre) o, con `--fusion`, el modelo entero en Q4_K_M.
Prueba en CPU: `--model tiny-random/qwen3.5 --tiny`.

## Datos

| Fuente | Para qué | Cantidad | Licencia |
|---|---|---|---|
| [Wikipedia en español](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.es`) | conocimiento general | ~500 MB, artículos de 1.500 caracteres o más, sin referencias | CC BY-SA 3.0 |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (`spa_Latn`) | redacción moderna y variada | ~450 MB, sin páginas de menús o listas | ODC-By |
| [Project Gutenberg](https://huggingface.co/datasets/manu/project_gutenberg) (`es`) | redacción literaria | ~320 MB, los 1.202 libros, sin el encabezado de Gutenberg | dominio público |

Unos 1,3 GB de texto, unos 330 M de tokens. Los diálogos (subtítulos) llegan después, al ajustar
la voz para conversar.

## Entrenar en Google Colab

1. Abre `https://colab.research.google.com`, *Archivo → Abrir cuaderno → GitHub*, y pega
   `franco-wrnight/alphard`. Elige `voice/alphard_voice.ipynb`.
2. *Entorno de ejecución → Cambiar tipo de entorno*: **CPU** para el paso 1 (datos).
3. Corre las celdas hasta el paso 1. Pide permiso para tu Google Drive: ahí queda todo, en `MyDrive/alphard-voice`.
4. Cambia el entorno a **T4 GPU**, corre las celdas de preparación y el paso 2.
5. Si Colab se desconecta, vuelve a correr las mismas celdas: sigue desde el último guardado.

Necesitas unos 3 GB libres en Drive.

## Probar en tu computador (sin GPU)

```bash
python prepare_data.py --out /tmp/voz --small        # 2 MB por fuente
python train.py --data /tmp/voz --out /tmp/voz-run --tiny
python sample.py --data /tmp/voz --out /tmp/voz-run "Había una vez"
```

Requiere `torch`, `datasets`, `numpy` y `tokenizers<1` (la versión 1.x ya no entrena tokenizadores).

## Qué esperar

La loss empieza cerca de 9,7 (= ln 16.384, adivinar al azar). Al principio aparecen pedazos de
palabra repetidos; después, palabras reales y conectores; al final, frases con buena gramática
que cambian de tema en una o dos oraciones. `samples.md` guarda esa evolución.

## Versión 2

Misma cantidad de matrices internas (18,9 M), mismos datos y mismos tokens que la línea base;
cambia la receta, tomada de modded-nanogpt y nanochat:

| | Línea base (`train.py`) | Versión 2 (`train_v2.py`) |
|---|---|---|
| Posición | embedding aprendido | RoPE |
| Atención | softmax(q·kᵀ/√d) | igual, con QK-norm |
| Normalización | LayerNorm | RMSNorm sin parámetros |
| MLP | GELU | ReLU² |
| Entrada y salida | la misma matriz | separadas (35,7 M parámetros en total) |
| Optimizador | AdamW | Muon (matrices) + AdamW (embedding y cabeza) |
| Tasa de aprendizaje | coseno | WSD: constante y bajada lineal en el último 20 % |

Con WSD la versión 2 baja de golpe al final: la comparación justa es la del paso 10.000.
