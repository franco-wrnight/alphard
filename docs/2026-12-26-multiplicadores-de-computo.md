# Multiplicadores de cómputo para la voz de Alphard (propuesta, 26-12-2026)

Un **multiplicador de cómputo** es un cambio que logra la misma loss con menos FLOPs. Un "2×" significa
que el modelo con el cambio llega, con 1 hora de GPU, adonde el original llegaría con 2. Es la forma
honesta de comparar técnicas: no "bajó la loss", sino "cuánto cómputo ahorra".

Contexto: GPT de ~36 M parámetros, español, una T4 (fp16, sin bf16 ni FP8), 10.000 pasos de 32 K tokens.
La versión 2 ya incluye los multiplicadores clásicos: Muon, RoPE, QK-norm, ReLU², softcap, WSD y
embeddings separados.

## Cómo medir

1. **Escalera de referencia.** Entrenar la v2 en 3 tamaños (`--n-layer 4/6/8`, ancho = 64·capas) con ~20
   tokens por parámetro. Ajustar loss ∝ C^(-α) con C = 6·N·D. Esa curva es la vara.
2. Una técnica se prueba en el tamaño chico. Su multiplicador es cuánto cómputo necesita la curva de
   referencia para llegar a la misma loss de validación.
3. Validación fija (ya lo hace `train_v2.py`, con semilla 1234) y, para instrucciones, **bits por byte**
   (`sft.py` y `lora_baseline.py`), que no dependen del tokenizador.

En una T4 cada punto chico cuesta ~20–40 min: la escalera completa cabe en una sesión de Kaggle.

## Técnicas, ordenadas por (ganancia esperada) / (esfuerzo)

| # | Técnica | Ganancia esperada | Esfuerzo | Estado |
|---|---|---|---|---|
| 1 | **Datos de calidad: FineWeb2-HQ** en vez de FineWeb-2 | alta: el filtrado por calidad suele valer 2–3× | una opción | **Listo**: `prepare_data.py --web-mb 0 --webhq-mb 450` |
| 2 | **Máscara de documento**: la atención no cruza `<|endoftext|>` | media, gratis en cómputo | ~20 líneas (`flex_attention` o máscara densa) | propuesto |
| 3 | **Value embeddings**: una tabla de embedding extra sumada a `v` en algunas capas | media; cero FLOPs, más parámetros | ~15 líneas en `model_v2.py` | propuesto |
| 4 | **Promedio de pesos** (EMA) en lugar de, o además de, la bajada de WSD | baja-media; checkpoints útiles a mitad de camino | ~10 líneas | propuesto |
| 5 | **Calentamiento de la secuencia**: empezar con contexto 128 y subir a 512 | media en tiempo de reloj | ~15 líneas | propuesto |
| 6 | **Predicción de varios tokens** como pérdida auxiliar al principio | incierta a esta escala | cabeza extra | más adelante |
| 7 | **Ajuste de tasa en modelo chico y transferencia** (idea de µP) | evita barridos caros al escalar | barrido corto | antes de escalar |
| 8 | **Destilación** desde Qwen3-0.6B (logits del maestro) | alta, pero los tokenizadores no coinciden | grande: re-tokenizar o destilar por texto generado | más adelante |
| — | FP8, kernels propios, MoE | grandes en H100 | — | **no en una T4** |

### Por qué este orden

- **Los datos ganan a la arquitectura** a esta escala. El informe de DatologyAI habla de un multiplicador
  de 6× solo con curación de datos y ajustes de optimización (sin revisión externa). FineWeb2-HQ es esa
  misma idea ya hecha para el español: el primer experimento debería ser este.
- **Máscara de documento y value embeddings** están en la historia de récords de modded-nanogpt y no
  cuestan FLOPs.
- **FP8** no aplica: la T4 no lo soporta.

## Experimento 1 (listo para correr)

Mismo modelo y mismos pasos que `run2`; solo cambia la fuente web:

```bash
python prepare_data.py --out DATA_HQ --web-mb 0 --webhq-mb 450
python train_v2.py --data DATA_HQ --out RUN2_HQ --max-hours 10.5
```

Ojo: el tokenizador se reentrena con los datos nuevos, así que la loss por token no se compara
directamente. Hay que comparar los **bits por byte** de validación, o evaluar los dos modelos sobre el
mismo texto. `sft.py` ya los calcula sobre las instrucciones.

## La sorpresa: que Alphard use su propia memoria

El trabajo de ICLR 2026 *Reusing Pre-Training Data at Test Time is a Compute Multiplier* mide que buscar
en los mismos datos de preentrenamiento al momento de responder vale **~5× de cómputo** en MMLU.

Alphard ya tiene medio camino hecho, en C++: vectores de palabras de Wikipedia (`models/full/vectors.txt`),
recuerdos (`memories.tsv`) y un `Mind` con atención que decide en qué fijarse. La propuesta:

1. Partir Wikipedia en trozos de ~100 palabras e indexarlos con el promedio de los vectores de palabras
   que `explore` ya sabe calcular (sin modelo nuevo).
2. Ante cada pregunta, `Mind` busca los 2–3 trozos más cercanos, con la cabeza 2 de atención
   (contexto + mensaje), y los pone delante de la pregunta: `<|él|>` responde leyendo.
3. Medir en `data/eval_instrucciones.txt` y en preguntas de hechos, con y sin recuerdos.

Para un modelo de 36 M, que no puede memorizar Wikipedia, leer antes de responder debería rendir más que
cualquier truco de arquitectura. Además une las dos mitades del proyecto: la memoria del motor C++ y la
voz en PyTorch.

## Fuentes

- [Reusing Pre-Training Data at Test Time is a Compute Multiplier (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/306264db5698839230be3642aafc849c-Abstract-Conference.html)
- [DatologyAI: multiplicador de 6× (anuncio)](https://x.com/datologyai/status/2122366590201307615)
- [Curriculum-Guided Layer Scaling](https://arxiv.org/pdf/2506.11389)
- [modded-nanogpt](https://github.com/kellerjordan/modded-nanogpt)
- [nanochat](https://github.com/karpathy/nanochat)
- [hunting for headroom on modded-nanoGPT](https://djdumpling.github.io/2026/05/27/modded-nanoGPT-WR.html)
- [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ)
- [TinyStories](https://arxiv.org/pdf/2305.07759)
