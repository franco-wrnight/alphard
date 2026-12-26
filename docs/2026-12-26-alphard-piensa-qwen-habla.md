# Alphard piensa, el modelo habla (diseño, 26-12-2026)

## La idea en una frase

El **Mind de C++** decide qué siente Alphard, en qué se fija y qué se le viene a la mente; un **modelo
de lenguaje abliterado** (Qwen3.5-4B heretic) lee ese pensamiento y escribe la respuesta con la voz y
la personalidad de Alphard.

```
 mensaje ──► Mind (C++) ──► <pensamiento> ──► Qwen3.5-4B + LoRA de Alphard ──► respuesta
              ánimo, tono,                     (llama-server en la RX 480,
              atención, recuerdos,              45 tok/s por Vulkan)
              sorpresa
                 ▲                                              │
                 └────────── "bien" / "mal" ajustan el ánimo ◄──┘
```

## Qué hace cada parte

| Parte | Qué aporta | Dónde está |
|---|---|---|
| Mind (C++) | ánimo con 8 neurotransmisores, tono del mensaje, atención de dos cabezas, asociaciones, recuerdos, sueño | `src/mind.hpp` |
| `src/think` | el puente: imprime el pensamiento de Mind en JSON | `src/think.cpp` (lo está escribiendo opencode) |
| `voice/pensamiento.py` | convierte ese JSON en el bloque `<pensamiento>` | listo |
| Qwen3.5-4B heretic | la voz: gramática, conocimiento, código, matemáticas, terminal | GGUF en la RX 480 |
| LoRA de Alphard | enseña a la voz a leer `<pensamiento>` y a hablar como Alphard | Colab, `voice/lora_qwen35.py` (en camino) |

## Sobre la "cadena de pensamiento"

Hay dos tipos de pensamiento, y conviene no mezclarlos:

- **El de Alphard** (emocional y de atención): qué siente, qué le importa del mensaje, qué recuerda y
  si lo sorprendió. Esto lo da el Mind, y es lo que hace único al personaje.
- **El lógico** (resolver un ejercicio, depurar código): el Mind no razona, porque trabaja con vectores de
  palabras. Ese razonamiento lo hace el propio Qwen con su modo de pensar (`<think>`), después de leer el
  pensamiento de Alphard. Para charlar se apaga; para matemáticas y código conviene encenderlo.

## Los datos de la LoRA

| Fuente | Para qué | Archivo |
|---|---|---|
| Tus ejemplos (pocos, valen mucho) | el estilo exacto | `data/ejemplos_alphard.jsonl` |
| Tu descripción del personaje | que el generador sepa quién es | `data/personalidad.md` |
| Diálogos sintéticos con ánimo | miles de ejemplos en los 5 ánimos y 6 categorías | `voice/gen_dialogos.py` → `data/sinteticos.jsonl` |
| Instrucciones en español | no perder la capacidad de ayudar | `voice/prepare_sft.py` |

Los diálogos sintéticos los escribe **Nemotron 3.5 Super (120B) por NVIDIA NIM**. Es mucho más capaz que
el 4B, así que el 4B aprende de un maestro mejor (destilación por texto). El pensamiento de cada
diálogo sale del Mind real, con el mismo formato que verá en uso.

## Y el GPT desde cero

No se abandona: sigue siendo el laboratorio para aprender (`train_v2.py`, multiplicadores de
cómputo). Un modelo de 36 M entrenado en casa no puede competir como voz con uno de 4 B, pero sirve
para entender cada pieza. Cuando la voz propia esté a la altura, puede reemplazar a Qwen en el mismo
lugar del diagrama, porque el `<pensamiento>` es el mismo.

## Orden de trabajo

1. `src/think` y su prueba (opencode, en un worktree; lo reviso antes de unirlo).
2. Escribir la personalidad y 20–50 ejemplos propios (Franco).
3. Generar ~3.000 diálogos sintéticos con NIM y revisar una muestra a mano.
4. Entrenar la LoRA en Colab (T4) con los diálogos + una parte de las instrucciones.
5. Exportar a GGUF y conversar en la RX 480: un `chat` que une Mind + llama-server.
