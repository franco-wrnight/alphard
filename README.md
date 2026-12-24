# Alphard

Un personaje con el que se conversa por texto. Sus respuestas cambian según ocho
neurotransmisores simulados, y salen de vectores de palabras entrenados desde cero
en C++ con la Wikipedia en español.

## Programas (`src/`)

| Programa | Qué hace |
|---|---|
| `train` | Entrena los vectores: skip-gram con muestreo negativo |
| `explore` | Laboratorio: vecinos, analogías y neurotransmisores |
| `chat` | La conversación |

```bash
cd src
g++ -std=c++17 -O3 -march=native -ffast-math -pthread train.cpp -o train
g++ -std=c++17 -O3 -march=native explore.cpp -o explore
g++ -std=c++17 -O3 -march=native chat.cpp -o chat
./chat ../models/full/vectors.txt
```

En `chat`, `bien` y `mal` juzgan la última respuesta, y `/help` muestra los comandos.

Pruebas: cada `test_*.cpp` es un programa. Por ejemplo,
`g++ -std=c++17 test_mood.cpp -o test_mood && ./test_mood`.

## Datos

`models/` no está en el repositorio porque pesa varios GB. Se genera con `scripts/`:
`download_wikipedia.sh`, `clean_wikipedia.py`, `build_vocab.py`, `encode_corpus.py` y
`build_inflected.py`; después, `train`. Las listas editables están en `data/`.

El diseño y los planes están en `docs/`; la ruta, en `ROADMAP.md`.
