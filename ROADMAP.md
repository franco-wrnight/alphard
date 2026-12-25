# Ruta de Alphard

Hecho: vectores de Wikipedia, ánimo con 8 neurotransmisores, `chat` que siente el
tono, aprende de `bien`/`mal`, recuerda y duerme (etapas 0, 1 y casi toda la 2).

Cada paso termina con algo que se puede probar y con su commit.

## Paso 1: que escuche mejor

| | Tarea | Quién |
|---|---|---|
| [x] | Llevar el turno de conversación de `chat.cpp` a un módulo `Mind`, sin cambiar cómo responde | Claude |
| [ ] | Escribir 20 frases de prueba en `data/eval_chat.txt` (formato abajo) | Franco |
| [ ] | Conversar 10 minutos con `chat` y anotar en `docs/notas-chat.md` las 5 respuestas que más molesten | Franco |
| [ ] | Programa `eval_chat` que mide el tono y el tema contra esas frases, usando `Mind` | Claude |
| [ ] | Sorprenderse al cambiar de tema | Claude |
| [ ] | Guardar entre sesiones cuántos elogios espera | Claude |

Listo cuando `eval_chat` acierte el tono en 17 de 20 frases.

### Formato de `data/eval_chat.txt`

Una frase por línea, con cuatro campos separados por `|`:

```
frase | tono | alarma | palabras esperadas
hoy tuve un día horrible en el trabajo | - | 0 | cansancio, agotar, oficina, jefe
qué lindo día para pasear | + | - | parque, caminar, sol, paseo
hay un incendio en mi casa | - | + | fuego, bomberos, humo, llamas
```

- **tono:** `+` positivo, `-` negativo, `0` neutro.
- **alarma:** `+` peligro, `-` calma, `0` ninguna.
- **palabras esperadas:** varias palabras que te parecería bien que mencionara.
  Basta con que diga una para contar como acierto.

Conviene variar los temas (fútbol, música, comida, familia, estudios, animales),
mezclar frases felices, tristes y tranquilas, y escribirlas como le hablarías de verdad.

## Paso 2: atención (previa a la red generativa)

Diseño y ecuaciones en `docs/2026-12-24-atencion-design.md`.

| | Tarea | Quién |
|---|---|---|
| [ ] | `positional_encoding`, `project` y `scaled_dot_attention` en `src/attention.hpp` | Franco |
| [ ] | Pruebas en `src/test_attention.cpp` (22 casos) | Claude, hecho |
| [ ] | `column_importance`, `combine_heads` y `Mood::attention_temperature` | Claude |
| [ ] | Cabeza 1 (auto-atención) y cabeza 2 (pregunta = contexto y mensaje) dentro de `Mind` | Claude |
| [ ] | Los pesos de atención ajustan el tono y el vector del mensaje | Claude |

Listo cuando `eval_chat` acierte el tema en 14 de 20 frases y, con contexto
deportivo, "¿qué opinas del fútbol?" pese más en *fútbol* que en *opinar*.

## Paso 3: conseguir diálogos

| | Tarea | Quién |
|---|---|---|
| [ ] | Elegir la fuente: subtítulos en español, u otra que prefieras | Franco |
| [ ] | Descargarla en el servidor y limpiarla, conservando las formas reales ("comió") | Claude |
| [ ] | Vocabulario de ~8.000 pedazos de palabra (BPE) | Claude |

## Paso 4: la voz

| | Tarea | Quién |
|---|---|---|
| [ ] | Red simple: mira las últimas palabras y predice la siguiente | Franco: capas y gradientes. Claude: pruebas |
| [ ] | Entrenarla y generar las primeras frases | Claude |
| [ ] | Transformer pequeño: la auto-atención del paso 2 con W_Q, W_K, W_V entrenadas | Franco: gradiente de la atención. Claude: pruebas |

## Paso 5: unir voz y ánimo

| | Tarea | Quién |
|---|---|---|
| [ ] | Los neurotransmisores actúan en cada palabra: temperatura, foco, contexto y recuerdos | Claude, con las decisiones de Franco |
| [ ] | Quitar las plantillas ("Mmm… me hace pensar en") | Claude |

## Después

Más vocabulario (pedazos de palabra, Wikcionario), más neurotransmisores, dos
personalidades conversando, gráficos del ánimo y nombre para el personaje.
