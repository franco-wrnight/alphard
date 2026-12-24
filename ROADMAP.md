# Ruta de Alphard

Hecho: vectores de Wikipedia, ánimo con 8 neurotransmisores, `chat` que siente el
tono, aprende de `bien`/`mal`, recuerda y duerme (etapas 0, 1 y casi toda la 2).

Cada paso termina con algo que se puede probar y con su commit.

## Paso 1: que escuche mejor

| | Tarea | Quién |
|---|---|---|
| [ ] | Escribir 20 frases de prueba en `data/eval_chat.txt` (formato abajo) | Franco |
| [ ] | Conversar 10 minutos con `chat` y anotar en `docs/notas-chat.md` las 5 respuestas que más molesten | Franco |
| [ ] | Programa `eval_chat` que mide el tono y el tema contra esas frases | Claude |
| [ ] | Responder sobre el tema (fútbol → cancha, gol) | Claude |
| [ ] | Sorprenderse al cambiar de tema | Claude |
| [ ] | Guardar entre sesiones cuántos elogios espera | Claude |

Listo cuando `eval_chat` acierte el tono en 17 de 20 frases y el tema en 14 de 20.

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

## Paso 2: conseguir diálogos

| | Tarea | Quién |
|---|---|---|
| [ ] | Elegir la fuente: subtítulos en español, u otra que prefieras | Franco |
| [ ] | Descargarla en el servidor y limpiarla, conservando las formas reales ("comió") | Claude |

## Paso 3: la voz

| | Tarea | Quién |
|---|---|---|
| [ ] | Red simple: mira las últimas palabras y predice la siguiente | Franco: capas y gradientes. Claude: pruebas |
| [ ] | Entrenarla y generar las primeras frases | Claude |
| [ ] | Red con memoria (GRU) | Franco: capas y gradientes. Claude: pruebas |

## Paso 4: unir voz y ánimo

| | Tarea | Quién |
|---|---|---|
| [ ] | Los neurotransmisores actúan en cada palabra: temperatura, contexto y recuerdos | Claude, con las decisiones de Franco |
| [ ] | Quitar las plantillas ("Mmm… me hace pensar en") | Claude |

## Después

Más neurotransmisores, dos personalidades conversando, gráficos del ánimo, más
dimensiones y nombre para el personaje.
