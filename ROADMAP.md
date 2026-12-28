# Ruta de Alphard

Objetivo de investigación: **escalamiento algorítmico**. Ganar capacidad con mejores algoritmos y
mejor organización (memoria semántica, cómputo selectivo, control del Mind), no con más parámetros.
Toda mejora se mide contra una línea base con el mismo presupuesto de cómputo.

El razonamiento completo (auditoría, mecanismos, diseño del MAS y fases) está en
`docs/informe/escalamiento-algoritmico.tex`.

## Hecho

- Vectores de Wikipedia con muestreo negativo propio (`src/train.cpp`): 57.496 palabras × 100.
- Ánimo con 8 variables, `Mind` con atención de dos cabezas, `chat`, recuerdos y sueño.
- `src/think`: el Mind en JSON, el único contrato entre módulos hasta hoy.
- Voz: GPT propio (v1 en el paso 1.000 de 10.000; v2 sin entrenar) y la LoRA de Qwen3.5-4B
  (código y pruebas listos, sin entrenar).
- `make test`: 10 pruebas de C++ y 32 de Python.

## Decisiones

- **MAS (mapa de abstracciones semánticas)**: un grafo multicapa. Los mismos nodos (al principio,
  una palabra cada uno, con su información y su vector) están en todas las capas, y cada capa
  guarda un tipo de relación (causalidad, pertenencia…). Cada capa es dispersa: en muchos pares no
  hay relación. Una consulta elige sus capas y recorre solo la ruta desde sus semillas, con un
  tope de nodos y saltos; el grafo completo solo se recorre al consolidar.
- **El GPT propio es el banco de pruebas** del escalamiento algorítmico. **Qwen es un instrumento**
  (línea base, juez, generador de datos, voz diaria): sus resultados se informan aparte.
- Fases 0 a 5 y 7 en CPU. GPU solo ocasional, en Kaggle o Colab gratis. Azure no se usa para GPU
  (la oferta para estudiantes no permite cuota de GPU).

P = prioridad (1 alta); D = dificultad (B, M, A); GPU: no u ocasional.

## Fase 0: estado real

| | ID | Tarea | Hecho cuando | P | D | GPU | Quién |
|---|---|---|---|---|---|---|---|
| [ ] | F0.1 | `docs/estado-real.md` desde la auditoría del informe | Cada componente marcado completo, parcial o planeado | 1 | B | no | Claude |
| [x] | F0.2 | Nombre (mapa de abstracciones semánticas) e hipótesis del MAS | Hipótesis abajo | 1 | B | no | Franco |
| [x] | F0.3 | `Makefile` con `make test` | Corre todas las pruebas desde un clon limpio | 1 | B | no | Claude |
| [ ] | F0.4 | `run.json` por corrida: commit, configuración, datos y semilla | Dos corridas iguales dan el mismo archivo | 2 | B | no | Claude |

**Hipótesis del MAS:** Recorriendo solo las capas que pide la consulta, el MAS responde preguntas de dos o más saltos con más aciertos que la búsqueda por vectores, con la misma latencia. Si no gana, o si su latencia crece en proporción al tamaño del grafo, se descarta.

## Fase 1: medir

| | ID | Tarea | Hecho cuando | P | D | GPU | Quién |
|---|---|---|---|---|---|---|---|
| [ ] | F1.1 | Escribir `data/eval_chat.txt` (20 frases, formato abajo) | Archivo revisado | 1 | B | no | Franco |
| [ ] | F1.2 | `src/eval_chat.cpp`: tono y tema con el Mind | Imprime X/20 | 1 | M | no | Claude |
| [ ] | F1.3 | `src/bench_mind.cpp`: latencia por etapa y RAM | Tabla p50/p95 repetible ±10 % | 1 | B | no | Claude |
| [ ] | F1.4 | Vectores en binario | Mismos vecinos, menos tiempo de carga | 2 | B | no | Claude |
| [ ] | F1.5 | Ampliar `eval_pairs` y `eval_analogies` a 200 o más cada uno | Error estándar informado | 2 | B | no | Franco |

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
- **palabras esperadas:** basta con que diga una para contar como acierto.

## Fase 2: experimentos con presupuesto igual

| | ID | Tarea | Hecho cuando | P | D | GPU | Quién |
|---|---|---|---|---|---|---|---|
| [ ] | F2.1 | Ablación del ánimo: cada variable contra una constante y contra ruido | Tabla con 5 semillas, media ± desviación | 1 | M | no | Claude |
| [ ] | F2.2 | Atención: identidad, coseno puro y sin atención | Diferencia en el tema | 1 | B | no | Claude |
| [ ] | F2.3 | Compuerta de deliberación contra presupuesto fijo y un clasificador simple | Aciertos por token en el benchmark de 20 | 2 | M | no (RX 480) | Claude |
| [ ] | F2.4 | GPT v2 completo (10.000 pasos) | Bits por byte de validación | 2 | B | ocasional | Franco lanza, Claude prepara |
| [ ] | F2.5 | Escalera de 3 tamaños del GPT | Curva de loss contra cómputo | 2 | M | ocasional | Claude |

## Fase 3: MAS en papel

| | ID | Tarea | Hecho cuando | P | D | GPU | Quién |
|---|---|---|---|---|---|---|---|
| [ ] | F3.1 | `docs/mas-spec.md`: capas, nodos, aristas, invariantes, operaciones y su costo | Revisado | 1 | M | no | Franco y Claude |
| [ ] | F3.2 | Generador de mundo sintético con semilla | Hechos, contradicciones y preguntas de 1 a 4 saltos | 1 | M | no | Claude |
| [ ] | F3.3 | Líneas base: clave-valor, vectores, grafo simple, jerárquica | Costo por recuperación correcta | 1 | M | no | Claude |

## Fase 4: MAS en C++

| | ID | Tarea | Hecho cuando | P | D | GPU | Quién |
|---|---|---|---|---|---|---|---|
| [ ] | F4.1 | `src/mas/store.hpp`: un CSR por capa, nodos con su información, tabla aparte para tiempo y fuente | Pruebas de agregar, buscar y recorrer | 1 | M | no | Franco y Claude |
| [ ] | F4.2 | Recuperación por activación con presupuesto (k, h) | Exactitud por saltos contra F3.3 | 1 | A | no | Franco y Claude |
| [ ] | F4.3 | Confianza, tiempo y conflictos | Casos sembrados resueltos | 2 | M | no | Claude |
| [ ] | F4.4 | Consolidación: unir, podar y compactar | Nada correcto se pierde | 2 | M | no | Claude |
| [ ] | F4.5 | Escalar N de 10³ a 10⁶ | Latencia sublineal, o se rediseña | 1 | M | no | Claude |

## Fase 5: Mind + MAS

| | ID | Tarea | Hecho cuando | P | D | GPU | Quién |
|---|---|---|---|---|---|---|---|
| [ ] | F5.1 | `Memory` pasa al MAS | `test_mind` pasa sin cambios | 1 | M | no | Claude |
| [ ] | F5.2 | La acetilcolina fija k y la noradrenalina fija h; contrato JSON v2 | Ablación como en F2.1 | 2 | M | no | Claude |
| [ ] | F5.3 | "bien" y "mal" cambian la confianza de los hechos usados | Prueba guionada | 2 | B | no | Claude |

## Fase 6: voz

| | ID | Tarea | Hecho cuando | P | D | GPU | Quién |
|---|---|---|---|---|---|---|---|
| [ ] | F6.1 | GPT v2 con y sin hechos del MAS delante | Exactitud en preguntas de hechos | 1 | M | ocasional | Claude |
| [ ] | F6.2 | **Experimento central:** 36 M + MAS contra ~144 M sin MAS, a igual cómputo | Tabla con 3 semillas | 1 | A | ocasional | Franco y Claude |
| [ ] | F6.3 | Lo mismo con Qwen congelado | Tabla aparte | 3 | M | no | Claude |

## Fase 7: memoria de largo plazo

| | ID | Tarea | Hecho cuando | P | D | GPU | Quién |
|---|---|---|---|---|---|---|---|
| [ ] | F7.1 | 1.000 conversaciones simuladas con hechos que cambian | Curva de retención | 2 | M | no | Claude |
| [ ] | F7.2 | Abstracciones automáticas al dormir | Menos nodos por consulta, misma exactitud | 3 | A | no | Claude |

## Fase 8: ¿escala?

| | ID | Tarea | Hecho cuando | P | D | GPU | Quién |
|---|---|---|---|---|---|---|---|
| [ ] | F8.1 | F6.2 con 3 tamaños de modelo y 3 de memoria | Ley de potencia con y sin MAS | 2 | A | ocasional | Franco y Claude |
| [ ] | F8.2 | Informe con los resultados negativos incluidos | Sección del preprint | 2 | M | no | Franco |

## Ahora

1. Escribir las 20 frases de `data/eval_chat.txt` (F1.1).
2. Implementar `src/eval_chat.cpp` y anotar el primer X/20 (F1.2).
3. Flag `--fixed-mood` en el Mind (todo en su base) y medir de nuevo (F2.1).
4. Apagar una variable a la vez: 8 corridas × 5 semillas (F2.1).
5. Medir la latencia por etapa con `bench_mind` (F1.3).
6. Página 1 de `docs/mas-spec.md`: capa, nodo, arista, episodio y sus campos (F3.1).
7. Generador sintético: 1.000 entidades y 50 preguntas de 1 y 2 saltos (F3.2).
8. Línea base por vectores sobre esas 50 preguntas: exactitud y latencia (F3.3).
9. `src/mas/store.hpp` mínimo con sus pruebas (F4.1).

## No empezar todavía

MoE, kernels propios y Vulkan, pesos dinámicos, jerarquías del MAS antes de que funcione la
recuperación plana, y cualquier resultado del preprint que use la capacidad de Qwen como propia.

## Pendiente de la etapa anterior

| | Tarea | Quién |
|---|---|---|
| [ ] | Conversar 10 minutos con `chat` y anotar en `docs/notas-chat.md` las 5 respuestas que más molesten | Franco |
| [ ] | Sorprenderse al cambiar de tema | Claude |
| [ ] | Guardar entre sesiones cuántos elogios espera | Claude |
| [ ] | Deliberación modulada: datos en español y LoRA (`docs/superpowers/plans/2026-12-26-deliberacion-modulada.md`) | Franco y Claude |
