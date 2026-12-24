# Personalidad: ánimo, memoria y voz

**Estado:** aprobado el 2026-12-24. Sigue a `2026-12-24-embeddings-v1-design.md`.

## Objetivo
Un personaje con el que Franco conversa por texto en la terminal. Su ánimo,
hecho de neurotransmisores, cambia cómo responde; aprende de lo que Franco le
dice y recuerda entre sesiones. Es un proyecto para aprender: Franco escribe
las piezas centrales y hace los cálculos en papel antes de programarlas.

## Metas
- Conversar por texto, con respuestas que cambian según su ánimo.
- Carácter sereno en reposo.
- El ánimo cambia con lo que se le dice, con "bien"/"mal" y con comandos.
- Vuelve a la calma un poco con cada mensaje, no con el reloj.
- "Bien" refuerza su última respuesta; los recuerdos se guardan en un archivo
  y él puede consultarlos en cualquier momento.
- Duerme y consolida lo que vivió.

## Fuera de alcance por ahora
- Tarjeta gráfica: todo corre en la CPU (Ryzen 5 5600G, 12 hilos).
- Hablar con fluidez de adulto: la voz propia será torpe al principio.
- Modificar los vectores de Wikipedia: lo aprendido va en una capa aparte.

## Anti-metas
- Que responda siempre igual, aunque su ánimo cambie.
- Que un solo mensaje lo deje alterado para siempre.
- Que su comportamiento no se pueda explicar a partir de sus niveles.

## Organización del ánimo (alternativa B)
Se consideraron tres formas:
- **A. Todo en R8**, con una matriz de 8×8. Uniforme, pero 64 números difíciles
  de interpretar.
- **B. Rápidos en R4 y lentos por encima (elegida).**
- **C. Solo R4.** La más simple, pero deja fuera el cortisol y el sueño.

**Rápidos** (el ánimo del momento, ya en `src/mood.hpp`): dopamina, serotonina,
noradrenalina y acetilcolina, en un vector de R4. Una matriz `M` de 4×4 dice
cómo influye cada uno en los demás en cada mensaje.

**Lentos:** cambian poco y mueven las bases de los rápidos.
- Cortisol: el estrés acumulado sube la base de la noradrenalina y baja la de la serotonina.
- Oxitocina: el apego hace que se calme antes con Franco.
- GABA: amortigua todos los empujones.
- Melatonina: sube con cada mensaje y, al llegar al máximo, duerme y consolida.

Bases serenas de los rápidos: dopamina 0,5, serotonina 0,7, noradrenalina 0,3 y
acetilcolina 0,5. Ritmos de calma elegidos por Franco: 0,08, 0,05, 0,12 y 0,10.

## Efecto en las respuestas
- Noradrenalina: temperatura del sorteo, `P(palabra) ∝ exp(puntaje / T)`.
- Serotonina: cuántos mensajes anteriores entran al contexto.
- Acetilcolina: cuánto pesan sus recuerdos frente a Wikipedia.
- Dopamina: favorece las asociaciones reforzadas.

## Etapas
| Etapa | Qué gana | Franco | Claude |
|---|---|---|---|
| 0 | Muestreo negativo definitivo | `build_negative_table` | Conectarlo en `train.cpp` |
| 1 | `set`, `status`, respuestas sorteadas | Matriz 4×4, lentos, softmax | Comandos, pruebas, guardar estado |
| 2 | Tono, "bien"/"mal", recuerdos, dormir | Dopamina como sorpresa, consolidación | Direcciones de tono, archivo de recuerdos |
| 3 | Habla con frases propias | La red: capas y gradientes | Datos con formas reales y diálogos |
| 4 | Dos personalidades, gráficos, más dimensiones | A elegir | El resto |

Cada etapa termina con algo que se puede probar y con su commit. Las etapas 1 y
2 responden con palabras y asociaciones, antes de que exista la voz.

## Decisiones abiertas (etapa 3)
- **Texto de la voz:** debe usar formas reales ("comió", no "comer"). El texto
  limpio sin reducir ya está en el servidor (`~/src/wikipedia/clean/`).
- **Diálogos:** Wikipedia no conversa; hace falta otra fuente de texto.
- **Tipo de red:** ventana fija de palabras, recurrente o transformer pequeño.

## Lo que queda al constructor
Formato del archivo de recuerdos y de estado, valores iniciales de la matriz
`M`, lista de palabras para las direcciones de tono y umbrales de sorpresa.
