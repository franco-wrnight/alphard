# Atención en Alphard

**Estado:** decisiones tomadas el 2026-12-24. Paso previo a la red generativa.

## Objetivo
Antes de mover el ánimo y responder, Alphard decide qué palabras del mensaje
importan más, considerando también lo que venían hablando.

## Lo que mostró la simulación con los vectores reales
- **√d aplana todo:** con vectores de largo 1, `q·k/√100` queda en [−0,1; 0,1] y el
  softmax da 0,14 a cada una de 7 palabras. Por eso las palabras entran escaladas por √d.
- **La auto-atención sin entrenar no elige:** con W = I es simétrica; en "¿qué opinas
  del fútbol?" da opinar 0,50 y fútbol 0,50. Distingue recién con W entrenadas (red generativa).
- **La posición tapa el significado** si no se escala: su vector mide √(d/2) ≈ 7,07.
- **Una pregunta externa sí elige hoy:** con Q = contexto deportivo, fútbol 0,78; con
  contexto de guitarra, fútbol 0,23. Castiga los temas nuevos, por eso Q se mezcla con el mensaje.

## Decisiones
| Decisión | Elegido | Alternativas descartadas |
|---|---|---|
| Forma | Dos cabezas: auto-atención y pregunta externa | Solo auto-atención (sin efecto hasta entrenar); solo pregunta externa (no prepara la red generativa) |
| Foco τ | Acetilcolina | Noradrenalina (ya controla la temperatura de la respuesta); combinación |
| Tema nuevo | Serotonina mantiene el hilo, noradrenalina lo rompe | Siempre lo nuevo; siempre el hilo |
| Lugar | Dentro de `Mind`, que se construye antes | Directo en `chat.cpp` |

## Ecuaciones
Notación: n palabras, d = 100, `e_i` el vector de la palabra i (largo 1).

**Codificación de posición** (Vaswani et al., 2017), para i = 0…n−1 y k = 0…d/2−1:

    p_i[2k]   = sin(i / 10000^(2k/d))
    p_i[2k+1] = cos(i / 10000^(2k/d))

Cada `p_i` mide √(d/2).

**Entrada** de la auto-atención: el significado escalado a largo √d y la posición
escalada al 10 % de eso:

    x_i = √d · e_i + 0,1 · √2 · p_i

**Proyecciones** (W vacía = identidad):

    Q = X·W_Q    K = X·W_K    V = X·W_V

**Atención con producto punto escalado y temperatura:**

    S_ij = (q_i · k_j) / (√d_k · τ)
    A_ij = exp(S_ij − max_j S_ij) / Σ_j exp(S_ij − max_j S_ij)
    Y    = A·V

**Cabeza 1, auto-atención:** Q, K, V salen de X. La importancia de cada palabra es
cuánto la miran las demás: `c_j = (1/n) Σ_i A_ij`.

**Cabeza 2, pregunta externa:** una sola pregunta, `Q = [√d · q]`, con

    q = normalizar((1 − λ)·contexto + λ·mensaje)
    λ = clamp(0,5 + (noradrenalina − base_NA) − (serotonina − base_SER) + 0,5·sorpresa, 0, 1)

K = V = palabras del mensaje escaladas por √d, sin posición. Sus pesos: `b_j = A_0j`.

**Combinación:** una palabra pesa si ambas cabezas la miran:
`w_j = c_j · b_j / Σ_k c_k · b_k`. Mientras W sea la identidad, `c` es casi pareja y manda `b`.

**Foco según la acetilcolina:** `τ = 2^(4 · (0,5 − acetilcolina))`. En reposo (0,5)
τ = 1; con 1, τ = 0,25 (foco agudo); con 0, τ = 4 (difuso).

**Uso de los pesos:** el vector del mensaje pasa a ser `normalizar(Σ_j w_j e_j)`, con el
peso por rareza que ya tenía cada palabra. El tono no usa la atención (decidido el
2026-12-25): al probar el chat, con contexto deportivo "el partido estuvo horrible" daba a
*horrible* un peso de 0,06 (0,00 con acetilcolina 1) y el tono salía positivo. La atención
decide de qué trata el mensaje; el tono escucha todas las palabras.

## Interfaz de `src/attention.hpp`
```cpp
using Matrix = std::vector<std::vector<double>>;   // una fila por palabra

// Franco
Matrix positional_encoding(std::size_t n, std::size_t d);
Matrix project(const Matrix& x, const Matrix& w);  // x·W; w vacía = copia de x
struct Attention { Matrix weights; Matrix output; };
Attention scaled_dot_attention(const Matrix& q, const Matrix& k, const Matrix& v, double tau);

// Claude
std::vector<double> column_importance(const Matrix& weights);
std::vector<double> combine_heads(const std::vector<double>& c, const std::vector<double>& b);
```
`scaled_dot_attention` lanza `std::invalid_argument` si τ ≤ 0, si alguna matriz está
vacía, si q y k tienen distinto número de columnas o si k y v tienen distinto número
de filas. q puede tener otro número de filas que k: así sirve para ambas cabezas.

`Mood::attention_temperature()` (Claude) aplica la fórmula del foco.

## Fuera de alcance
Entrenar W_Q, W_K y W_V: llega con la red generativa, que da el objetivo para hacerlo.
