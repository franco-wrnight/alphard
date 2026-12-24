# Embeddings en español, versión 1

**Estado:** plan aprobado el 2026-12-24.

## Objetivo
Reemplazar los vectores aleatorios por vectores aprendidos de la Wikipedia en
español, para encontrar palabras parecidas, resolver analogías y aprender cómo
funciona el entrenamiento. Es la primera versión de un modelo que va a crecer.

## Decisiones tomadas
- Entrenar en 100 dimensiones y bajar a 3 con PCA. Se guardan ambas versiones.
- Los ejes de R3 no tendrán nombre: son las direcciones de mayor variación.
- Wikipedia completa, guardada solo en el servidor (`debian`, por Tailscale).
- Las formas se reducen a su base: "comió" cuenta como "comer".
- Las palabras con muy pocas apariciones quedan fuera (mínimo inicial: 20).
- Franco escribe la sigmoide, la pérdida y la actualización de gradientes.
  Claude hace descarga, limpieza, lectura, hilos y pruebas.

## Alternativas consideradas
- **Entrenar directo en 3D:** más simple, pero con peores vecinos y analogías.
- **Ejes con nombre (bueno/malo, etc.):** legibles, pero exigen puntuaciones
  hechas a mano y no capturan temas.
- **100D y luego PCA (elegida):** buenos vecinos en 100D y vista en 3D. Al bajar
  a 3D se pierde detalle, así que `nearest` y `analogy` usan 100D.

## Recorrido
1. **Descarga** (servidor): 5,46 GB comprimidos, con verificación.
2. **Limpieza** (servidor): se lee comprimido, se quita el marcado, se pasa a
   minúsculas, se reduce a la forma base y se deja solo `palabras_es.txt`.
3. **Corpus** (servidor -> PC): cada palabra como un número.
4. **Entrenamiento** (PC, C++): skip-gram con muestreo negativo. Ventana 5,
   5 negativos. Matrices continuas de `float`.
5. **PCA** (PC, C++): de 100D a 3D.
6. **Consola**: `nearest` y `analogy`.

Primero se recorre todo con una porción pequeña y después con el total.

## Conectores
Palabras como "de", "la", "que" no se entrenan en esta versión, pero no se
borran del corpus: se marcan y el entrenamiento las salta. Cada palabra tiene:

    struct WordInfo {
        std::string word;
        std::uint64_t count = 0;
        bool is_connector = false;
    };

Para cada conector se guarda además qué palabras aparecen a su izquierda y a su
derecha, y cuántas veces. Así, una versión futura puede usarlos o entrenarlos
sin volver a procesar Wikipedia. La lista de conectores es un archivo editable.

## Cómo se mide
Unas 30 parejas y 20 analogías fijadas antes de entrenar, comparadas con los
vectores aleatorios. Los gradientes se comparan con uno numérico.

## Límites conocidos
- Las formas ambiguas ("vino") se asignan a una sola base.
- Un vector por palabra: "banco" mezcla sus significados.
- Los antónimos suelen quedar cerca, porque aparecen en contextos parecidos.
