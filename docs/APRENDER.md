# Aprender Tiznara siguiendo una coma

¿Cómo decide el motor que después de «Once upon a time» viene una coma? Abre la [referencia de Stories15M](../reference/stories15M-q4_0-greedy.json). El último ID de entrada es `931` y el primero generado es `29892`. Entre esos dos enteros transcurre casi todo lo que queremos entender. No hace falta descargar pesos ni ejecutar el programa.

**Primera lectura:** sigue el dibujo, haz las cuentas del [modelo de bolsillo](BOLSILLO.md) y vuelve al código. **Segunda lectura:** abre las funciones enlazadas. Dentro de cada módulo busca el nombre indicado; no hace falta leer el fichero de arriba abajo.

1. [Del texto al ID](#del-texto-al-id) · qué se carga y qué se reinicia.
2. [Del ID al vector](#del-id-al-vector) · números, filas y productos.
3. [Dentro de una capa](#dentro-de-una-capa) · qué recuerda y qué transforma.
4. [Del vector a la coma](#del-vector-a-la-coma) · predicción y generación.
5. [Del disco a la memoria](#del-disco-a-la-memoria) · GGUF y cuantización.
6. [El salto a LFM3](#el-salto-a-lfm3) · qué cambia y cómo comprobarlo.

```text
Al abrir un modelo   GGUF ──► configuración + vocabulario + pesos (se reutilizan)
Cada entrada         texto ──► IDs; crear estado vacío con posición 0
Cada ID                        │
                       buscar una fila del embedding
                               │
                     ┌─► RMS → atención con memoria KV → sumar a x
             6 capas │   RMS → red FFN                 → sumar a x
                     └── repetir con los pesos de la capa siguiente
                               │
                       RMS final → clasificador → 32 000 puntuaciones
                               │
Si queda entrada     consumir el siguiente ID conocido, no el predicho
Si se acabó          elegir el máximo → ¿fin? → si no, guardar el ID
                     y, si falta otra predicción, usarlo como entrada
Al mostrar           IDs generados ──► texto
```

## Del texto al ID

**Una vez por modelo.** Sigue [OpenModel y OpenStories15M](../src/Sources/ModelSelection.twin#L11) → [LoadStoriesGguf](../src/Sources/Gguf.twin#L103). La configuración da los tamaños, el vocabulario relaciona piezas con enteros y los pesos son los números aprendidos durante el entrenamiento. Inferir es usarlos, no modificarlos.

**Una vez por entrada.** [ContinuePrompt](../src/Sources/Generation.twin#L46) llama a [EncodePrompt → EncodeStoriesSpm](../src/Sources/Tokenizer.twin#L79). Para Stories15M, `Once upon a time` se representa primero como `▁Once▁upon▁a▁time`. Se fusionan símbolos vecinos según la puntuación del vocabulario, con desempate a la izquierda; los que quedan sin pieza se representan por bytes. Se antepone el ID de inicio (BOS). La [cola de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-vocab.cpp#L96-L205) prioriza pares; twinBASIC recorre los tramos enlazados por `following()` para encontrar el mejor. La puntuación de una fusión no es una predicción de la red.

| Misma frase | IDs de entrada |
| --- | --- |
| [Stories260K](../LEEME.txt#L45-L46) | `1 403 407 261 378` |
| [Stories15M](../reference/stories15M-q4_0-greedy.json) | `1 9038 2501 263 931` |
| [LFM3, referencia con BOS explícito](../reference/lfm3/lfm3-q4_0-io.json) | `124894 13641 3879 267 893` |

Un token puede contener parte de una palabra, un espacio o un signo. Su ID es un índice local, no una medida de significado. `/ids` evita el tokenizador: si con los IDs correctos se obtiene la continuación esperada pero con texto no, empieza por comparar la primera fila de números que imprime la consola. [Prueba de vocabulario y consola](../tools/verificar_stories15m.py).

## Del ID al vector

En [InitSequence y Forward](../src/Sources/Transformer.twin#L10), `state` guarda el pasado de **esta** entrada. Al llegar a `931`, `state.Position = 4`: ya se consumieron cuatro IDs. [`ReadEmbeddingRow`](../src/Sources/Transformer.twin#L91) busca una fila de 288 números. Si el embedding está expandido, la fila empieza a `931 × 288 = 268128` elementos de su base. No se multiplican las 32 000 filas por el ID.

Un **canal** es una coordenada del vector; una **matriz** es una colección de filas. [`MatVecSingle`](../src/Sources/Transformer.twin#L139) produce un número por fila. En twinBASIC `0 To 2` incluye el 2; `UBound` devuelve el último índice, no el tamaño. Prueba con este ejemplo inventado:

```text
       filas de W       x          productos por fila
       [ 1  0 -1 ]   [ 2 ]         1·2 + 0·1 − 1·3 = −1
 W x = [ 2  1  0 ] × [ 1 ]   →     2·2 + 1·1 + 0·3 =  5
       [ 0 -1  2 ]   [ 3 ]         0·2 − 1·1 + 2·3 =  5
```

La segunda fila empieza en `offset + 1 × 3`. En GGML, `ne[0]` cuenta los elementos contiguos de la fila. En el [grafo Llama](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp) hay operaciones sobre tensores; para un solo token, una proyección se puede leer como dos bucles (fila y columna), no como una transposición. [Cómo se coteja la distribución de los tensores de Stories260K](../tools/verificar_mapeo_stories.py).

## Dentro de una capa

Sigue el `For layer` de [Forward](../src/Sources/Transformer.twin#L21). `x` tiene 288 canales al entrar y al salir. Dentro de la capa hay dos preguntas distintas: ¿qué información traer de las posiciones anteriores y la actual?, y ¿cómo transformar lo reunido en esta posición?

### 1. Mezclar posiciones: atención

- **RMSNorm.** [`RmsNormalize`](../src/Sources/Transformer.twin#L155) divide cada canal por `√(media(x²) + ε)` y multiplica por su peso aprendido. No resta la media de `x`. En Stories15M, `ε = 0,00001` evita dividir por cero. Se normaliza una copia para conservar `x` en la suma posterior.
- **Q, K, V.** Tres matrices aplicadas al mismo vector producen una consulta (qué busco), una clave (cómo encontrarme) y un valor (qué aporto). En Stories15M cada vector se divide en seis cabezas de 48 canales.
- **Posición.** [`ApplyRoPE`](../src/Sources/Transformer.twin#L169) gira pares consecutivos en Q y K; V no gira. Al comparar dos vectores rotados importa la diferencia de ángulos. La K se guarda ya girada para no volver a hacerlo en cada paso. [Grafo C++](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L99-L159) · [pares en GGML](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ops.cpp#L6565-L6573).
- **Memoria KV.** Para cada capa se escriben K y V de la posición 4 antes de leer las posiciones 0 a 4. No hace falta guardar consultas antiguas. El límite `To state.Position` implementa la causalidad: no se lee el futuro, aunque haya espacio reservado.
- **Mezcla.** [`Attention`](../src/Sources/Transformer.twin#L185) calcula `Q·K / √48` por posición y cabeza. [`Softmax`](../src/Sources/Transformer.twin#L222) resta el máximo, aplica exponenciales y divide por la suma. Así se obtienen pesos que suman 1 sin exponenciar números positivos enormes. La suma ponderada de V da 48 números por cabeza. Juntarlos, proyectarlos y sumarlos a `x` produce el primer **residual**: la capa añade una corrección en lugar de reemplazar el vector.

### 2. Transformar canales: FFN

Se normaliza el nuevo `x`. Dos proyecciones, `Gate` y `Up`, pasan de 288 a 768 canales. Cada canal calcula `SiLU(gate) × up`, donde `SiLU(g) = g / (1 + exp(−g))`. `Down` devuelve 288 números para poder sumarlos a `x`. Esta red no consulta otras posiciones. En el [grafo de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp) busca `build_ffn`; en BASIC busca el bucle que sobrescribe `gate(channel)`. La rama anterior ya no necesita ese espacio.

**Pausa para calcular:** [haz las dos pasadas de una capa a mano](BOLSILLO.md). Para el modelo real, [VerifyLogits](../src/Sources/Main.twin#L250) y el [verificador de Stories15M](../tools/verificar_stories15m.py) contrastan la salida conjunta; no son pruebas aisladas de cada bucle.

## Del vector a la coma

Tras seis capas, otra RMSNorm prepara el vector para el clasificador. Es un producto de 32 000 filas por 288 columnas. Esta vez **sí** necesitamos todas las filas: cada una puntúa un ID posible. En Stories15M existe `output.weight`; [la regla de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L34-L45) es reutilizar el embedding solo si falta esa matriz.

Un **logit** es una puntuación sin normalizar. [BestToken](../src/Sources/Main.twin#L307) conserva el índice del máximo. Usar softmax aquí no cambiaría el orden; en atención sí hacen falta los pesos de la mezcla. Mira [los datos originales](../reference/stories15M-q4_0-greedy.json):

| Posición | ID consumido | Máximo de los logits | Decisión de la consola |
| ---: | ---: | ---: | --- |
| 0 | 1 | 9038 | Aún hay entrada: usar el segundo ID dado. |
| 1 | 9038 | 2501 | Seguir leyendo. |
| 2 | 2501 | 263 | Seguir leyendo. |
| 3 | 263 | 931 | Seguir leyendo. |
| 4 | 931 | 29892 | Guardar la coma. |
| 5 | 29892 | 727 | Guardar la siguiente pieza si queda presupuesto. |

Aquí coinciden las primeras predicciones y la entrada. **Aunque no coincidieran**, [ContinuePrompt](../src/Sources/Generation.twin#L46) usaría los IDs del usuario. A partir de la coma la elección es del modelo. [DecodeTokens](../src/Sources/Tokenizer.twin#L213) reconstruye el texto. El [verificador](../tools/verificar_stories15m.py) compara tanto los IDs como la continuación.

**Ejercicio.** Si solo pides tres piezas y no aparece el fin de secuencia, ¿cuántas veces se llama a `Forward`? **Solución:** 5 + 2 = 7. El quinto paso ya predice la primera pieza. No se realimenta la última porque no se pide una cuarta.

## Del disco a la memoria

Ahora vuelve al principio. **GGUF es un contenedor**, no una precisión. Contiene metadatos (por ejemplo, el ancho), descriptores de tensores (nombre, forma, tipo y desplazamiento) y datos. Un desplazamiento de tensor se mide desde el comienzo alineado de la zona de datos, no desde el primer byte del archivo. [Lector GGUF de referencia](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/gguf.cpp) · [lectura y decodificación en twinBASIC](../src/Sources/Gguf.twin#L768).

Un byte tiene ocho bits. `Byte` representa 0…255, `Long` es un entero de 32 bits con signo y `Single` es un número de coma flotante de 32 bits. No todos los decimales caben exactamente. En un producto largo, cambiar el orden de las sumas puede cambiar el último decimal incluso sin cambiar los pesos.

| Tipo almacenado | Qué leer | Qué hace Tiznara |
| --- | --- | --- |
| F32 | 4 bytes por número | Usa `Single`. |
| F16 | 2 bytes: signo, exponente y fracción | `FiniteHalf` interpreta los bits finitos. Ampliar a `Single` no recupera la precisión perdida al guardar. |
| Q4_0 | 32 pesos en 18 bytes | `DecodeQ4Block`: escala F16 y 16 bytes con dos códigos de 4 bits cada uno. |
| Q8_0 | 32 pesos en 34 bytes | `DecodeQ8Block`: escala F16 y 32 enteros con signo. El byte 255 representa −1, no 255. |
| Q6_K | 256 pesos en 210 bytes | `DecodeQ6KBlock`: unir 4 bits bajos y 2 altos por código; aplicar `escala × subescala con signo × (código − 32)`. |

**Ejercicio de lectura.** En Q4_0, si la escala es `0,5` y el primer byte después de ella es `0xB3`, ¿qué valores se reconstruyen? El código bajo es 3 y el alto es 11. El peso 0 vale `(3 − 8) × 0,5 = −2,5`; el peso **16**, no el 1, vale `(11 − 8) × 0,5 = 1,5`. Comprueba el orden en [GGML](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-quants.c) y en `DecodeQ4Block`.

En [MatVec](../src/Sources/Transformer.twin#L107), una ubicación no negativa cuenta elementos de `Data()`. Una negativa codifica un desplazamiento en bytes de `PackedQ4()` mediante `Not`: el byte 0 se etiqueta como −1 y `Not (−1)` recupera 0. Así cabe distinguir las dos reservas sin confundir sus comienzos. En modo compacto, una fila de 288 pesos Q4_0 ocupa `9 × 18 = 162` bytes frente a `288 × 4 = 1152` expandidos. Se ahorra memoria, pero se repite la decodificación.

**Cómo comprobarlo:** [F16](../tools/verificar_stories_f16.py), [Q4_0](../tools/verificar_stories_q4_0.py), [Q8_0 y Q6_K](../tools/verificar.ps1) y [compacto frente a expandido](../tools/verificar_q4_compacto.py). No confundas dos preguntas: si se desempaqueta igual y se suma en el mismo orden buscamos igualdad exacta; si otro motor cuantiza también las activaciones, comparamos errores y ganadores con las [referencias adecuadas](RECURSOS.md#referencia-stories15m-q4_0).

## El salto a LFM3

Sigue [GenerateLfm3](../src/Sources/Lfm3Console.twin#L85) → [ForwardLfm3](../src/Sources/Lfm3Forward.twin#L64). Se conserva la idea de consumir un ID y actualizar el estado. Cambia qué se guarda. En los pasos intermedios de entrada, `predict = False` evita calcular 128 000 logits que nadie leerá. No se salta ninguna capa.

| Dónde mirar | Cambio respecto a Stories | Cómo contrastarlo |
| --- | --- | --- |
| [EncodeLfm3](../src/Sources/Lfm3Tokenizer.twin#L47) | BPE de bytes con segmentación Unicode, no las fusiones SentencePiece de Stories15M. Texto y chat tampoco preparan la misma entrada. | [Tokenizador](../tools/verificar_lfm3_tokenizer.py) y [consola](../tools/verificar_lfm3_consola.py) |
| [Lfm3ShortConv](../src/Sources/Lfm3Forward.twin#L134) | En 13 capas, [el operador C++](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/lfm-base.cpp#L7-L65) separa B, C y X. Cada canal filtra seis productos B×X pasados y el actual, multiplica por C y conserva los seis últimos B×X. No guarda las salidas filtradas. | [Capa 0](../src/Sources/Lfm3ConvChecks.twin) |
| [Lfm3AttentionLayer](../src/Sources/Lfm3Attention.twin#L24) | En las otras 11 capas, [la atención](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/lfm3.cpp#L101-L134) normaliza Q y K por cabeza, gira pares separados por 64 canales y comparte cada pareja KV entre cuatro consultas. Una ventana de 256 no recorta un contexto de 128, pero sus frecuencias difieren de las globales. | [Capas 2 y 4](../src/Sources/Lfm3AttentionChecks.twin) |
| [FinishLfm3Block y ForwardLfm3](../src/Sources/Lfm3Forward.twin#L158) | [El bloque](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/lfm3.cpp#L151-L207) normaliza también las correcciones **antes** de sumarlas. Sin `output.weight`, el clasificador comparte el embedding [Q6_K](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-quants.c#L1949-L1977) expandido a `Single`. | [Recorrido completo](../src/Sources/Lfm3ForwardChecks.twin) |

**Para investigar un fallo**, compara primero IDs, después la fila de entrada y luego la primera capa que difiere. Si solo falla a partir del segundo token, inspecciona el historial y la posición antes de culpar al clasificador. Las [trazas de LFM3](LFM3.md) permiten distinguir el error de una rama del efecto acumulado en los logits.

**Para pensar en velocidad**, vuelve a la diferencia entre leer una fila y multiplicarlas todas. Cuenta qué operaciones se repiten por capa y cuáles por predicción. Eso da una hipótesis; decidir qué optimizar exige [mediciones independientes](MEDICIONES.md#perfil-por-operación-lfm3). La ruta escalar es el punto de comparación.

[Volver al estado del proyecto](../DESARROLLO.md)
