# Desarrollo de Tiznara

## Estado y siguiente hito

Verificado en Windows x64 con twinBASIC beta 1049 el 29 de noviembre de 2026. Se importó `src` y un EXE nuevo compilado en una carpeta temporal pasó las cuatro comprobaciones del motor y la paridad de generación en consola antes de actualizar los artefactos locales. [Procedimiento](docs/COMPILAR.md)

| Modelo | Checkpoint y vocabulario | Modelo y prueba de logits |
| --- | --- | --- |
| Stories260K, inglés | `models/stories260K.bin` y `models/tok512.bin` | Llama 2, 5 capas, ancho 64, 8 cabezas de consulta y 4 de clave/valor, 512 tokens. `--test` compara 8 posiciones y 4.096 logits frente a `llama2.c`. Error máximo observado de 8,106232 × 10⁻⁶. |
| cero-micro-es base, español | `models/cero-micro-es.bin` y `models/tok-cero.bin` | 6 capas, ancho 256, 4 cabezas de consulta y 4 de clave/valor, 4.096 tokens. `--test-cero` compara 4 posiciones y 16.384 logits frente a NumPy sobre los pesos originales. Error máximo observado de 1,144409 × 10⁻⁵. |

- `--gguf <ruta>` abre el archivo sin cargar un modelo de consola y lee GGUF v2 y v3 little-endian. Muestra los escalares, el tipo y la cantidad de elementos de arrays planos y el índice de tensores. El índice conserva las dimensiones en orden GGML, el código de tipo y los desplazamientos relativos y absolutos en bytes. El comando deja los pesos en disco. Para diagnosticar archivos mal formados, los errores de inspección incluyen la posición de lectura y el ejecutable devuelve un código distinto de cero.
- `models/stories260K.gguf` es el archivo público de prueba de ggml-org, revisión `6e091d8`, de 1.185.376 bytes. Se cotejaron los 19 metadatos y los 48 tensores con `GGUFReader` de llama.cpp. Su sección de datos empieza en el byte `14176`, con alineación de 32 bytes. `token_embd.weight` tiene forma `[64 x 512]`, tipo `F32 (0)` y desplazamiento relativo cero. Se verificaron además archivos sintéticos v2 y v3 con tipos F16 y Q4_0, alineación de 64 bytes, y casos de cabeceras truncadas y desplazamientos inválidos. [Archivo de prueba](https://huggingface.co/ggml-org/tiny-llamas/blob/6e091d8/stories260K.gguf) · [Lector de referencia](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/gguf_reader.py)
- **Decisión: Stories260K, arquitectura Llama, pesos F32.** Ejecuta `python tools/verificar_mapeo_stories.py` con el EXE local y los dos modelos de prueba. La [auditoría](tools/verificar_mapeo_stories.py) compara las formas y los bytes de los 48 tensores del GGUF con los grupos del checkpoint v0. Coinciden todos, incluidas Q y K de las cinco capas. En este archivo no hay que transponer matrices ni permutar filas para el RoPE de pares consecutivos de `Forward`. En términos de GGML, `ne[0]` es la dimensión contigua: en `MatVec` corresponde al número de columnas, no al de filas.
- **Diferencias de representación:** `output.weight` es explícito en GGUF e idéntico al embedding que el checkpoint reutiliza como clasificador. El GGUF declara contexto 128, no 512 como el checkpoint: el cargador debe respetar 128. Las dos tablas RoPE históricas del checkpoint no hacen falta; `Forward` calcula los ángulos.
- **Inferencia directa comprobada:** `--test-gguf` lee los 48 tensores F32 por nombre desde el mismo archivo abierto, los agrupa por función y capa en `LlamaModel.Data` y ejecuta `Forward` sin archivo de checkpoint v0 ni vocabulario externo. Con solo el GGUF y la referencia externa: 4.096 logits, error máximo 8,106232 × 10⁻⁶, ocho ganadores correctos. Una copia truncada, un descriptor F16 y un clasificador puesto a cero fallaron con código 1 por lectura, tipo y diferencia numérica, respectivamente. `--gguf` sigue siendo solo inspección.
- **Consola GGUF comprobada:** `--stories-gguf` y `/modelo stories-gguf` seleccionan estos pesos y reutilizan `tok512.bin`. Con «Once upon a time», la ruta v0 y las dos formas de seleccionar GGUF producen los mismos cinco IDs de entrada, los mismos 64 IDs generados y el mismo texto completo. Se comprobó además que con solo el GGUF y el vocabulario externo se rechaza una entrada de 128 IDs y el siguiente prompt genera texto normalmente.
- **Siguiente hito propuesto:** comparar el vocabulario embebido (piezas, puntuaciones, tipos e IDs especiales) con el externo y usarlo sin cambiar la tokenización ni la continuación de referencia. No se ha ampliado el soporte a otros modelos ni a pesos cuantizados.

## Mapa de archivos

| Ruta | Papel |
| --- | --- |
| `src/Settings` y `src/Sources/` | Ajustes y fuentes editables. El inicio es `Sub Main` y el producto es un ejecutable de consola. |
| `Tiznara.twinproj` | Proyecto que carga twinBASIC. La importación de `src` empaqueta las fuentes en este archivo. |
| `Build/Tiznara_win64.exe` | Ejecutable de Windows x64. Busca los modelos y las referencias a partir de `App.Path` o de su directorio padre. |
| `src/Sources/Main.twin` | Selecciona inspección GGUF, prueba numérica o consola. `VerifyLogits` compara cada puntuación con tolerancia absoluta de `0.0002` y también coteja el ID ganador. |
| `src/Sources/ModelSelection.twin` | Une el checkpoint, el vocabulario y la referencia de cada modelo. Establece el epsilon RMS de Cero en `0.000001`. |
| `src/Sources/Checkpoint.twin` | Lee el formato v0 de `llama2.c`, con siete enteros de cabecera y una serie de pesos FP32. `LlamaModel` guarda el vector `Data() As Single` y sus índices por grupo de pesos. |
| `src/Sources/Gguf.twin` | Lee cabecera, metadatos y descriptores en orden. El desplazamiento absoluto es el inicio alineado de los datos más el desplazamiento relativo del descriptor. |
| `src/Sources/Transformer.twin` | `Forward` consume un ID y devuelve los logits del siguiente. Recorre RMSNorm, Q/K/V, RoPE, atención causal con caché KV, SwiGLU y proyección de salida. |
| `src/Sources/Tokenizer.twin`, `CeroTokenizer.twin`, `Generation.twin`, `ConsoleIO.twin` | Tokenización y decodificación, BPE de Cero, ciclo de generación y entrada/salida de consola en Windows. |
| `reference/`, `tools/convertir_cero_micro.py` | `stories260K-logits.bin` y `cero-micro-logits.bin` guardan los IDs y logits esperados. El conversor de Cero reordena las filas de Q y K para la convención RoPE de `Forward`. [Origen y regeneración](docs/RECURSOS.md) |
| [Transformer mínimo](ejemplos/transformer-minimo/LEEME.txt) | Ejemplo autónomo de un Transformer de una capa con pesos escritos a mano. |
