# Modelos de prueba de Tiznara

Git no incluye los pesos ni los vocabularios. Después de clonar el repositorio, guarda las descargas en esta carpeta con los nombres indicados.

## Stories260K (inglés)

| Nombre aquí | Descarga |
| --- | --- |
| `stories260K.bin` | [Checkpoint FP32 de Karpathy](https://huggingface.co/karpathy/tinyllamas/resolve/cbffbc9/stories260K/stories260K.bin) |
| `tok512.bin` | [Vocabulario de 512 tokens](https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da/stories260K/tok512.bin) |
| `stories260K.gguf` | [GGUF de ggml-org](https://huggingface.co/ggml-org/tiny-llamas/resolve/6e091d8/stories260K.gguf) |

Para la consola `--stories-gguf` basta con `stories260K.gguf`: contiene los pesos y el vocabulario. La consola v0 usa `stories260K.bin` y `tok512.bin`. Conserva los tres para las pruebas de paridad. Las huellas SHA-256 están en [Recursos](../docs/RECURSOS.md#integridad).

### Stories260K mixto F16/F32

Desde la raíz, `python tools/preparar_stories_f16.py` genera `models/stories260K-f16.gguf` a partir del GGUF F32 fijado arriba. Conserva el vocabulario y los vectores de normalización F32; redondea las matrices a F16. `--stories-gguf-f16` abre esta variante y `--test-gguf-f16` coteja sus logits. La [referencia y su regeneración](../docs/RECURSOS.md#referencia-f16) explican cómo separar el redondeo del error del motor.

### Stories260K mixto Q4_0/F32

Compila el codec de [GGML](../docs/RECURSOS.md#referencia-q4_0) y ejecuta `python tools/preparar_stories_q4_0.py <ruta-al-codec>` desde la raíz. Genera `models/stories260K-q4_0.gguf` a partir del GGUF F32 de arriba; conserva el vocabulario, los vectores de norma y las cinco matrices `ffn_down` de 172 columnas. El resto de matrices pasa a Q4_0, cuyos bloques no pueden cruzar la fila. `--stories-gguf-q4_0` abre esta variante.

## cero-micro-es base (español)

Guarda [model.safetensors](https://huggingface.co/Jhonic/cero-micro-es/resolve/dd4e7664d1e852f5d8c7b592af7437372c95c12d/base/model.safetensors) y [tokenizador.json](https://huggingface.co/Jhonic/cero-micro-es/resolve/dd4e7664d1e852f5d8c7b592af7437372c95c12d/base/tokenizador.json) en `originales-cero/`, junto a esta carpeta, y ejecuta con Python desde la raíz del repositorio:

```powershell
python .\tools\convertir_cero_micro.py .\originales-cero .
```

El [conversor](../tools/convertir_cero_micro.py) genera `models/cero-micro-es.bin` y `models/tok-cero.bin` sin dependencias adicionales. Los logits de referencia ya están versionados; para regenerar los de Cero, instala NumPy y añade `--reference`. [Modelo base y licencia MIT](https://huggingface.co/Jhonic/cero-micro-es/tree/dd4e7664d1e852f5d8c7b592af7437372c95c12d/base).

Con los cinco archivos de modelos en su sitio, sigue la [guía de compilación y verificación](../docs/COMPILAR.md).
