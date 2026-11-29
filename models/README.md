# Modelos de prueba de Tiznara

Git no incluye los pesos ni los vocabularios. Después de clonar el repositorio, guarda las descargas en esta carpeta con los nombres indicados.

## Stories260K (inglés)

| Nombre aquí | Descarga |
| --- | --- |
| `stories260K.bin` | [Checkpoint FP32 de Karpathy](https://huggingface.co/karpathy/tinyllamas/resolve/cbffbc9/stories260K/stories260K.bin) |
| `tok512.bin` | [Vocabulario de 512 tokens](https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da/stories260K/tok512.bin) |
| `stories260K.gguf` | [GGUF de ggml-org](https://huggingface.co/ggml-org/tiny-llamas/resolve/6e091d8/stories260K.gguf) |

Para la consola `--stories-gguf` basta con `stories260K.gguf`: contiene los pesos y el vocabulario. La consola v0 usa `stories260K.bin` y `tok512.bin`. Conserva los tres para las pruebas de paridad. Las huellas SHA-256 están en [Recursos](../docs/RECURSOS.md#integridad).

## cero-micro-es base (español)

Guarda [model.safetensors](https://huggingface.co/Jhonic/cero-micro-es/resolve/dd4e7664d1e852f5d8c7b592af7437372c95c12d/base/model.safetensors) y [tokenizador.json](https://huggingface.co/Jhonic/cero-micro-es/resolve/dd4e7664d1e852f5d8c7b592af7437372c95c12d/base/tokenizador.json) en `originales-cero/`, junto a esta carpeta, y ejecuta con Python desde la raíz del repositorio:

```powershell
python .\tools\convertir_cero_micro.py .\originales-cero .
```

El [conversor](../tools/convertir_cero_micro.py) genera `models/cero-micro-es.bin` y `models/tok-cero.bin` sin dependencias adicionales. Los logits de referencia ya están versionados; para regenerar los de Cero, instala NumPy y añade `--reference`. [Modelo base y licencia MIT](https://huggingface.co/Jhonic/cero-micro-es/tree/dd4e7664d1e852f5d8c7b592af7437372c95c12d/base).

Con los cinco archivos de modelos en su sitio, sigue la [guía de compilación y verificación](../docs/COMPILAR.md).
