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

Compila el codec de [GGML](../docs/RECURSOS.md#referencia-q4_0) y ejecuta `python tools/preparar_stories_q4_0.py <ruta-al-codec>` desde la raíz. Genera `models/stories260K-q4_0.gguf` a partir del GGUF F32 de arriba; conserva el vocabulario, los vectores de norma y las cinco matrices `ffn_down` de 172 columnas. El resto de matrices pasa a Q4_0, cuyos bloques no pueden cruzar la fila. `--stories-gguf-q4_0` expande todos los pesos a `Single`; `--stories-gguf-q4_0-compact` conserva los bloques Q4_0 del mismo archivo en memoria.

## Stories15M mixto Q4_0/Q8_0/F32 (inglés)

Guarda [stories15M-q4_0.gguf](https://huggingface.co/ggml-org/models-moved/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories15M-q4_0.gguf) (19.077.344 bytes) en esta carpeta. Es la variante little-endian de ggml-org, revisión `499bc8821c6b12b4e53c5bffcb21ec206f212d81`. No usar la variante `-be`.

```powershell
Get-FileHash .\models\stories15M-q4_0.gguf
```

SHA-256 esperado, igual al [OID LFS publicado](https://huggingface.co/api/models/ggml-org/models-moved/tree/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas): `66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739`.

Inicia con `--stories15m` o cambia con `/modelo stories15m`. La consola necesita solo este GGUF; el contexto es de 128 tokens. `--test-stories15m` compara los logits con [las dos referencias CPU de llama.cpp](../docs/RECURSOS.md#referencia-stories15m-q4_0). Con `--stories15m-compact` (o `/modelo stories15m-compact`), solo Q4_0 se conserva empaquetado en RAM: el clasificador Q8_0 y los vectores F32 se cargan como `Single`.

## LFM3-1.7B Q4_0 (texto, referencia)

Guarda [LFM3-1.7B-Q4_0.gguf](https://huggingface.co/ss-lab/LFM3-1.7B-GGUF/resolve/c63dfb216c89aa0d51b22ba282eae0f72d4b6fa7/LFM3-1.7B-Q4_0.gguf) con ese nombre en esta carpeta. Es la conversión directa desde F16 de ss-lab, revisión `c63dfb216c89aa0d51b22ba282eae0f72d4b6fa7`, no el Q4_0 QAD oficial. Tamaño: 1.049.615.648 bytes. Comprueba con `Get-FileHash .\models\LFM3-1.7B-Q4_0.gguf`: SHA-256 `a1b6f16392ee422327ba852945195320f3ef449e9f1ef9c057a20dc6936559de`.

Ejecuta `--lfm3` en el EXE x64 para continuación de texto o chat de un turno en CPU, con contexto 128. La consola lee pesos y vocabulario del mismo GGUF; necesita 6 GiB libres de RAM y de margen de compromiso. `--gguf` solo lo inspecciona. Consulta los [comandos de consola](../LEEME.txt) y la [auditoría y las referencias](../docs/LFM3.md). El modelo completo es una descarga local y está sujeto a la [licencia LFM](../reference/lfm3/LICENSE-LFM.txt).

## cero-micro-es base (español)

Guarda [model.safetensors](https://huggingface.co/Jhonic/cero-micro-es/resolve/dd4e7664d1e852f5d8c7b592af7437372c95c12d/base/model.safetensors) y [tokenizador.json](https://huggingface.co/Jhonic/cero-micro-es/resolve/dd4e7664d1e852f5d8c7b592af7437372c95c12d/base/tokenizador.json) en `originales-cero/`, junto a esta carpeta, y ejecuta con Python desde la raíz del repositorio:

```powershell
python .\tools\convertir_cero_micro.py .\originales-cero .
```

El [conversor](../tools/convertir_cero_micro.py) genera `models/cero-micro-es.bin` y `models/tok-cero.bin` sin dependencias adicionales. Los logits de referencia ya están versionados; para regenerar los de Cero, instala NumPy y añade `--reference`. [Modelo base y licencia MIT](https://huggingface.co/Jhonic/cero-micro-es/tree/dd4e7664d1e852f5d8c7b592af7437372c95c12d/base).

Con los cinco archivos de modelos en su sitio, sigue la [guía de compilación y verificación](../docs/COMPILAR.md).
