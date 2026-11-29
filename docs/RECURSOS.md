# Referencias y recuperación de modelos

## Lenguaje y herramientas

Consulta la [documentación de twinBASIC](https://docs.twinbasic.com/) para buscar instrucciones y funciones. Para pesos, punteros y offsets consulta los [tipos de datos](https://docs.twinbasic.com/Reference/Data-Types). Sin red, si dispones de `twinbasic-docs-offline.zip`, extráelo y abre `index.html` o `Reference/Data-Types.html`. También puedes consultar `twinBASIC.Book.pdf` si está disponible en el equipo.

## Modelos de prueba

Los pesos y vocabularios no se guardan en Git. Consulta la [guía de modelos](../models/README.md) para descargar Stories260K y convertir cero-micro-es al formato local.

## Integridad

Compara la salida de `Get-FileHash -Path .\models\stories260K.bin,.\models\tok512.bin,.\models\stories260K.gguf` con estas huellas SHA-256.

- `stories260K.bin` · `b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696`
- `tok512.bin` · `037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312`
- `stories260K.gguf` · `047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b`

## Referencia F16

La [referencia F16](../reference/stories260K-f16-logits.bin) usa el mismo formato que F32: ocho posiciones, sus IDs de entrada y 512 logits por posición. Para regenerarla, crea un checkpoint v0 con las matrices redondeadas a IEEE binary16 por Python y ensanchadas de vuelta a F32. [llama2.c, revisión `2fbf705`](https://github.com/karpathy/llama2.c/tree/2fbf705) calcula los logits a partir de ese checkpoint: no intervienen el lector GGUF ni el motor twinBASIC. Se usó MSVC x64 con `/fp:strict`; la regeneración F32 con ese compilador dio la misma referencia F32 byte a byte.

Desde la raíz y en una terminal de desarrollador de Visual Studio x64, ajusta la ruta de `llama2.c`:

```powershell
$src = 'C:\ruta\a\llama2.c'
$rounded = Join-Path $env:TEMP 'stories260K-f16-v0.bin'
python tools/preparar_stories_f16.py --checkpoint $rounded
cl /nologo /fp:strict /I "$src" reference\make_logits.c "$src\win.c" /Fe:"$env:TEMP\make_logits.exe"
& "$env:TEMP\make_logits.exe" $rounded reference\stories260K-f16-logits.bin
python tools/verificar_stories_f16.py
```

SHA-256 del GGUF generado: `91881677380bbab20943f767310ddfde957398bf2c3feb806958fbc0e2113c3e`. De la referencia F16: `bdc0415b461cc4863ac0238c5ced952cc257f167d142b76daa86390850385883`.

## Referencia Q4_0

El [codec de referencia](../reference/q4_0_codec.c) llama a `ggml_quantize_chunk` y al `to_float` de Q4_0, que usa [`dequantize_row_q4_0`](https://github.com/ggml-org/ggml/blob/bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4/src/ggml-quants.c#L462-L480). Los [bloques de prueba](../reference/q4_0-blocks.bin) contienen cuatro registros de 18 bytes Q4_0 seguidos de los 32 F32 esperados para cada uno (escalas positiva, negativa, subnormal y cero). La [referencia de logits](../reference/stories260K-q4_0-logits.bin) usa `llama2.c` sobre el checkpoint v0 descomprimido por GGML y toma los IDs de entrada de la referencia F32, no los que vaya prediciendo. Esto aísla el efecto de cuantizar frente a F32.

Para compilar el codec en una terminal de desarrollador de Visual Studio x64, desde la raíz y con una copia de GGML en la revisión [`bb877c0`](https://github.com/ggml-org/ggml/tree/bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4):

```powershell
$ggml = 'C:\ruta\a\ggml'
$build = Join-Path $env:TEMP 'ggml-tiznara-q4'
cmake -S $ggml -B $build -G 'Visual Studio 17 2022' -A x64 -DBUILD_SHARED_LIBS=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_NATIVE=OFF
cmake --build $build --config Release --target ggml-base
$codec = Join-Path $build 'q4_0_codec.exe'
cl /nologo /MD /O2 /I "$ggml\include" reference\q4_0_codec.c "$build\src\Release\ggml-base.lib" /Fe:"$codec"
python tools/preparar_stories_q4_0.py $codec
python tools/verificar_stories_q4_0.py
```

Para regenerar también las referencias, compila el generador de `llama2.c` como en F16 y ejecuta:

```powershell
$v0 = Join-Path $env:TEMP 'stories260K-q4_0-v0.bin'
python tools/preparar_stories_q4_0.py $codec --checkpoint $v0 --blocks reference/q4_0-blocks.bin
& "$env:TEMP\make_logits.exe" $v0 reference\stories260K-q4_0-logits.bin reference\stories260K-logits.bin
```

SHA-256 del GGUF generado: `b4163279daf9f719421f27e91a658936119c70ad7ad1455267bc98b0165e105e`. De los bloques: `d00ea3558e23b82ea27a388dd1bb15b4ae39d93b680447497d312e3f9d34d332`. De la referencia de logits: `2e20cc7eb4c367c070497bc8022447c7947254f2c4050984678a266668abbacb`.

## Referencias externas

Tiznara empezó como MiniLlama, un [ejemplo autónomo de Transformer causal](../ejemplos/transformer-minimo/LEEME.txt). El orden de las operaciones sigue llama2.c. Los enlaces siguientes reúnen las referencias del motor y sus modelos de prueba. El [aviso de terceros](AVISOS-DE-TERCEROS.txt) no es una licencia del código propio de Tiznara.

- [Artículo TinyStories](https://arxiv.org/abs/2305.07759) y [configuración del checkpoint](https://huggingface.co/karpathy/tinyllamas/tree/cbffbc9/stories260K).
- [Referencia C para logits](https://github.com/karpathy/llama2.c/tree/2fbf705) y [generador local](../reference/make_logits.c).
- [Especificación GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [lector C++](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/gguf.cpp), [tipos GGML](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h) y [grafo Llama](https://github.com/ggml-org/llama.cpp/blob/master/src/models/llama.cpp).
