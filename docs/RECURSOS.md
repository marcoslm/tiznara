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

## Referencias externas

Tiznara empezó como MiniLlama, un [ejemplo autónomo de Transformer causal](../ejemplos/transformer-minimo/LEEME.txt). El orden de las operaciones sigue llama2.c. Los enlaces siguientes reúnen las referencias del motor y sus modelos de prueba. El [aviso de terceros](AVISOS-DE-TERCEROS.txt) no es una licencia del código propio de Tiznara.

- [Artículo TinyStories](https://arxiv.org/abs/2305.07759) y [configuración del checkpoint](https://huggingface.co/karpathy/tinyllamas/tree/cbffbc9/stories260K).
- [Referencia C para logits](https://github.com/karpathy/llama2.c/tree/2fbf705) y [generador local](../reference/make_logits.c).
- [Especificación GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [lector C++](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/gguf.cpp), [tipos GGML](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h) y [grafo Llama](https://github.com/ggml-org/llama.cpp/blob/master/src/models/llama.cpp).
