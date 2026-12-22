# Referencias y recuperación de modelos

## Lenguaje y herramientas

Consulta la [documentación de twinBASIC](https://docs.twinbasic.com/) para buscar instrucciones y funciones. Para pesos, punteros y offsets consulta los [tipos de datos](https://docs.twinbasic.com/Reference/Data-Types). Sin red, si dispones de `twinbasic-docs-offline.zip`, extráelo y abre `index.html` o `Reference/Data-Types.html`. También puedes consultar `twinBASIC.Book.pdf` si está disponible en el equipo.

## Modelos de prueba

Los pesos y vocabularios no se guardan en Git. Consulta la [guía de modelos](../models/README.md) para descargar Stories260K y convertir cero-micro-es al formato local. La auditoría, la implementación en twinBASIC y las referencias de LFM3 están en [LFM3](LFM3.md).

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

### Producto escalar con Q4_0 compacto

La [ruta Q4_0 compacta](../src/Sources/Transformer.twin) usa el mismo orden que `dequantize_row_q4_0`: `qs[i] & 0x0f` ocupa la primera mitad del bloque y `qs[i] >> 4` la segunda. En twinBASIC se aplica `(nibble - 8) * escala` al llenar un temporal de 32 `Single`; a continuación se multiplica y acumula en `Single` recorriendo las columnas en el mismo orden que la ruta expandida. A diferencia del producto cuantizado de GGML con activaciones en Q8_0, este kernel **no cuantiza las activaciones**. No hay ensamblador, vectorización ni mapeo de archivo en esta ruta.

El [cargador](../src/Sources/Gguf.twin) conserva cada bloque de 18 bytes tal como está en disco, valida todas sus escalas F16 al cargar y mantiene las ubicaciones por tensor y capa. Los índices no negativos apuntan al vector `Single`; para Q4_0, `Not ubicación` recupera el desplazamiento en bytes. Así, si falta `output.weight`, la salida puede compartir la ubicación del embedding compacto sin duplicarlo. Q8_0, F16 y F32 siguen el camino de `Single`.

`--test-q4-rows` construye dos filas de 64 columnas con los [cuatro bloques de GGML](../reference/q4_0-blocks.bin), a partir de un desplazamiento no nulo. Coteja la lectura de las dos filas de embedding y ambos productos con los mismos datos expandidos. `--test-q4-parity` compara todos los logits en las secuencias fijas: 4.096 de Stories260K y 160.000 de Stories15M. El [verificador](../tools/verificar_q4_compacto.py) comprueba también las referencias externas, la salida compartida, las escalas incompatibles, una proyección Q F32 en una sola capa entre capas Q4_0 y la paridad del texto completo en consola.

## Referencia Stories15M Q4_0

Usa el [GGUF little-endian fijado](../models/README.md#stories15m-mixto-q4_0q8_0f32-inglés). La [auditoría](../tools/auditar_stories15m.py) compara los 20 metadatos y los 57 descriptores (nombre, forma, tipo y ambos offsets) de `--gguf` con [`GGUFReader`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/gguf-py/gguf/gguf_reader.py). El cotejo de arrays del inspector abarca tipo y longitud; el lector de referencia también comprueba sus contenidos. Cabecera v3, alineación 32, datos en el byte 727136.

| Peso | Forma GGML (`ne[0]` primero) | Tipo | Cantidad |
| --- | --- | --- | ---: |
| `token_embd.weight` | `[288 × 32000]` | Q4_0 | 1 |
| `output.weight` | `[288 × 32000]` | Q8_0 | 1 |
| `output_norm.weight`, `blk.N.attn_norm.weight`, `blk.N.ffn_norm.weight` | `[288]` | F32 | 13 |
| `blk.N.attn_q.weight`, `attn_k`, `attn_v`, `attn_output` | `[288 × 288]` | Q4_0 | 24 |
| `blk.N.ffn_gate.weight`, `ffn_up` | `[288 × 768]` | Q4_0 | 12 |
| `blk.N.ffn_down.weight` | `[768 × 288]` | Q4_0 | 6 |

- **Atención y RoPE:** seis capas Llama, ancho 288, FFN 768, contexto declarado 128, RMS epsilon `1e-5`. No hay `head_count_kv`: [llama.cpp toma `n_head_kv = n_head`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-model.cpp#L1677-L1695), así que son seis cabezas Q y seis KV de ancho 48. El [grafo](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L99-L159) usa atención causal a escala `1/sqrt(48)` y RoPE completo (48 canales/cabeza, base 10000, factor 1). El [modo normal de GGML](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ops.cpp#L6565-L6573) rota pares consecutivos, como `ApplyRoPE` en [Transformer.twin](../src/Sources/Transformer.twin#L169-L183). En las matrices, `ne[0]` es el ancho de la fila contigua de `MatVec`; no transponer ni permutar Q/K para este archivo.
- **Clasificador:** [llama.cpp reutiliza el embedding solo si no hay `output.weight`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/llama.cpp#L34-L45). Aquí sí está y debe usarse: son 9.792.000 bytes de Q8_0 separados del embedding Q4_0. Todas las filas cuantizadas son múltiplos de 32. El [cargador](../src/Sources/Gguf.twin#L103) admite F32, F16, Q4_0 y Q8_0 por tensor; por defecto se expanden a `Single` antes de `Forward`; el modo compacto conserva Q4_0. [GGML](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-quants.c#L556-L570) aplica una escala F16 a 32 `int8_t` consecutivos. En twinBASIC `Byte` no tiene signo: se resta 256 a los valores 128–255 antes de multiplicar por la escala y producir `Single`.
- **Vocabulario SentencePiece:** 32.000 piezas, 0 desconocido, 1/2 BOS/EOS, 3–258 bytes y 31.741 piezas normales. `▁` es el ID 29871; aparece en 16.409 piezas. Longitud máxima: 48 bytes UTF-8. La pieza normal 30143 está vacía en disco; [llama.cpp la sustituye por `[EMPTY_30143]`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-vocab.cpp#L2863-L2885). El [tokenizador Stories15M](../src/Sources/Tokenizer.twin#L145) conserva `▁` durante las fusiones. Al igual que la [cola de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-vocab.cpp#L96-L205), escoge el mayor score (el par más a la izquierda si empata) y convierte a IDs de byte solo los símbolos sin pieza que quedan al final. En twinBASIC se usa una lista de índices de los tramos UTF-8 y se vuelve a recorrer para hallar el próximo par. El camino de 512 piezas sigue usando la representación de Stories260K v0.

### Regeneración en Windows x64

Se usó [llama.cpp v1.1.0, commit `171527522610996f5f0acf12334e185156ca8f44`](https://github.com/ggml-org/llama.cpp/tree/171527522610996f5f0acf12334e185156ca8f44), MSVC 19.44 (VS 2022), CMake 3.25.2 y Python 3.12 para la auditoría. Ejecuta desde la raíz después de comprobar el SHA-256 del GGUF. Los comandos generan copias temporales para no sobrescribir las referencias versionadas:

```powershell
$work = Join-Path $env:TEMP ('Tiznara-ref-' + [guid]::NewGuid().ToString('N'))
$llama = Join-Path $work 'llama.cpp'
$build = Join-Path $work 'build'
New-Item -ItemType Directory -Path $work | Out-Null
git clone --depth 1 --branch v1.1.0 https://github.com/ggml-org/llama.cpp.git $llama
if ((git -C $llama rev-parse HEAD) -cne '171527522610996f5f0acf12334e185156ca8f44') { throw 'Revisión distinta' }
py -3.12 -m venv (Join-Path $work 'venv')
$python = Join-Path $work 'venv\Scripts\python.exe'
& $python -m pip install (Join-Path $llama 'gguf-py')
& $python tools/auditar_stories15m.py
cmake -S reference/stories15m -B $build -G 'Visual Studio 17 2022' -A x64 "-DLLAMA_CPP_SOURCE=$llama"
cmake --build $build --config Release --target stories15m_reference
& "$build\Release\stories15m_reference.exe" .\models\stories15M-q4_0.gguf `
    "$work\stories15M-q4_0-logits.bin" "$work\stories15M-q4_0-greedy.json" "$work\q8_0-blocks.bin"
if ($LASTEXITCODE -ne 0) { throw 'Falló la exportación' }
Get-FileHash -Path "$work\stories15M-q4_0-*", "$work\q8_0-blocks.bin"
```

El [exportador](../reference/stories15m/export.c) usa CPU sin GPU, un hilo, una secuencia, un token por lote, caché KV F32 y sin Flash Attention. Pide contexto 128; esta revisión [redondea la reserva a 256](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-context.cpp#L424-L430), pero la prueba solo usa las primeras 21 posiciones. El [proyecto CMake](../reference/stories15m/CMakeLists.txt) desactiva AVX, el reempaquetado y los backends auxiliares de CPU; conserva los kernels cuantizados de GGML. No es una referencia FP32 de los pesos desempaquetados: no aplicar a ciegas la tolerancia de Stories260K.

Dos ejecuciones produjeron los tres artefactos byte a byte en ese entorno:

- [Logits](../reference/stories15M-q4_0-logits.bin): `ece5599cacdce331f3eeb05847e71198f4354283dc903f18b7df5bd604b09cce`. Dos `int32` little-endian (`5`, `32000`), seguidos por cinco filas de `{ ID int32, 32000 logits float32 }`, sin softmax. Se fuerza la entrada `1 9038 2501 263 931`, conservando el estado entre posiciones; 160.000 logits finitos.
- [IDs y texto greedy](../reference/stories15M-q4_0-greedy.json): `6af6cacf60b8ecf5a03b416155f6d3c99843bdfd2fbfb582e84deb605b4e7d11`. Verifica los IDs de «Once upon a time» con el tokenizador de llama.cpp. A partir de los logits de la última posición elige el argmax (ID más bajo en caso de empate) hasta 16 tokens o fin de generación.
- [Prueba Q8_0](../reference/q8_0-blocks.bin): `1f04fdbf6b017aa3131e0b32c228e5494edab6b2a9e1fa52ef8c994d280a50e3`. Cuatro registros de 34 bytes Q8_0 más 32 `float32` calculados por GGML (escalas positiva, negativa, subnormal y cero; extremos `-128` y `127`). Ejecuta `--test-q8-blocks` sobre Tiznara; se comparan 128 valores exactos.

### Separar el error del motor del kernel cuantizado

El [GGUF de diagnóstico F32](../tools/preparar_stories15m_f32.py) se genera con `dequantize` de [gguf-py](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/gguf-py/gguf/quants.py): no se usa el checkpoint FP32 original ni se requantiza. Solo cambian el tipo y almacenamiento de los pesos; se preservan las formas, los valores representados, el vocabulario y el grafo Llama. Desde la misma sesión de regeneración:

```powershell
$tool = Join-Path $build 'Release\stories15m_reference.exe'
$f32 = Join-Path $work 'stories15M-dequant-f32.gguf'
& $python tools/preparar_stories15m_f32.py $f32
if ($LASTEXITCODE -ne 0) { throw 'Falló el desempaquetado' }
& $tool $f32 "$work\stories15M-dequant-f32-logits.bin" "$work\greedy-f32.json" "$work\q8-f32-run.bin"
if ($LASTEXITCODE -ne 0) { throw 'Falló la referencia F32' }
& $tool --tokens .\models\stories15M-q4_0.gguf "$work\stories15M-tokenizer.json"
if ($LASTEXITCODE -ne 0) { throw 'Falló la referencia de tokenización' }
```

- GGUF F32 temporal: SHA-256 `54c70f7a219470124e4276df77f35e37c5d281485fa17ff086bf85ca58823055`.
- [Logits F32](../reference/stories15M-dequant-f32-logits.bin): SHA-256 `78fd54b1ebd040460b2aa4f37369f67028b8b10e9dbaa5bbec6a8d0cd4c34b05`. Los IDs de entrada y el formato binario son los mismos de la referencia cuantizada.
- [Casos del tokenizador](../reference/stories15M-tokenizer.json): SHA-256 `04e39392d8f51ebead43927d94d0c0549f447ffd456a4250174dba3f99da5e35`. Incluye BOS/EOS, espacios repetidos, UTF-8 con emoji, entrada vacía y decodificación explícita de la pieza 30143 y de tokens byte con `llama_token_to_piece` sin especiales.

`--test-stories15m` compara 160.000 logits con cada referencia, exige los cinco argmax y comprueba máximo absoluto y RMS. El RMS se calcula sobre todas las posiciones y todos los IDs, no sobre sus ganadores.

| Referencia CPU | Error máximo | RMS | Ganadores | Límites máximo / RMS |
| --- | ---: | ---: | ---: | ---: |
| Pesos desempaquetados F32 | 0,0000252724 | 0,00000858269 | 5/5 | 0,0002 / 0,00003 |
| Kernels cuantizados del GGUF original | 0,448125 | 0,0879767 | 5/5 | 0,5 / 0,1 |

Las dos referencias **sin Tiznara** ya difieren en máximo `0,448121` y RMS `0,0879734`, con 5/5 ganadores iguales. En el camino cuantizado de [GGML CPU](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ggml-cpu.c#L243-L278), el vector de activación se convierte a Q8_0 antes de los productos con las matrices Q4_0/Q8_0; `MatVec` de Tiznara mantiene activaciones y pesos desempaquetados en `Single`. Por eso la referencia F32 es la comprobación estricta del cargador y de `Forward`; los umbrales del camino cuantizado no la sustituyen.

## Referencias externas

Tiznara empezó como MiniLlama, un [ejemplo autónomo de Transformer causal](../ejemplos/transformer-minimo/LEEME.txt). El orden de las operaciones sigue llama2.c. Los enlaces siguientes reúnen las referencias del motor y sus modelos de prueba. El [aviso de terceros](AVISOS-DE-TERCEROS.txt) no es una licencia del código propio de Tiznara.

- [Artículo TinyStories](https://arxiv.org/abs/2305.07759) y [configuración del checkpoint](https://huggingface.co/karpathy/tinyllamas/tree/cbffbc9/stories260K).
- [Referencia C para logits](https://github.com/karpathy/llama2.c/tree/2fbf705) y [generador local](../reference/make_logits.c).
- [Especificación GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [lector C++](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/gguf.cpp), [tipos GGML](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h) y [grafo Llama](https://github.com/ggml-org/llama.cpp/blob/master/src/models/llama.cpp).
