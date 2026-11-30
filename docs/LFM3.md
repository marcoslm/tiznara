# Hito 5 · Auditoría de LFM3-1.7B de texto

## Artefacto fijado

Se eligió [LFM3-1.7B-Q4_0.gguf de ss-lab](https://huggingface.co/ss-lab/LFM3-1.7B-GGUF/blob/c63dfb216c89aa0d51b22ba282eae0f72d4b6fa7/LFM3-1.7B-Q4_0.gguf), revisión `c63dfb216c89aa0d51b22ba282eae0f72d4b6fa7`. Su [publicación](https://huggingface.co/ss-lab/LFM3-1.7B-GGUF/raw/c63dfb216c89aa0d51b22ba282eae0f72d4b6fa7/README.md) indica que cuantiza directamente el checkpoint de texto de Liquid AI desde F16. **No es QAD**; el [Q4_0 oficial](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/README.md#qad-q4_0-gguf) sí lo es. El archivo local completo mide 1.049.615.648 bytes; su SHA-256 verificado es `a1b6f16392ee422327ba852945195320f3ef449e9f1ef9c057a20dc6936559de`, igual al [OID LFS de esa revisión](https://huggingface.co/api/models/ss-lab/LFM3-1.7B-GGUF/tree/c63dfb216c89aa0d51b22ba282eae0f72d4b6fa7). Los fragmentos Q6_K de prueba van acompañados de una [copia de la licencia LFM](../reference/lfm3/LICENSE-LFM.txt); el modelo completo no se incluye en Git.

GGUF v3 little-endian, alineación de 32 bytes, sección de datos en el byte 8.247.328. Se cotejaron los **287 descriptores** entre `--gguf` de Tiznara y `GGUFReader` de llama.cpp. El [mapa completo](../reference/lfm3/tensores.tsv) incluye nombre, tipo, forma `ne[0]` primero, offset absoluto y bytes de cada tensor. Son 1.728.801.600 parámetros; los pesos ocupan 1.041.368.320 bytes sin contar cabecera y relleno. `token_embd.weight` es Q6_K y **no hay** `output.weight`: el clasificador reutiliza el embedding.

## Capas y forma de los pesos

Ancho 2048, FFN 7680, contexto declarado 262.144, RMS epsilon `1e-5`. Las capas se numeran desde cero:

| Operador | Capas | Cómo se identifica en GGUF |
| --- | --- | --- |
| Convolución corta causal | 0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23 | `head_count_kv[i] = 0` y tres pesos `shortconv.*` |
| Atención global | 2, 6, 10, 14, 18, 22 | 4 cabezas KV y `sliding_window_pattern[i] = false` |
| Atención de ventana | 4, 8, 12, 16, 20 | 4 cabezas KV y `sliding_window_pattern[i] = true`; ventana 256 |

| Ámbito | Pesos y formas GGML | Tipo |
| --- | --- | --- |
| Modelo | `token_embd.weight` `[2048 × 128000]`; `output_norm.weight` `[2048]`; `rope_freqs.weight` `[64]` | Q6_K para embedding/salida, F32 para los otros dos |
| Todas las capas | `attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`, todos `[2048]` | F32 |
| Todas las capas | `ffn_gate` y `ffn_up` `[2048 × 7680]`; `ffn_down` `[7680 × 2048]` | Q4_0 |
| Convolución | `shortconv.in_proj` `[2048 × 6144]`; `shortconv.out_proj` `[2048 × 2048]`; `shortconv.conv` `[7 × 2048]` | Q4_0 para proyecciones y F32 para el filtro |
| Atención | Q y salida `[2048 × 2048]`; K y V `[2048 × 512]`; `attn_gate` `[2048 × 16]`; `attn_q_norm` y `attn_k_norm` `[128]` | Las cinco matrices Q4_0, ambas normas F32 |

Totales: **153 Q4_0, 133 F32, un Q6_K**. Como en Stories, `ne[0]` contiene las columnas contiguas de `MatVec`; las filas Q4_0 tienen múltiplos de 32 y el embedding Q6_K tiene ocho bloques de 256 por fila. El Q4_0 de hito 4 puede reutilizarse; no hace falta otra variante para la primera prueba.

## Del grafo C++ a twinBASIC

- **Orden del bloque:** [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/lfm3.cpp#L151-L207) hace `RMS(attn_norm) → operador → RMS(post_attention_norm) → suma residual`, luego `RMS(ffn_norm) → SwiGLU → RMS(post_ffw_norm) → segunda suma residual`. Al final, `output_norm` y la proyección con el embedding compartido. No mover las dos normas posteriores detrás de las sumas. En twinBASIC se pueden reutilizar `RmsNormalize`, `MatVec` y SwiGLU, pero el recorrido de capas no es el de Llama.
- **Convolución:** [el bloque C++](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/lfm-base.cpp#L7-L65) separa `in_proj` en B, C y X. Calcula `B * X` por canal, concatena seis valores históricos (inicialmente cero) y el actual, y aplica el filtro de siete taps por canal, del más antiguo al presente. Conserva los seis últimos `B * X` para el paso siguiente. Multiplica la salida del filtro por C antes de `out_proj`. En twinBASIC bastan seis `Single` por canal y capa, con orden explícito de lectura.
- **Atención:** [el grafo](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/lfm3.cpp#L101-L134) proyecta Q/K/V; aplica RMS a Q y K por cabeza **antes de RoPE**. Son 16 consultas, 4 parejas KV, ancho 128 y escala `1/sqrt(128)`. A la salida por cabeza se le aplica `sigmoid(attn_gate · entrada normalizada)` antes de la proyección de salida. Para SWA, [la máscara](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-hparams.h#L565-L577) excluye un token pasado si `pos_consulta − pos_clave >= 256`; las capas globales no aplican esa condición. Para contexto 128 ambas ven todo lo anterior, pero sus frecuencias difieren.
- **RoPE:** aquí es **NEOX**, no la rotación de pares consecutivos de Stories: se emparejan los canales `i` e `i+64`. Las globales usan base `1.000.000` y dividen el ángulo de cada par entre su factor: 32 factores `1` y 32 de aproximadamente `1e30`, que dejan prácticamente inmóviles los pares correspondientes. Las SWA usan base `10.000` sin ese tensor de factores. Se comprobó la fórmula `θ = pos × base^(-2i/128) / factor` en las trazas Q/K de ambas clases. [Selección de factores en C++](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-model.cpp#L3088-L3108) · [rotación NEOX en GGML](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ops.cpp#L6565-L6573).
- **Q6_K:** [GGML](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-quants.c#L1949-L1977) usa 128 bytes de nibbles bajos, 64 de bits altos, 16 subescalas `int8_t` y una escala F16 al final: `d × subescala × (q6 − 32)`. En twinBASIC se debe extender el signo de las subescalas `Byte` y conservar el orden de ambos grupos de 128. Para el primer motor, expandir **solo** este tensor a `Single` y apuntar embedding y salida a la misma reserva. Los demás pesos Q4_0 se mantienen compactos. La referencia de llama.cpp usa sus kernels cuantizados; si las activaciones `Single` del motor dan diferencias como en Stories15M, contrastar además con la misma aritmética sobre pesos ya desempaquetados antes de fijar tolerancias.

## Vocabulario y preparación de entradas

`tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = lfm2`: **BPE de bytes**, no SentencePiece. Hay 128.000 piezas y 293.320 fusiones. En [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-vocab.cpp#L2483-L2491), `lfm2` usa la segmentación Unicode de Llama 3, sin limpiar espacios. Primero intenta la pieza completa cuando está en el vocabulario; de lo contrario aplica las fusiones por rango. No basta sustituir `▁` ni reutilizar sin cambios la segmentación de Cero. Hay que probar contracciones, grupos de hasta tres dígitos, espacios, tabulaciones, saltos, UTF-8 y controles con y sin interpretación de especiales.

BOS `124894` (`<|startoftext|>`), EOS `124900` (`<|im_end|>`) y *padding* `124893` (`<|pad|>`). El modelo **no añade BOS/EOS automáticamente**; llama.cpp trata también `124895` (`<|endoftext|>`) como fin de generación. El prompt numérico de prueba añade BOS explícito a «Once upon a time». Para chat se renderiza el `tokenizer.chat_template` del GGUF con `add_generation_prompt=true`, `enable_thinking=false` y `tools=[]`, y se tokeniza reconociendo especiales. El ejemplo «Say only hello.» termina el prompt con `<think></think>` y produce «Hello.» seguido de 124900. No usar ese envoltorio para los IDs de la prueba numérica.

## Referencia local reproducible

Dos ejecuciones produjeron los mismos artefactos byte a byte en Windows x64 con [llama.cpp v1.1.0, commit `17152752`](https://github.com/ggml-org/llama.cpp/tree/171527522610996f5f0acf12334e185156ca8f44), MSVC 19.44.35222.0 y CPU. Sin GPU, mapeo, reempaquetado ni Flash Attention; KV F32, un hilo, un token por lote. Se pide contexto 128 y llama.cpp reserva 256; las secuencias de referencia son más cortas que ambos. El exportador reinicia la memoria al pasar de texto plano a chat.

| Artefacto | Contenido |
| --- | --- |
| [Logits](../reference/lfm3/lfm3-q4_0-logits.bin) | Cabecera `<2I` (`5`, `128000`), luego cinco filas con ID `int32` y los 128.000 logits `float32` sin softmax, little-endian. SHA-256 `9e35f363517fe9b86362d36a99e9b486577e90541c1daf6209b22ad40f85892c`. |
| [Activaciones](../reference/lfm3/lfm3-q4_0-states.bin) | `LFMT`, versión `uint32=1`; 260 registros: posición y longitud del nombre `uint32`, nombre ASCII, cuatro dimensiones GGML `uint32`, datos F32 little-endian contiguos con `ne[0]` primero. Incluye las 24 salidas residuales por posición y nodos de convolución (capa 0), atención global (2) y SWA (4). SHA-256 `4859d209dd21d8a5540724471a90405bd9abdde2b24d41074da6d34350bc3a4f`. |
| [IDs, texto y chat](../reference/lfm3/lfm3-q4_0-io.json) | Entrada fija `124894 13641 3879 267 893`, cinco ganadores, ocho IDs greedy de texto plano, chat renderizado con sus IDs y cuatro casos de tokenizador. SHA-256 `b12877a438f9e9774939d54a2949c6f2bbb418a9d6f4e8324e1f936fabcce0b3`. |
| [Bloques Q6_K](../reference/lfm3/lfm3-q4_0-q6_k.bin) | `Q6KR`, versión `uint32=1`, registros `uint32=3`; cada registro: fila y bloque `uint32`, 210 bytes originales y 256 F32 de GGML. Filas 0, BOS y última. SHA-256 `df894e96fbdfeea2d9649532871df799dac0d671fd9840dfdedc4ecbb013e109`. |

Desde la raíz de Tiznara, con el [GGUF local](../models/README.md#lfm3-17b-q4_0-texto-referencia), CMake, Visual Studio 2022 y Python 3.12:

```powershell
$work = Join-Path $env:TEMP ('Tiznara-lfm3-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$llama = Join-Path $work 'llama.cpp'
git clone --depth 1 --branch v1.1.0 https://github.com/ggml-org/llama.cpp.git $llama
if ((git -C $llama rev-parse HEAD) -cne '171527522610996f5f0acf12334e185156ca8f44') { throw 'Revisión distinta' }
py -3.12 -m venv (Join-Path $work 'venv')
$python = Join-Path $work 'venv\Scripts\python.exe'
& $python -m pip install (Join-Path $llama 'gguf-py') 'Jinja2==3.1.6'
& $python tools/auditar_lfm3.py --exe .\Build\Tiznara_win64.exe --table "$work\tensores.tsv" --chat "$work\chat.txt"
if ($LASTEXITCODE -ne 0) { throw 'Falló la auditoría' }
$build = Join-Path $work 'build'
cmake -S reference/lfm3 -B $build -G 'Visual Studio 17 2022' -A x64 "-DLLAMA_CPP_SOURCE=$llama"
cmake --build $build --config Release --target lfm3_reference
& "$build\Release\lfm3_reference.exe" .\models\LFM3-1.7B-Q4_0.gguf "$work\chat.txt" "$work\lfm3-q4_0"
if ($LASTEXITCODE -ne 0) { throw 'Falló la referencia' }
& $python tools/verificar_lfm3_ref.py --reference $work
Get-FileHash -Path "$work\lfm3-q4_0-*"
```

`--exe` solo compara el índice con el inspector: no ejecuta LFM3 en Tiznara. El [verificador](../tools/verificar_lfm3_ref.py) coteja los 640.000 logits y argmax, las formas y finitud de las trazas y los 768 pesos Q6_K contra `gguf-py`. Recalcula el desplazamiento de los seis pasos de historial, la convolución, el orden de las normas/residuos y ambas variantes de RoPE sobre las activaciones observadas.

## Presupuesto y pruebas del siguiente hito

[Dos ejecuciones residentes de llama.cpp](mediciones/lfm3-llama-cpu-2026-11-30.json) alcanzaron un pico privado máximo de **1,123 GiB** (1.205.686.272 bytes) en el Ryzen 7 3800X con 32 GiB de RAM. La carga llegó a 1.100,71 MiB; llama.cpp registró 993,13 MiB de pesos, 6 MiB de KV global, 5 MiB de KV SWA, 0,61 MiB de estado recurrente y 0,54 MiB de buffers de cálculo. Los 11 MiB de KV corresponden a su reserva de 256. Son medidas de **llama.cpp, no de Tiznara**.

Para Tiznara se mantiene una sola secuencia, lote 1, CPU, texto y contexto efectivo **128**: 3 MiB de KV global, 2,5 MiB de KV SWA y 0,61 MiB de historial convolucional. El escenario de una sola copia, Q4_0 compacto y Q6_K expandido solo en el embedding estima **2,07 GiB de pico** frente al límite de **2,5 GiB**. Mantener el presupuesto de [6 GiB disponibles de RAM y margen de compromiso](MEDICIONES.md#presupuesto-provisional-para-lfm3), arrancar sin otro modelo activo y leer con buffers acotados. No subir los límites de Stories para admitir otros GGUF; se necesitará un perfil LFM3 separado.

1. **Antes del grafo completo:** decodificar los tres bloques Q6_K del fixture y cotejar los 768 F32 con GGML; probar una fila completa y su uso compartido como clasificador. Reutilizar la prueba Q4_0 sin convertir todo el modelo a F32.
2. **Tres operadores:** usar capa 0 para inicialización, desplazamiento y reinicio del estado; 2 y 4 para Q/K normalizados, rotación, compuertas y salidas. Probar aparte un historial de atención sintético en 255/256: con consulta 256, clave 0 fuera de ventana y clave 1 dentro; en global, ambas quedan disponibles. Usar `l_out-N` para localizar la primera divergencia y distinguir diferencia de aritmética de fallo de disposición.
3. **Texto extremo a extremo:** cotejar primero los IDs fijos y logits. Luego verificar los casos de tokenizador y el prompt de chat con y sin interpretación de especiales, los IDs de fin y los primeros tokens greedy. Medir el pico real antes de ampliar el contexto.

Todavía no se añadió inferencia LFM3 a Tiznara.
