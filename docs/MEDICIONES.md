# Mediciones del motor en Windows x64

## Cómo reproducirla

Prepara [los GGUF Q4_0 de Stories260K y Stories15M](../models/README.md), compila en win64 según la [guía de compilación](COMPILAR.md) y, desde la raíz, ejecuta con Python 3.11+ x64:

```powershell
python tools/medir_stories.py --twinbasic 0.15.1050 --storage both --repetitions 5 --output .\stories-medicion.json
```

Ajusta la versión al compilador usado. `--exe` admite la ruta del binario temporal y busca los modelos donde los buscaría el propio EXE. El [controlador](../tools/medir_stories.py) comprueba el SHA-256 de ambos GGUF, inicia un proceso nuevo por pasada, ejecuta un modelo a la vez y alterna el orden por ronda. Guarda la primera pasada aparte: **no es una medida en frío**, porque no se vacía la caché del sistema y la verificación de huellas ya leyó los archivos. Las medianas excluyen esa pasada.

- **Misma carga de trabajo:** contexto asignado de 128 tokens, una secuencia, un hilo de inferencia, ocho IDs de entrada (`1 403 407 261 378 432 383 286`) y 24 pasos greedy completos. Son los mismos números, no las mismas piezas: los vocabularios son distintos. El benchmark no corta por EOS, para ejecutar exactamente el mismo número de pasos, y comprueba que los IDs producidos se repiten en todas las pasadas de cada modelo.
- **Tiempos:** [el benchmark twinBASIC](../src/Sources/Benchmark.twin) usa `QueryPerformanceCounter`. Cronometra `OpenModel` (lectura, vocabulario, desempaquetado y entrega de la sesión), reserva KV, ocho llamadas a `Forward` del prompt y, por separado, 24 pares de `BestToken` + `Forward`. No cuenta arranque del EXE, tokenización, impresión, ni tiempo del monitor antes de la inferencia.
- **Memoria:** se mide el **compromiso privado** del proceso, no el working set ni la caché de archivos. El pico de carga es `PeakPagefileUsage` de [Windows](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex), leído justo al terminar la carga; incluye el pequeño coste de arranque. El monitor habilita la inferencia después de ese punto y muestrea `PrivateUsage` con un intervalo objetivo de 2 ms, más lecturas internas inicial y final. Si no se supera el pico acumulado previo, el máximo de inferencia es el **mayor valor observado**, no una cota frente a picos submuestreados. Los bytes teóricos de pesos suman `Data() As Single` y, en la ruta compacta, `PackedQ4() As Byte`; KV es `2 × capas × ancho_KV × contexto × 4`.

## Resultados

### Hito 3 · Línea base histórica

Estos datos corresponden al ejecutable del commit `d431ed9`, antes de retirar la copia al activar el modelo. La comparación con y sin empaquetado del hito 4 usa un ejecutable nuevo para ambas rutas.

29 de noviembre de 2026, AMD Ryzen 7 3800X (8 núcleos / 16 hilos), plan **AMD Ryzen Balanced**, 32 GiB instalados (31,91 GiB visibles; 21,30 GiB disponibles al inicio), Windows 10 Pro x64 22H2 (19045), twinBASIC 0.15.1050 y Python 3.14.3. Los dos modelos se ejecutaron con el mismo EXE. [Captura completa: huellas, contadores, duraciones, IDs y medianas](mediciones/stories-win64-2026-11-29.json).

| Modelo y tipos por tensor | GGUF (MB) | Pesos `Single` (bytes) | KV (bytes) | Pico de carga (MiB) | Pico de inferencia observado (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stories260K · 32 Q4_0, 16 F32 | 0,371 | 1.171.200 | 163.840 | 4,78 | 3,63 |
| Stories15M · 43 Q4_0, 1 Q8_0, 13 F32 | 19,077 | 97.630.848 | 1.769.472 | 196,90 | 103,82 |

| Modelo | Carga (ms) | Reserva KV (ms) | Prompt (ms) | Prompt (tok/s) | Generación (ms) | Generación (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stories260K | 14,801 | 0,012 | 36,594 | 218,62 | 117,659 | 203,98 |
| Stories15M | 989,309 | 0,399 | 2.029,181 | 3,94 | 6.119,108 | 3,92 |

Los picos y tiempos de las tablas son medianas de **cinco repeticiones**. El intervalo promedio de muestreo por ejecución tuvo mediana de 2,99 ms para Stories260K y 2,89 ms para Stories15M. La primera pasada observada, excluida de las medianas, dio respectivamente **14,062 ms** y **991,155 ms** de carga; **204,83** y **3,89 tok/s** de generación; y **4,75/3,63 MiB** y **196,95/103,87 MiB** de pico de carga/inferencia observado.

Stories15M generó unas **52 veces más despacio** con este motor. Su pico de carga fue unos **93 MiB** mayor que el de inferencia, prácticamente el tamaño de su vector de pesos. El resultado es coherente con la asignación `active = candidate` que usaba esa versión: durante la entrega de la sesión se solapaban ambos vectores. Las cifras de velocidad no se extrapolan a LFM3.

### Hito 4 · Q4_0 compacto frente a `Single`

30 de noviembre de 2026, mismo Ryzen 7 3800X, Windows 10 Pro x64 (19045) y twinBASIC 0.15.1050 que en la línea base (18,31 GiB disponibles al arrancar la serie). Las cuatro configuraciones usaron el **mismo EXE, los mismos archivos por modelo y cinco repeticiones**, más una primera pasada excluida. En todas se produjeron los mismos 24 IDs greedy por modelo. [Captura completa](mediciones/stories-win64-q4-compacto-2026-11-30.json).

| Modelo / ruta | Pesos residentes (bytes) | Pico carga (MiB) | Pico inferencia observado (MiB) | Carga (ms) | Prompt (tok/s) | Generación (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stories260K · `Single` | 1.171.200 | 3,66 | 3,64 | 14,04 | 215,89 | 201,45 |
| Stories260K · compacto | 356.320 | 2,83 | 2,80 | 8,74 | 109,56 | 106,54 |
| Stories15M · `Single` | 97.630.848 | 111,04 | 103,51 | 996,92 | 3,85 | 3,82 |
| Stories15M · compacto | 45.422.208 | 61,25 | 53,69 | 660,68 | 2,58 | 2,57 |

Contexto 128; KV sin cambios: 163.840 y 1.769.472 bytes respectivamente. En las rutas compactas, los bloques Q4_0 ocupan 133.344 y 8.543.232 bytes respectivamente; el resto sigue como `Single`. Cadencia promedio de muestreo por ejecución: medianas de 2,89–2,97 ms. En Stories260K compacto, la caché puede elevar el pico durante la inferencia por encima del de carga de esa misma ejecución.

Frente a `Single` **en el mismo EXE**, la ruta compacta reduce el pico de carga un **22,6 %** en Stories260K y un **44,8 %** en Stories15M. El pico observado en inferencia se reduce **22,9 %** y **48,1 %**, respectivamente. A cambio, este kernel escalar baja la velocidad de generación un **47,1 %** y un **32,8 %**. Se conserva la ruta `Single` como predeterminada y se selecciona la compacta con `-compact`.

La [carga nueva](../src/Sources/ModelSelection.twin) escribe directamente en una ranura vacía y la consola la activa cambiando un índice, sin copiar los vectores. Eso beneficia a ambas rutas: el pico de Stories15M expandido bajó de 196,90 MiB (hito 3) a 111,04 MiB. Al cambiar de modelo en una consola que ya tiene otro abierto, pueden coexistir el anterior y el candidato hasta que termina la validación; el presupuesto de LFM3 supone arrancar sin otro modelo activo.

## Presupuesto provisional para LFM3

La [publicación oficial de Liquid AI](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/README.md#qad-q4_0-gguf) ofrece como Q4_0 el checkpoint **QAD**, no un Q4_0 sin destilación. Para estimar RAM se usó como candidato concreto la [conversión Q4_0 directa de ss-lab](https://huggingface.co/ss-lab/LFM3-1.7B-GGUF/blob/c63dfb216c89aa0d51b22ba282eae0f72d4b6fa7/LFM3-1.7B-Q4_0.gguf), no QAD. El [hito 5](LFM3.md) fijó después ese artefacto, verificó su SHA-256 completo y lo ejecutó en llama.cpp CPU; el pico privado medido fue **1,123 GiB**. Las estimaciones de esta sección son las del diseño de Tiznara, no esa medición.

```powershell
python tools/presupuestar_lfm3.py --contexto 128
```

El [estimador](../tools/presupuestar_lfm3.py) solicita solo los 8.247.328 bytes de cabecera, verifica su SHA-256 y deriva tamaños de formas, tipos y offsets; no solicita el cuerpo de pesos. El [manifiesto del repositorio](https://huggingface.co/api/models/ss-lab/LFM3-1.7B-GGUF/tree/c63dfb216c89aa0d51b22ba282eae0f72d4b6fa7) declara un archivo de 1.049.615.648 bytes. La cabecera declara 1.728.801.600 valores: 153 tensores Q4_0, 133 F32 y un embedding **Q6_K** de 215.040.000 bytes que también sirve de clasificador (no hay `output.weight`). Mantener Q4_0 compacto en el hito 4 no añade por sí solo soporte para este embedding.

**Configuración inicial:** CPU, texto, lote 1, una secuencia y **128 tokens de contexto efectivo**. Aunque el modelo declara 262.144, no se reserva esa capacidad. Con cuatro cabezas KV de 128 canales, los seis bloques de atención global necesitan **3 MiB** de KV F32, y los cinco de ventana necesitan **2,5 MiB** (`min(128, 256)`). Para los 13 bloques de convolución, `13 × 2048 × (7 − 1) × 4` da **0,61 MiB** de estado, siguiendo la [dimensión recurrente de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-hparams.cpp#L219-L221). Se añaden 16 MiB para temporales de inferencia y una reserva de 128 MiB para vocabulario, metadatos y proceso. Son reservas de diseño, no mediciones de LFM3.

| Almacenamiento de pesos | Pesos residentes | Inferencia estimada | Pico de carga estimado con una copia |
| --- | ---: | ---: | ---: |
| Q4_0 y Q6_K compactos; F32 nativo | 0,97 GiB | 1,12 GiB | 1,30 GiB |
| Q4_0 compacto; solo Q6_K ensanchado a `Single` | 1,75 GiB | 1,89 GiB | 2,07 GiB |
| Todo ensanchado a `Single` | 6,44 GiB | 6,59 GiB | 6,77 GiB |

El cálculo añadía un búfer de lectura de 205,08 MiB y una reserva de proceso de 128 MiB. El presupuesto fijado fue **≤ 2,5 GiB** de pico privado y **≥ 6 GiB** de RAM disponible y margen de compromiso al arrancar. El hito 6 usa el escenario mixto sin duplicar el embedding y con un búfer menor; el [pico real](#medir-la-consola-lfm3) queda por debajo de la estimación. Los límites de Stories permanecen separados.

## Medir la consola LFM3

```powershell
python tools/verificar_lfm3_consola.py --twinbasic 0.15.1050 --medicion lfm3-medicion.json
```

El controlador prepara una carpeta con el EXE y un único GGUF y arranca tres procesos consecutivos. Usa el contexto 128, los cinco IDs fijos de referencia y tres IDs de salida greedy (dos pasos de realimentación). Separa carga, preparación, procesamiento del prompt y generación usando `QueryPerformanceCounter`; la latencia del primer token pertenece al prompt. El pico privado es acumulado al final de carga y al final de inferencia, leído del contador del proceso que mantiene Windows. No se suma a la RAM el mapeo de otros procesos ni se toma el *working set*. Esta primera medida no es directamente comparable en velocidad con Stories, que usa otro prompt y 24 pasos de generación.

[Resultados de los tres arranques](mediciones/lfm3-tiznara-cpu-2026-11-30.json): Windows 10 x64, twinBASIC 0.15.1050 y AMD Ryzen 7 3800X. Las medianas fueron **20,31 s** de carga, **0,01794 tok/s** de prompt y **0,01681 tok/s** de generación (59,5 s por paso). El pico privado mediano de carga fue **1,814 GiB**; el mayor pico desde el inicio hasta terminar la inferencia fue **1,821 GiB** (1.954.783.232 bytes), con el vocabulario ya residente, por debajo de **2,5 GiB**. Los tres arranques reprodujeron los primeros tres IDs greedy de llama.cpp. Esta es una implementación escalar de referencia: se alcanzó el objetivo de memoria, no una velocidad adecuada para chat interactivo.

## Perfil por operación LFM3

Con el equipo libre de otras inferencias y al menos 6 GiB disponibles tanto de RAM como de margen de compromiso, usar el mismo EXE nuevo en ambas series. Sustituir `RUTA_EXE` por el binario compilado y verificado.

```powershell
python tools/verificar_lfm3_consola.py RUTA_EXE --medicion base.json
python tools/verificar_lfm3_consola.py RUTA_EXE --medicion perfil.json --perfil
```

`--perfil` selecciona `--profile-lfm3` en vez de `--bench-lfm3`. En los siete pasos se esperan 1.071 productos Q4_0 (tres FFN por capa, dos proyecciones por convolución y cinco por atención), tres clasificadores, 77 llamadas a `AttendLfm3` y 91 a `Lfm3ShortConv`. Como en el grafo de llama.cpp, las proyecciones son productos de matriz por vector: en twinBASIC se mide cada `MatVecQ4` completo, no sus bloques. El clasificador usa `MatVecSingle` con el embedding compartido. El resto por diferencia incluye normalización, RoPE, gestión de caché, selección y sobrecarga; sus llamadas cuentan pasos. Los contadores se reinician por entrada.

Los porcentajes se calculan sobre `prompt_ticks + decode_ticks`. Para estimar la sobrecarga, comparar las medianas de esa suma dividida por `clock_hz` en ambas series. `first_token_seconds` suma tokenización (análisis de IDs aquí), preparación, prompt y primera selección, sin carga ni E/S. En el EXE nuevo se descuenta esa selección de la velocidad de generación; las mediciones históricas la incluían.

### Una pasada instrumentada de LFM3 · 2026-12-22

Con el EXE temporal x64, `--profile-lfm3`, CPU a un hilo y contexto 128, `/tokens 3` seguido de `/ids 124894 13641 3879 267 893` produjo `20 296 267` («, in a»), como en la [referencia](../reference/lfm3/lfm3-q4_0-io.json). Carga: 20,20 s. Primer ID sin carga: 276,61 s. Dos pasos posteriores: 58,73 s/paso. Pico privado: 1,821 GiB.

Los productos Q4_0 consumieron **96,65 %** de los 394,07 s de inferencia y el clasificador, **3,27 %**. Las proyecciones de atención y convolución están incluidas en Q4_0, no en los tiempos de sus núcleos. Las llamadas y la suma de ticks cuadran. Es una observación aislada, no una mediana ni una medida de sobrecarga o mejora.

```text
EXE SHA-256 fd29f7c701fc87ce741ad3345e24bf27f50299d93bb8858c50c08fca07ca8cbc
GGUF SHA-256 a1b6f16392ee422327ba852945195320f3ef449e9f1ef9c057a20dc6936559de
BENCH_LFM3_LOAD clock_hz=10000000 load_ticks=201955596 baseline_peak=2560000 load_peak=1947889664 ctx=128
BENCH_LFM3_DONE mode=ids prompt_tokens=5 generated=3 decode_steps=2 tokenize_ticks=198 setup_ticks=7899 prompt_ticks=2766068655 decode_ticks=1174600323 inference_peak=1954754560 first_pick_ticks=17563
PROFILE_LFM3 op=q4 calls=1071 ticks=3808804126
PROFILE_LFM3 op=classifier calls=3 ticks=128772218
PROFILE_LFM3 op=attention calls=77 ticks=246596
PROFILE_LFM3 op=conv calls=91 ticks=434962
PROFILE_LFM3 op=rest calls=7 ticks=2411076
```
