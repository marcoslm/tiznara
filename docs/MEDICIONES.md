# Hito 3 · Línea base en Windows x64

## Cómo reproducirla

Prepara [los GGUF Q4_0 de Stories260K y Stories15M](../models/README.md), compila en win64 según la [guía de compilación](COMPILAR.md) y, desde la raíz, ejecuta con Python 3.11+ x64:

```powershell
python tools/medir_stories.py --twinbasic 0.15.1050 --repetitions 5 --output .\stories-medicion.json
```

Ajusta la versión al compilador usado. `--exe` admite la ruta del binario temporal y busca los modelos donde los buscaría el propio EXE. El [controlador](../tools/medir_stories.py) comprueba el SHA-256 de ambos GGUF, inicia un proceso nuevo por pasada, ejecuta un modelo a la vez y alterna el orden por ronda. Guarda la primera pasada aparte: **no es una medida en frío**, porque no se vacía la caché del sistema y la verificación de huellas ya leyó los archivos. Las medianas excluyen esa pasada.

- **Misma carga de trabajo:** contexto asignado de 128 tokens, una secuencia, un hilo de inferencia, ocho IDs de entrada (`1 403 407 261 378 432 383 286`) y 24 pasos greedy completos. Son los mismos números, no las mismas piezas: los vocabularios son distintos. El benchmark no corta por EOS, para ejecutar exactamente el mismo número de pasos, y comprueba que los IDs producidos se repiten en todas las pasadas de cada modelo.
- **Tiempos:** [el benchmark twinBASIC](../src/Sources/Benchmark.twin) usa `QueryPerformanceCounter`. Cronometra `OpenModel` (lectura, vocabulario, desempaquetado y entrega de la sesión), reserva KV, ocho llamadas a `Forward` del prompt y, por separado, 24 pares de `BestToken` + `Forward`. No cuenta arranque del EXE, tokenización, impresión, ni tiempo del monitor antes de la inferencia.
- **Memoria:** se mide el **compromiso privado** del proceso, no el working set ni la caché de archivos. El pico de carga es `PeakPagefileUsage` de [Windows](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex), leído justo al terminar la carga; incluye el pequeño coste de arranque. El monitor habilita la inferencia después de ese punto y muestrea `PrivateUsage` con un intervalo objetivo de 2 ms, más lecturas internas inicial y final. Si no se supera el pico acumulado previo, el máximo de inferencia es el **mayor valor observado**, no una cota frente a picos submuestreados. Los bytes teóricos de pesos son los de `Data() As Single`; KV es `2 × capas × ancho_KV × contexto × 4`.

## Resultados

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

Stories15M generó unas **52 veces más despacio** con este motor. Su pico de carga fue unos **93 MiB** mayor que el de inferencia, prácticamente el tamaño de su vector de pesos. El resultado es coherente con la [entrega `active = candidate`](../src/Sources/ModelSelection.twin#L43): durante el cambio de sesión se solapan ambos vectores. Para LFM3 no conviene replicar esta copia. Las cifras de velocidad no se extrapolan a LFM3 ni predicen cuánto acelerará o ralentizará un kernel compacto.

## Presupuesto provisional para LFM3

La [publicación oficial de Liquid AI](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/README.md#qad-q4_0-gguf) ofrece como Q4_0 el checkpoint **QAD**, no un Q4_0 sin destilación. Para estimar RAM usamos como candidato concreto la [conversión Q4_0 directa de ss-lab](https://huggingface.co/ss-lab/LFM3-1.7B-GGUF/blob/c63dfb216c89aa0d51b22ba282eae0f72d4b6fa7/LFM3-1.7B-Q4_0.gguf), no QAD. No se cargó ni se verificó el hash del GGUF completo. La elección del artefacto definitivo y su prueba en llama.cpp quedan para el hito 5.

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

El pico estimado añade al almacenamiento residente el tensor empaquetado más grande (205,08 MiB) como buffer de lectura, y la reserva de 128 MiB. Una segunda copia del modelo durante la entrega de la sesión llevaría el caso todo F32 a **13,01 GiB**. El objetivo para la primera ejecución de LFM3 es **≤ 2,5 GiB de pico privado del proceso** y comenzar con **≥ 6 GiB** de RAM disponible y margen de compromiso; no implica que ya quepa en el cargador actual (acotado a 160 MiB de archivo y 128 MiB de pesos). Mantener una sola copia en memoria y validar el pico medido antes de intentar la integración completa.
