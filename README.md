# Tiznara

Empecé Tiznara para aprender cómo funcionan por dentro los motores de inferencia basados en Transformers. Como domino Visual Basic 6 y su sucesor moderno, twinBASIC, me resulta más fácil centrarme en lo que hace el motor que en aprender otro lenguaje.

Desarrollo Tiznara con amplia ayuda de agentes de código de IA en distintos entornos. Sé usar la IA, pero aún estoy aprendiendo cómo funciona la inferencia y qué papel tienen muchos de sus componentes. Los agentes me ayudan a implementar y comprobar el código, y a entender por qué funciona. Ojalá el proyecto también le sirva a quien quiera aprender lo mismo partiendo de un lenguaje que ya conoce.

Tiznara es un experimento escrito en twinBASIC para Windows x64. La consola genera continuaciones con Stories260K y Stories15M en inglés y con cero-micro-es en español. También inspecciona archivos GGUF. Las variantes GGUF de la tabla contienen los pesos y el vocabulario en un solo archivo.

## Modelos soportados

| Modelo | Tipo de archivo | Cuantización de los pesos | Parámetro de arranque | Tamaño en disco | Benchmark (mediana) |
| --- | --- | --- | --- | ---: | --- |
| Stories260K (inglés) | Checkpoint v0 + vocabulario separado | F32 (sin cuantizar) | Sin parámetro (predeterminado) | 1,057 MB | — |
| Stories260K (inglés) | GGUF | F32 (sin cuantizar) | `--stories-gguf` | 1,185 MB | — |
| Stories260K (inglés) | GGUF | F16 + F32 | `--stories-gguf-f16` | 0,601 MB | — |
| Stories260K (inglés) | GGUF | Q4_0 + F32 | `--stories-gguf-q4_0`<br>`--stories-gguf-q4_0-compact` | 0,371 MB | Carga: 14,04 → 8,74 ms<br>Prompt: 215,89 → 109,56 tok/s<br>Generación: 201,45 → 106,54 tok/s<br>Pico privado de carga: 3,66 → 2,83 MiB<br>Pico observado en inferencia: 3,64 → 2,80 MiB |
| Stories15M (inglés) | GGUF | Q4_0 + Q8_0 + F32 | `--stories15m`<br>`--stories15m-compact` | 19,077 MB | Carga: 996,92 → 660,68 ms<br>Prompt: 3,85 → 2,58 tok/s<br>Generación: 3,82 → 2,57 tok/s<br>Pico privado de carga: 111,04 → 61,25 MiB<br>Pico observado en inferencia: 103,51 → 53,69 MiB |
| cero-micro-es base (español) | Checkpoint v0 + vocabulario separado | F32 (sin cuantizar) | `--cero` | 23,098 MB | — |
| LFM3-1.7B (texto, en desarrollo) | GGUF | Q4_0 + Q6_K + F32 | — (en desarrollo; `--gguf` solo inspecciona) | 1.049,616 MB | — |

El tamaño corresponde al archivo del modelo (1 MB = 1.000.000 bytes) y no incluye el vocabulario cuando va por separado. Los [resultados del benchmark](docs/MEDICIONES.md#hito-4--q4_0-compacto-frente-a-single) son medianas de cinco repeticiones con el mismo ejecutable Windows x64 (twinBASIC 0.15.1050) el 30 de noviembre de 2026 en un Ryzen 7 3800X. Las flechas indican **Q4_0 expandido a `Single` → Q4_0 compacto**; el resto de pesos sigue en `Single` en ambas rutas y el archivo GGUF es el mismo. «—» indica que no hay mediciones publicadas para esa variante.

Para cambiar de modelo dentro de la consola, usa `/modelo` con el nombre del parámetro sin los guiones iniciales (por ejemplo, `/modelo stories15m`). El checkpoint predeterminado no tiene opción de línea de comandos: se selecciona con `/modelo stories`.

La fila de LFM3-1.7B señala el trabajo en curso: está [auditado con una referencia CPU](docs/LFM3.md), pero la consola todavía no lo ejecuta; solo se puede inspeccionar con `--gguf`. Su primera inferencia es el siguiente hito.

## La consola en funcionamiento

![Consola de Tiznara mostrando los IDs de entrada, los IDs generados y las continuaciones en inglés con Stories260K GGUF F32 y F16, y en español con cero-micro-es](docs/consola.png)

Para probarlo, descarga o prepara los [modelos](models/README.md) y sigue la [guía de compilación](docs/COMPILAR.md). La [guía de uso](LEEME.txt) explica los comandos de la consola. Los modelos y el ejecutable no se incluyen en el repositorio.
