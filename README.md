# Tiznara

Empecé Tiznara para aprender cómo funcionan por dentro los motores de inferencia basados en Transformers. Como domino Visual Basic 6 y su sucesor moderno, twinBASIC, me resulta más fácil centrarme en lo que hace el motor que en aprender otro lenguaje.

Desarrollo Tiznara con amplia ayuda de agentes de código de IA en distintos entornos. Sé usar la IA, pero aún estoy aprendiendo cómo funciona la inferencia y qué papel tienen muchos de sus componentes. Los agentes me ayudan a implementar y comprobar el código, y a entender por qué funciona. Ojalá el proyecto también le sirva a quien quiera aprender lo mismo partiendo de un lenguaje que ya conoce.

Tiznara es un experimento escrito en twinBASIC para Windows x64. La consola genera continuaciones con Stories260K y Stories15M en inglés y con cero-micro-es en español. También inspecciona archivos GGUF. Las variantes GGUF de la tabla contienen los pesos y el vocabulario en un solo archivo.

## Modelos soportados

| Modelo | Tipo | Cuantización | Parámetro de arranque | Tamaño |
| --- | --- | --- | --- | ---: |
| Stories260K (inglés) | Checkpoint v0 | F32 | Sin parámetro (predeterminado) | 1,057 MB |
| Stories260K (inglés) | GGUF | F32 | `--stories-gguf` | 1,185 MB |
| Stories260K (inglés) | GGUF | F16 + F32 | `--stories-gguf-f16` | 0,601 MB |
| Stories260K (inglés) | GGUF | Q4_0 + F32 | `--stories-gguf-q4_0`<br>`--stories-gguf-q4_0-compact` | 0,371 MB |
| Stories15M (inglés) | GGUF | Q4_0 + Q8_0 + F32 | `--stories15m`<br>`--stories15m-compact` | 19,077 MB |
| cero-micro-es base (español) | Checkpoint v0 | F32 | `--cero` | 23,098 MB |
| LFM3-1.7B (texto, en desarrollo) | GGUF | Q4_0 + Q6_K + F32 | — (en desarrollo; `--gguf` solo inspecciona) | 1.049,616 MB |

El tamaño corresponde al archivo del modelo (1 MB = 1.000.000 bytes) y no incluye el vocabulario cuando va por separado: los checkpoint v0 necesitan `tok512.bin` o `tok-cero.bin`. Las variantes GGUF contienen pesos y vocabulario en el mismo archivo.

La fila de LFM3-1.7B señala el trabajo en curso: está [auditado con una referencia CPU](docs/LFM3.md), pero la consola todavía no lo ejecuta; solo se puede inspeccionar con `--gguf`. Su primera inferencia es el siguiente hito.

Para cambiar de modelo dentro de la consola, usa `/modelo` con el nombre del parámetro sin los guiones iniciales (por ejemplo, `/modelo stories15m`). El checkpoint predeterminado no tiene opción de línea de comandos: se selecciona con `/modelo stories`.

### Rendimiento

Medianas de cinco repeticiones con el mismo ejecutable Windows x64 (twinBASIC 0.15.1050) el 30 de noviembre de 2026 en un Ryzen 7 3800X. «Expandido» ensancha los pesos cuantizados a `Single`; «compacto» conserva los bloques Q4_0 del mismo GGUF y deja el resto en `Single`. El pico es el compromiso privado del proceso: máximo durante la carga / mayor valor observado en inferencia. [Método y capturas](docs/MEDICIONES.md#hito-4--q4_0-compacto-frente-a-single).

| Modelo / ruta | Carga | Prompt | Generación | Pico privado: carga / inferencia |
| --- | ---: | ---: | ---: | ---: |
| Stories260K · expandido | 14,04 ms | 215,89 tok/s | 201,45 tok/s | 3,66 / 3,64 MiB |
| Stories260K · compacto | 8,74 ms | 109,56 tok/s | 106,54 tok/s | 2,83 / 2,80 MiB |
| Stories15M · expandido | 996,92 ms | 3,85 tok/s | 3,82 tok/s | 111,04 / 103,51 MiB |
| Stories15M · compacto | 660,68 ms | 2,58 tok/s | 2,57 tok/s | 61,25 / 53,69 MiB |

## La consola en funcionamiento

![Consola de Tiznara mostrando los IDs de entrada, los IDs generados y las continuaciones en inglés con Stories260K GGUF F32 y F16, y en español con cero-micro-es](docs/consola.png)

Para probarlo, descarga o prepara los [modelos](models/README.md) y sigue la [guía de compilación](docs/COMPILAR.md). La [guía de uso](LEEME.txt) explica los comandos de la consola. Los modelos y el ejecutable no se incluyen en el repositorio.
