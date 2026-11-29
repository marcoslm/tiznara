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
| Stories260K (inglés) | GGUF | Q4_0 + F32 | `--stories-gguf-q4_0` | 0,371 MB | Carga: 14,8 ms<br>Prompt: 218,62 tok/s<br>Generación: 203,98 tok/s<br>Pico privado: 4,78 / 3,63 MiB |
| Stories15M (inglés) | GGUF | Q4_0 + Q8_0 + F32 | `--stories15m` | 19,077 MB | Carga: 989,3 ms<br>Prompt: 3,94 tok/s<br>Generación: 3,92 tok/s<br>Pico privado: 196,90 / 103,82 MiB |
| cero-micro-es base (español) | Checkpoint v0 + vocabulario separado | F32 (sin cuantizar) | `--cero` | 23,098 MB | — |

El tamaño corresponde al archivo del modelo (1 MB = 1.000.000 bytes) y no incluye el vocabulario cuando va por separado. Los [resultados del benchmark](docs/MEDICIONES.md#resultados) son medianas de cinco repeticiones con el mismo ejecutable Windows x64 en un Ryzen 7 3800X. El pico privado se indica como carga / inferencia observada. «—» indica que no hay mediciones publicadas para esa variante.

Para cambiar de modelo dentro de la consola, usa `/modelo` con el nombre del parámetro sin los guiones iniciales (por ejemplo, `/modelo stories15m`). Para volver al checkpoint predeterminado, usa `/modelo stories`.

## La consola en funcionamiento

![Consola de Tiznara mostrando los IDs de entrada, los IDs generados y las continuaciones en inglés con Stories260K GGUF F32 y F16, y en español con cero-micro-es](docs/consola.png)

Para probarlo, descarga o prepara los [modelos](models/README.md) y sigue la [guía de compilación](docs/COMPILAR.md). La [guía de uso](LEEME.txt) explica los comandos de la consola. Los modelos y el ejecutable no se incluyen en el repositorio.
