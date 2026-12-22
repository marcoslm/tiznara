# Tiznara

**Proyecto congelado para estudio.** [Sigue una coma desde el texto hasta los logits](docs/APRENDER.md) o [calcula un Transformer de bolsillo a mano](docs/BOLSILLO.md). No necesitas instalar nada ni descargar modelos. [Estado y límites conocidos](DESARROLLO.md).

Empecé Tiznara para aprender cómo funcionan por dentro los motores de inferencia basados en Transformers. Como domino Visual Basic 6 y su sucesor moderno, twinBASIC, me resulta más fácil centrarme en lo que hace el motor que en aprender otro lenguaje.

He desarrollado Tiznara con amplia ayuda de agentes de código de IA en distintos entornos. Sé usar la IA, pero aún estoy aprendiendo cómo funciona la inferencia y qué papel tienen muchos de sus componentes. Los agentes me ayudan a implementar y comprobar el código, y a entender por qué funciona. Ojalá el proyecto también le sirva a quien quiera aprender lo mismo partiendo de un lenguaje que ya conoce.

Tiznara es un motor de inferencia experimental escrito en twinBASIC para Windows x64. Carga y ejecuta modelos de lenguaje pequeños, bien desde un checkpoint v0 de llama2.c, bien directamente desde un GGUF: en las variantes GGUF lee los pesos y el vocabulario del mismo archivo, sin checkpoint ni tokenizador aparte. La consola genera continuaciones con Stories260K (F32, F16 y Q4_0), Stories15M (Q4_0, Q8_0 y F32) y cero-micro-es base (checkpoint v0), y puede conservar los bloques Q4_0 en RAM con el modo compacto. LFM3-1.7B tiene una consola de texto y chat de un turno en CPU, con contexto 128. `--gguf` inspecciona archivos GGUF v2 y v3 sin ejecutar el modelo.

## Modelos soportados

| Modelo | Tipo | Cuantización | Parámetro de arranque | Tamaño |
| --- | --- | --- | --- | ---: |
| Stories260K (inglés) | Checkpoint v0 | F32 | Sin parámetro (predeterminado) | 1,057 MB |
| Stories260K (inglés) | GGUF | F32 | `--stories-gguf` | 1,185 MB |
| Stories260K (inglés) | GGUF | F16 + F32 | `--stories-gguf-f16` | 0,601 MB |
| Stories260K (inglés) | GGUF | Q4_0 + F32 | `--stories-gguf-q4_0`<br>`--stories-gguf-q4_0-compact` | 0,371 MB |
| Stories15M (inglés) | GGUF | Q4_0 + Q8_0 + F32 | `--stories15m`<br>`--stories15m-compact` | 19,077 MB |
| cero-micro-es base (español) | Checkpoint v0 | F32 | `--cero` | 23,098 MB |
| LFM3-1.7B (texto) | GGUF | Q4_0 + Q6_K + F32 | `--lfm3` (consola separada) | 1.049,616 MB |

El tamaño corresponde al archivo del modelo (1 MB = 1.000.000 bytes) y no incluye el vocabulario cuando va por separado: los checkpoint v0 necesitan `tok512.bin` o `tok-cero.bin`. Las variantes GGUF contienen los pesos y el vocabulario en el mismo archivo; la consola las abre con un solo archivo y sin checkpoint.

Para cambiar de modelo dentro de la consola, usa `/modelo` con el nombre del parámetro sin los guiones iniciales: `/modelo stories`, `/modelo stories-gguf`, `/modelo stories-gguf-f16`, `/modelo stories-gguf-q4_0`, `/modelo stories15m` o `/modelo cero`. Añade `-compact` a `stories-gguf-q4_0` y `stories15m` para conservar Q4_0 en RAM. El checkpoint de Stories260K es el modelo predeterminado y no tiene opción de línea de comandos: `/modelo stories` vuelve a él. LFM3 se inicia con `--lfm3`; usa `/chat` para un turno de chat y no cambia de modelo en caliente.

### Rendimiento

Medianas de cinco repeticiones con el mismo ejecutable Windows x64 (twinBASIC 0.15.1050) el 30 de noviembre de 2026 en un Ryzen 7 3800X. «Expandido» ensancha los pesos cuantizados a `Single`; «compacto» conserva los bloques Q4_0 del mismo GGUF y deja el resto en `Single`. El pico es la memoria privada comprometida del proceso, no el working set: máximo durante la carga / mayor valor observado en inferencia. [Método y capturas](docs/MEDICIONES.md#hito-4--q4_0-compacto-frente-a-single).

| Modelo / ruta | Carga | Prompt | Generación | Pico privado: carga / inferencia |
| --- | ---: | ---: | ---: | ---: |
| Stories260K · expandido | 14,04 ms | 215,89 tok/s | 201,45 tok/s | 3,66 / 3,64 MiB |
| Stories260K · compacto | 8,74 ms | 109,56 tok/s | 106,54 tok/s | 2,83 / 2,80 MiB |
| Stories15M · expandido | 996,92 ms | 3,85 tok/s | 3,82 tok/s | 111,04 / 103,51 MiB |
| Stories15M · compacto | 660,68 ms | 2,58 tok/s | 2,57 tok/s | 61,25 / 53,69 MiB |

La ruta compacta reduce el pico de carga un 22,6 % en Stories260K y un 44,8 % en Stories15M, a cambio de un 47,1 % y un 32,8 % menos de velocidad de generación. `Single` sigue siendo la ruta predeterminada para Stories. Para LFM3, en [tres arranques independientes](docs/MEDICIONES.md#medir-la-consola-lfm3), el pico privado máximo fue 1,821 GiB y la mediana de generación fue 0,01681 tok/s (59,5 s por token). La consola LFM3 sirve como referencia numérica, no como chat interactivo rápido.

## La consola en funcionamiento

![Consola de Tiznara mostrando los IDs de entrada, los IDs generados y las continuaciones en inglés con Stories260K GGUF F32 y F16, y en español con cero-micro-es](docs/consola.png)

Para probarlo, descarga o prepara los [modelos](models/README.md) y sigue la [guía de compilación](docs/COMPILAR.md). La [guía de uso](LEEME.txt) explica los comandos de la consola. Los pesos y el ejecutable no se incluyen en el repositorio: los modelos se descargan y el EXE se compila en local.

## Licencia

El código de Tiznara se distribuye bajo la licencia MIT. El texto completo está en [LICENSE](LICENSE).

### Avisos y licencias de terceros

- **llama2.c**, de Andrej Karpathy: licencia MIT, Copyright (c) 2023 Andrej. El ejemplo de Transformer mínimo sigue su `forward()` y las referencias de Stories260K se generaron con él. Texto completo en [docs/AVISOS-DE-TERCEROS.txt](docs/AVISOS-DE-TERCEROS.txt) y en [ejemplos/transformer-minimo/LICENSE.txt](ejemplos/transformer-minimo/LICENSE.txt).
- **llama.cpp**, de los autores de ggml: licencia MIT. La tabla Unicode de LFM3 se deriva de la revisión auditada; su licencia se conserva en [LICENSE-llama.cpp.txt](reference/lfm3/LICENSE-llama.cpp.txt).
- **LFM3-1.7B**, de Liquid AI: las referencias de `reference/lfm3/` se generaron a partir de su modelo (GGUF de ss-lab). Texto completo de la licencia en [reference/lfm3/LICENSE-LFM.txt](reference/lfm3/LICENSE-LFM.txt).
- **cero-micro-es**, de Jhoni Cerón: licencia MIT. Detalles y enlace al modelo en [models/README.md](models/README.md).
- **Stories260K y Stories15M**: pesos de Andrej Karpathy publicados por ggml-org. No se distribuyen en el repositorio; los detalles están en [models/README.md](models/README.md).
