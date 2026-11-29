# Tiznara

Empecé Tiznara para aprender cómo funcionan por dentro los motores de inferencia basados en Transformers. Como domino Visual Basic 6 y su sucesor moderno, twinBASIC, me resulta más fácil centrarme en lo que hace el motor que en aprender otro lenguaje.

Desarrollo Tiznara con amplia ayuda de agentes de código de IA en distintos entornos. Sé usar la IA, pero aún estoy aprendiendo cómo funciona la inferencia y qué papel tienen muchos de sus componentes. Los agentes me ayudan a implementar y comprobar el código, y a entender por qué funciona. Ojalá el proyecto también le sirva a quien quiera aprender lo mismo partiendo de un lenguaje que ya conoce.

Tiznara es un experimento escrito en twinBASIC para Windows x64. La consola genera continuaciones con dos modelos pequeños: Stories260K en inglés y cero-micro-es en español. También inspecciona archivos GGUF. Con `--stories-gguf`, la consola genera texto directamente con un único archivo de Stories260K que contiene los pesos F32 y su vocabulario; `--test-gguf` comprueba sus 4.096 logits de referencia.

## La consola en funcionamiento

![Consola de Tiznara mostrando los IDs de entrada, los IDs generados y las continuaciones en inglés con Stories260K GGUF F32 y F16, y en español con cero-micro-es](docs/consola.png)

Para probarlo, descarga o prepara los [modelos](models/README.md) y sigue la [guía de compilación](docs/COMPILAR.md). La [guía de uso](LEEME.txt) explica los comandos de la consola. Los modelos y el ejecutable no se incluyen en el repositorio.
