# Tiznara

Tiznara es un motor experimental de inferencia de modelos de lenguaje, escrito en twinBASIC para Windows x64. El objetivo es estudiar cómo funciona un Transformer al generar texto, con una implementación pequeña que se pueda leer y comprobar.

La consola genera continuaciones con dos modelos pequeños: Stories260K en inglés y cero-micro-es en español. También puede inspeccionar archivos GGUF, pero todavía no carga sus pesos para generar texto.

Para probarlo, descarga o prepara los [modelos](models/README.md) y sigue la [guía de compilación](docs/COMPILAR.md). La [guía de uso](LEEME.txt) explica los comandos de la consola. Los modelos y el ejecutable no se incluyen en el repositorio.
