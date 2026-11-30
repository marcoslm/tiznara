# Plan de escalado de Tiznara

El primer objetivo es generar con **Stories15M Q4_0** y medir el coste de escalar el motor Llama. El objetivo posterior es ejecutar **LFM3-1.7B de texto en Q4_0** en twinBASIC. Los hitos 1–6 están verificados. Los resultados y las regresiones existentes están en [DESARROLLO.md](../DESARROLLO.md).

## Hito 1 · Auditar Stories15M y fijar la referencia

1. Elegir el archivo público Q4_0 de unos 19 MB, fijar su revisión y verificar SHA-256. Conservar el GGUF localmente y registrar su procedencia en la guía de modelos cuando se incorpore como prueba. [Stories15M Q4_0](https://huggingface.co/ggml-org/models-moved/blob/main/tinyllamas/stories15M-q4_0.gguf)
2. Usar el inspector actual para inventariar dimensiones, contexto, parámetros de atención y RoPE, vocabulario, nombres, formas y tipos **por tensor**. Contrastar el inventario con el lector de referencia. Comprobar en concreto si el clasificador tiene tensor propio o comparte embeddings y si todos los formatos que aparecen tienen lector.
3. Preparar una referencia CPU de llama.cpp en una revisión registrada, con el mismo GGUF y una secuencia fija de IDs. Exportar logits del vocabulario completo en varias posiciones, incluida una con atención a tokens anteriores. Guardar además los IDs de entrada y la continuación greedy de un prompt corto. [Lector GGUF](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/gguf_reader.py) · [Grafo Llama](https://github.com/ggml-org/llama.cpp/blob/master/src/models/llama.cpp)

**Cierre.** Inventario cotejado, referencia reproducible y lista explícita de convenciones y tipos que Tiznara necesita para ese archivo. Si aparece un tipo adicional, resolverlo como cambio aislado con una prueba de bloque antes de integrar el cargador.

**Resultado verificado.** [Auditoría y regeneración](RECURSOS.md#referencia-stories15m-q4_0): 57 tensores, clasificador Q8_0 explícito (prueba de bloque aislada), 160.000 logits y 16 IDs greedy de llama.cpp. La inferencia en Tiznara se verifica por separado en el hito 2.

## Hito 2 · Inferir Stories15M con el motor actual

1. Sustituir los valores fijos de Stories260K por metadatos dentro de un perfil Llama acotado. Validar presencia de pesos, formas, divisibilidad de cabezas, alineación y tamaño de filas cuantizadas, rangos en archivo y límites de memoria. Comprobar productos y posiciones en 64 bits antes de reservar o convertir a índices menores. Admitir el clasificador compartido solo cuando el formato lo permita.
2. Conservar la carga a `Single` y probar primero `Forward` con los IDs fijos. Comparar el vector completo de logits y registrar error máximo, RMS y ganadores. Una diferencia frente a un kernel cuantizado de llama.cpp puede venir de la aritmética. Si ocurre, contrastar también con una referencia FP32 que use los mismos pesos desempaquetados y documentar la tolerancia para cada referencia.
3. Adaptar el vocabulario integrado al tamaño y las convenciones reales del archivo. Cotejar IDs, BOS/EOS y texto decodificado con la referencia. Probar la consola desde una carpeta que contenga únicamente el EXE y el GGUF. Cubrir texto, entrada por IDs y el límite de contexto.

**Cierre.** Stories15M supera la comprobación numérica con tolerancias registradas y genera una continuación desde un único GGUF. Se comprueba que un archivo truncado o incompatible falla con un diagnóstico concreto y que siguen pasando Stories260K v0, GGUF F32/F16/Q4_0 y cero-micro-es.

**Resultado verificado.** [Stories15M genera desde un solo GGUF](../DESARROLLO.md#estado-y-siguiente-hito) y reproduce los primeros 16 tokens greedy de llama.cpp con texto y con IDs. El error máximo respecto a los mismos pesos desempaquetados es `2,52724 × 10⁻⁵` (RMS `8,58269 × 10⁻⁶`, ganadores 5/5); la [comparación con el kernel cuantizado](RECURSOS.md#separar-el-error-del-motor-del-kernel-cuantizado) también pasa su tolerancia. Nueve archivos incompatibles se rechazaron con código 1 y las regresiones existentes pasan.

## Hito 3 · Medir carga, memoria y velocidad

1. Medir Stories260K y Stories15M en el mismo Windows x64, con el mismo ejecutable, configuración e IDs comparables. Registrar CPU, RAM, versiones, tipo de pesos y longitud efectiva del contexto.
2. Separar tiempo de carga, procesamiento del prompt y generación. Registrar MB del archivo, memoria privada máxima del proceso durante la carga y la inferencia, bytes de pesos y caché calculados, y tokens/s para prompt y generación. Usar al menos tres repeticiones y publicar la mediana. Si se mide el primer arranque, anotarlo aparte de las repeticiones.
3. A partir de esas medidas, fijar el presupuesto de RAM y el contexto inicial para la prueba con LFM3. Expandir 1.700 millones de pesos a cuatro bytes supondría unos 6,8 GB solo en pesos. Estimar por separado cachés, buffers y pico de carga para el GGUF concreto.

**Cierre.** Tabla reproducible con los dos modelos y un presupuesto explícito antes de intentar alojar LFM3 en memoria.

**Resultado verificado.** [Línea base reproducible](MEDICIONES.md#resultados) con cinco repeticiones por modelo, sin cambiar `Forward`. Stories15M alcanza 3,92 tok/s de generación y un pico de carga de 196,90 MiB. El [presupuesto provisional de LFM3](MEDICIONES.md#presupuesto-provisional-para-lfm3) fija 128 tokens de contexto y ≤ 2,5 GiB de pico privado; hay que evitar una segunda copia de los pesos al cargar.

## Hito 4 · Multiplicar con pesos Q4_0 compactos

1. Mantener las matrices Q4_0 en bloques GGML y hacer que `MatVec` consuma una fila por bloques. Empezar con un producto escalar acumulado en `Single` y conservar el camino actual para los tensores F32/F16. Incluir la lectura de una fila de embedding y la proyección de salida cuando usen pesos compactos o compartidos.
2. Comparar el producto por fila con el mismo tensor desempaquetado, después los logits de Stories260K y Stories15M y finalmente la generación. Repetir las mediciones del hito 3 en ambas rutas con el mismo GGUF. [Implementación de referencia de Q4_0 en GGML](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c)
3. Resolver las rutas de acceso restantes solo cuando hagan falta. Empezar con lectura por tensor y buffers acotados. Si las medidas lo justifican, estudiar mapeo de archivo, vectorización o varios hilos como cambios separados.

**Cierre.** El motor genera con los pesos Q4_0 compactos, el pico de memoria baja de forma medida y la comparación numérica sigue pasando. Registrar el coste en tokens/s, aunque el primer kernel resulte más lento. Si el presupuesto de LFM3 sigue sin cumplirse, resolver la causa antes de integrar el modelo completo.

**Resultado verificado.** [Comparación con el mismo EXE y GGUF](MEDICIONES.md#hito-4--q4_0-compacto-frente-a-single): 164.096 logits exactos y la misma generación; en Stories15M el pico de carga baja de 111,04 a 61,25 MiB y la generación de 3,82 a 2,57 tok/s. Se evita copiar los pesos al activar la sesión y se mantiene `Single` como ruta predeterminada. El presupuesto provisional de LFM3 se mantiene; el Q6_K y la elección del GGUF quedan para la auditoría.

## Hito 5 · Auditar LFM3-1.7B de texto

1. Fijar revisión, nombre exacto y SHA-256 de un **Q4_0 estándar, no QAD**, del checkpoint de Liquid AI. Su publicación solo ofrece Q4_0 en variante QAD; se decidió auditar la [conversión directa desde F16 de ss-lab](LFM3.md#artefacto-fijado) en lugar de cuantizar localmente. Inventariar los tipos reales por tensor, parámetros, disposición, vocabulario y formato de prompt. Ejecutar ese mismo archivo en una versión compatible de llama.cpp y guardar los IDs, logits y salidas intermedias que servirán para depurar. [Publicación de los GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)
2. Trazar el mapa de las 24 capas a partir del archivo y el grafo de referencia. Identificar convolución causal con estado, atención de ventana, atención global, compuertas por cabeza, RoPE parcial y orden de normalización. Dimensionar por separado el estado de convolución, las cachés de atención y los pesos. [Arquitectura de Liquid AI](https://www.liquid.ai/blog/lfm3)
3. Decidir con el inventario si se puede reutilizar el almacenamiento compacto del hito 4 y qué tipos u operaciones faltan. Acotar la primera prueba a CPU, texto, una secuencia y un contexto corto.

**Cierre.** Mapa de tensores y operadores, referencia local utilizable y presupuesto de memoria compatible con el equipo. Cualquier tipo de peso o comportamiento del tokenizador que quede por implementar tiene una prueba prevista.

**Resultado verificado.** [Auditoría completa](LFM3.md): GGUF Q4_0 directo (no QAD) de `ss-lab`, revisión `c63dfb2` y SHA-256 del archivo completo; 287 tensores cotejados con `GGUFReader` y con el inspector, 153 Q4_0, 133 F32 y el embedding Q6_K compartido con la salida. Tres clases de capa, RoPE NEOX global/SWA, convolución causal de siete taps, compuertas por cabeza y doble norma posterior identificadas en el grafo. Referencia CPU de llama.cpp con 640.000 logits, 260 registros de activaciones internas y 768 pesos Q6_K; dos ejecuciones idénticas. Pico privado medido en llama.cpp: 1,123 GiB. El presupuesto de Tiznara (≤ 2,5 GiB, contexto 128) sigue siendo una estimación de diseño. La primera prueba se acota a CPU, texto, una secuencia y 128 tokens.

## Hito 6 · Primera inferencia LFM3

1. Comparar por separado los tres tipos de bloque con la referencia. Probar el estado inicial, su actualización entre tokens, el reinicio de secuencia y el borde de la ventana deslizante con una prueba pequeña. Verificar las normalizaciones, compuertas y RoPE en el orden que dicta el grafo.
2. Ensamblar el recorrido completo con IDs fijos. Comparar logits y ganadores en varias posiciones y usar las salidas por bloque para localizar la primera divergencia. Añadir después la tokenización y la preparación del prompt que requiera el modelo.
3. Generar una continuación greedy desde el EXE y un único GGUF. Medir RAM y velocidad con la misma metodología y repetir las regresiones de Llama y Cero.

**Cierre.** LFM3 Q4_0 genera texto en Tiznara con paridad numérica documentada y dentro del presupuesto medido. Evaluar después Q4_K_M con un inventario propio de tipos y una comparación de calidad, RAM y velocidad. Puede abordarse en otro hito si el resultado lo justifica.

**Resultado verificado.** [LFM3](LFM3.md#consola-de-texto-y-chat) ejecuta las 24 capas en CPU con un solo GGUF y contexto 128. El recorrido numérico reproduce 5/5 ganadores frente a las referencias cuantizada y F32, y la consola aislada reproduce la continuación de ocho IDs y el chat de un turno de llama.cpp. Pasaron las regresiones de Llama y Cero. [Tres arranques](MEDICIONES.md#medir-la-consola-lfm3) alcanzaron un pico máximo de 1,821 GiB y una mediana de 0,01681 tok/s en generación. La próxima decisión es cómo reducir ese coste sin perder paridad y cuándo auditar Q4_K_M.

Al cerrar cada hito, actualizar **Estado y siguiente hito** en [DESARROLLO.md](../DESARROLLO.md) con el artefacto probado, comandos o reproducción, resultados y decisión siguiente. Mantener las descargas en la [guía de modelos](../models/README.md) y las referencias reproducibles en [Recursos](RECURSOS.md).
