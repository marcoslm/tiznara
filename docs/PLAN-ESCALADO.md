# Plan de desarrollo de Tiznara · rendimiento en CPU

Los hitos 1–6 están cerrados: Stories15M desde GGUF, pesos compactos y primera inferencia LFM3. El [resumen del desarrollo](../DESARROLLO.md#resultados-ya-verificados) enlaza las pruebas y mediciones; el detalle histórico del plan queda en Git, en `ff550fa`.

**Objetivo:** hacer utilizable LFM3-1.7B en CPU sin perder la capacidad de verificar el motor. Windows x64, un EXE y un GGUF, sin instalar dependencias de ejecución ni necesitar GPU, CUDA o Vulkan. Python y las herramientas de referencia son solo de desarrollo. Mantener inicialmente texto, una secuencia, contexto 128 y el [GGUF Q4_0 fijado](../models/README.md#lfm3-17b-q4_0-texto-referencia). La [línea base](MEDICIONES.md#medir-la-consola-lfm3) es 0,01681 tok/s y 1,821 GiB de pico privado; el límite para ese perfil sigue en 2,5 GiB.

## Hito 6.5 · Consolidación didáctica

**Cerrado:** [guía de lectura](APRENDER.md) y [ejemplo resuelto](BOLSILLO.md).

**Objetivo:** que una persona que conoce BASIC pero no Transformers pueda seguir una inferencia desde el texto hasta el siguiente token, calcular un ejemplo a mano y localizar cada paso en el motor. Este hito precede a las mediciones del hito 7. No requiere cargar modelos, compilar ni ejecutar benchmarks.

1. **Crear una puerta de entrada.** Enlazar desde el [estado del proyecto](../DESARROLLO.md#estado-y-siguiente-hito) un índice de aprendizaje en español. Empezar con un diagrama de una inferencia y un mapa de módulos y funciones. Distinguir lo que ocurre al cargar, una vez por entrada y una vez por token.
2. **Recorrer primero el camino sencillo.** Usar Stories como hilo conductor: números en memoria, vectores y matrices, tokenización, embedding, RMSNorm, atención, RoPE, caché KV, conexiones residuales, FFN, logits y selección del siguiente ID. Después explicar GGUF, F16, Q4_0, Q8_0 y Q6_K, y qué cambia en LFM3 al alternar convolución causal y atención global o de ventana. Dejar la optimización para el final.
3. **Resolver una inferencia diminuta.** Mostrar dimensiones, valores intermedios y redondeos. Empezar con un producto matriz-vector de 3 × 3 y seguir con un ejemplo de dos tokens que permita ver qué se guarda y reutiliza. Separar los datos inventados de las referencias reales e incluir ejercicios con solución.
4. **Conectar teoría y código.** En cada etapa explicar para qué sirve, qué entra y qué sale. Enlazar la operación de llama.cpp o GGML en la revisión de referencia, su equivalente en twinBASIC y la prueba que lo comprueba. Señalar diferencias de representación, índices, precisión y orden de acumulación, sin suponer una traducción línea por línea.
5. **Comentar las decisiones en las fuentes.** Explicar dimensiones, desplazamientos, reutilización de memoria y motivos de los bucles menos evidentes. Evitar narrar la sintaxis. Conservar la ruta escalar legible y no cambiar el cálculo ni mezclar esta revisión con optimizaciones.

**Criterio de cierre:** desde el índice se puede seguir un token sin conocer los nombres de los módulos, reproducir a mano el ID ganador del ejemplo y encontrar la función y la prueba de cada etapa. Revisar enlaces, cuentas y correspondencia con las fuentes; comprobar que los cambios en el motor son solo comentarios. Las mediciones no son requisito de este hito.

## Fase I · Medir y mejorar un hilo

### Hito 7 · Medir dónde se va el tiempo

1. Añadir un perfil opcional, sin cambiar el cálculo: tiempos y llamadas de productos Q4_0, clasificador, atención, convolución y resto. Usar contadores por operación o fase, nunca por peso ni por bloque en la ruta medida; contrastar la sobrecarga del perfil con una corrida sin instrumentación. Separar carga, tokenización, tiempo al primer token y generación. El cálculo comienza con los IDs fijos del hito 6, no con prompts distintos entre motores.
2. Medir Tiznara y llama.cpp a **un hilo** en el mismo Ryzen 7 3800X, con el mismo GGUF, entradas, pasos de generación y CPU solamente. Añadir una referencia de llama.cpp con ocho hilos para orientar el hito 9. Registrar revisión, compilación, instrucciones CPU habilitadas, hilos efectivos, tamaños de lote, caché KV y contexto pedido/efectivo. El exportador numérico del hito 5 deshabilita SIMD opcional; **no sirve como única referencia de velocidad**. Tampoco mezclar una corrida batched de llama.cpp con el bucle token a token de Tiznara sin etiquetarla.
3. Guardar datos brutos, medianas de al menos tres repeticiones para las configuraciones decisivas y pico privado. Usar pruebas cortas para iterar; medir el modelo completo antes de aceptar cambios. Mantener separadas la exactitud frente a pesos desempaquetados y las diferencias frente al kernel cuantizado de llama.cpp.

**Salida:** tabla reproducible, porcentaje del tiempo por operación y primer cambio elegido a partir de los datos. Si domina el clasificador en vez de Q4_0, cambiar el orden del hito 8, no el modelo de prueba.

### Hito 8 · Acelerar el kernel a un hilo

1. Consultar la documentación oficial de twinBASIC sobre código nativo, opciones de compilación y SIMD; anotar versión y edición, y verificar las opciones posibles con un microbenchmark y, si se puede, inspección del código generado. No asumir que el compilador vectoriza un bucle por sí solo.
2. Probar **una variante por vez** sobre filas reales: tabla de escalas F16; desempaquetado fusionado con el producto sin temporal de 32 pesos; reducir llamadas o trabajo escalar medido. Conservar el orden de acumulación inicialmente. Si sigue habiendo una brecha grande y el perfil lo justifica, ensayar SIMD de CPU (por ejemplo AVX2), con detección de capacidades y ruta escalar de respaldo. El binario de distribución no debe depender de una DLL que el usuario tenga que instalar.
3. Mantener la ruta escalar de referencia. Exigir paridad exacta para los cambios que preservan el orden aritmético; si se cambia de orden o se cuantizan activaciones, justificar antes las tolerancias y comprobar filas, logits, ganadores y los casos greedy de texto y chat. Medir el cambio en el GGUF completo y repetir las regresiones de Stories y Cero.

**Salida:** una mejora reproducible del recorrido completo, no solo del microbenchmark, dentro de 2,5 GiB. No esperar al kernel perfecto: después de la primera ronda útil, pasar a repartir las filas si el perfil lo respalda. Si la mejora es marginal, documentar el techo observado y decidir si merece un kernel especializado antes de acumular más variantes.

## Fase II · Varios núcleos y uso real

### Hito 9 · Paralelizar por filas

1. Empezar por la proyección que más tiempo consuma. Partir filas contiguas en grupos disjuntos; compartir pesos y activaciones de solo lectura, separar temporales y salidas, y sincronizar antes de la siguiente operación dependiente. Usar trabajadores persistentes, sin crear hilos por matriz. Mantener secuencial la dependencia entre tokens y ruta a un hilo para trabajos pequeños y diagnóstico.
2. Medir **1, 2, 4, 8 y 16 hilos** en el 3800X y registrar escalado, latencia y memoria. Configurar el número de hilos; no suponer que todos los lógicos ganan, ni usar el porcentaje de CPU como criterio de éxito. Revisar estabilidad, finalización de trabajadores y paridad en ejecuciones repetidas.

**Salida:** mejora real de segundos por token sin superar el presupuesto ni degradar las regresiones. Elegir un valor predeterminado según resultados y conservar una opción para limitar los hilos en equipos modestos.

### Hito 10 · Validar LFM3 en un equipo modesto

Elegir un equipo objetivo concreto y fijar un umbral de uso antes de optimizar más: tiempo a la primera respuesta, segundos por token, pico privado y tiempo para completar una tarea breve. Como punto de partida, evaluar **1 tok/s sostenido** en generación; es un objetivo provisional, no un resultado ni garantía de comodidad. Probar texto y chat con el EXE y el GGUF en una carpeta limpia. No ampliar el contexto hasta entender cuánto cuesta; añadir un prompt realista a la serie sin sustituir el caso fijo que permite comparar versiones.

**Salida:** decidir con cifras si LFM3 ya sirve en ese hardware, qué queda por acelerar y qué conjunto de capacidades CPU se puede exigir sin sacrificar la compatibilidad.

## Fase III · Otros perfiles, solo si la base los justifica

- **Hito 11, candidato: LFM3 Q4_K_M.** Elegir y fijar un GGUF; inventariar los tipos de tensor reales (Q4_K_M es una mezcla). Añadir solo los lectores y kernels que necesite, con pruebas de bloque y fila; después medir memoria, latencia, generación y diferencias de salida frente a una referencia del mismo archivo. No tratarlo como solución automática al rendimiento de Q4_0.
- **Hito 12, candidato: Qwen3.5 4B de texto.** Primero auditar una variante GGUF concreta, su arquitectura, estado, vocabulario y plantilla. Medirla en llama.cpp CPU sobre el hardware objetivo, con presupuesto propio de RAM y latencia. Decidir si se incorpora a Tiznara antes de modificar los límites o empezar el port. No prometer soporte ni una velocidad por anticipado.

Un motor futuro especializado en pocos modelos de hasta 4B, o un arnés para tareas sencillas, queda fuera de este plan. Tiznara debe dejar mediciones y kernels verificables que ayuden a decidir su alcance; el arnés se juzgaría por **tiempo y acierto al completar la tarea**, no solo por tok/s.

Al cerrar cada hito, actualizar brevemente el [estado del proyecto](../DESARROLLO.md#estado-y-siguiente-hito) y guardar las cifras y cómo reproducirlas en [Mediciones](MEDICIONES.md).
