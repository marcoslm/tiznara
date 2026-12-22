# Desarrollo de Tiznara

## Estado y siguiente hito

**Hito 6 cerrado** en Windows x64 con twinBASIC 0.15.1050. LFM3-1.7B funciona en CPU con una secuencia, contexto 128 y un único GGUF: texto plano, IDs explícitos y chat de un turno. Pasaron las regresiones de Stories260K v0/GGUF F32/F16/Q4_0, Stories15M, Q4_0 compacto y Cero.

**Hito 6.5 cerrado · [Aprender Tiznara siguiendo una coma](docs/APRENDER.md).** Empieza con la frase de Stories15M y sigue los enlaces al código. El [Transformer de bolsillo](docs/BOLSILLO.md) permite calcular dos pasos a mano sin descargar pesos. Se cotejaron los IDs con la referencia, se recalcularon los logits del ejemplo y se verificó que este hito solo añadió comentarios al motor.

**En pausa: [hito 7, perfilar la inferencia CPU](docs/PLAN-ESCALADO.md#hito-7--medir-dónde-se-va-el-tiempo).** El [perfil opcional](docs/MEDICIONES.md#perfil-por-operación-lfm3) compiló en x64 en una carpeta temporal; el analizador pasó pruebas sintéticas. No se sustituyó el EXE local. La carga se detuvo por RAM insuficiente mientras otro modelo estaba activo. Cuando Marcos confirme que el equipo está libre, verificar el EXE nuevo, cotejar IDs y sobrecarga con y sin perfil, y comparar con llama.cpp CPU a uno y ocho hilos. No elegir kernel ni cambiar modelo o contexto antes de medir.

## Resultados ya verificados

| Etapa | Resultado | Pruebas y reproducción |
| --- | --- | --- |
| Base Llama y Cero | Stories260K v0 y GGUF F32, F16 y Q4_0; Cero desde checkpoint v0. El inspector GGUF v2/v3 no carga pesos. Se cotejaron los 48 tensores de Stories260K F32 con v0 y la consola reproduce la misma continuación. | [Referencias](docs/RECURSOS.md), [auditoría de tensores](tools/verificar_mapeo_stories.py), [consola aislada](tools/verificar_gguf_autonomo.py). |
| Hitos 1–2 · Stories15M | Un solo GGUF Q4_0/Q8_0/F32; reproduce 16 IDs greedy de llama.cpp y coteja 160.000 logits. Frente a los mismos pesos desempaquetados, error máximo `2,52724 × 10⁻⁵` y 5/5 ganadores. | [Referencias CPU y tolerancias](docs/RECURSOS.md#referencia-stories15m-q4_0), [verificador](tools/verificar_stories15m.py). |
| Hitos 3–4 · Medición y Q4_0 compacto | Conservar Q4_0 en RAM mantuvo exactos los 164.096 logits de ambos Stories. En Stories15M, el pico de carga bajó de 111,04 a 61,25 MiB y la generación de 3,82 a 2,57 tok/s. La ruta expandida sigue siendo la predeterminada. | [Mediciones](docs/MEDICIONES.md#hito-4--q4_0-compacto-frente-a-single), [paridad del kernel](tools/verificar_q4_compacto.py). |
| Hito 5 · Auditoría LFM3 | Q4_0 directo de ss-lab, no QAD. Inventario de 287 tensores y 24 capas: convolución causal, atención global y de ventana. Referencias CPU de llama.cpp fijadas por revisión. | [Modelo y huella](models/README.md#lfm3-17b-q4_0-texto-referencia), [arquitectura y referencias](docs/LFM3.md). |
| Hito 6 · Inferencia LFM3 | Q4_0 compacto y embedding Q6_K expandido por tandas a `Single`, compartido con el clasificador. 640.000 logits cotejados: máximo `1,19209 × 10⁻⁴` frente a NumPy F32 y 5/5 ganadores también frente a llama.cpp cuantizado. El tokenizador coincide en 108 casos; la consola aislada reproduce ocho IDs greedy y el chat de referencia. | [Pruebas de LFM3](docs/LFM3.md#recorrido-completo-con-ids-fijos), [consola de texto y chat](docs/LFM3.md#consola-de-texto-y-chat). |

**Línea base de LFM3:** en [tres arranques medidos](docs/MEDICIONES.md#medir-la-consola-lfm3), la carga tardó **20,31 s** de mediana; prompt **0,01794 tok/s** y generación **0,01681 tok/s** (59,5 s por paso). Pico privado máximo **1,821 GiB**, frente al límite de **2,5 GiB**. Sirve como referencia numérica, no como chat interactivo rápido.

## Para retomar

- [Plan vigente](docs/PLAN-ESCALADO.md), [compilación y regresiones](docs/COMPILAR.md), [comandos de consola](LEEME.txt) y [descarga de modelos](models/README.md).
- [Lector GGUF](src/Sources/Gguf.twin), [productos matriz-vector](src/Sources/Transformer.twin) y [recorrido LFM3](src/Sources/Lfm3Forward.twin). El perfil LFM3 tiene límites propios; no eleva los del cargador Llama.
- [Referencias técnicas](docs/RECURSOS.md) y [datos de mediciones](docs/mediciones/). Los resultados cerrados deben quedar en estos documentos, no repetirse como checklists en el plan.
