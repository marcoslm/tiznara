# Tiznara · estado congelado

**Sin tareas activas.** Para estudiar el motor, empieza por [seguir una coma](docs/APRENDER.md) o [calcular dos pasos a mano](docs/BOLSILLO.md). No hacen falta modelos ni compilación.

## Qué está comprobado

- **Motor (hitos 1–6):** Windows x64, twinBASIC 0.15.1050. [Stories y Cero](docs/RECURSOS.md) y [LFM3-1.7B](docs/LFM3.md) en CPU. LFM3: una secuencia, contexto 128 y chat de un turno. Las [mediciones históricas](docs/MEDICIONES.md) corresponden a sus versiones, no al perfil posterior.
- **Guía (6.5):** ejemplos recalculados y enlaces locales revisados. Los comentarios didácticos no cambian el cálculo.
- **Perfil experimental (7):** compiló en una carpeta temporal; el analizador se probó con datos sintéticos. La carga se detuvo por falta de RAM. No se verificaron la inferencia instrumentada ni la sobrecarga; no se sustituyó el EXE local. [Plan archivado](docs/PLAN-ESCALADO.md).

## Límites observados en la revisión estática

- Una opción desconocida puede acabar en [Stories por defecto](src/Sources/Main.twin#L119-L135). Comprueba el nombre del modelo que imprime la consola.
- [La orden `/prueba`](src/Sources/Generation.twin#L14-L20) requiere las [referencias del modelo](src/Sources/Main.twin#L316-L325). Si faltan, el error puede llegar a `LaunchFailed` y cerrar la consola. No es necesaria para generar texto.
- En [la prueba integral de LFM3](src/Sources/Lfm3ForwardChecks.twin#L36-L53), el éxito exige los ganadores F32. Las coincidencias con llama.cpp cuantizado se informan aparte: el 5/5 fue un resultado observado, no una condición de éxito.
