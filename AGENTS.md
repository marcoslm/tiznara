# Tiznara

Trabaja como agente único. No utilices subagentes ni delegues tareas a otros agentes.

Motor de inferencia de Transformers en twinBASIC. Haz cambios pequeños y comprobables. Explica en español qué aprendimos y cómo se traduce el C++ pertinente de llama.cpp a twinBASIC.

- Para retomar el motor, consulta **Estado y siguiente hito** en [DESARROLLO.md](DESARROLLO.md). Actualízalo cuando cambien los resultados o la decisión pendiente.
- Edita `src/Sources/` y `src/Settings`. Sigue la [guía de compilación](docs/COMPILAR.md) y verifica el EXE nuevo antes de reemplazar los artefactos locales. Conserva las referencias externas al depurar diferencias.
- Consulta según la tarea el [uso de la consola](LEEME.txt), las [referencias técnicas](docs/RECURSOS.md) o la [guía de modelos](models/README.md).
- Si no hay un Windows con twinBASIC, deja las fuentes listas y anota la compilación y las pruebas pendientes. Un EXE anterior sirve como línea base.

## Documentación local de twinBASIC

- Consulta primero los Markdown de [docs-twinbasic/docs](docs-twinbasic/docs/) para dudas de lenguaje, bibliotecas o compilador. Es un clon local de la [documentación oficial](https://github.com/twinbasic/documentation), ignorado por Git; puede faltar en otro workspace. Si falta o necesitas verificar una novedad, usa el [sitio oficial](https://docs.twinbasic.com/).
- Al investigar capacidades del compilador (como LLVM, SIMD o hilos), registra la revisión consultada (`git -C docs-twinbasic rev-parse --short HEAD`) y la versión de twinBASIC probada. Confirma el comportamiento con una prueba pequeña en esa compilación: la documentación local puede ser de otra revisión.

## Compilar desde DSH en Windows

- Importa y verifica con `workspace-write`. No arranques el IDE bajo ese modo: WebView2 falla en `platform_channel.cc` con «Acceso denegado (0x5)». Lanza solo el paso de compilación con aprobación puntual fuera del sandbox; si no se autoriza, pide compilación manual.
- Entre llamadas de terminal, recupera la ruta absoluta de `$stage` que imprime la importación y vuelve a asignar `$twinBasic` para compilar.
- Si PowerShell no interactivo devuelve `AuthorizationManager`, revisa el script y verifica con `powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\tools\verificar.ps1 -Executable $exe`. Esa política solo afecta al proceso hijo; comprueba que termina con código 0.
