# Tiznara

Trabaja como agente único. No utilices subagentes ni delegues tareas a otros agentes.

Motor de inferencia de Transformers en twinBASIC. Haz cambios pequeños y comprobables. Explica en español qué aprendimos y cómo se traduce el C++ pertinente de llama.cpp a twinBASIC.

- Para retomar el motor, consulta **Estado y siguiente hito** en [DESARROLLO.md](DESARROLLO.md). Actualízalo cuando cambien los resultados o la decisión pendiente.
- Edita `src/Sources/` y `src/Settings`. Para importar, compilar y verificar el EXE nuevo, sigue la [guía de compilación](docs/COMPILAR.md), que separa el arranque del IDE en DSH del resto de pasos. Conserva las referencias externas al depurar diferencias.
- Consulta según la tarea el [uso de la consola](LEEME.txt), las [referencias técnicas](docs/RECURSOS.md) o la [guía de modelos](models/README.md).

Abre la raíz del workspace en VS Code Insiders o dsh. Si tu arnés omite este archivo, adjúntalo. En VS Code puedes comprobarlo en **Chat: Open Customizations**. En dsh revisa el complemento `dsh-agent-instructions` del perfil.
