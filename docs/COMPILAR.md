# Compilar en Windows

Necesitas twinBASIC, con `twinBASIC.exe` y `bin\twinBASIC_win32.exe`, y los [modelos de prueba](../models/README.md). El proyecto principal y el ejecutable se generan localmente; no están en Git.

## Desde twinBASIC

1. Elige **Import from folder…**, selecciona `src` y guarda el proyecto como `Tiznara.twinproj` en la raíz del repositorio.
2. Selecciona **win64** y pulsa **Build**. Se generará `Build\Tiznara_win64.exe`.
3. Desde la raíz, ejecuta `.\tools\verificar.ps1`.

El verificador compara los logits de Stories260K desde el checkpoint v0 y desde GGUF, los de Cero desde v0 y la salida del inspector GGUF. Además, coteja las 512 piezas y puntuaciones del vocabulario GGUF con el externo y prueba cuatro bloques Q8_0 contra GGML, sin necesitar los pesos de Stories15M. Comprueba también tres bloques y dos filas completas Q6_K de LFM3 contra GGML sin necesitar el GGUF de LFM3. También genera con la consola real y coteja los IDs y el texto de Stories260K entre v0 y GGUF. Para generar texto, consulta la [guía de uso](../LEEME.txt).

Para probar además F16, genera el [fixture](../models/README.md#stories260k-mixto-f16f32) y ejecuta `python tools/verificar_stories_f16.py` desde la raíz. Para Q4_0, prepara el [fixture mixto](../models/README.md#stories260k-mixto-q4_0f32) y ejecuta `python tools/verificar_stories_q4_0.py`. Los dos scripts aceptan como argumento el EXE temporal para probarlo antes de copiarlo.

Con el [GGUF Stories15M](../models/README.md#stories15m-mixto-q4_0q8_0f32-inglés) y el GGUF F32 de Stories260K, ejecuta `python tools/verificar_stories15m.py [EXE]`. Verifica ambas referencias numéricas, la consola autónoma, su contexto y el rechazo de archivos incompatibles; no necesita llama.cpp instalado.

Con ambos GGUF Q4_0, ejecuta `python tools/verificar_q4_compacto.py [EXE]`. Coteja las filas, los logits, la generación desde una carpeta aislada y el clasificador ligado al embedding, y prueba que un fallo al cargar no reemplaza la sesión activa.

Con el [GGUF LFM3 auditado](../models/README.md#lfm3-17b-q4_0-texto-referencia), ejecuta `python tools/verificar_lfm3_carga.py [EXE]` en x64. Coteja el embedding cargado y el presupuesto de memoria, y comprueba el rechazo de GGUF incompatibles. Para cotejar la convolución causal de la capa 0 (sin ejecutar el resto del modelo), usa `--test-lfm3-conv [archivo.gguf]` con el mismo EXE y las trazas de referencia. Para cotejar de forma aislada la atención global de la capa 2 y la de ventana de la capa 4, usa `--test-lfm3-attention [archivo.gguf]`. Para ejecutar las 24 capas con cinco IDs fijos y comparar los 640.000 logits con las dos referencias, usa `--test-lfm3-forward [archivo.gguf]` (puede tardar varios minutos). `python tools/verificar_lfm3_tokenizer.py [EXE]` compara el tokenizador de ese mismo GGUF con la traza de llama.cpp sin cargar pesos. `python tools/verificar_lfm3_consola.py [EXE]` copia solo el EXE y el GGUF a una carpeta temporal y coteja la generación y las paradas de la consola.

Para medir Stories260K y Stories15M con el mismo EXE, usa el [procedimiento de benchmark](MEDICIONES.md#cómo-reproducirla) después de copiar los dos GGUF al proyecto temporal. No ejecutes otras pruebas durante la serie de medición.

## Desde PowerShell

Ejecuta los bloques desde la raíz, en la misma sesión. Ajusta `$twinBasic` si lo instalaste en otra carpeta. Se compila en una carpeta temporal para no sustituir el EXE anterior hasta verificar el nuevo.

### 1. Importar las fuentes

```powershell
$ErrorActionPreference = 'Stop'
$twinBasic = Join-Path $env:ProgramFiles 'twinBASIC'
$stage = Join-Path $env:TEMP ('Tiznara-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null
$project = Join-Path $stage 'Tiznara.twinproj'
& (Join-Path $twinBasic 'bin\twinBASIC_win32.exe') import $project (Join-Path (Get-Location).Path 'src') | Out-Host
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $project -PathType Leaf)) {
    throw 'Fallo al importar src'
}
$stage
```

### 2. Compilar

`--buildAndExit64` abre el IDE. Si el IDE o WebView2 no arrancan, [compila desde twinBASIC](#desde-twinbasic).

```powershell
$ErrorActionPreference = 'Stop'
$project = Join-Path $stage 'Tiznara.twinproj'
$ide = Join-Path $twinBasic 'twinBASIC.exe'
$arguments = '"{0}" --buildAndExit64 --no-update-recent-files' -f $project
$previousWebViewFolder = $env:WEBVIEW2_USER_DATA_FOLDER
try {
    $env:WEBVIEW2_USER_DATA_FOLDER = Join-Path $stage 'WebView2'
    $build = Start-Process -FilePath $ide -ArgumentList $arguments -WorkingDirectory $stage -PassThru
} finally {
    $env:WEBVIEW2_USER_DATA_FOLDER = $previousWebViewFolder
}
if (-not $build.WaitForExit(60000)) {
    $build.Kill()
    throw 'El IDE no terminó de compilar en 60 segundos'
}
$exe = Join-Path $stage 'Build\Tiznara_win64.exe'
if ($build.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    throw 'La compilación no produjo un EXE nuevo'
}
```

### 3. Verificar el EXE nuevo

```powershell
$ErrorActionPreference = 'Stop'
$exe = Join-Path $stage 'Build\Tiznara_win64.exe'
Copy-Item -LiteralPath .\models,.\reference -Destination $stage -Recurse
.\tools\verificar.ps1 -Executable $exe
```

Si pasan todas las comprobaciones, copia el proyecto y el EXE a sus ubicaciones habituales. Antes de reemplazar el proyecto, guarda aparte cualquier cambio pendiente en el IDE.

```powershell
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Path .\Build -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $stage 'Tiznara.twinproj') -Destination .\Tiznara.twinproj -Force
Copy-Item -LiteralPath (Join-Path $stage 'Build\Tiznara_win64.exe') -Destination .\Build\Tiznara_win64.exe -Force
```

[Importador de twinBASIC](https://docs.twinbasic.com/Features/Packages/Import-Export-Tool) · [Opciones de compilación](https://docs.twinbasic.com/Documentation/Development/Tools-Compiler)

## Notas para DSH en Windows

- Importa y verifica en `workspace-write`. El IDE necesita WebView2 y puede fallar en ese modo con `platform_channel.cc` (0x5). Solo compila fuera del sandbox si está autorizado; en caso contrario, deja pendiente la compilación manual. Entre terminales recupera la ruta absoluta de `$stage` y vuelve a definir `$twinBasic`.
- Si aparece `AuthorizationManager`, revisa el script y la política del equipo antes de verificar. Comprueba el código de salida 0. No tomes un EXE anterior como prueba de las fuentes nuevas.
- Para investigar capacidades del compilador, anota la versión probada, la revisión de la documentación local (`git -C docs-twinbasic rev-parse --short HEAD`) y una prueba mínima.
