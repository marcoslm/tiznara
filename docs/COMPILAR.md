# Compilar en Windows

Necesitas twinBASIC, con `twinBASIC.exe` y `bin\twinBASIC_win32.exe`, y los [modelos de prueba](../models/README.md). El proyecto principal y el ejecutable se generan localmente; no están en Git.

## Desde twinBASIC

1. Elige **Import from folder…**, selecciona `src` y guarda el proyecto como `Tiznara.twinproj` en la raíz del repositorio.
2. Selecciona **win64** y pulsa **Build**. Se generará `Build\Tiznara_win64.exe`.
3. Desde la raíz, ejecuta `.\tools\verificar.ps1`.

El verificador compara los logits de Stories260K desde el checkpoint v0 y desde GGUF, los de Cero desde v0 y la salida del inspector GGUF. Además, coteja las 512 piezas y puntuaciones del vocabulario GGUF con el externo y prueba cuatro bloques Q8_0 contra GGML, sin necesitar los pesos de Stories15M. También genera con la consola real y coteja los IDs y el texto de Stories260K entre v0 y GGUF. Para generar texto, consulta la [guía de uso](../LEEME.txt).

Para probar además F16, genera el [fixture](../models/README.md#stories260k-mixto-f16f32) y ejecuta `python tools/verificar_stories_f16.py` desde la raíz. Para Q4_0, prepara el [fixture mixto](../models/README.md#stories260k-mixto-q4_0f32) y ejecuta `python tools/verificar_stories_q4_0.py`. Los dos scripts aceptan como argumento el EXE temporal para probarlo antes de copiarlo.

Con el [GGUF Stories15M](../models/README.md#stories15m-mixto-q4_0q8_0f32-inglés) y el GGUF F32 de Stories260K, ejecuta `python tools/verificar_stories15m.py [EXE]`. Verifica ambas referencias numéricas, la consola autónoma, su contexto y el rechazo de archivos incompatibles; no necesita llama.cpp instalado.

Con ambos GGUF Q4_0, ejecuta `python tools/verificar_q4_compacto.py [EXE]`. Coteja las filas, los logits, la generación desde una carpeta aislada y el clasificador ligado al embedding, y prueba que un fallo al cargar no reemplaza la sesión activa.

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
