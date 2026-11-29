# Compilar en Windows

Tras clonar el repositorio, [prepara los modelos](../models/README.md) y genera el proyecto y el EXE: ambos son artefactos locales y no se versionan. Desde la raíz, ejecuta las instrucciones de la sección que corresponda. Si ya tienes un EXE, puedes comprobarlo con `.\tools\verificar.ps1`.

Si Windows PowerShell no interactivo devuelve `AuthorizationManager` al intentar mostrar una confirmación (como ocurrió desde DSH), revisa primero el contenido del script. Si es de confianza, lánzalo en un proceso hijo con una política limitada a esa ejecución:

```powershell
powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\tools\verificar.ps1
```

Esto no cambia la política del proceso padre, del usuario ni del equipo, ni desactiva el sandbox de DSH. Usa esta opción solo para scripts que hayas revisado, no como política general.

## Desde la terminal, sin automatizar el escritorio

Se necesita Windows con una instalación de twinBASIC que incluya `twinBASIC.exe` y `bin/twinBASIC_win32.exe`. El importador empaqueta `src` y `--buildAndExit64` inicia el IDE en el mismo Windows para generar el ejecutable. Una sesión sin escritorio interactivo puede impedir que arranque WebView2. El código de salida del IDE por sí solo es insuficiente, así que comprueba que aparece un EXE nuevo y pruébalo antes de copiarlo.

En esta configuración de DSH para Windows, importa y verifica con `workspace-write`, pero **no vuelvas a arrancar el IDE bajo ese modo**: WebView2 falló con `FATAL … platform_channel.cc … Acceso denegado (0x5)` y mostró un diálogo de error de Windows. El arranque del IDE con una aprobación puntual fuera del sandbox permitió generar el EXE. Si no se autoriza ese arranque, compila manualmente. No hace falta cambiar el modo de toda la sesión ni sacar el verificador del sandbox.

Ejecuta los pasos desde la raíz. Ajusta `$twinBasic` si twinBASIC está instalado en otra carpeta. Si cada paso se ejecuta en un proceso distinto (como en DSH), vuelve a asignar `$stage` con la ruta absoluta que imprime el paso 1. Usa la misma carpeta en todos los pasos.

### 1. Importar las fuentes a una carpeta temporal

```powershell
$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
$twinBasic = Join-Path $env:ProgramFiles 'twinBASIC'
$stage = Join-Path $env:TEMP ('Tiznara-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null

$project = Join-Path $stage 'Tiznara.twinproj'
$importer = Join-Path $twinBasic 'bin\twinBASIC_win32.exe'
& $importer import $project (Join-Path $root 'src') | Out-Host
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $project -PathType Leaf)) {
    throw 'Fallo al importar src'
}
$stage
```

### 2. Compilar el proyecto temporal

Desde DSH, este es el único paso que requiere aprobación puntual para ejecutarse fuera del sandbox en esta configuración. Si no se concede, usa la [compilación manual](#desde-el-ide-o-con-ayuda-de-una-persona).

```powershell
$ErrorActionPreference = 'Stop'
$project = Join-Path $stage 'Tiznara.twinproj'
$twinBasic = Join-Path $env:ProgramFiles 'twinBASIC'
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
    throw 'Fallo de compilación o arranque del IDE'
}
```

### 3. Verificar el EXE nuevo

En DSH, vuelve a usar `workspace-write` para la verificación.

```powershell
$ErrorActionPreference = 'Stop'
$exe = Join-Path $stage 'Build\Tiznara_win64.exe'
Copy-Item -LiteralPath .\models,.\reference -Destination $stage -Recurse
powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\tools\verificar.ps1 -Executable $exe
if ($LASTEXITCODE -ne 0) { throw 'El EXE nuevo no superó la verificación' }
```

Cuando pasen las tres comprobaciones, guarda el proyecto y el binario verificados en sus ubicaciones del workspace. Si el IDE tiene el proyecto abierto con cambios pendientes, conserva esos cambios antes de reemplazar el archivo.

```powershell
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Path .\Build -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $stage 'Tiznara.twinproj') -Destination .\Tiznara.twinproj -Force
Copy-Item -LiteralPath (Join-Path $stage 'Build\Tiznara_win64.exe') -Destination .\Build\Tiznara_win64.exe -Force
```

[Importador de twinBASIC](https://docs.twinbasic.com/Features/Packages/Import-Export-Tool) · [Opciones de compilación y limitaciones](https://docs.twinbasic.com/Documentation/Development/Tools-Compiler)

## Desde el IDE o con ayuda de una persona

Abre twinBASIC, elige **Import from folder…**, selecciona `src` y guarda `Tiznara.twinproj` en la raíz de Tiznara. Compila para **win64**. Pulsa **F5** para la prueba inicial de Stories260K y ejecuta `.\tools\verificar.ps1` desde la raíz para comprobar el EXE. Si el arranque automatizado devuelve un error de `msedgewebview2.exe`, se puede abrir el IDE a mano. Si la sesión carece de un Windows con twinBASIC, deja listas las fuentes y registra la compilación y las pruebas que queden pendientes. Las pruebas sobre un EXE anterior sirven como línea base.
