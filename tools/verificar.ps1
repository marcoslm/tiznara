param(
    [string] $Executable = (Join-Path $PSScriptRoot '..\Build\Tiznara_win64.exe')
)

$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot '..'
$fixture = Join-Path $root 'models\stories260K.gguf'
$exe = (Get-Item -LiteralPath $Executable).FullName

if (-not (Test-Path -LiteralPath $fixture -PathType Leaf)) {
    throw 'Falta models/stories260K.gguf. Mira docs/RECURSOS.md para recuperar el archivo.'
}

$checks = @(
    @{ Arguments = @('--test'); Expected = @('OK | 4096 logits') }
    @{ Arguments = @('--test-gguf', $fixture); Expected = @('Stories260K GGUF F32 | contexto 128', 'OK | 4096 logits') }
    @{ Arguments = @('--test-vocab-gguf'); Expected = @('OK | 512 piezas y puntuaciones') }
    @{ Arguments = @('--test-cero'); Expected = @('OK | 16384 logits') }
    @{ Arguments = @('--test-q8-blocks'); Expected = @('OK | Q8_0 | 128 pesos exactos frente a GGML') }
    @{ Arguments = @('--test-q6k-blocks'); Expected = @('OK | Q6_K | 768 pesos exactos frente a GGML') }
    @{ Arguments = @('--test-q6k-rows'); Expected = @('OK | Q6_K | 4096 pesos exactos y 2 productos con el embedding compartido') }
    @{
        Arguments = @('--gguf', $fixture)
        Expected = @(
            'GGUF v3 | 19 metadatos | 48 tensores'
            'token_embd.weight | [64 x 512] | F32 (0) | 0 | 14176'
        )
    }
)

foreach ($check in $checks) {
    $arguments = $check.Arguments
    $output = & $exe @arguments
    $code = $LASTEXITCODE
    $label = $arguments[0]
    if ($code -ne 0) {
        throw "$label (salida $code)`n$($output -join [Environment]::NewLine)"
    }
    foreach ($expected in $check.Expected) {
        $matchingLines = $output | Select-String -SimpleMatch $expected
        if (-not $matchingLines) {
            throw "$label no produjo la salida esperada ($expected).`n$($output -join [Environment]::NewLine)"
        }
        $matchingLines | ForEach-Object { $_.Line }
    }
}

# Usar la consola real: incluye tokenización, elección greedy y decodificación.
function Get-StoryContinuation([string[]] $options, [string[]] $commands, [string] $titlePattern) {
    $lines = $commands | & $exe @options
    if ($LASTEXITCODE -ne 0) { throw "La consola terminó con código $LASTEXITCODE" }
    $text = $lines -join "`n"
    if ($text -cnotmatch $titlePattern) { throw "No se seleccionó el modelo esperado: $text" }
    $pattern = '(?ms)^> IDs de entrada  1 403 407 261 378\nIDs generados   (?<ids>\d+(?: \d+){63})\nContinuación\n(?<story>.+?)\n\n> \z'
    if ($text -cnotmatch $pattern) { throw "Generación incompleta: $text" }
    return ($Matches.ids + "`n" + $Matches.story)
}

$previousEncoding = [Console]::OutputEncoding
try {
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    $promptLines = @('Once upon a time', '/salir')
    $baseline = Get-StoryContinuation @() $promptLines '^Stories260K \(inglés\)'
    $gguf = Get-StoryContinuation @('--stories-gguf') $promptLines '^Stories260K GGUF F32'
    $switch = Get-StoryContinuation @() (@('/modelo stories-gguf') + $promptLines) '(?m)^> Stories260K GGUF F32'
    if ($baseline -cne $gguf -or $baseline -cne $switch) { throw 'Los IDs o el texto generado difieren entre v0 y GGUF' }
    'OK | consola v0/GGUF | 5 IDs de entrada, 64 IDs generados y texto idénticos'
} finally {
    [Console]::OutputEncoding = $previousEncoding
}
