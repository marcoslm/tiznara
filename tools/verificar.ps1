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
    @{ Arguments = @('--test-cero'); Expected = @('OK | 16384 logits') }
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
