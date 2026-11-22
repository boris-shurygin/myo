param([string]$EngineRoot = 'C:\Program Files\Epic Games\UE_5.8')

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$enginePython = Join-Path $EngineRoot 'Engine\Binaries\ThirdParty\Python3\Win64\python.exe'
if (-not (Test-Path -LiteralPath $enginePython)) { throw 'UE embedded Python was not found.' }
Push-Location $projectRoot
try {
    & uv pip install --python $enginePython --target '.cache/unreal/python311' --cache-dir '.cache/uv' 'numpy==2.3.5'
    if ($LASTEXITCODE -ne 0) { throw 'UE presentation dependency installation failed.' }
} finally { Pop-Location }
