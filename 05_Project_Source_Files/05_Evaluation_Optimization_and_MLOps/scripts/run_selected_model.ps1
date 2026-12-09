[CmdletBinding()]
param(
    [string]$BindAddress = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$modelPath = Join-Path $projectRoot "models\best_xgboost.joblib"
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
    throw "Active model artifact not found: $modelPath"
}
Write-Host "Serving the fixed API model: $modelPath"
Write-Host "Artifact SHA-256: $((Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash.ToLowerInvariant())"
Write-Host "Model details: http://$BindAddress`:$Port/model-info"
Push-Location $projectRoot
try {
    $arguments = @("app.main:app", "--host", $BindAddress, "--port", "$Port")
    if ($Reload) { $arguments += "--reload" }
    & python -m uvicorn @arguments
    if ($LASTEXITCODE -ne 0) { throw "Uvicorn exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}