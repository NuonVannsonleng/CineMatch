# Full ML pipeline: download -> preprocess -> EDA -> cast & crew -> train -> evaluate -> report, then (re)seed the app DB.
# Usage (from the project root):  powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1 [-Quick]
param([switch]$Quick)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
$env:PYTHONIOENCODING = "utf-8"
function Invoke-Step($label, [string[]]$cmd) {
    Write-Host "==> $label" -ForegroundColor Cyan
    & $py @cmd
    if ($LASTEXITCODE -ne 0) { throw "$label failed (exit $LASTEXITCODE)" }
}
Invoke-Step "download"   @("-m", "ml.download")
Invoke-Step "preprocess" @("-m", "ml.preprocess")
Invoke-Step "eda"        @("-m", "ml.eda")
Invoke-Step "cast & crew (Wikidata)" @("-m", "ml.credits")
if ($Quick) { Invoke-Step "train (quick)" @("-m", "ml.train", "--quick") } else { Invoke-Step "train" @("-m", "ml.train") }
Invoke-Step "evaluate"   @("-m", "ml.evaluate")
Invoke-Step "report"     @("-m", "ml.report")
Push-Location backend
try { Invoke-Step "db init + seed" @("-m", "app.manage", "init") } finally { Pop-Location }
Write-Host "Done. Report: reports\REPORT.md" -ForegroundColor Green
