# Start backend (port 8000) and frontend (port 5173) in two new windows.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\dev.ps1
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
Start-Process powershell -WorkingDirectory $root -ArgumentList "-NoExit", "-Command", "& '$py' -m uvicorn app.main:app --app-dir backend --port 8000 --reload --reload-dir backend"
Start-Process powershell -WorkingDirectory (Join-Path $root "frontend") -ArgumentList "-NoExit", "-Command", "npm run dev"
Write-Host "Backend: http://localhost:8000/docs   Frontend: http://localhost:5173"
