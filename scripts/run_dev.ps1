# SLTK Development Server (Windows PowerShell)
# Starts both the FastAPI backend and Vite frontend dev server.

$ErrorActionPreference = "Stop"
$PROJECT_ROOT = Split-Path -Parent $PSScriptRoot

# Activate virtual environment
$venvActivate = Join-Path $PROJECT_ROOT ".venv\Scripts\Activate.ps1"
if (Test-Path $venvActivate) {
    & $venvActivate
} else {
    Write-Warning ".venv not found at $venvActivate — using system Python"
}

# Reduce PyTorch logging noise
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

# Start backend
Write-Host "Starting SLTK backend on http://localhost:8000 ..."
$backend = Start-Process -NoNewWindow -PassThru -FilePath "python" -ArgumentList "-m", "uvicorn", "sltk.api.main:app", "--port", "8000" -WorkingDirectory $PROJECT_ROOT

# Start frontend
$frontendDir = Join-Path $PROJECT_ROOT "frontend"
if (-not (Test-Path (Join-Path $frontendDir "node_modules"))) {
    Write-Host "Installing frontend dependencies..."
    Push-Location $frontendDir
    npm install
    Pop-Location
}

Write-Host "Starting Vite frontend on http://localhost:5173 ..."
$frontend = Start-Process -NoNewWindow -PassThru -FilePath "npm" -ArgumentList "run", "dev" -WorkingDirectory $frontendDir

Write-Host ""
Write-Host "SLTK dev servers running. Press Ctrl+C to stop."

try {
    Wait-Process -Id $backend.Id
} finally {
    if (-not $backend.HasExited) { Stop-Process -Id $backend.Id -Force }
    if (-not $frontend.HasExited) { Stop-Process -Id $frontend.Id -Force }
    Write-Host "Servers stopped."
}
