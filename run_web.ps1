param(
    [int]$Port = 8000,
    [double]$Confidence = 0.25
)

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
$ModelPath = Join-Path $ProjectRoot "models\best.pt"
$AppDirectory = Join-Path $ProjectRoot "app"

if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
    throw "Model file not found: $ModelPath"
}

$PythonCandidates = @(
    (Join-Path $ProjectRoot ".venv\Scripts\python.exe"),
    (Join-Path (Split-Path $ProjectRoot -Parent) ".venv\Scripts\python.exe")
)
$Python = $PythonCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $Python) {
    $PythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $PythonCommand) {
        throw "Python was not found. Install Python 3.10 or later, or create a .venv in the project folder."
    }
    $Python = $PythonCommand.Source
}

$env:MODEL_PATH = $ModelPath
$env:MARQUEZ_URL = "http://localhost:5002"
$env:CONF_THRESHOLD = [string]$Confidence
$env:PORT = [string]$Port

Write-Host "Starting image prediction web app..." -ForegroundColor Cyan
Write-Host "Model: $ModelPath"
Write-Host "Open http://localhost:$Port in your browser."
Write-Host "Press Ctrl+C in this window to stop the server."

Push-Location $AppDirectory
try {
    & $Python -c "import flask, ultralytics, PIL, prometheus_client" 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "Required Python packages are missing. Install them with: `n  & `"$Python`" -m pip install -r `"$(Join-Path $ProjectRoot 'requirements.txt')`""
    }
    & $Python -c "import runpy; runpy.run_path('app.py', run_name='__main__')"
    if ($LASTEXITCODE -ne 0) {
        throw "The web server exited with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
