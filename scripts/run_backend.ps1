param(
  [string]$HostName = "127.0.0.1",
  [int]$Port = 8000
)

if (-not (Test-Path ".venv\Scripts\Activate.ps1")) {
  Write-Error "Virtual environment not found. Create it with: python -m venv .venv"
  exit 1
}

. .\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --reload --host $HostName --port $Port

