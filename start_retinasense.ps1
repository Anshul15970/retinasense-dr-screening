$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting RetinaSense FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "E:\Anaconda\envs\intentiq\python.exe" `
  -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
  -WorkingDirectory $Root -PassThru

Write-Host "Starting RetinaSense Vite Frontend on http://127.0.0.1:5173 ..." -ForegroundColor Cyan
$frontend = Start-Process -FilePath "npm.cmd" `
  -ArgumentList "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173" `
  -WorkingDirectory (Join-Path $Root "frontend") -PassThru

Write-Host "Both servers started (Backend PID: $($backend.Id), Frontend PID: $($frontend.Id)). Press Ctrl+C or close windows to stop." -ForegroundColor Green
