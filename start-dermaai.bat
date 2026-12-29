@echo off
setlocal
cd /d "%~dp0"
if /i "%~1"=="cpu" (
    docker compose up --build
) else if /i "%~1"=="docker-gpu" (
    docker compose -f compose.yaml -f compose.gpu.yaml up --build
) else (
    start "DermaAI Backend" wsl.exe --cd "%CD%" --exec bash ./start-wsl.sh
    cd frontend
    call npm.cmd start -- --open
)
if errorlevel 1 pause
