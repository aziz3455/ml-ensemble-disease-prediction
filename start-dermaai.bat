@echo off
title DermaAI Launcher

echo Starting DermaAI...
echo.

start "DermaAI Backend" wsl.exe bash -lc "source ~/ml_env/bin/activate && cd /mnt/c/ML_Projects/DermaAI/backend && python -m uvicorn main:app --port 8000"

start "DermaAI Frontend" cmd /k "cd /d C:\ML_Projects\DermaAI\frontend && ng.cmd serve --open"

echo DermaAI launch commands executed.
echo Backend:  http://localhost:8000/docs
echo Frontend: http://localhost:4200
echo.

pause