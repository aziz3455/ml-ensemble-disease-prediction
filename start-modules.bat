@echo off
rem Lance l'interface SANS les pages D15/D16 (pas de GPU, pas de PanDerm) : backend leger + frontend Angular.
rem Premier lancement : installe tout seul les paquets Python et Node (internet necessaire, quelques minutes).
title DermaAI - modules
cd /d "%~dp0"

if not exist "frontend\node_modules" (
  echo [installation] npm install - premiere fois seulement...
  pushd frontend
  call npm install
  popd
)

echo [installation] paquets Python...
python -m pip install -q -r backend\requirements.txt

echo.
echo [1/2] Backend  : http://localhost:8000/docs
start "DermaAI backend (modules)" cmd /k "cd /d %~dp0backend && python -m uvicorn main_modules_only:app --port 8000"

echo [2/2] Frontend : http://localhost:4200
start "DermaAI frontend" cmd /k "cd /d %~dp0frontend && npx ng serve --open"

echo.
echo Deux fenetres noires sont ouvertes : les garder ouvertes. Pour arreter, les fermer.
echo Au premier lancement, les 16 modeles de chaque module sont entraines (10 a 30 secondes).
pause
