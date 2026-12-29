#!/usr/bin/env bash
# Linux / macOS : même chose que start-modules.bat (backend léger + frontend Angular).
cd "$(dirname "$0")"
(cd backend && python -m uvicorn main_modules_only:app --port 8000) &
BACK=$!
trap 'kill $BACK 2>/dev/null' EXIT
cd frontend && npx ng serve --open
