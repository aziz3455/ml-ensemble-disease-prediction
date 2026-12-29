"""Serveur LÉGER : seulement les modules « jeux de données du groupe » (Fusion, D14, et les vôtres).

Il ne charge ni les modèles D15 (images, PanDerm) ni D16 : pas besoin de GPU ni de l'environnement PanDerm.
Pratique pour développer ou tester sa propre partie :

    cd backend
    python -m uvicorn main_modules_only:app --port 8000

Le serveur complet (main.py) expose exactement les mêmes routes /api/modules.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from modules.registry import router as modules_router, registry_ids

app = FastAPI(title="DermaAI API (modules only)", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://127.0.0.1:4200"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(modules_router)


@app.get("/")
def root():
    return {"application": "DermaAI (modules only)", "status": "running", "modules": registry_ids()}


@app.get("/api/health")
def health():
    # même forme que main.py pour que la pastille « API Online » du menu fonctionne
    return {
        "status": "healthy",
        "models": {"D15": "not loaded (modules only)", "D16": "not loaded (modules only)"},
        "panderm_environment_available": False,
        "modules": registry_ids(),
    }
