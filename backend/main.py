import os

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from modules.registry import registry_ids, router as modules_router
from routes import d15, d16
from services import extractor
from services.bundles import Unavailable, bundle

app = FastAPI(title="DermaAI API", description="Ensemble Learning Research Platform",
              version="1.0.0")
app.include_router(d15.router)
app.include_router(d16.router)
app.include_router(modules_router)


@app.exception_handler(Unavailable)
async def unavailable(request, exc):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/")
def root():
    return {"application": "DermaAI", "status": "running", "version": app.version}


@app.get("/api/health")
def health():
    models = {}
    for dataset in ("d15", "d16"):
        try:
            bundle(dataset)
            models[dataset.upper()] = "loaded"
        except Unavailable:
            models[dataset.upper()] = "unavailable"
    state = extractor.status()
    available = state not in ("missing assets", "unavailable")
    return {
        "status": "healthy" if available and "unavailable" not in models.values() else "degraded",
        "models": models,
        "modules": registry_ids(),
        "panderm_environment_available": available,
        "panderm": state,
        "device_mode": os.getenv("PANDERM_DEVICE", "auto"),
    }
