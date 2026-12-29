from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Form
)

from fastapi.middleware.cors import CORSMiddleware

from pydantic import (
    BaseModel,
    StrictInt,
    StrictFloat
)

from services import d15_service, d16_service
from modules.registry import router as modules_router, registry_ids


app = FastAPI(
    title="DermaAI API",
    description="Ensemble Learning Research Platform",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4200",
        "http://127.0.0.1:4200"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Modules « jeux de données du groupe » (Fusion D12+D13, D14, et les prochains) : voir backend/modules/README_MODULE.md
app.include_router(modules_router)


class D16PredictionRequest(BaseModel):

    features: dict[
        str, StrictInt | StrictFloat | None
    ]


@app.get("/")
def root():

    return {
        "application": "DermaAI",
        "status": "running",
        "version": "1.0.0"
    }


@app.get("/api/health")
def health():

    return {
        "status": "healthy",
        "models": {
            "D15": "classifier loaded",
            "D16": "loaded"
        },
        "panderm_environment_available":
            d15_service.PANDERM_PYTHON.is_file(),
        "modules": registry_ids()
    }


# =========================
# D16 - Dermatology
# =========================

@app.get("/api/d16/schema")
def d16_schema():

    return d16_service.get_schema()


@app.post("/api/d16/predict")
def d16_predict(request: D16PredictionRequest):

    try:

        return d16_service.predict(
            request.features
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error


# =========================
# D15 - HAM10000
# =========================

@app.get("/api/d15/schema")
def d15_schema():

    return d15_service.get_schema()


@app.post("/api/d15/predict")
def d15_predict(
    image: UploadFile = File(...),
    age: float | None = Form(None),
    sex: str = Form("unknown"),
    localization: str = Form("unknown")
):

    try:

        image_bytes = image.file.read(
            d15_service.MAX_IMAGE_BYTES + 1
        )

        if len(image_bytes) > d15_service.MAX_IMAGE_BYTES:

            raise HTTPException(
                status_code=413,
                detail="Maximum image size is 10 MB."
            )

        return d15_service.predict(
            image_bytes,
            age,
            sex,
            localization
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except RuntimeError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error

    finally:

        image.file.close()