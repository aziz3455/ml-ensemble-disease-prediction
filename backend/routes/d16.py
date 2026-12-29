from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, StrictFloat, StrictInt

from services import d16_service

router = APIRouter(prefix="/api/d16", tags=["D16"])


class D16PredictionRequest(BaseModel):
    features: dict[str, StrictInt | StrictFloat | None]


@router.get("/schema")
def schema():
    return d16_service.get_schema()


@router.post("/predict")
def predict(request: D16PredictionRequest):
    try:
        return d16_service.predict(request.features)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
