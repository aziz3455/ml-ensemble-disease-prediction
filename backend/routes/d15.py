from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from services import d15_service

router = APIRouter(prefix="/api/d15", tags=["D15"])


@router.get("/schema")
def schema():
    return d15_service.get_schema()


@router.post("/predict")
def predict(image: UploadFile = File(...), age: float | None = Form(None),
            sex: str = Form("unknown"), localization: str = Form("unknown")):
    try:
        data = image.file.read(d15_service.MAX_IMAGE_BYTES + 1)
        if len(data) > d15_service.MAX_IMAGE_BYTES:
            raise HTTPException(413, "Maximum image size is 10 MB.")
        return d15_service.predict(data, age, sex, localization)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        image.file.close()
