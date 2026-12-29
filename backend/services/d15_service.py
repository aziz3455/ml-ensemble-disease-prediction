import io

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import softmax

from .bundles import bundle
from .extractor import extract_visual_features

MAX_IMAGE_BYTES = 10 * 1024 * 1024

CLASS_NAMES = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions"
}

SEX_OPTIONS = [
    "male",
    "female",
    "unknown"
]

LOCALIZATION_OPTIONS = [
    "abdomen",
    "acral",
    "back",
    "chest",
    "ear",
    "face",
    "foot",
    "genital",
    "hand",
    "lower extremity",
    "neck",
    "scalp",
    "trunk",
    "unknown",
    "upper extremity"
]

def get_schema():
    artifact = bundle("d15")
    classes = artifact["classes"]
    confidence_threshold = artifact["confidence_threshold"]

    return {
        "dataset": artifact["dataset"],
        "model": artifact["model_name"],
        "sex_options": SEX_OPTIONS,
        "localization_options": LOCALIZATION_OPTIONS,
        "classes": [
            {
                "id": str(label),
                "name": CLASS_NAMES[label]
            }
            for label in classes
        ],
        "confidence_threshold": confidence_threshold
    }


def validate_input(image_bytes, age, sex, localization):

    if not image_bytes:
        raise ValueError("No image provided.")

    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Maximum image size is 10 MB.")

    try:

        with Image.open(io.BytesIO(image_bytes)) as img:

            if img.format not in ["JPEG", "PNG"]:
                raise ValueError("Only JPEG and PNG are supported.")

            if img.width * img.height > 20_000_000:
                raise ValueError("Image dimensions are too large.")

            img.verify()

    except (OSError, Image.DecompressionBombError) as error:

        raise ValueError("Invalid image.") from error

    if age is not None:

        if not np.isfinite(age) or not 0 <= age <= 120:
            raise ValueError("Age must be between 0 and 120.")

    if sex not in SEX_OPTIONS:
        raise ValueError("Invalid sex value.")

    if localization not in LOCALIZATION_OPTIONS:
        raise ValueError("Invalid localization.")


def predict(image_bytes, age, sex, localization):

    validate_input(
        image_bytes,
        age,
        sex,
        localization
    )

    artifact = bundle("d15")
    pipeline = artifact["pipeline"]
    classes = np.asarray(artifact["classes"])
    feature_names = artifact["feature_names"]
    visual_columns = artifact["visual_columns"]
    melanoma_bias = artifact["melanoma_bias"]
    temperature = artifact["temperature"]
    confidence_threshold = artifact["confidence_threshold"]

    embedding, device = extract_visual_features(
        image_bytes
    )

    row = {
        "age": np.nan if age is None else age,
        "sex": sex,
        "localization": localization
    }

    row.update(
        dict(zip(visual_columns, embedding))
    )

    X = pd.DataFrame(
        [row],
        columns=feature_names
    )

    probabilities = pipeline.predict_proba(X)[0]

    scores = np.log(
        np.clip(probabilities, 1e-12, 1)
    )

    # Bias affects selection only, never the calibrated distribution.
    decision_scores = scores.copy()

    mel_index = np.flatnonzero(
        classes == "mel"
    )[0]

    decision_scores[mel_index] += melanoma_bias

    predicted_index = int(
        np.argmax(decision_scores)
    )

    predicted_class = str(
        classes[predicted_index]
    )

    calibrated = softmax(
        scores / temperature
    )

    confidence = float(
        calibrated[predicted_index]
    )

    requires_review = bool(
        confidence < confidence_threshold
    )

    results = [
        {
            "class_id": str(label),
            "disease": CLASS_NAMES[label],
            "probability": float(probability)
        }
        for label, probability in zip(
            classes, calibrated
        )
    ]

    results.sort(
        key=lambda item: item["probability"],
        reverse=True
    )

    return {
        "dataset": artifact["dataset"],
        "model": artifact["model_name"],
        "extractor": "PanDerm-Base",
        "device": device,

        "prediction": {
            "class_id": predicted_class,
            "disease": CLASS_NAMES[predicted_class]
        },

        "confidence": confidence,
        "confidence_threshold": confidence_threshold,
        "requires_review": requires_review,

        "probabilities": results,

        "disclaimer": (
            "Educational research prototype. "
            "Not a clinical diagnostic tool."
        )
    }
