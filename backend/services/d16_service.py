from pathlib import Path
import math

import cloudpickle
import numpy as np
import pandas as pd


ARTIFACT_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "d16_model.pkl"
)

# Chargement du modèle au démarrage
with open(ARTIFACT_PATH, "rb") as f:
    artifact = cloudpickle.load(f)

pipeline = artifact["pipeline"]
feature_names = artifact["feature_names"]
class_names = artifact["class_names"]
classes = artifact["classes"]

print("Modèle D16 chargé avec succès.")


def get_schema():

    schema = []

    for index, feature in enumerate(feature_names):

        if feature == "age":
            group = "Demographic"
            minimum = 0
            maximum = 120
            required = False

        elif feature == "family history":
            group = "Demographic"
            minimum = 0
            maximum = 1
            required = True

        else:
            group = (
                "Clinical"
                if index < 10
                else "Histopathological"
            )

            minimum = 0
            maximum = 3
            required = True

        schema.append({
            "name": feature,
            "group": group,
            "min": minimum,
            "max": maximum,
            "required": required
        })

    return {
        "dataset": artifact["dataset"],
        "model": artifact["model_name"],
        "features": schema,
        "classes": [
            {
                "id": int(c),
                "name": class_names[c]
            }
            for c in classes
        ]
    }


def validate_features(features):

    unknown = set(features) - set(feature_names)

    if unknown:
        raise ValueError(
            f"Unknown features: {sorted(unknown)}"
        )

    validated = {}

    for feature in feature_names:

        value = features.get(feature)

        # L'âge peut être manquant
        if feature == "age" and value is None:
            validated[feature] = np.nan
            continue

        if value is None:
            raise ValueError(
                f"Missing feature: {feature}"
            )

        if not math.isfinite(value):
            raise ValueError(
                f"Invalid value for {feature}"
            )

        if feature == "age":

            if not 0 <= value <= 120:
                raise ValueError(
                    "Age must be between 0 and 120."
                )

        elif feature == "family history":

            if value not in [0, 1]:
                raise ValueError(
                    "Family history must be 0 or 1."
                )

        elif value not in [0, 1, 2, 3]:

            raise ValueError(
                f"{feature} must be 0, 1, 2 or 3."
            )

        validated[feature] = value

    return validated


def predict(features):

    validated = validate_features(features)

    X = pd.DataFrame(
        [validated],
        columns=feature_names
    )

    predicted_class = int(pipeline.predict(X)[0])

    probabilities = pipeline.predict_proba(X)[0]

    results = [
        {
            "class_id": int(label),
            "disease": class_names[label],
            "probability": float(probability)
        }
        for label, probability in zip(
            pipeline.classes_,
            probabilities
        )
    ]

    results.sort(
        key=lambda item: item["probability"],
        reverse=True
    )

    return {
        "dataset": artifact["dataset"],
        "model": artifact["model_name"],
        "prediction": {
            "class_id": predicted_class,
            "disease": class_names[predicted_class]
        },
        "probabilities": results,
        "disclaimer": (
            "Educational research prototype. "
            "Not a clinical diagnostic tool."
        )
    }