import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from main import app
from services import bundles, d15_service, d16_service, extractor, panderm_worker

CLIENT = TestClient(app)
DEMO = json.loads(Path(__file__).with_name("d16.json").read_text())
REFERENCE = os.getenv("D15_REFERENCE")


class ApiTests(unittest.TestCase):
    def test_invalid_requests(self):
        for payload in ({}, {"features": {"age": "12"}}, {"features": {"age": True}}):
            self.assertEqual(CLIENT.post("/api/d16/predict", json=payload).status_code, 422)
        for data in (b"", b"junk"):
            response = CLIENT.post("/api/d15/predict", files={"image": ("x.jpg", data)})
            self.assertEqual(response.status_code, 422)

    def test_missing_model(self):
        with patch.object(bundles, "_load", side_effect=FileNotFoundError), self.assertLogs():
            self.assertEqual(CLIENT.get("/api/d15/schema").status_code, 503)
            self.assertEqual(CLIENT.get("/api/health").json()["status"], "degraded")

    def test_d16_validation(self):
        sample = DEMO["features"]
        with patch.object(d16_service, "bundle", return_value={"feature_names": list(sample)}):
            for bad in ({"age": 121}, {"family history": 2}, {"scaling": 0.5},
                        {"extra": 2}, {"itching": None}):
                with self.assertRaises(ValueError):
                    d16_service.validate_features(sample | bad)
            self.assertTrue(np.isnan(d16_service.validate_features(sample | {"age": None})["age"]))

    def test_bias_is_not_calibration(self):
        image = io.BytesIO()
        Image.new("RGB", (16, 16)).save(image, format="PNG")
        model = Mock()
        model.predict_proba.return_value = np.array([[.49, .51]])
        artifact = dict(classes=["mel", "nv"], pipeline=model, feature_names=["age"],
                        visual_columns=[], melanoma_bias=.06, temperature=1.,
                        confidence_threshold=.5, dataset="test", model_name="test")
        with patch.object(d15_service, "bundle", return_value=artifact), patch.object(
            d15_service, "extract_visual_features", return_value=([], "CPU")
        ):
            result = d15_service.predict(image.getvalue(), None, "unknown", "unknown")
            self.assertEqual(result["prediction"]["class_id"], "mel")
            self.assertAlmostEqual(result["confidence"], .49)
            self.assertTrue(result["requires_review"])
            artifact["confidence_threshold"] = result["confidence"]
            self.assertFalse(d15_service.predict(image.getvalue(), None, "unknown", "unknown")["requires_review"])

    def test_devices(self):
        torch = Mock()
        torch.cuda.is_available.return_value = False
        with patch.dict(os.environ, PANDERM_DEVICE="auto"):
            self.assertEqual(panderm_worker.select_device(torch), "cpu")
            torch.cuda.is_available.return_value = True
            torch.cuda.device_count.return_value = 2
            torch.cuda.get_device_name.side_effect = ["GPU", "RTX 5070 Laptop"]
            self.assertEqual(panderm_worker.select_device(torch), "cuda:1")
        with patch.dict(os.environ, PANDERM_DEVICE="cuda"):
            torch.cuda.is_available.return_value = False
            with self.assertRaises(RuntimeError):
                panderm_worker.select_device(torch)

    @unittest.skipUnless(REFERENCE, "set D15_REFERENCE to ISIC_0024306.jpg")
    def test_embedding(self):
        data = Path(REFERENCE).read_bytes()
        a, device = extractor.extract_visual_features(data)
        b, _ = extractor.extract_visual_features(data)
        print(device)
        np.testing.assert_allclose(a[:5], [.004955, -.038346, .392423, -.319316, -.172661], atol=.002)
        np.testing.assert_allclose(a, b, atol=1e-5)


@unittest.skipUnless(os.getenv("TEST_BUNDLES") == "1", "opt in for trusted artifacts")
class BundleTests(unittest.TestCase):
    def test_d16(self):
        self.assertEqual(len(CLIENT.get("/api/d16/schema").json()["features"]), 34)
        response = CLIENT.post("/api/d16/predict", json=DEMO).json()
        self.assertEqual(response["prediction"], {"class_id": 3, "disease": "Lichen planus"})
        scores = {item["class_id"]: item["probability"] for item in response["probabilities"]}
        self.assertEqual(scores, {1: .03, 2: 0., 3: .94, 4: .01, 5: .02, 6: 0.})

    def test_d15_schema(self):
        self.assertEqual(len(CLIENT.get("/api/d15/schema").json()["classes"]), 7)

    @unittest.skipUnless(REFERENCE, "requires reference image")
    def test_d15(self):
        response = CLIENT.post("/api/d15/predict",
                               files={"image": ("x.jpg", Path(REFERENCE).read_bytes())},
                               data={"age": 45, "sex": "male", "localization": "trunk"}).json()
        self.assertEqual(response["prediction"]["class_id"], "nv")
        self.assertAlmostEqual(response["confidence"], .994796, delta=.001)
        self.assertFalse(response["requires_review"])
        self.assertAlmostEqual(sum(p["probability"] for p in response["probabilities"]), 1.)
