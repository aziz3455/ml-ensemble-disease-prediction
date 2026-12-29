"""Check the locked cohorts, weighted predictions and optional real worker."""
import json
import os
import unittest
from unittest.mock import patch
from contextlib import nullcontext
from pathlib import Path

from fastapi.testclient import TestClient
from main import app


class StudyTests(unittest.TestCase):
    def test_components_and_splits(self):
        client = TestClient(app)
        for key, n, count, group in (("d4", 60, 11, "Heart"), ("d11", 230, 19, "Eye")):
            with self.subTest(module=key):
                url = "/api/modules/" + key
                config = client.get(url).json()
                results = client.get(url + "/results").json()
                split = json.loads((Path(__file__).parents[1] / "modules" / key / "splits.json").read_text())
                self.assertFalse(set(split["dev_idx"]) & set(split["test_idx"]))
                self.assertEqual(config["nav_group"], group)
                self.assertEqual(len(config["features"]), count)
                report = results["holdout"]
                names = {row["name"] for row in report["benchmark"]}
                self.assertEqual(len(names), 17 if key == "d4" else 16)
                self.assertEqual(names, {row["name"] for row in report["alternate_benchmark"]})
                self.assertEqual(config["summary"]["benchmark_count"], len(names))
                weights = results["holdout"]["weights"]
                self.assertEqual(set(weights), {"Logistic regression", "CatBoost", "TabPFN"})
                self.assertAlmostEqual(sum(weights.values()), 1)
                for row in results["models"]:
                    self.assertEqual(sum(map(sum, row["test"]["confusion"])), n)
                self.assertEqual(len(config["examples"]), 2)
                for example in config["examples"]:
                    self.assertIn(example["row"] - 1, split["test_idx"])
                    values = example["values"]
                    self.assertNotIn("time", values)
                    self.assertNotIn(split["target"], values)
                    folder = Path(__file__).parents[1] / "modules" / key
                    reference = json.loads((folder / "tabpfn.json").read_text())["probabilities"][example["row"] - 1]
                    worker = (nullcontext() if os.getenv("TEST_TABPFN") == "1" else
                              patch("services.tabpfn_client.probability", return_value=reference))
                    with worker:
                        response = client.post(url + "/predict", json={"features": values})
                    self.assertEqual(response.status_code, 200, response.text[:150])
                    result = response.json()
                    prob = {v["name"]: v["probability"] for v in result["votes"]}
                    self.assertAlmostEqual(prob["TabPFN"], reference, delta=.005)
                    blend = sum(prob[k] * w for k, w in weights.items())
                    self.assertAlmostEqual(blend, example["held_out_probability"], delta=.005)
                    self.assertAlmostEqual(prob["SLSQP Super Learner"], blend)
                    self.assertEqual(result["prediction"]["class_id"], int(blend >= .5))
                    self.assertEqual(result["screening"]["class_id"], int(blend >= result["screening"]["threshold"]))
                    for bad in ({}, values | {"time": 7}, values | {next(iter(values)): -1}):
                        self.assertEqual(client.post(url + "/predict", json={"features": bad}).status_code, 422)
