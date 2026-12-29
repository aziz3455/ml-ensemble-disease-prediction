"""Check persisted pipelines against the team's saved notebook and test split."""
import unittest

from fastapi.testclient import TestClient

from main import app


class HeartTests(unittest.TestCase):
    def test_heart_modules(self):
        client = TestClient(app)
        for key, n, held_out, threshold, misses, alarms in (
            ("d1", 918, 184, .20, 4, 31), ("d2", 302, 61, .23, 1, 11)
        ):
            with self.subTest(dataset=key):
                url = "/api/modules/" + key
                detail = client.get(url).json()
                results = client.get(url + "/results").json()
                self.assertEqual(detail["nav_group"], "Heart")
                self.assertEqual(results["dataset"]["n"], n)
                self.assertEqual(results["holdout"]["test_n"], held_out)
                self.assertTrue(all(0 < v <= 1 for v in results["dataset"]["missing_by_feature"].values()))
                benchmark = {m["name"]: m for m in results["holdout"]["benchmark"]}
                self.assertEqual(len(benchmark), 12)
                primary, stack = results["models"]
                for live, original in ((primary, "Régression logistique"), (stack, "Stacking classique")):
                    for metric in ("accuracy", "precision", "recall", "f1", "auc"):
                        self.assertEqual(round(live["test"][metric], 3), benchmark[original][metric])
                matrix = primary["screening"]["confusion"]
                self.assertEqual((matrix[1][0], matrix[0][1]), (misses, alarms))
                self.assertEqual(len(detail["examples"]), 2)
                for example in detail["examples"]:
                    values = example["values"]
                    reply = client.post(url + "/predict", json={"features": values})
                    self.assertEqual(reply.status_code, 200)
                    result = reply.json()
                    votes = {v["name"]: v["probability"] for v in result["votes"]}
                    self.assertEqual(set(votes), {primary["name"], stack["name"]})
                    self.assertAlmostEqual(votes[primary["name"]], example["held_out_probability"])
                    self.assertEqual(result["screening"]["threshold"], threshold)
                    required = {f["name"]: values[f["name"]] for f in detail["features"] if f["required"]}
                    self.assertEqual(client.post(url + "/predict", json={"features": required}).status_code, 200)
                    for invalid in ({"age": None}, {"sex": 2}, {"age": 220}):
                        response = client.post(url + "/predict", json={"features": values | invalid})
                        self.assertEqual(response.status_code, 422)
