"""Integration checks for the shared binary modules and their declared models."""
import os
import unittest

from fastapi.testclient import TestClient

import main
import main_modules_only


class ModuleTests(unittest.TestCase):
    def test_navigation_and_routes(self):
        for app in (main.app, main_modules_only.app):
            client = TestClient(app)
            modules = {m["id"]: m["nav_group"] for m in client.get("/api/modules").json()}
            for key in ("d5", "d6", "d7", "d14", "fusion"):
                self.assertEqual(modules[key], "Kidney" if key in ("fusion", "d14") else "Liver")
            self.assertEqual(client.get("/api/modules/unknown").status_code, 404)
            for key in modules:
                path = "/api/modules/" + key
                self.assertEqual(client.get(path).status_code, 200)
                self.assertEqual(client.post(path + "/predict", json={"features": {"invalid": 1}}).status_code, 422)

    @unittest.skipUnless(os.getenv("TEST_MODULES") == "1", "requires all native classifiers")
    def test_all_examples(self):
        client = TestClient(main.app)
        for key in ("d5", "d6", "d7", "fusion", "d14"):
            with self.subTest(module=key):
                path = "/api/modules/" + key
                detail = client.get(path).json()
                expected = {m["name"] for m in client.get(path + "/results").json()["models"]}
                self.assertTrue(detail["examples"])
                for sample in detail["examples"]:
                    response = client.post(path + "/predict", json={"features": sample["values"]})
                    self.assertEqual(response.status_code, 200, response.text[:200])
                    result = response.json()
                    self.assertEqual(result["model"], detail["deployed_model"])
                    self.assertEqual({vote["name"] for vote in result["votes"]}, expected)
                    self.assertAlmostEqual(sum(p["probability"] for p in result["probabilities"]), 1.)
