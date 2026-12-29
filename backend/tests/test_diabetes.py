"""Regression checks for the questionnaire split and live diabetes examples."""
import unittest

import pandas as pd
from fastapi.testclient import TestClient

from main import app
from train_diabetes import ROOT, folds


class DiabetesTests(unittest.TestCase):
    def test_matching_questionnaires_stay_together(self):
        frame = pd.read_csv(ROOT / "d10" / "data.csv").drop(columns="RegularMedicine")
        labels = frame.pop("target")
        groups = frame.groupby(list(frame.columns), dropna=False).ngroup()
        self.assertTrue(groups.duplicated().any())
        train, test = next(folds(frame, labels))
        self.assertTrue(set(groups.iloc[train]).isdisjoint(groups.iloc[test]))
        for left, right in folds(frame.iloc[train], labels.iloc[train]):
            self.assertTrue(set(groups.iloc[train[left]]).isdisjoint(groups.iloc[train[right]]))

    def test_live_predictions(self):
        client = TestClient(app)
        for key in ("d8", "d9", "d10"):
            with self.subTest(key=key):
                url = "/api/modules/" + key
                config = client.get(url).json()
                results = client.get(url + "/results").json()
                self.assertEqual(config["nav_group"], "Diabetes")
                self.assertEqual(len(results["holdout"]["benchmark"]), 18)
                frame = pd.read_csv(ROOT / key / "data.csv")
                labels = frame.pop("target")
                columns = [f["name"] for f in config["features"]]
                self.assertNotIn("RegularMedicine", columns)
                _, test = next(folds(frame[columns], labels))
                self.assertEqual(len(test), results["holdout"]["test_n"])
                self.assertTrue(config["examples"])
                for sample in config["examples"]:
                    self.assertIn(sample["row"] - 1, test)
                    values = sample["values"]
                    reply = client.post(url + "/predict", json={"features": values})
                    self.assertEqual(reply.status_code, 200, reply.text[:200])
                    result = reply.json()
                    votes = {v["name"]: v["probability"] for v in result["votes"]}
                    self.assertEqual(len(votes), 2)
                    score = votes[config["deployed_model"]]
                    self.assertAlmostEqual(score, sample["held_out_probability"])
                    alt = result["screening"]
                    self.assertEqual(alt["class_id"], int(score >= alt["threshold"]))
                invalid = {"d8": {"Gender": 2}, "d9": {"Glucose": 0}, "d10": {"RegularMedicine": 1}}
                bad = client.post(url + "/predict", json={"features": values | invalid[key]})
                self.assertEqual(bad.status_code, 422)
