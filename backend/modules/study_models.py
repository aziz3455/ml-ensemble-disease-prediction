"""Inference-only classes; no Optuna, Arrow or TabPFN imports on API startup."""
import numpy as np
from scipy.special import logit


class Sigmoid:
    def __init__(self, model, calibration):
        self.model = model
        self.calibration = calibration

    @staticmethod
    def logits(probability):
        return logit(np.clip(probability, 1e-6, 1 - 1e-6)).reshape(-1, 1)

    def predict_proba(self, frame):
        return self.calibration.predict_proba(self.logits(self.model.predict_proba(frame)[:, 1]))
