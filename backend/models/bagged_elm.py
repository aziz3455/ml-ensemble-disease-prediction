import numpy as np
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin


class BaggedELMClassifier(ClassifierMixin, BaseEstimator):
    """Inference-only adapter for the fitted D15 random hidden layers and ridge heads."""

    def __init__(self, n_estimators=20, n_hidden=1024, ridge_alpha=0.1, random_state=42):
        self.n_estimators = n_estimators
        self.n_hidden = n_hidden
        self.ridge_alpha = ridge_alpha
        self.random_state = random_state

    def fit(self, X, y=None):
        # sklearn checks for this method even when loading a fitted pipeline.
        raise NotImplementedError("Inference-only: use the original training implementation")

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        scores = [
            head.predict(np.tanh(X @ weights + bias))
            for weights, bias, head in self.estimators_
        ]
        return softmax(np.mean(scores, axis=0), axis=1)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
