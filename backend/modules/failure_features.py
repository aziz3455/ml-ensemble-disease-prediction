# Adapted from the team modeling notebook: row-wise feature engineering.
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def build_d4_feature_groups(X_raw_df):
    """Compute row-wise deterministic clinical feature groups without mutating X_raw_df."""
    X = X_raw_df.copy()
    groups = {}

    # Group 1: Cardiorenal syndrome & hemodynamic ratios
    cardiorenal = pd.DataFrame(index=X.index)
    cardiorenal["creatinine_to_sodium"] = X["serum_creatinine"] / (X["serum_sodium"] + 1e-6)
    cardiorenal["ef_per_age"] = X["ejection_fraction"] / (X["age"] + 1e-6)
    cardiorenal["ef_x_sodium"] = X["ejection_fraction"] * X["serum_sodium"]
    cardiorenal["log_cpk_x_scr"] = np.log1p(np.maximum(X["creatinine_phosphokinase"], 0.0)) * X["serum_creatinine"]
    groups["cardiorenal"] = cardiorenal

    # Group 2: Established cardiology risk thresholds & comorbidity burden
    flags = pd.DataFrame(index=X.index)
    flags["ef_severely_reduced"] = (X["ejection_fraction"] <= 30).astype(float)
    flags["creatinine_elevated"] = (X["serum_creatinine"] > 1.5).astype(float)
    flags["hyponatremia"] = (X["serum_sodium"] < 135).astype(float)
    flags["elderly_70plus"] = (X["age"] >= 70).astype(float)
    flags["comorbidity_burden"] = (
        X["anaemia"] + X["diabetes"] + X["high_blood_pressure"] + X["smoking"]
    ).astype(float)
    groups["clinical_flags"] = flags

    # Group 3: Heavy-tail variance-stabilizing transforms
    logs = pd.DataFrame(index=X.index)
    logs["log_cpk"] = np.log1p(np.maximum(X["creatinine_phosphokinase"], 0.0))
    logs["log_scr"] = np.log1p(np.maximum(X["serum_creatinine"], 0.0))
    logs["sqrt_platelets"] = np.sqrt(np.maximum(X["platelets"], 0.0))
    groups["log_transforms"] = logs

    # Compact 4-feature core physiology set
    clean_clin = pd.DataFrame(index=X.index)
    clean_clin["creatinine_to_sodium"] = cardiorenal["creatinine_to_sodium"]
    clean_clin["ef_per_age"] = cardiorenal["ef_per_age"]
    clean_clin["ef_severely_reduced"] = flags["ef_severely_reduced"]
    clean_clin["creatinine_elevated"] = flags["creatinine_elevated"]
    groups["clean_clinical"] = clean_clin

    return groups


class DomainFeatureEngineer(TransformerMixin, BaseEstimator):
    """Scikit-learn compatible row-wise feature constructor for leak-free nested CV pipelines."""

    def __init__(self, feature_set="raw", retained_groups=("cardiorenal", "clinical_flags")):
        self.feature_set = feature_set
        self.retained_groups = retained_groups

    def fit(self, X, y=None):
        self.raw_columns_ = list(X.columns)
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X, columns=self.raw_columns_) if not isinstance(X, pd.DataFrame) else X.copy()
        if self.feature_set == "raw":
            return X_df
        if self.feature_set in ("clinical_pair", "clinical_pair_log"):
            pair = X_df[["ejection_fraction", "serum_creatinine"]].copy()
            if self.feature_set == "clinical_pair_log":
                pair["log_scr"] = np.log1p(pair["serum_creatinine"].clip(lower=0))
            return pair
        groups = build_d4_feature_groups(X_df)
        if self.feature_set in groups:
            return pd.concat([X_df, groups[self.feature_set]], axis=1)
        if self.feature_set == "pruned_engineered":
            parts = [X_df] + [groups[g] for g in self.retained_groups if g in groups]
            return pd.concat(parts, axis=1)
        if self.feature_set == "all_new":
            parts = [X_df, groups["cardiorenal"], groups["clinical_flags"], groups["log_transforms"]]
            return pd.concat(parts, axis=1)
        raise ValueError(f"Unknown feature_set: {self.feature_set}")
