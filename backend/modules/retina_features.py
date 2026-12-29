# Adapted from the team modeling notebook: row-wise feature engineering.
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.pipeline import Pipeline


MA_COLS = [f"ma{i}" for i in range(1, 7)]
EX_COLS = [f"exudate{i}" for i in range(1, 9)]


def build_feature_groups(X_raw_df):
    """Compute row-wise deterministic candidate feature groups without mutating X_raw_df."""
    X = X_raw_df.copy()
    groups = {}

    # 1. Successive confidence-threshold differences (marginal detections per confidence band)
    diffs = pd.DataFrame(index=X.index)
    for i in range(1, 6):
        diffs[f"ma_diff_{i}_{i+1}"] = X[f"ma{i}"] - X[f"ma{i+1}"]
    for i in range(1, 8):
        diffs[f"ex_diff_{i}_{i+1}"] = X[f"exudate{i}"] - X[f"exudate{i+1}"]
    groups["diffs"] = diffs

    # 2. Confidence retention ratios (how strongly detections persist at stricter thresholds)
    ratios = pd.DataFrame(index=X.index)
    ratios["ma_retention_6_1"] = X["ma6"] / (X["ma1"] + 1.0)
    ratios["ma_retention_3_1"] = X["ma3"] / (X["ma1"] + 1.0)
    ratios["ex_retention_8_1"] = X["exudate8"] / (X["exudate1"] + 1.0)
    ratios["ex_retention_4_1"] = X["exudate4"] / (X["exudate1"] + 1.0)
    groups["ratios"] = ratios

    # 3. Zero-detection indicators & count of active (non-zero) threshold levels
    zeros = pd.DataFrame(index=X.index)
    zeros["ma1_is_zero"] = (X["ma1"] == 0).astype(float)
    zeros["ma6_is_zero"] = (X["ma6"] == 0).astype(float)
    zeros["ex1_is_zero"] = (X["exudate1"] == 0).astype(float)
    zeros["ex8_is_zero"] = (X["exudate8"] == 0).astype(float)
    zeros["ma_nonzero_levels"] = (X[MA_COLS] > 0).sum(axis=1).astype(float)
    zeros["ex_nonzero_levels"] = (X[EX_COLS] > 0).sum(axis=1).astype(float)
    groups["zeros"] = zeros

    # 4. Aggregate detection-curve measurements (discrete area under threshold curve + dispersion)
    curve = pd.DataFrame(index=X.index)
    curve["ma_curve_integral"] = X[MA_COLS].sum(axis=1)
    curve["ex_curve_integral"] = X[EX_COLS].sum(axis=1)
    curve["ma_curve_std"] = X[MA_COLS].std(axis=1)
    curve["ex_curve_std"] = X[EX_COLS].std(axis=1)
    groups["curve"] = curve

    # 5. Compact 3-feature domain summary (curve integral + top-level persistence ratios)
    compact_domain = pd.DataFrame(index=X.index)
    compact_domain["ma_curve_integral"] = X[MA_COLS].sum(axis=1)
    compact_domain["ma_retention_6_1"] = X["ma6"] / (X["ma1"] + 1.0)
    compact_domain["ex_retention_8_1"] = X["exudate8"] / (X["exudate1"] + 1.0)
    groups["clean_hybrid"] = compact_domain

    return groups


class DomainFeatureEngineer(TransformerMixin, BaseEstimator):
    """Scikit-learn compatible row-wise feature constructor for leak-free nested CV pipelines."""

    def __init__(self, feature_set="raw", retained_groups=("ratios", "curve")):
        self.feature_set = feature_set
        self.retained_groups = tuple(retained_groups)

    def fit(self, X, y=None):
        self.raw_columns_ = list(X.columns)
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X, columns=self.raw_columns_) if not isinstance(X, pd.DataFrame) else X.copy()
        if self.feature_set == "raw":
            return X_df
        groups = build_feature_groups(X_df)
        if self.feature_set in groups:
            return pd.concat([X_df, groups[self.feature_set]], axis=1)
        if self.feature_set == "pruned_engineered":
            parts = [X_df] + [groups[g] for g in self.retained_groups if g in groups]
            return pd.concat(parts, axis=1)
        if self.feature_set == "all_new":
            parts = [X_df, groups["diffs"], groups["ratios"], groups["zeros"], groups["curve"]]
            return pd.concat(parts, axis=1)
        raise ValueError(f"Unknown feature_set: {self.feature_set}")


class PercentileClipper(TransformerMixin, BaseEstimator):
    """Cap each feature at lower/upper quantiles learned strictly from the current training fold."""

    def __init__(self, lower_quantile=0.01, upper_quantile=0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        X_array = check_array(X, dtype=float, ensure_2d=True)
        self.n_features_in_ = X_array.shape[1]
        self.lower_bounds_ = np.quantile(X_array, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.quantile(X_array, self.upper_quantile, axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self, attributes=["lower_bounds_", "upper_bounds_"])
        X_array = check_array(X, dtype=float, ensure_2d=True)
        return np.clip(X_array, self.lower_bounds_, self.upper_bounds_)


class ToFloat32Array(TransformerMixin, BaseEstimator):
    """Convert DataFrame/ndarray cleanly to float32 numpy array for TabPFN."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X, dtype=np.float32)


def make_lr_preprocessor(preprocessing_name):
    """Return a fresh preprocessing transformer for linear models."""
    if preprocessing_name == "StandardScaler":
        return StandardScaler()
    if preprocessing_name == "RobustScaler":
        return RobustScaler()
    if preprocessing_name == "Clip_1_99_plus_YeoJohnson":
        return Pipeline([
            ("clipper", PercentileClipper(lower_quantile=0.01, upper_quantile=0.99)),
            ("yeo_johnson", PowerTransformer(method="yeo-johnson", standardize=True)),
        ])
    raise ValueError(f"Unknown preprocessing_name: {preprocessing_name}")
