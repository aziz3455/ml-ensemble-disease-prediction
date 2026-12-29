"""Boîte à outils des modules « foie » (D5 BUPA, D6 ILPD, D7 HCC vs ICC) : le protocole B de l'ami du groupe.

Reprend à l'identique ce que font ses notebooks :
  - les 15 méthodes du papier (+ arbre de référence) avec leurs classes `DaggingClassifier` et `LogitBoostClassifier`,
  - les 3 réseaux de neurones (ANN seul, bagging de 20 ANN, hybride ANN + arbres) et la régression logistique de référence,
  - le prétraitement (médiane + log1p + standardisation, ou one-hot pour D7) et les ratios entre analyses,
  - SEED = 42.

Les ratios sont calculés DANS le pipeline (étape `Engineer`) : le formulaire envoie seulement les mesures brutes.
Les bibliothèques natives (CatBoost, XGBoost, LightGBM) sont facultatives : si Windows en bloque une, la variante
est ignorée et le reste continue à fonctionner.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier, StackingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

SEED = 42


# ---------------------------------------------------------------------------------------------------- classes maison
class DaggingClassifier(ClassifierMixin, BaseEstimator):
    """Disjoint aggregating: one base model per disjoint stratified part of the training set, probabilities averaged."""

    def __init__(self, estimator=None, n_folds=10, random_state=None):
        self.estimator = estimator
        self.n_folds = n_folds
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_, counts = np.unique(y, return_counts=True)
        k = max(2, min(self.n_folds, counts.min()))  # every part must contain both classes
        parts = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.random_state).split(X, y)
        base = DecisionTreeClassifier() if self.estimator is None else self.estimator
        self.estimators_ = []
        for i, (_, part) in enumerate(parts):  # the k "held-out" folds are the disjoint parts
            m = clone(base)
            if "random_state" in m.get_params():
                m.set_params(random_state=(self.random_state or 0) + i)
            self.estimators_.append(m.fit(X[part], y[part]))
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(np.asarray(X)) for m in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class LogitBoostClassifier(ClassifierMixin, BaseEstimator):
    """Two-class LogitBoost (Friedman, Hastie & Tibshirani, 2000) with small regression trees (stumps by default)."""

    def __init__(self, n_estimators=100, learning_rate=1.0, max_depth=1, z_max=4.0, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.z_max = z_max
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        assert len(self.classes_) == 2, "binary problems only"
        t = (y == self.classes_[1]).astype(float)
        F, p = np.zeros(len(t)), np.full(len(t), 0.5)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            w = np.clip(p * (1 - p), 1e-5, None)
            z = np.clip((t - p) / w, -self.z_max, self.z_max)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state).fit(X, z, sample_weight=w)
            F += self.learning_rate * 0.5 * tree.predict(X)
            p = 1 / (1 + np.exp(-2 * F))
            self.estimators_.append(tree)
        return self

    def decision_function(self, X):
        return self.learning_rate * 0.5 * np.sum([m.predict(np.asarray(X)) for m in self.estimators_], axis=0)

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-2 * self.decision_function(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


class Engineer(BaseEstimator, TransformerMixin):
    """Étape sans apprentissage : calcule les ratios entre analyses à partir des mesures brutes du formulaire."""

    def __init__(self, kind="none"):
        self.kind = kind

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        df = pd.DataFrame(X, columns=self.columns_).copy()
        if self.kind == "bupa":
            df["ast_alt"] = df["sgot"] / (df["sgpt"] + 1)
            df["ggt_alp"] = df["gammagt"] / df["alkphos"]
        elif self.kind == "ilpd":
            ag = df["ALB"] / (df["TP"] - df["ALB"]).replace(0, np.nan)  # repare AG_ratio avec sa definition
            df["AG_ratio"] = df["AG_ratio"].fillna(ag)
            df["ast_alt"] = df["SGOT"] / (df["SGPT"] + 1)
            df["db_tb"] = df["DB"] / df["TB"]
        return df


# ---------------------------------------------------------------------------------------------------- prétraitement
# num / log : colonnes numériques APRÈS les ratios ; cat : colonnes catégorielles (codes entiers, D7)
SPECS = {
    "D5_BUPA": {"kind": "bupa",
                "num": ["mcv", "alkphos", "sgpt", "sgot", "gammagt", "drinks", "ast_alt", "ggt_alp"],
                "log": ["sgpt", "sgot", "gammagt", "ast_alt", "ggt_alp"], "cat": []},
    "D6_ILPD": {"kind": "ilpd",
                "num": ["Age", "Gender", "TB", "DB", "Alkphos", "SGPT", "SGOT", "TP", "ALB", "AG_ratio", "ast_alt", "db_tb"],
                "log": ["TB", "DB", "Alkphos", "SGPT", "SGOT", "ast_alt", "db_tb"], "cat": []},
    "D7_COVID": {"kind": "none", "num": ["Month", "Age", "PS"], "log": [], "cat": ["Year", "Mode_Presentation", "Gender"]},
}


def preprocessor(spec: dict) -> ColumnTransformer:
    plain = [c for c in spec["num"] if c not in spec["log"]]
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    log_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                         ("sc", StandardScaler())])
    tr = []
    if plain:
        tr.append(("num", num_pipe, plain))
    if spec["log"]:
        tr.append(("log", log_pipe, list(spec["log"])))
    if spec["cat"]:
        tr.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                    ("oh", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False))]),
                   list(spec["cat"])))
    return ColumnTransformer(tr)


def make_pipe(clf, spec: dict) -> Pipeline:
    return Pipeline([("fe", Engineer(spec["kind"])), ("prep", preprocessor(spec)), ("clf", clone(clf))])


# ---------------------------------------------------------------------------------------------------- les modèles
def _opt(nom: str, module: str):
    try:
        return getattr(__import__(module, fromlist=[nom]), nom)
    except Exception as e:  # DLL bloquee par Windows, bibliotheque absente...
        print(f"[liver_kit] {nom} indisponible ({str(e)[:80]}) : variante ignoree")
        return None


ANN_NAMES = ("Single ANN", "Bagging of 20 ANNs", "Hybrid (ANNs + trees)")


def ann_family(hidden=(16, 8), alpha=1.0) -> dict:
    ann = MLPClassifier(hidden_layer_sizes=tuple(hidden), activation="relu", solver="adam", alpha=alpha,
                        learning_rate_init=0.005, max_iter=300, random_state=SEED)
    bag = BaggingClassifier(estimator=ann, n_estimators=20, random_state=SEED)
    members = [("bag_ann", bag), ("extra_trees", ExtraTreesClassifier(n_estimators=200, random_state=SEED))]
    cat = _opt("CatBoostClassifier", "catboost")
    if cat:
        members.append(("catboost", cat(iterations=100, random_seed=SEED, verbose=0, thread_count=1, allow_writing_files=False)))
    hybrid = StackingClassifier(estimators=members, final_estimator=LogisticRegression(max_iter=1000), cv=5)
    return {"Single ANN": ann, "Bagging of 20 ANNs": bag, "Hybrid (ANNs + trees)": hybrid}


def all_models(hidden=(16, 8), alpha=1.0) -> dict:
    """nom -> (estimateur, famille). Même ordre et mêmes réglages de départ que les notebooks."""
    S = SEED
    m = {
        "Decision Tree (reference)": (DecisionTreeClassifier(random_state=S), "tree"),
        "Classical Bagging": (BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=100, random_state=S), "bagging"),
        "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=S), "bagging"),
        "Extra Trees": (ExtraTreesClassifier(n_estimators=100, random_state=S), "bagging"),
        "Random Subspace": (BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=100, bootstrap=False,
                                              max_features=0.5, random_state=S), "bagging"),
        "Dagging": (DaggingClassifier(estimator=DecisionTreeClassifier(), n_folds=10, random_state=S), "bagging"),
        "AdaBoost": (AdaBoostClassifier(n_estimators=100, random_state=S), "boosting"),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=S), "boosting"),
    }
    XGB, LGBM, CAT = _opt("XGBClassifier", "xgboost"), _opt("LGBMClassifier", "lightgbm"), _opt("CatBoostClassifier", "catboost")
    if XGB:
        m["XGBoost"] = (XGB(n_estimators=100, random_state=S, verbosity=0, n_jobs=1), "boosting")
    if LGBM:
        m["LightGBM"] = (LGBM(n_estimators=100, random_state=S, verbose=-1, n_jobs=1), "boosting")
    if CAT:
        m["CatBoost"] = (CAT(iterations=100, random_seed=S, verbose=0, thread_count=1, allow_writing_files=False), "boosting")
    m["LogitBoost"] = (LogitBoostClassifier(n_estimators=100, random_state=S), "boosting")

    def level1():
        return [("rf", RandomForestClassifier(n_estimators=100, random_state=S)),
                ("svm", SVC(probability=True, random_state=S)), ("knn", KNeighborsClassifier())]

    def level2():
        return [("lr2", LogisticRegression(max_iter=1000)),
                ("gb2", GradientBoostingClassifier(n_estimators=50, max_depth=2, learning_rate=0.1, random_state=S))]

    def level3():
        return [("lr3", LogisticRegression(max_iter=1000)),
                ("rf3", RandomForestClassifier(n_estimators=50, max_depth=3, random_state=S))]

    def LR():
        return LogisticRegression(max_iter=1000)

    m["Classical Stacking"] = (StackingClassifier(level1(), LR(), cv=5), "stacking")
    m["Two-Level Stacking"] = (StackingClassifier(level1(), StackingClassifier(level2(), LR(), cv=5), cv=5), "stacking")
    m["Multi-Level Stacking"] = (StackingClassifier(level1(), StackingClassifier(level2(), StackingClassifier(level3(), LR(), cv=5), cv=5), cv=5), "stacking")
    for name, est in ann_family(hidden, alpha).items():
        m[name] = (est, "neural")
    m["Logistic Regression (baseline)"] = (LogisticRegression(max_iter=1000), "reference")
    return m


def load_module(folder: Path):
    meta = json.loads((folder / "module.json").read_text(encoding="utf-8"))
    data = pd.read_csv(folder / "data.csv")
    res_path = folder / "results.json"
    results = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {}
    return meta, data, results


def fitted_pipeline(name: str, spec: dict, results: dict, X: pd.DataFrame, y: pd.Series):
    """Un modèle réglé comme dans results.json, entraîné sur (X, y)."""
    params_by_model = {m["name"]: m.get("params_final", {}) for m in results.get("models", [])}
    ann = results.get("ann_settings", {"hidden_layer_sizes": [16, 8], "alpha": 1.0})
    models = all_models(tuple(ann["hidden_layer_sizes"]), ann["alpha"])
    est, _fam = models[name]
    pipe = make_pipe(est, spec)
    if name not in ANN_NAMES:
        p = {f"clf__{k}": (tuple(v) if k.endswith("hidden_layer_sizes") and isinstance(v, list) else v)
             for k, v in params_by_model.get(name, {}).items()}
        if p:
            pipe.set_params(**p)
    return pipe.fit(X, y)


def build_models(folder: Path) -> dict:
    """Appelée par registry.py (builder « python ») : entraîne chaque modèle sur TOUT le jeu."""
    meta, data, results = load_module(folder)
    spec = SPECS[meta["builder"]["spec"]]
    X, y = data[[f["name"] for f in meta["features"]]], data["target"]
    ann = results.get("ann_settings", {"hidden_layer_sizes": [16, 8], "alpha": 1.0})
    out = {}
    for name in all_models(tuple(ann["hidden_layer_sizes"]), ann["alpha"]):
        try:
            out[name] = fitted_pipeline(name, spec, results, X, y)
        except Exception as e:  # un modele qui ne s'entraine pas ne doit pas casser les autres
            print(f"[{meta['id']}] {name} ignore ({str(e)[:90]})")
    return out
