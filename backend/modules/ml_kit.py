"""ml_kit.py : briques de machine learning du module « Fusion D12+D13 » et du module « D14 ».

Copie allégée de `outils_ml.py` (rendu du groupe) : on garde le nettoyage, le prétraitement, les 15 variantes + la
régression logistique de référence. Le réglage complet (validation croisée imbriquée) reste dans `lancer_reglage.py`.

(version d'origine ci-dessous)

Outils communs aux deux notebooks (fusion D12+D13, et D14).

Contenu
    1. nettoyage       : les décisions de nettoyage, écrites une seule fois (utilisées par les notebooks)
    2. pretraitement   : valeurs impossibles, extrêmes, cases vides, normalisation (dans un Pipeline : aucune fuite)
    3. variantes       : les 15 variantes d'ensemble de l'article + une régression logistique de référence
    4. choisir         : règle d'égalité (réglage le plus simple)
    5. tout            : réglage en validation croisée imbriquée + modèle final + test de robustesse (D14)

Ce fichier ne modifie AUCUN fichier d'origine : il lit `../base de donne/` et écrit dans `resultats/`.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier, StackingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

SEED = 42
QUANTILES = (0.01, 0.99)
ICI = Path(__file__).resolve().parent   # backend/modules/
DOSSIERS = {"FUSION": ICI / "fusion", "D14": ICI / "d14"}

# ----------------------------------------------------------------------------------------------------------------------
# 1. NETTOYAGE (les décisions du notebook, une fonction par décision)
# ----------------------------------------------------------------------------------------------------------------------
CODES_D12 = {
    "rbc": {"normal": 0, "abnormal": 1}, "pc": {"normal": 0, "abnormal": 1},
    "pcc": {"notpresent": 0, "present": 1}, "ba": {"notpresent": 0, "present": 1},
    **{c: {"no": 0, "yes": 1} for c in ["htn", "dm", "cad", "pe", "ane"]},
    "appet": {"good": 0, "poor": 1},
    "classification": {"notckd": 0, "ckd": 1},
}
NUMERIQUES_D12 = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"]
# jumelles : (colonne de D12, colonne de D13) = même mesure dans les deux fichiers
JUMELLES = [("bp", "Bp"), ("sg", "Sg"), ("al", "Al"), ("su", "Su"), ("rbc", "Rbc"), ("bu", "Bu"), ("sc", "Sc"),
            ("sod", "Sod"), ("pot", "Pot"), ("hemo", "Hemo"), ("wc", "Wbcc"), ("rc", "Rbcc"), ("htn", "Htn"),
            ("classification", "Class")]
DECIMALES_D14 = {"gravity": 3, "ph": 2, "osmo": 0, "cond": 1, "urea": 0, "calc": 2}


def nettoyer_d12(brut):
    """Décisions 1 à 5 : id supprimé, espaces enlevés, « ? » -> case vide, nombres, codes 0/1. Cases vides gardées."""
    d = brut.drop(columns="id").copy()
    for c in [c for c in d.columns if not pd.api.types.is_numeric_dtype(d[c])]:
        d[c] = d[c].str.strip()
    d = d.replace("?", np.nan)
    for c in NUMERIQUES_D12:
        d[c] = pd.to_numeric(d[c], errors="raise")
    for c, m in CODES_D12.items():
        inconnues = set(d[c].dropna().unique()) - set(m)
        assert not inconnues, f"{c} : valeurs inconnues {inconnues}"
        d[c] = d[c].map(m)
    return d


def construire_fusion(d12, d13):
    """D12 dont les cases vides sont remplies avec la case jumelle de D13.
    Rbc est codé à l'envers dans D13 (1 - Rbc) ; Htn de D13 contient 0,37 (pas un oui/non) : ces cases restent vides."""
    f = d12.copy()
    n_remplies = {}
    for a, b in JUMELLES:
        v = (1 - d13[b]) if b == "Rbc" else d13[b]
        if a == "htn":
            v = v.where(v.isin([0, 1]))
        vides = f[a].isna()
        f.loc[vides, a] = v[vides]
        n_remplies[a] = int((vides & v.notna()).sum())
    return f, n_remplies


def suspectes_d14(d14):
    """Lignes dont la densité n'est pas arrondie au millième (signe de lignes synthétiques)."""
    g = d14["gravity"] * 1000
    return ~np.isclose(g, np.round(g), atol=1e-6)


def arrondir_d14(d14):
    """Arrondit les lignes suspectes à la précision des vraies lignes (colonnes : 3, 2, 0, 1, 0, 2 décimales)."""
    d = d14.copy()
    s = suspectes_d14(d)
    for c, k in DECIMALES_D14.items():
        d.loc[s, c] = d.loc[s, c].round(k)
    return d


# ----------------------------------------------------------------------------------------------------------------------
# 2. PRÉTRAITEMENT (dans le Pipeline : appris sur l'entraînement du pli seulement)
# ----------------------------------------------------------------------------------------------------------------------
BIN_D12 = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
JEUX = {
    "FUSION": dict(cible="classification", binaires=BIN_D12, n_reel=None,
                   impossibles={"age": (0, 120), "bp": (1, 300), "sod": (100, 180), "pot": (1.5, 10), "hemo": (0.1, 25)},
                   continues=["age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"]),
    "D14": dict(cible="target", binaires=[], n_reel=77,
                impossibles={"gravity": (1.0, 1.05), "ph": (0, 14)},
                continues=["gravity", "ph", "osmo", "cond", "urea", "calc"]),
}


def charger_jeu(nom):
    """(X, y) du jeu de travail, lus dans `data.csv` du module (jeu déjà nettoyé, cases vides gardées)."""
    d = pd.read_csv(DOSSIERS[nom] / "data.csv")
    c = JEUX[nom]["cible"]
    return d.drop(columns=c), d[c]


def decouper(X, y, part_test=0.2, seed=SEED):
    return train_test_split(X, y, test_size=part_test, stratify=y, random_state=seed)


class Extremes(BaseEstimator, TransformerMixin):
    """1) vide les valeurs impossibles ; 2) ramène les valeurs extrêmes aux quantiles 1 % et 99 % de l'entraînement."""

    def __init__(self, impossibles=None, winsor=None, quantiles=QUANTILES):
        self.impossibles, self.winsor, self.quantiles = impossibles, winsor, quantiles

    def _vider(self, X):
        X = X.copy()
        for c, (lo, hi) in (self.impossibles or {}).items():
            X.loc[(X[c] < lo) | (X[c] > hi), c] = np.nan
        return X

    def fit(self, X, y=None):
        X = self._vider(pd.DataFrame(X))
        self.bornes_ = {c: (X[c].quantile(self.quantiles[0]), X[c].quantile(self.quantiles[1])) for c in (self.winsor or [])}
        return self

    def transform(self, X):
        X = self._vider(pd.DataFrame(X))
        for c, (lo, hi) in self.bornes_.items():
            X[c] = X[c].clip(lo, hi)
        return X


def pretraitement(nom, colonnes=None, normaliser=True, extremes=True):
    """Extrêmes -> remplissage (médiane / valeur la plus fréquente) -> normalisation Min-Max."""
    cfg = JEUX[nom]
    cols = list(colonnes if colonnes is not None else charger_jeu(nom)[0].columns)
    nombres = [c for c in cols if c not in cfg["binaires"]]
    blocs = [("nombres", SimpleImputer(strategy="median"), nombres)]
    if cfg["binaires"]:
        blocs.append(("binaires", SimpleImputer(strategy="most_frequent"), cfg["binaires"]))
    etapes = []
    if extremes:
        etapes.append(("extremes", Extremes(cfg["impossibles"], cfg["continues"])))
    etapes.append(("remplissage", ColumnTransformer(blocs, verbose_feature_names_out=False).set_output(transform="pandas")))
    if normaliser:
        etapes.append(("normalisation", MinMaxScaler().set_output(transform="pandas")))
    return Pipeline(etapes)


# ----------------------------------------------------------------------------------------------------------------------
# 3. LES 15 VARIANTES (+ référence) : estimateur de départ, grille, réglage « par défaut » de la bibliothèque
# ----------------------------------------------------------------------------------------------------------------------
class Dagging(ClassifierMixin, BaseEstimator):
    """Dagging (Ting & Witten, 1997) : k morceaux disjoints et stratifiés ; un arbre par morceau ; vote moyen."""

    def __init__(self, n_folds=10, max_depth=1, random_state=SEED):
        self.n_folds, self.max_depth, self.random_state = n_folds, max_depth, random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        skf = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.random_state)
        self.estimators_ = [DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.random_state).fit(X[i], y[i])
                            for _, i in skf.split(X, y)]
        return self

    def predict_proba(self, X):
        return np.mean([e.predict_proba(np.asarray(X)) for e in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _base():
    return [("dt", DecisionTreeClassifier(max_depth=5, random_state=SEED)), ("knn", KNeighborsClassifier(5)),
            ("lr", LogisticRegression(max_iter=2000)), ("nb", GaussianNB())]


def variantes():
    """{nom: (estimateur, grille, estimateur_par_defaut)}. Les justifications des grilles sont dans les notebooks."""
    # CatBoost, XGBoost ou LightGBM peuvent etre bloques par une regle de securite Windows :
    # on saute alors la variante au lieu de faire echouer toute l'interface.
    def _essayer(nom, module):
        try:
            return getattr(__import__(module, fromlist=[nom]), nom)
        except Exception as e:
            print(f"[modules] {nom} indisponible ({str(e)[:80]}) : variante ignoree")
            return None
    CatBoostClassifier = _essayer("CatBoostClassifier", "catboost")
    LGBMClassifier = _essayer("LGBMClassifier", "lightgbm")
    XGBClassifier = _essayer("XGBClassifier", "xgboost")
    s = SEED
    dt = lambda **k: DecisionTreeClassifier(random_state=s, **k)
    lr = lambda: LogisticRegression(max_iter=2000)
    l2 = lambda: [("rf", RandomForestClassifier(100, random_state=s)), ("gb", GradientBoostingClassifier(random_state=s))]
    l3 = lambda: [("et", ExtraTreesClassifier(100, random_state=s)), ("ada", AdaBoostClassifier(random_state=s))]
    st = lambda est, fin: StackingClassifier(est, fin, cv=5, stack_method="predict_proba")
    V = {}
    V["Classical bagging"] = (BaggingClassifier(dt(), random_state=s),
                              {"n_estimators": [10, 25, 50, 100, 200], "max_samples": [0.8, 1.0]},
                              BaggingClassifier(dt(), random_state=s))
    V["Decision tree"] = (dt(), {"max_depth": [2, 3, 4, 5, 7, None], "min_samples_leaf": [1, 2, 3, 5], "criterion": ["gini", "entropy"]}, dt())
    rf = lambda: RandomForestClassifier(random_state=s)
    V["Random forest"] = (rf(), {"n_estimators": [100, 300], "max_depth": [3, 5, None], "min_samples_leaf": [1, 3], "max_features": ["sqrt", 0.6]}, rf())
    et = lambda: ExtraTreesClassifier(random_state=s)
    V["Extra trees"] = (et(), {"n_estimators": [100, 300], "max_depth": [3, 5, None], "min_samples_leaf": [1, 3], "max_features": ["sqrt", 0.6]}, et())
    V["Dagging"] = (Dagging(), {"n_folds": [3, 5, 10], "max_depth": [1, 2, 3]}, Dagging())
    V["Random subspace"] = (BaggingClassifier(dt(), bootstrap=False, random_state=s),
                            {"n_estimators": [10, 50, 100, 200], "max_features": [0.3, 0.5, 0.7, 0.9]},
                            BaggingClassifier(dt(), bootstrap=False, max_features=0.5, random_state=s))
    V["Classical boosting"] = (GradientBoostingClassifier(random_state=s),
                               {"n_estimators": [50, 100, 200], "learning_rate": [0.03, 0.05, 0.1], "max_depth": [1, 2, 3], "subsample": [0.7, 1.0]},
                               GradientBoostingClassifier(random_state=s))
    V["AdaBoost"] = (AdaBoostClassifier(estimator=dt(max_depth=1), random_state=s),
                     {"n_estimators": [50, 100, 200, 400], "learning_rate": [0.1, 0.5, 1.0], "estimator__max_depth": [1, 2]},
                     AdaBoostClassifier(estimator=dt(max_depth=1), random_state=s))
    cb = lambda: CatBoostClassifier(verbose=0, thread_count=1, allow_writing_files=False, random_seed=s)
    if CatBoostClassifier: V["CatBoost"] = (cb(), {"iterations": [100, 300], "depth": [4, 6], "learning_rate": [0.05, 0.1], "l2_leaf_reg": [1, 5]}, cb())
    xg = lambda: XGBClassifier(random_state=s, n_jobs=1, eval_metric="logloss")
    if XGBClassifier: V["XGBoost"] = (xg(), {"n_estimators": [100, 300], "max_depth": [2, 3, 5], "learning_rate": [0.03, 0.1], "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0]}, xg())
    lg = lambda: LGBMClassifier(random_state=s, n_jobs=1, verbose=-1)
    if LGBMClassifier: V["LightGBM"] = (lg(), {"n_estimators": [100, 300], "num_leaves": [4, 8, 15], "learning_rate": [0.03, 0.1], "min_child_samples": [3, 5, 10]}, lg())
    V["LogitBoost"] = (GradientBoostingClassifier(max_depth=1, random_state=s),
                       {"n_estimators": [10, 50, 100, 200, 400], "learning_rate": [0.05, 0.1, 0.5, 1.0]},
                       GradientBoostingClassifier(max_depth=1, n_estimators=10, learning_rate=1.0, random_state=s))
    V["Classical stacking"] = (st(_base(), lr()), {"final_estimator__C": [0.1, 1, 10]}, st(_base(), lr()))
    V["Two-level stacking"] = (st(_base(), st(l2(), lr())), {}, st(_base(), st(l2(), lr())))
    V["Multi-level stacking"] = (st(_base(), st(l2(), st(l3(), lr()))), {}, st(_base(), st(l2(), st(l3(), lr()))))
    V["Régression logistique (référence)"] = (lr(), {"C": [0.01, 0.1, 1, 10, 100]}, lr())
    return V


# ----------------------------------------------------------------------------------------------------------------------
# 4. RÈGLE D'ÉGALITÉ : à score exactement égal, on prend le réglage le plus simple
# ----------------------------------------------------------------------------------------------------------------------
def _inf(v):
    return float("inf") if v is None else v


def _mf(v):
    return 0.0 if v == "sqrt" else float(v)


def complexite(var, p):
    """Plus petit = plus simple (moins d'arbres, moins profonds, plus régularisé)."""
    n = p.get("n_estimators", 0)
    if var == "Classical bagging": return (n, p["max_samples"])
    if var == "Decision tree": return (_inf(p["max_depth"]), -p["min_samples_leaf"], p["criterion"] == "entropy")
    if var in ("Random forest", "Extra trees"): return (n, _inf(p["max_depth"]), -p["min_samples_leaf"], _mf(p["max_features"]))
    if var == "Dagging": return (p["max_depth"], p["n_folds"])
    if var == "Random subspace": return (n, p["max_features"])
    if var == "Classical boosting": return (n * 2 ** p["max_depth"], -p["learning_rate"], p["subsample"] == 1.0)
    if var == "XGBoost": return (n * 2 ** p["max_depth"], -p["learning_rate"], p["subsample"] + p["colsample_bytree"])
    if var == "AdaBoost": return (n * 2 ** p["estimator__max_depth"], -p["learning_rate"])
    if var == "CatBoost": return (p["iterations"] * 2 ** p["depth"], -p["learning_rate"], -p["l2_leaf_reg"])
    if var == "LightGBM": return (n * p["num_leaves"], -p["learning_rate"], -p["min_child_samples"])
    if var == "LogitBoost": return (n, -p["learning_rate"])
    if var == "Classical stacking": return (p["final_estimator__C"],)
    if var.startswith("Régression"): return (p["C"],)
    return (0,)


def choisir(var):
    def refit(res):
        m = np.array(res["mean_test_score"])
        cand = [i for i in range(len(m)) if m[i] >= m.max() - 1e-12]
        prm = lambda i: {k.replace("modele__", ""): v for k, v in res["params"][i].items()}
        return min(cand, key=lambda i: complexite(var, prm(i)))
    return refit


