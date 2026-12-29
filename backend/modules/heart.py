"""Raw-input transforms for the D1 and D2 notebook pipelines."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
PRIMARY = "Logistic regression"
STACK = "Classic stacking"
INVALID = {"d1": {"resting bp s": 0, "cholesterol": 0, "ST slope": 0},
           "d2": {"ca": 4, "thal": 0}}
FIELDS = {
    "d1": ["resting bp s", "cholesterol", "max heart rate", "fasting blood sugar",
           "exercise angina", "chest pain type", "resting ecg", "ST slope"],
    "d2": ["trestbps", "chol", "thalach", "fbs", "exang", "cp", "restecg", "slope", "ca", "thal"],
}


def engineer(frame, dataset):
    x = frame.copy()
    bp, chol, rate = FIELDS[dataset][:3]
    if dataset == "d1":
        x["cholesterol_inconnu"] = x[chol].isna().astype(int)
    x["pct_fc_max"] = x[rate] / (220 - x["age"])
    x["categorie_tension"] = pd.cut(x[bp], [0, 120, 130, 140, 400], right=False, labels=False)
    x["categorie_chol"] = pd.cut(x[chol], [0, 200, 240, 1000], right=False, labels=False)
    return x


def folds():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def pipeline(dataset, estimator):
    bp, chol, rate, sugar, angina, *categories = FIELDS[dataset]
    binary = ["sex", sugar, angina]
    if dataset == "d1":
        binary.append("cholesterol_inconnu")
    preprocess = ColumnTransformer([
        ("continuous", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         ["age", bp, chol, rate, "oldpeak", "pct_fc_max"]),
        ("binary", SimpleImputer(strategy="most_frequent"), binary),
        ("categories", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
         categories + ["categorie_tension", "categorie_chol"]),
    ])
    return make_pipeline(FunctionTransformer(engineer, kw_args={"dataset": dataset}),
                         preprocess, estimator)


def classifiers():
    base = [("lr", LogisticRegression(max_iter=1000)), ("knn", KNeighborsClassifier()),
            ("svm", SVC(probability=True, random_state=SEED)), ("nb", GaussianNB()),
            ("tree", DecisionTreeClassifier(max_depth=5, random_state=SEED))]
    return {PRIMARY: LogisticRegression(C=0.1, max_iter=1000),
            STACK: StackingClassifier(base, final_estimator=LogisticRegression(max_iter=1000),
                                      cv=folds())}
