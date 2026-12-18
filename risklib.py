"""Shared helpers: data loading, cleaning, pipelines, metrics, risk bands, capacity analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

SEED = 42
COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
        "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
FEATURES = COLS[:-1]
# Columns where 0 is physiologically impossible -> a missing-value code
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
ZERO_IDX = [FEATURES.index(c) for c in ZERO_IS_MISSING]


def load_raw(path="data/pima.csv") -> pd.DataFrame:
    return pd.read_csv(path, header=None, names=COLS)


def audit_zeros(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in FEATURES:
        z = int((df[c] == 0).sum())
        rows.append({"feature": c, "zeros": z, "zero_pct": round(100 * z / len(df), 1),
                     "zero_is_invalid": c in ZERO_IS_MISSING,
                     "min_nonzero": df.loc[df[c] > 0, c].min(),
                     "median_nonzero": df.loc[df[c] > 0, c].median(),
                     "max": df[c].max()})
    return pd.DataFrame(rows)


def zero_to_nan(X):
    X = np.array(X, dtype=float, copy=True)
    X[:, ZERO_IDX] = np.where(X[:, ZERO_IDX] == 0, np.nan, X[:, ZERO_IDX])
    return X


def preprocessor(scale=True, strategy="median", indicator=True):
    steps = [("zero2nan", FunctionTransformer(zero_to_nan, validate=False, feature_names_out="one-to-one")),
             ("impute", SimpleImputer(strategy=strategy, add_indicator=indicator))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def make_model(name: str, **kw) -> Pipeline:
    if name == "Logistic Regression":
        clf = LogisticRegression(max_iter=2000, random_state=SEED, **kw)
        return Pipeline(preprocessor(True) + [("clf", clf)])
    if name == "SVM (RBF)":
        clf = SVC(kernel="rbf", random_state=SEED, **kw)
        return Pipeline(preprocessor(True) + [("clf", clf)])
    if name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=2, **kw)
        return Pipeline(preprocessor(False) + [("clf", clf)])
    if name == "Gradient Boosting":
        clf = GradientBoostingClassifier(random_state=SEED, **kw)
        return Pipeline(preprocessor(False) + [("clf", clf)])
    raise ValueError(name)


PARAM_GRIDS = {
    "Logistic Regression": {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
                            "clf__class_weight": [None, "balanced"]},
    "SVM (RBF)": {"clf__C": [0.3, 1, 3, 10], "clf__gamma": ["scale", 0.01, 0.03, 0.1],
                  "clf__class_weight": [None, "balanced"]},
    "Random Forest": {"clf__max_depth": [3, 5, 8, None], "clf__min_samples_leaf": [3, 5, 10, 20],
                      "clf__max_features": ["sqrt", 0.5], "clf__class_weight": [None, "balanced"]},
    "Gradient Boosting": {"clf__n_estimators": [50, 100, 200], "clf__learning_rate": [0.03, 0.1],
                          "clf__max_depth": [1, 2, 3], "clf__subsample": [0.7, 1.0]},
}


def calibrated(pipe: Pipeline, method: str, cv=5):
    """Calibrate the *whole* pipeline: imputer/scaler/model are re-fit in every calibration fold."""
    if method == "none":
        return clone(pipe)
    return CalibratedClassifierCV(clone(pipe), method=method, cv=cv)


# ---------------------------------------------------------------- metrics
def ece(y, p, bins=10):
    """Expected calibration error with equal-frequency bins."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    chunks = np.array_split(order, bins)
    return float(sum(len(c) / len(y) * abs(y[c].mean() - p[c].mean()) for c in chunks if len(c)))


def metrics_at(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "recall": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "precision": tp / max(tp + fp, 1)}


def full_metrics(y, p, thr=0.5):
    d = metrics_at(y, p, thr)
    d.update({"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
              "brier": brier_score_loss(y, p), "ece": ece(y, p), "threshold": thr})
    return d


# ---------------------------------------------------------------- risk bands
def choose_bands(y, p, low_recall_target=0.95, high_ppv_target=0.65):
    """Thresholds from out-of-fold *training* predictions only.

    t_low : largest threshold such that people scored below it contain <= (1-target) of all cases
            (i.e. Medium+High together keep recall >= target).
    t_high: smallest threshold such that people scored at/above it have precision >= target.
    """
    y, p = np.asarray(y), np.asarray(p)
    grid = np.unique(np.round(p, 4))
    pos = y.sum()
    t_low = grid[0]
    for t in grid:
        if y[p >= t].sum() / pos >= low_recall_target:
            t_low = t
        else:
            break
    t_high = None
    for t in grid[::-1]:
        sel = p >= t
        if sel.sum() >= 15 and y[sel].mean() >= high_ppv_target:
            t_high = t  # keep lowering while PPV target still holds
    if t_high is None or t_high <= t_low:
        t_high = float(np.quantile(p, 0.85))
    return float(t_low), float(t_high)


def assign_bands(p, t_low, t_high):
    return np.where(p >= t_high, "High", np.where(p >= t_low, "Medium", "Low"))


def band_table(y, p, t_low, t_high):
    b = assign_bands(p, t_low, t_high)
    y = np.asarray(y)
    rows = []
    for name in ["Low", "Medium", "High"]:
        m = b == name
        n, c = int(m.sum()), int(y[m].sum())
        rows.append({"band": name, "n": n, "share_of_people_%": 100 * n / len(y), "cases": c,
                     "observed_rate_%": 100 * c / max(n, 1), "mean_pred_%": 100 * p[m].mean() if n else np.nan,
                     "share_of_all_cases_%": 100 * c / max(y.sum(), 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- capacity
def capacity_curve(y, score, fractions=None):
    """Follow up the top-k fraction of people ranked by risk score."""
    y, score = np.asarray(y), np.asarray(score)
    fractions = np.arange(0.05, 1.0001, 0.05) if fractions is None else fractions
    order = np.argsort(-score, kind="stable")
    ys = y[order]
    P, N = y.sum(), (1 - y).sum()
    rows = []
    for f in fractions:
        k = int(round(f * len(y)))
        tp = int(ys[:k].sum())
        fp = k - tp
        rows.append({"capacity_frac": f, "followed_up": k, "tp": tp, "fp": fp,
                     "recall": tp / P, "specificity": 1 - fp / N, "precision": tp / max(k, 1),
                     "fp_per_tp": fp / max(tp, 1), "lift": (tp / max(k, 1)) / (P / len(y))})
    return pd.DataFrame(rows)


def prevalence_adjust(p, prev_train, prev_new):
    """Prior-shift correction of calibrated probabilities to a different base rate."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    a = p * prev_new / prev_train
    b = (1 - p) * (1 - prev_new) / (1 - prev_train)
    return a / (a + b)
