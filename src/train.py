"""Training + evaluasi. Jalankan:  python -m src.train

Alur: build dataset -> split kronologis -> baseline -> tuning pada validasi ->
refit (train+valid) -> evaluasi test -> simpan model + log JSON.
"""
from __future__ import annotations

import json
import platform
import warnings
from itertools import product

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from src.pipeline import (CATEGORY_LABELS, CONFIG, PARAMS, ROOT, build_all,
                          chronological_split, feature_columns)

SEED = PARAMS["random_state"]


class LabelEncoderTransformer:
    """Wrapper agar XGBoost bisa menerima label string."""
    def fit(self, X, y=None):
        from sklearn.preprocessing import LabelEncoder
        self.le_ = LabelEncoder().fit(y)
        return self
    def transform(self, X, y=None):
        return X
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
    def get_params(self, deep=True): return {}
    def set_params(self, **p): return self


class XGBPipeline(sklearn.base.BaseEstimator, sklearn.base.ClassifierMixin):
    """Pipeline sederhana: encode label → XGBClassifier."""
    def __init__(self, random_state=42, n_estimators=100, max_depth=3, learning_rate=0.1):
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate

    def fit(self, X, y):
        from sklearn.preprocessing import LabelEncoder
        from xgboost import XGBClassifier
        self.le_ = LabelEncoder()
        y_enc = self.le_.fit_transform(y)
        self.xgb_ = XGBClassifier(
            random_state=self.random_state,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            eval_metric="mlogloss", verbosity=0
        )
        self.xgb_.fit(X, y_enc)
        self.classes_ = self.le_.classes_
        return self

    def predict(self, X):
        return self.le_.inverse_transform(self.xgb_.predict(X))


def make_model(name: str, **kw):
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, class_weight="balanced", **kw)
    if name == "random_forest":
        return RandomForestClassifier(random_state=SEED, class_weight="balanced", n_jobs=1, **kw)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=SEED, **kw)
    if name == "xgboost":
        if not HAS_XGBOOST:
            raise ImportError("xgboost tidak terinstall. Jalankan: pip install xgboost")
        return XGBPipeline(random_state=SEED,
                           n_estimators=kw.get("n_estimators", 100),
                           max_depth=kw.get("max_depth", 3),
                           learning_rate=kw.get("learning_rate", 0.1))
    if name == "svm":
        return Pipeline([("sc", StandardScaler()),
                         ("svc", SVC(class_weight="balanced", probability=True, random_state=SEED, **kw))])
    if name == "knn":
        return Pipeline([("sc", StandardScaler()),
                         ("knn", KNeighborsClassifier(**kw))])
    if name == "adaboost":
        return AdaBoostClassifier(random_state=SEED, **kw)
    if name == "naive_bayes":
        return Pipeline([("sc", StandardScaler()),
                         ("nb", GaussianNB(**kw))])
    if name == "logistic_regression":
        return Pipeline([("sc", StandardScaler()),
                         ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED, **kw))])
    raise ValueError(name)


def grid(name: str):
    g = PARAMS["models"][name]
    keys = list(g)
    for vals in product(*[g[k] for k in keys]):
        yield dict(zip(keys, vals))


def metrics(y_true, y_pred) -> dict:
    """Metrik lengkap: accuracy, precision, recall, f1, balanced_accuracy."""
    labels = sorted(set(y_true))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bal = balanced_accuracy_score(y_true, y_pred)
    return {
        "accuracy":           round(float(accuracy_score(y_true, y_pred)), 4),
        "precision":          round(float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "recall":             round(float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "macro_f1":           round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "balanced_accuracy":  round(float(bal), 4),
    }


def cv_score(model, X, y, n_splits=5) -> dict:
    """TimeSeriesSplit cross-validation — tidak bocorkan data masa depan."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            scores = cross_val_score(model, X, y, cv=tscv, scoring="f1_macro", n_jobs=1)
            return {"cv_mean": round(float(scores.mean()), 4), "cv_std": round(float(scores.std()), 4)}
        except Exception:
            # fallback manual untuk model yg tidak kompatibel penuh dgn sklearn CV
            scores = []
            for tr_idx, va_idx in tscv.split(X):
                Xtr_cv, Xva_cv = X.iloc[tr_idx], X.iloc[va_idx]
                ytr_cv, yva_cv = y.iloc[tr_idx], y.iloc[va_idx]
                m = sklearn.clone(model) if hasattr(sklearn, "clone") else type(model)()
                try:
                    import sklearn as sk
                    m = sk.clone(model)
                except Exception:
                    m = type(model)()
                m.fit(Xtr_cv, ytr_cv)
                pred = m.predict(Xva_cv)
                labels = sorted(set(ytr_cv))
                scores.append(f1_score(yva_cv, pred, labels=labels, average="macro", zero_division=0))
            arr = np.array(scores)
            return {"cv_mean": round(float(arr.mean()), 4), "cv_std": round(float(arr.std()), 4)}


def tune(name, Xtr, ytr, Xva, yva):
    rows = []
    for kw in grid(name):
        m = make_model(name, **kw).fit(Xtr, ytr)
        rows.append({"params": kw, **metrics(yva, m.predict(Xva))})
    rows.sort(key=lambda r: (r["macro_f1"], r["accuracy"]), reverse=True)
    return rows


def main():
    cl, series, sup = build_all()
    for key, d in [("clean_data", cl), ("series_data", series), ("supervised_data", sup)]:
        d.to_csv(ROOT / CONFIG["paths"][key], index=False)

    tr, va, te = chronological_split(sup)
    trva = pd.concat([tr, va])
    log = {
        "dataset": CONFIG["dataset"],
        "env": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                "pandas": pd.__version__, "numpy": np.__version__},
        "random_state": SEED,
        "split": {n: {"n": len(d), "start": str(d.timestamp_data.min()), "end": str(d.timestamp_data.max()),
                      "target_counts": d["target"].value_counts().to_dict()}
                  for n, d in [("train", tr), ("valid", va), ("test", te)]},
        "experiments": {},
    }

    for scenario, with_lag in [("dengan_lag_aqi", True), ("hanya_cuaca_waktu", False)]:
        cols = feature_columns(with_lag)
        Xtr, ytr, Xva, yva = tr[cols], tr["target"], va[cols], va["target"]
        Xtv, ytv, Xte, yte = trva[cols], trva["target"], te[cols], te["target"]
        exp = {"features": cols, "baselines": {}, "tuning": {}, "test": {}}

        # --- baseline ---
        maj = DummyClassifier(strategy="most_frequent").fit(Xtv, ytv)
        exp["baselines"]["mayoritas_test"] = metrics(yte, maj.predict(Xte))
        exp["baselines"]["mayoritas_valid"] = metrics(yva, DummyClassifier(strategy="most_frequent").fit(Xtr, ytr).predict(Xva))
        exp["baselines"]["persistensi_test"] = metrics(yte, te["current_category"])
        exp["baselines"]["persistensi_valid"] = metrics(yva, va["current_category"])

        # --- tuning di valid -> refit train+valid -> test ---
        fitted = {}
        for name in PARAMS["models"]:
            rows = tune(name, Xtr, ytr, Xva, yva)
            exp["tuning"][name] = rows
            best = rows[0]["params"]
            final = make_model(name, **best).fit(Xtv, ytv)
            pred = final.predict(Xte)
            labels = [l for l in CATEGORY_LABELS if l in set(ytv) | set(yte)]
            # CV pada train+valid dengan TimeSeriesSplit
            cv = cv_score(make_model(name, **best), Xtv, ytv)
            exp["test"][name] = {
                "best_params": best, **metrics(yte, pred), "valid_macro_f1": rows[0]["macro_f1"],
                **cv,
                "labels": labels,
                "confusion_matrix": confusion_matrix(yte, pred, labels=labels).tolist(),
            }
            fitted[name] = final
        # feature importance dari pohon/RF
        rf = fitted["random_forest"]
        exp["feature_importance_rf"] = dict(sorted(zip(cols, map(lambda v: round(float(v), 4), rf.feature_importances_)),
                                                   key=lambda kv: -kv[1]))
        best_name = max(exp["test"], key=lambda n: (exp["test"][n]["valid_macro_f1"]))  # pilih via validasi, bukan test
        exp["selected_model"] = best_name
        log["experiments"][scenario] = exp

        path = CONFIG["paths"]["model"] if with_lag else CONFIG["paths"]["model_weather_only"]
        joblib.dump({"model": fitted[best_name], "features": cols, "classes": list(fitted[best_name].classes_),
                     "model_name": best_name, "trained_on": f"{trva.timestamp_data.min()} s.d. {trva.timestamp_data.max()}",
                     "sklearn": sklearn.__version__}, ROOT / path)

    (ROOT / CONFIG["paths"]["metrics"]).write_text(json.dumps(log, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return log


if __name__ == "__main__":
    lg = main()
    for sc, e in lg["experiments"].items():
        print("\n==", sc, "| terpilih:", e["selected_model"])
        print(f" {'model':<22} {'acc':>6} {'prec':>6} {'rec':>6} {'f1':>6} {'bal':>6} {'cv_mean':>8} {'cv_std':>7}")
        for n, t in e["test"].items():
            print(f" {n:<22} {t['accuracy']:>6.4f} {t['precision']:>6.4f} {t['recall']:>6.4f} {t['macro_f1']:>6.4f} {t['balanced_accuracy']:>6.4f} {t['cv_mean']:>8.4f} {t['cv_std']:>7.4f}")
