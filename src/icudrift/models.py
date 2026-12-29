"""Model families: logistic regression, LightGBM, XGBoost (tabular) and a GRU-D-lite (hourly).

All preprocessing (imputation, scaling, one-hot encoding) is fit on the training fold only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

N_JOBS = 1


class Prep:
    """Train-only preprocessing. Trees get raw numerics (NaN kept) + one-hot cats; LR gets imputed+scaled."""

    def __init__(self, num, cats, linear: bool):
        self.num, self.cats, self.linear = list(num), list(cats), linear

    def fit(self, X: pd.DataFrame):
        num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                     ("sc", StandardScaler())] if self.linear else [("id", "passthrough")]
        tr = [("num", Pipeline(num_steps) if self.linear else "passthrough", self.num)]
        if self.cats:
            tr.append(("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), self.cats))
        self.ct = ColumnTransformer(tr, verbose_feature_names_out=False).fit(X)
        self.names = list(self.ct.get_feature_names_out())
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.ct.transform(X), dtype=np.float64)

    def base_feature(self, name: str) -> str:
        """Map an engineered column back to its source feature (for attribution aggregation)."""
        if name.startswith("missingindicator_"):
            return name[len("missingindicator_"):]
        for c in self.cats:
            if name.startswith(c + "_"):
                return c
        return name


def make_model(kind: str, seed: int, scale_pos_weight: float = 1.0):
    if kind == "lr":
        return LogisticRegression(C=0.1, max_iter=2000, solver="lbfgs")
    if kind == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                                  random_state=seed, n_jobs=N_JOBS, verbose=-1)
    if kind == "xgb":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, min_child_weight=2,
                                 subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, eval_metric="logloss",
                                 early_stopping_rounds=100, random_state=seed, n_jobs=N_JOBS, tree_method="hist")
    raise ValueError(kind)


class TabModel:
    """Fit = preprocessing + classifier with early stopping on a validation fold."""

    def __init__(self, kind, num, cats, seed):
        self.kind, self.seed = kind, seed
        self.prep = Prep(num, cats, linear=(kind == "lr"))

    def fit(self, Xtr, ytr, Xva, yva):
        self.prep.fit(Xtr)
        A, B = self.prep.transform(Xtr), self.prep.transform(Xva)
        self.clf = make_model(self.kind, self.seed)
        if self.kind == "lgbm":
            import lightgbm as lgb
            self.clf.fit(A, ytr, eval_set=[(B, yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
        elif self.kind == "xgb":
            self.clf.fit(A, ytr, eval_set=[(B, yva)], verbose=False)
        else:
            self.clf.fit(A, ytr)
        return self

    def predict(self, X) -> np.ndarray:
        return self.clf.predict_proba(self.prep.transform(X))[:, 1]

    def logit(self, X) -> np.ndarray:
        p = np.clip(self.predict(X), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
