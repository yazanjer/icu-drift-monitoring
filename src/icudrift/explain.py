"""SHAP attributions (exact TreeSHAP for boosted trees, interventional linear SHAP for LR),
aggregation to source features, and ranking-stability measures (Eqs. 6-8)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau


def shap_matrix(model, X: pd.DataFrame) -> pd.DataFrame:
    """Per-sample attributions on the log-odds scale, aggregated to source features."""
    A = model.prep.transform(X)
    clf = model.clf
    if model.kind == "lgbm":
        phi = clf.booster_.predict(A, pred_contrib=True)[:, :-1]
    elif model.kind == "xgb":
        import xgboost as xgb
        phi = clf.get_booster().predict(xgb.DMatrix(A), pred_contribs=True)[:, :-1]
    elif model.kind == "lr":
        if not hasattr(model, "_mu"):
            raise RuntimeError("set model._mu (training mean in transformed space) first")
        phi = (A - model._mu) * clf.coef_[0]
    else:
        raise ValueError(model.kind)
    names = model.prep.names
    df = pd.DataFrame(phi, columns=names, index=X.index)
    base = [model.prep.base_feature(n) for n in names]
    return df.T.groupby(base).sum().T


def importance(phi: pd.DataFrame) -> pd.Series:
    """Global importance: mean absolute attribution per feature (Eq. 6)."""
    return phi.abs().mean(axis=0)


def kendall(a: pd.Series, b: pd.Series) -> float:
    idx = a.index.union(b.index)
    t = kendalltau(a.reindex(idx, fill_value=0).values, b.reindex(idx, fill_value=0).values).statistic
    return float(t)


def topk_jaccard(a: pd.Series, b: pd.Series, k: int = 10) -> float:
    A, B = set(a.nlargest(k).index), set(b.nlargest(k).index)
    return len(A & B) / len(A | B)


def rbo(a: pd.Series, b: pd.Series, p: float = 0.9, depth: int = 30) -> float:
    """Rank-biased overlap (extrapolated) of two importance rankings (Eq. 8)."""
    ra, rb = list(a.sort_values(ascending=False).index), list(b.sort_values(ascending=False).index)
    depth = min(depth, len(ra), len(rb))
    s, A, B = 0.0, set(), set()
    for d in range(1, depth + 1):
        A.add(ra[d - 1]); B.add(rb[d - 1])
        s += (p ** (d - 1)) * len(A & B) / d
    x_k = len(A & B)
    return float((1 - p) * s + (p ** depth) * x_k / depth)


def attribution_shift(a: pd.Series, b: pd.Series) -> float:
    """Total-variation distance between normalised importance profiles (Eq. 9), in [0, 1]."""
    idx = a.index.union(b.index)
    u, v = a.reindex(idx, fill_value=0).values, b.reindex(idx, fill_value=0).values
    return float(0.5 * np.abs(u / u.sum() - v / v.sum()).sum())


def stability(a: pd.Series, b: pd.Series, k: int = 10) -> dict:
    return {"kendall_tau": kendall(a, b), f"top{k}_jaccard": topk_jaccard(a, b, k), "rbo": rbo(a, b),
            "attr_tv": attribution_shift(a, b)}
