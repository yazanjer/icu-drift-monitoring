"""Discrimination and calibration metrics, bootstrap CIs."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error with equal-mass (quantile) bins (Eq. 4)."""
    y, p = np.asarray(y), np.asarray(p)
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def cal_slope_intercept(y, p):
    """Logistic recalibration slope and calibration-in-the-large intercept (Eq. 5)."""
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(lp, y).coef_[0, 0]
    # intercept with slope fixed to 1: one-parameter logistic fit via offset (Newton)
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(lp[:, 0] + a)))
        g, h = np.sum(y - mu), np.sum(mu * (1 - mu)) + 1e-9
        a += g / h
        if abs(g / h) < 1e-8:
            break
    return float(slope), float(a)


def all_metrics(y, p) -> dict:
    y, p = np.asarray(y).astype(int), np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    out = {"n": int(len(y)), "prev": float(y.mean()), "mean_p": float(p.mean())}
    if 0 < y.sum() < len(y):
        s, a = cal_slope_intercept(y, p)
        out.update(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)),
                   brier=float(brier_score_loss(y, p)), logloss=float(log_loss(y, p)), ece=ece(y, p),
                   cal_slope=s, cal_intercept=a)
    return out


def bootstrap_ci(y, p, fn, n: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
