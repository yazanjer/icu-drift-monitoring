"""Post-hoc recalibration maps applied to a fixed model's logit (Eqs. 13-15)."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Identity:
    def fit(self, p, y):
        return self

    def __call__(self, p):
        return np.asarray(p, float)


class Intercept:
    """Recalibration-in-the-large: shift the logit by a constant a (slope fixed to 1)."""

    def fit(self, p, y):
        lp, a = _logit(p), 0.0
        for _ in range(100):
            mu = 1 / (1 + np.exp(-(lp + a)))
            step = np.sum(y - mu) / (np.sum(mu * (1 - mu)) + 1e-9)
            a += step
            if abs(step) < 1e-9:
                break
        self.a = a
        return self

    def __call__(self, p):
        return 1 / (1 + np.exp(-(_logit(p) + self.a)))


class Platt:
    """Logistic recalibration: sigma(a + b * logit(p)); weak L2 prior keeps small windows stable."""

    def fit(self, p, y):
        self.lr = LogisticRegression(C=10.0, max_iter=1000).fit(_logit(p).reshape(-1, 1), y)
        return self

    def __call__(self, p):
        return self.lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


class Isotonic:
    def fit(self, p, y):
        self.ir = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(np.asarray(p), y)
        return self

    def __call__(self, p):
        return self.ir.predict(np.asarray(p))


MAPS = {"none": Identity, "intercept": Intercept, "platt": Platt, "isotonic": Isotonic}
