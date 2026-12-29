"""Label-free drift statistics for a deployment batch (Eqs. 10-12).

D_in : mean population-stability index (PSI) over the m most important input features.
D_exp: total-variation distance between the batch's normalised mean|SHAP| profile and the reference profile.
Alarm thresholds are the (1 - alpha) quantiles of each statistic over bootstrap batches drawn from the
in-distribution reference pool with the same batch size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .explain import attribution_shift, importance, shap_matrix


class PSI:
    def __init__(self, ref: pd.DataFrame, cols, bins: int = 10):
        self.cols, self.edges, self.pref = list(cols), {}, {}
        for c in self.cols:
            x = pd.to_numeric(ref[c], errors="coerce").values.astype(float)
            q = np.unique(np.nanquantile(x, np.linspace(0, 1, bins + 1))) if np.isfinite(x).any() else np.array([0.0])
            self.edges[c] = q[1:-1]
            self.pref[c] = self._hist(x, self.edges[c])

    @staticmethod
    def _hist(x, e):
        nan = ~np.isfinite(x)
        h = np.bincount(np.searchsorted(e, x[~nan], side="right"), minlength=len(e) + 1).astype(float)
        h = np.append(h, nan.sum())
        return (h + 0.5) / (h.sum() + 0.5 * len(h))

    def __call__(self, X: pd.DataFrame) -> float:
        v = []
        for c in self.cols:
            p = self._hist(pd.to_numeric(X[c], errors="coerce").values.astype(float), self.edges[c])
            q = self.pref[c]
            v.append(np.sum((p - q) * np.log(p / q)))
        return float(np.mean(v))


class Monitor:
    """Holds the reference statistics of one deployed model and computes (D_in, D_exp) per batch."""

    def __init__(self, model, ref: pd.DataFrame, num_cols, batch_size: int, null: pd.DataFrame | None = None,
                 m: int = 20, n_boot: int = 200, alpha: float = 0.01, seed: int = 0):
        """ref defines the reference histograms / attribution profile; null batches for the thresholds are drawn
        from an independent in-distribution pool (a random half of ref when null is None)."""
        self.model = model
        rng = np.random.default_rng(seed)
        if null is None:
            perm = rng.permutation(len(ref))
            ref, null = ref.iloc[perm[: len(ref) // 2]], ref.iloc[perm[len(ref) // 2:]]
        phi = shap_matrix(model, ref)
        self.ref_imp = importance(phi)
        top = [c for c in self.ref_imp.sort_values(ascending=False).index if c in num_cols][:m]
        self.psi = PSI(ref, top)
        phi_null = shap_matrix(model, null)
        din, dexp = [], []
        n = len(null)
        for _ in range(n_boot):
            i = rng.choice(n, size=batch_size, replace=True)
            din.append(self.psi(null.iloc[i]))
            dexp.append(attribution_shift(self.ref_imp, importance(phi_null.iloc[i])))
        self.thr_in = float(np.quantile(din, 1 - alpha))
        self.thr_exp = float(np.quantile(dexp, 1 - alpha))

    def __call__(self, X: pd.DataFrame) -> dict:
        d_in = self.psi(X)
        imp = importance(shap_matrix(self.model, X))
        d_exp = attribution_shift(self.ref_imp, imp)
        return {"d_in": d_in, "d_exp": d_exp, "alarm_in": d_in > self.thr_in, "alarm_exp": d_exp > self.thr_exp,
                "thr_in": self.thr_in, "thr_exp": self.thr_exp, "imp": imp}
