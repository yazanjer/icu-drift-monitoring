"""GRU with missingness masks and time-since-last-observation inputs (GRU-D-lite) for hourly ICU data."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import log_loss


def featurise(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """X: (n, T, d) hourly means with NaN. Returns [x_ffill_norm, mask, delta/T] of shape (n, T, 3d)."""
    n, T, d = X.shape
    m = np.isfinite(X).astype(np.float32)
    xf = np.where(m > 0, (X - mean) / std, 0.0).astype(np.float32)
    delta = np.zeros_like(xf)
    last = np.zeros((n, d), dtype=np.float32)
    for t in range(T):
        if t > 0:
            delta[:, t] = np.where(m[:, t - 1] > 0, 1.0, delta[:, t - 1] + 1.0)
            last = np.where(m[:, t - 1:t].squeeze(1) > 0, xf[:, t - 1], last)
        xf[:, t] = np.where(m[:, t] > 0, xf[:, t], last)
    return np.concatenate([np.clip(xf, -6, 6), m, delta / T], axis=2)


class Net(nn.Module):
    def __init__(self, d_in, d_static, h=64):
        super().__init__()
        self.gru = nn.GRU(d_in, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h + d_static, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x, s):
        _, hN = self.gru(x)
        return self.head(torch.cat([hN[-1], s], 1)).squeeze(1)


class GRUModel:
    kind = "gru"

    def __init__(self, seed: int, epochs: int = 40, patience: int = 6, lr: float = 1e-3):
        self.seed, self.epochs, self.patience, self.lr = seed, epochs, patience, lr

    def _prep(self, Xs, S):
        return (torch.tensor(featurise(Xs, self.mu, self.sd)),
                torch.tensor(np.nan_to_num((S - self.smu) / self.ssd).astype(np.float32)))

    def fit(self, Xtr, Str, ytr, Xva, Sva, yva):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        torch.set_num_threads(4)
        flat = Xtr.reshape(-1, Xtr.shape[2])
        self.mu, self.sd = np.nanmean(flat, 0), np.nanstd(flat, 0) + 1e-6
        self.mu, self.sd = np.nan_to_num(self.mu), np.where(np.isfinite(self.sd), self.sd, 1.0)
        self.smu, self.ssd = np.nanmean(Str, 0), np.nanstd(Str, 0) + 1e-6
        xt, st = self._prep(Xtr, Str); xv, sv = self._prep(Xva, Sva)
        yt = torch.tensor(ytr, dtype=torch.float32)
        self.net = Net(xt.shape[2], st.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss()  # unweighted: keeps probabilities calibrated in the source domain
        best, bad, state = np.inf, 0, None
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(yt), generator=g).split(128):
                opt.zero_grad()
                loss = lossf(self.net(xt[idx], st[idx]), yt[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            pv = self._predict_t(xv, sv)
            vl = log_loss(yva, np.clip(pv, 1e-6, 1 - 1e-6))
            if vl < best - 1e-4:
                best, bad, state = vl, 0, {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(state)
        self.epochs_run = ep + 1
        return self

    def _predict_t(self, x, s):
        self.net.eval()
        with torch.no_grad():
            return torch.sigmoid(torch.cat([self.net(x[i:i + 512], s[i:i + 512]) for i in range(0, len(x), 512)])).numpy()

    def predict(self, X, S):
        return self._predict_t(*self._prep(X, S))
