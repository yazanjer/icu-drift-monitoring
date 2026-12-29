"""PhysioNet/CinC Challenge 2012 (v1.0.0, ODC-BY 1.0) -> per-stay summary features + hourly tensor.

Sets a, b, c (12,000 ICU stays, first 48 h). Outcome: In-hospital_death. Site: ICUType
(1 CCU, 2 CSRU, 3 MICU, 4 SICU). Static descriptors with value -1 are missing.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

TS = ["Albumin", "ALP", "ALT", "AST", "Bilirubin", "BUN", "Cholesterol", "Creatinine", "DiasABP", "FiO2",
      "GCS", "Glucose", "HCO3", "HCT", "HR", "K", "Lactate", "Mg", "MAP", "MechVent", "Na", "NIDiasABP",
      "NIMAP", "NISysABP", "PaCO2", "PaO2", "pH", "Platelets", "RespRate", "SaO2", "SysABP", "Temp",
      "TroponinI", "TroponinT", "Urine", "WBC", "Weight"]
UNIT = {1: "CCU", 2: "CSRU", 3: "MICU", 4: "SICU"}
HOURS = 48


def _parse(path):
    d = pd.read_csv(path)
    d.columns = ["Time", "Parameter", "Value"]
    d["t"] = d["Time"].str.slice(0, 2).astype(int) * 60 + d["Time"].str.slice(3, 5).astype(int)
    st = d[d["t"] == 0].drop_duplicates("Parameter", keep="first").set_index("Parameter")["Value"]
    rid = int(st.get("RecordID"))
    static = {k: st.get(k, np.nan) for k in ("Age", "Gender", "Height", "ICUType")}
    static = {k: (np.nan if (v is None or v == -1) else float(v)) for k, v in static.items()}
    ts = d[d["Parameter"].isin(TS)].copy()
    ts = ts[ts["Value"] >= 0]
    # physiologically impossible zeros recorded for some vitals are treated as missing
    zero_bad = ["HR", "MAP", "SysABP", "DiasABP", "NIMAP", "NISysABP", "NIDiasABP", "Temp", "pH", "Weight"]
    ts = ts[~(ts["Parameter"].isin(zero_bad) & (ts["Value"] <= 0))]
    return rid, static, ts


def _record(f, hourly: bool):
    rid, static, ts = _parse(f)
    r = {"stay_id": rid, **{k.lower(): v for k, v in static.items()}}
    g = {v: d.sort_values("t")["Value"].values for v, d in ts.groupby("Parameter")}
    for v in TS:
        x = g.get(v, np.array([]))
        if v == "Urine":
            r["Urine_sum"] = x.sum() if len(x) else np.nan
        if v == "MechVent":
            r["MechVent_any"] = float(len(x) > 0)
            continue
        if len(x):
            r.update({f"{v}_first": x[0], f"{v}_last": x[-1], f"{v}_min": x.min(), f"{v}_max": x.max(),
                      f"{v}_mean": x.mean(), f"{v}_n": float(len(x))})
        else:
            r[f"{v}_n"] = 0.0
    X = None
    if hourly:
        h = np.minimum(ts["t"].values // 60, HOURS - 1)
        X = np.full((HOURS, len(TS)), np.nan, dtype=np.float32)
        for j, v in enumerate(TS):
            sel = ts["Parameter"].values == v
            if sel.any():
                gg = pd.Series(ts["Value"].values[sel]).groupby(h[sel]).mean()
                X[gg.index.values, j] = gg.values
    return r, X


def build(raw: str, out_npz: str | None = None) -> pd.DataFrame:
    outs = []
    for s in ("a", "b", "c"):
        p = os.path.join(raw, f"Outcomes-{s}.txt")
        if os.path.exists(p):
            o = pd.read_csv(p)
            o["set"] = s
            outs.append(o)
    out = pd.concat(outs).set_index("RecordID")
    files = sorted(glob.glob(os.path.join(raw, "set-*", "*.txt")))
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=-1, batch_size=64)(delayed(_record)(f, bool(out_npz)) for f in files)
    res = [r for r in res if r[0]["stay_id"] in out.index]
    rows = [r[0] for r in res]
    if out_npz:
        seq = [r[1] for r in res]
        ids = [r[0]["stay_id"] for r in res]
    df = pd.DataFrame(rows).set_index("stay_id")
    df = df.join(out[["In-hospital_death", "set", "SAPS-I"]], how="inner")
    df["y"] = df.pop("In-hospital_death").astype(int)
    df["site"] = df.pop("icutype").map(UNIT)
    df["era"] = df.pop("set")
    df["patient_id"] = df.index.astype(str)
    saps = pd.to_numeric(df.pop("SAPS-I"), errors="coerce")
    df["ref_saps"] = saps.where(saps >= 0)
    df.loc[(df["height"] < 100) | (df["height"] > 230), "height"] = np.nan
    df = df.dropna(subset=["site"])
    if out_npz:
        np.savez_compressed(out_npz, X=np.stack(seq), ids=np.array(ids), names=np.array(TS))
    return df


def feature_columns(df):
    meta = {"patient_id", "site", "era", "y", "ref_saps"}
    num = [c for c in df.columns if c not in meta and c != "gender"]
    return num + ["gender"], []
