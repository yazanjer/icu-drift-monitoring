"""Dataset registry: source/target definitions and seeded, patient-grouped source splits."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import data_eicu, data_p12

FRAC = {"train": 0.45, "val": 0.15, "cal": 0.15, "id": 0.25}


def load(name: str, data_dir: str):
    cache = os.path.join(data_dir, f"{name}_features.csv.gz")
    if os.path.exists(cache):
        df = pd.read_csv(cache, index_col=0, low_memory=False)
    else:
        if name == "eicu":
            df = data_eicu.build(os.path.join(data_dir, "eicu"))
        else:
            df = data_p12.build(os.path.join(data_dir, "p12"), out_npz=os.path.join(data_dir, "p12_hourly.npz"))
        df.to_csv(cache)
    if name == "eicu":
        num, cats = data_eicu.feature_columns(df)
        src = (df["era"] == 2014).values.copy()
        tgt_all = (df["era"] == 2015).values.copy()
        # patient-disjointness: drop target stays of patients who appear in the source era
        seen = set(df.loc[src, "patient_id"])
        tgt_all &= ~df["patient_id"].isin(seen).values
        targets = {"2015": tgt_all}
        ref_col = "ref_apache"
    else:
        num, cats = data_p12.feature_columns(df)
        src = df["site"].isin(["MICU", "SICU"]).values
        targets = {"CCU+CSRU": df["site"].isin(["CCU", "CSRU"]).values,
                   "CCU": (df["site"] == "CCU").values, "CSRU": (df["site"] == "CSRU").values}
        ref_col = "ref_saps"
    return df, num, cats, src, targets, ref_col


def split_source(df: pd.DataFrame, src: np.ndarray, seed: int) -> dict:
    """Patient-grouped split of the source domain into train / val / cal / id (in-distribution test)."""
    rng = np.random.default_rng(1000 + seed)
    pids = np.array(sorted(df.loc[src, "patient_id"].unique()))
    rng.shuffle(pids)
    cuts = np.cumsum([int(round(FRAC[k] * len(pids))) for k in ("train", "val", "cal")])
    groups = dict(zip(("train", "val", "cal", "id"), np.split(pids, cuts)))
    out = {}
    pid = df["patient_id"].values
    for k, g in groups.items():
        out[k] = np.where(src & np.isin(pid, g))[0]
    return out
