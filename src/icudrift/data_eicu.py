"""eICU-CRD Demo (v2.0.1, ODbL) -> one row per ICU stay with first-24 h features.

Cohort: first ICU stay (unitvisitnumber == 1) of each hospital stay, age >= 16, known hospital
discharge status. Outcome: in-hospital death (hospitaldischargestatus == 'Expired').
Era: hospitaldischargeyear (2014 / 2015). Site: hospitalid.
APACHE IVa predicted hospital mortality is kept as an external reference score (not a feature).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

APS = ["intubated", "vent", "dialysis", "eyes", "motor", "verbal", "meds", "urine", "wbc", "temperature",
       "respiratoryrate", "sodium", "heartrate", "meanbp", "ph", "hematocrit", "creatinine", "albumin",
       "pao2", "pco2", "bun", "glucose", "bilirubin", "fio2"]
PRED = ["aids", "hepaticfailure", "lymphoma", "metastaticcancer", "leukemia", "immunosuppression",
        "cirrhosis", "diabetes", "electivesurgery", "readmit", "ventday1", "thrombolytics", "activetx"]
LABS = {"lactate": "lactate", "platelets x 1000": "platelets", "potassium": "potassium", "Hgb": "hgb",
        "chloride": "chloride", "bicarbonate": "bicarbonate", "total bilirubin": "tbili", "INR": "inr",
        "-lymphs": "lymphs", "magnesium": "magnesium"}
CATS = ["unittype", "unitadmitsource", "gender"]


def _read(raw: str, name: str) -> pd.DataFrame:
    for fn in (f"{name}.csv.gz", f"{name}.csv"):
        p = os.path.join(raw, fn)
        if os.path.exists(p):
            df = pd.read_csv(p, low_memory=False)
            df.columns = [c.lower() for c in df.columns]
            return df
    raise FileNotFoundError(os.path.join(raw, name))


def _age(v):
    if pd.isna(v) or str(v).strip() == "":
        return np.nan
    s = str(v).strip()
    if s.startswith(">"):
        return 90.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def build(raw: str) -> pd.DataFrame:
    pat = _read(raw, "patient")
    pat = pat[pat["unitvisitnumber"] == 1].copy()
    pat = pat[pat["hospitaldischargestatus"].isin(["Alive", "Expired"])]
    pat["age"] = pat["age"].map(_age)
    pat = pat[pat["age"] >= 16]
    df = pd.DataFrame({
        "stay_id": pat["patientunitstayid"].values,
        "patient_id": pat["uniquepid"].astype(str).values,
        "site": pat["hospitalid"].values,
        "era": pat["hospitaldischargeyear"].values,
        "y": (pat["hospitaldischargestatus"] == "Expired").astype(int).values,
        "age": pat["age"].values,
        "height": pd.to_numeric(pat["admissionheight"], errors="coerce").values,
        "weight": pd.to_numeric(pat["admissionweight"], errors="coerce").values,
        "gender": pat["gender"].fillna("Unknown").astype(str).values,
        "unittype": pat["unittype"].fillna("Unknown").astype(str).values,
        "unitadmitsource": pat["unitadmitsource"].fillna("Unknown").astype(str).values,
    }).set_index("stay_id")
    df.loc[(df.height < 100) | (df.height > 230), "height"] = np.nan
    df.loc[(df.weight < 25) | (df.weight > 350), "weight"] = np.nan

    aps = _read(raw, "apacheApsVar").drop_duplicates("patientunitstayid").set_index("patientunitstayid")
    aps = aps[[c for c in APS if c in aps.columns]].apply(pd.to_numeric, errors="coerce")
    aps = aps.where(aps >= 0)  # -1 encodes "not measured"
    df = df.join(aps.add_prefix("aps_"), how="left")

    pv = _read(raw, "apachePredVar").drop_duplicates("patientunitstayid").set_index("patientunitstayid")
    pv = pv[[c for c in PRED if c in pv.columns]].apply(pd.to_numeric, errors="coerce")
    pv = pv.where(pv >= 0)
    df = df.join(pv.add_prefix("pv_"), how="left")

    lab = _read(raw, "lab")
    lab = lab[(lab["labresultoffset"] >= -360) & (lab["labresultoffset"] <= 1440) & lab["labname"].isin(LABS)]
    lab = lab.assign(labresult=pd.to_numeric(lab["labresult"], errors="coerce")).dropna(subset=["labresult"])
    agg = lab.groupby(["patientunitstayid", "labname"])["labresult"].agg(["min", "max"]).unstack("labname")
    agg.columns = [f"lab_{LABS[n]}_{s}" for s, n in agg.columns]
    df = df.join(agg, how="left")

    apr = _read(raw, "apachePatientResult")
    apr = apr[apr["apacheversion"].astype(str) == "IVa"].drop_duplicates("patientunitstayid")
    ref = pd.to_numeric(apr.set_index("patientunitstayid")["predictedhospitalmortality"], errors="coerce")
    df["ref_apache"] = ref.where(ref >= 0)
    return df


def feature_columns(df: pd.DataFrame):
    meta = {"patient_id", "site", "era", "y", "ref_apache"}
    num = [c for c in df.columns if c not in meta and c not in CATS]
    cats = [c for c in CATS if c in df.columns]
    return num, cats
