"""Experiments X1-X5. Usage: python -m icudrift.exp <x1|x2|x3|x4|x5|all> --data DIR --out DIR [--datasets eicu,p12]

X1 shift evaluation (ID vs shifted) of LR / LightGBM / XGBoost (+ external reference score), 5 seeds.
X2 explanation stability (SHAP ranking agreement) across domains vs sampling and seed noise floors.
X3 label-budget adaptation on the shifted domain: recalibration maps vs retraining.
X4 deployment-stream simulation of monitoring/updating policies.
X5 GRU on hourly PhysioNet-2012 data (X1 protocol).
"""
from __future__ import annotations

import argparse
import json
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import models as M
from .data import load, split_source
from .drift import Monitor
from .explain import importance, shap_matrix, stability
from .metrics import all_metrics
from .recal import MAPS

SEEDS = [int(x) for x in os.environ.get("ICUDRIFT_SEEDS", "0,1,2,3,4").split(",")]
KINDS = ["lr", "lgbm", "xgb"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fit_model(kind, df, num, cats, tr, va, seed):
    X = df[num + cats]
    m = M.TabModel(kind, num, cats, seed).fit(X.iloc[tr], df["y"].values[tr], X.iloc[va], df["y"].values[va])
    if kind == "lr":
        m._mu = m.prep.transform(X.iloc[tr]).mean(axis=0)
    return m


# ------------------------------------------------------------------ X1 + X2
def _x12_task(name, data_dir, kind, seed, out=None):
    df, num, cats, src, targets, ref_col = load(name, data_dir)
    sp = split_source(df, src, seed)
    m = fit_model(kind, df, num, cats, sp["train"], sp["val"], seed)
    if out:
        import joblib
        os.makedirs(os.path.join(out, "models"), exist_ok=True)
        joblib.dump(m, os.path.join(out, "models", f"{name}_{kind}_seed{seed}.joblib"))
    X = df[num + cats]
    platt = MAPS["platt"]().fit(m.predict(X.iloc[sp["cal"]]), df["y"].values[sp["cal"]])
    sets = {"id": sp["id"], **{f"tgt:{k}": np.where(v)[0] for k, v in targets.items()}}
    preds, imps = [], []
    for s, idx in sets.items():
        p = m.predict(X.iloc[idx])
        preds.append(pd.DataFrame({"stay_id": df.index.values[idx], "set": s, "model": kind, "seed": seed,
                                   "y": df["y"].values[idx], "p_raw": p, "p_platt": platt(p)}))
    # explanation stability with matched sample sizes
    rng = np.random.default_rng(seed)
    hold = np.concatenate([sp["cal"], sp["id"]])
    phi_h = shap_matrix(m, X.iloc[hold])
    rows = []
    imp_full = {"src_holdout": importance(phi_h)}
    for k, v in targets.items():
        t_idx = np.where(v)[0]
        phi_t = shap_matrix(m, X.iloc[t_idx])
        imp_full[f"tgt:{k}"] = importance(phi_t)
        n_h = min(len(hold) // 2, len(t_idx))
        for r in range(20):
            perm = rng.permutation(len(hold))
            a, b = perm[:n_h], perm[n_h:2 * n_h]
            ia, ib = importance(phi_h.iloc[a]), importance(phi_h.iloc[b])
            it = importance(phi_t.iloc[rng.choice(len(t_idx), n_h, replace=False)])
            rows.append({"model": kind, "seed": seed, "target": k, "rep": r, "cmp": "src_vs_src",
                         **stability(ia, ib)})
            rows.append({"model": kind, "seed": seed, "target": k, "rep": r, "cmp": "src_vs_tgt",
                         **stability(ia, it)})
    for s, imp in imp_full.items():
        imps.append(pd.DataFrame({"model": kind, "seed": seed, "set": s, "feature": imp.index, "imp": imp.values}))
    # retrained-on-target model (patient-grouped split of the target domain) for model-level stability
    for k, v in targets.items():
        tsp = split_source(df, v, seed)
        mt = fit_model(kind, df, num, cats, np.concatenate([tsp["train"], tsp["cal"]]), tsp["val"], seed)
        ev = tsp["id"]
        i_src = importance(shap_matrix(m, X.iloc[ev]))
        i_tgt = importance(shap_matrix(mt, X.iloc[ev]))
        rows.append({"model": kind, "seed": seed, "target": k, "rep": -1, "cmp": "srcmodel_vs_tgtmodel",
                     **stability(i_src, i_tgt)})
        imps.append(pd.DataFrame({"model": kind, "seed": seed, "set": f"tgtmodel:{k}", "feature": i_tgt.index,
                                  "imp": i_tgt.values}))
        p_t = mt.predict(X.iloc[ev])
        preds.append(pd.DataFrame({"stay_id": df.index.values[ev], "set": f"tgtmodel_eval:{k}", "model": kind,
                                   "seed": seed, "y": df["y"].values[ev], "p_raw": p_t, "p_platt": np.nan}))
        p_s = m.predict(X.iloc[ev])
        preds.append(pd.DataFrame({"stay_id": df.index.values[ev], "set": f"srcmodel_eval:{k}", "model": kind,
                                   "seed": seed, "y": df["y"].values[ev], "p_raw": p_s, "p_platt": platt(p_s)}))
    shap_dump = None
    if kind == "lgbm" and seed == 0:
        t0 = np.where(list(targets.values())[0])[0]
        shap_dump = {"id": (phi_h, X.iloc[hold]), "tgt": (shap_matrix(m, X.iloc[t0]), X.iloc[t0])}
    return pd.concat(preds), pd.concat(imps), pd.DataFrame(rows), shap_dump, {
        "model": kind, "seed": seed, "n_train": len(sp["train"]), "n_val": len(sp["val"]), "n_cal": len(sp["cal"]),
        "n_id": len(sp["id"]), "best_iter": int(getattr(m.clf, "best_iteration_", 0) or getattr(m.clf, "best_iteration", 0) or 0)}


def run_x12(name, data_dir, out, n_jobs):
    df, num, cats, src, targets, ref_col = load(name, data_dir)
    res = Parallel(n_jobs=n_jobs)(delayed(_x12_task)(name, data_dir, k, s, out) for k in KINDS for s in SEEDS)
    pd.concat([r[0] for r in res]).to_csv(os.path.join(out, "x1_predictions.csv.gz"), index=False)
    pd.concat([r[1] for r in res]).to_csv(os.path.join(out, "x2_importance.csv.gz"), index=False)
    pd.concat([r[2] for r in res]).to_csv(os.path.join(out, "x2_stability.csv.gz"), index=False)
    pd.DataFrame([r[4] for r in res]).to_csv(os.path.join(out, "x1_fitinfo.csv"), index=False)
    for r in res:
        if r[3] is not None:
            for s, (phi, Xs) in r[3].items():
                phi.to_csv(os.path.join(out, f"x2_shap_lgbm_s0_{s}.csv.gz"))
                Xs.to_csv(os.path.join(out, f"x2_feat_lgbm_s0_{s}.csv.gz"))
    # external reference score: raw (APACHE IVa probability) or logistic-mapped (SAPS-I, fit on source train)
    rows = []
    for seed in SEEDS:
        sp = split_source(df, src, seed)
        r = df[ref_col].values.astype(float)
        if ref_col == "ref_saps":
            from sklearn.linear_model import LogisticRegression
            ok = np.isfinite(r[sp["train"]])
            lr = LogisticRegression().fit(r[sp["train"]][ok].reshape(-1, 1), df["y"].values[sp["train"]][ok])
            pr = np.where(np.isfinite(r), lr.predict_proba(np.nan_to_num(r).reshape(-1, 1))[:, 1], np.nan)
        else:
            pr = r
        sets = {"id": sp["id"], **{f"tgt:{k}": np.where(v)[0] for k, v in targets.items()}}
        for s, idx in sets.items():
            rows.append(pd.DataFrame({"stay_id": df.index.values[idx], "set": s, "model": "ref", "seed": seed,
                                      "y": df["y"].values[idx], "p_raw": pr[idx]}))
    pd.concat(rows).to_csv(os.path.join(out, "x1_reference_score.csv.gz"), index=False)
    # cohort description
    desc = {"n_total": int(len(df)), "n_source": int(src.sum()), "mort_source": float(df.y[src].mean()),
            **{f"n_tgt:{k}": int(v.sum()) for k, v in targets.items()},
            **{f"mort_tgt:{k}": float(df.y[v].mean()) for k, v in targets.items()},
            "n_features_num": len(num), "cats": cats, "sites": int(df["site"].nunique()),
            "eras": {str(k): int(v) for k, v in df["era"].value_counts().items()},
            "ref_available_frac": float(np.isfinite(df[ref_col].astype(float)).mean())}
    json.dump(desc, open(os.path.join(out, "cohort.json"), "w"), indent=1)
    df[["site", "era", "y"]].to_csv(os.path.join(out, "cohort_index.csv.gz"))


# ------------------------------------------------------------------ X3
BUDGETS = [25, 50, 100, 200, 400]


def _x3_task(name, data_dir, kind, seed, tgt):
    df, num, cats, src, targets, _ = load(name, data_dir)
    sp = split_source(df, src, seed)
    m = fit_model(kind, df, num, cats, sp["train"], sp["val"], seed)
    X, y = df[num + cats], df["y"].values
    rng = np.random.default_rng(seed)
    t_idx = rng.permutation(np.where(targets[tgt])[0])
    pool, ev = t_idx[: len(t_idx) // 2], t_idx[len(t_idx) // 2:]
    p_ev = m.predict(X.iloc[ev])
    src_platt = MAPS["platt"]().fit(m.predict(X.iloc[sp["cal"]]), y[sp["cal"]])
    rows = [{"model": kind, "seed": seed, "target": tgt, "n_lab": 0, "rep": 0, "method": "static",
             **all_metrics(y[ev], src_platt(p_ev))},
            {"model": kind, "seed": seed, "target": tgt, "n_lab": 0, "rep": 0, "method": "static_raw",
             **all_metrics(y[ev], p_ev)}]
    for n in [b for b in BUDGETS if b <= len(pool)]:
        for rep in range(5):
            lab = rng.choice(pool, n, replace=False)
            if y[lab].sum() < 2:
                continue
            p_lab = m.predict(X.iloc[lab])
            for meth in ("intercept", "platt", "isotonic"):
                f = MAPS[meth]().fit(p_lab, y[lab])
                rows.append({"model": kind, "seed": seed, "target": tgt, "n_lab": n, "rep": rep, "method": meth,
                             **all_metrics(y[ev], f(p_ev))})
            # retrain on source train + labelled target (early stopping on source val + 20% of labelled)
            nv = max(1, n // 5)
            mc = fit_model(kind, df, num, cats, np.concatenate([sp["train"], lab[nv:]]),
                           np.concatenate([sp["val"], lab[:nv]]), seed)
            rows.append({"model": kind, "seed": seed, "target": tgt, "n_lab": n, "rep": rep, "method": "retrain_pooled",
                         **all_metrics(y[ev], mc.predict(X.iloc[ev]))})
            if y[lab[nv:]].sum() >= 2 and y[lab[:nv]].sum() >= 1:
                mt = fit_model(kind, df, num, cats, lab[nv:], lab[:nv], seed)
                rows.append({"model": kind, "seed": seed, "target": tgt, "n_lab": n, "rep": rep,
                             "method": "retrain_target_only", **all_metrics(y[ev], mt.predict(X.iloc[ev]))})
    return pd.DataFrame(rows)


def run_x3(name, data_dir, out, n_jobs):
    _, _, _, _, targets, _ = load(name, data_dir)
    tg = list(targets)[:1]
    res = Parallel(n_jobs=n_jobs)(delayed(_x3_task)(name, data_dir, k, s, t)
                                  for k in ("lr", "lgbm") for s in SEEDS for t in tg)
    pd.concat(res).to_csv(os.path.join(out, "x3_label_budget.csv"), index=False)


# ------------------------------------------------------------------ X4
STREAM = {"eicu": {"batch": 100, "window": 3, "period": 3, "cooldown": 3},
          "p12": {"batch": 200, "window": 3, "period": 3, "cooldown": 3}}
POLICIES = ["static", "recal_always", "retrain_periodic", "trig_recal_in", "trig_recal_exp", "trig_recal_any",
            "trig_retrain_any"]


def build_stream(name, df, sp, targets, order):
    """Returns list of index arrays (batches) and the index of the first shifted batch."""
    rng = np.random.default_rng(500 + order)
    B = STREAM[name]["batch"]
    idp = rng.permutation(sp["id"])
    tg = rng.permutation(np.where(list(targets.values())[0])[0])
    if name == "eicu":  # genuine temporal change point: held-out 2014 stays, then all 2015 stays
        pre = [idp[i:i + B] for i in range(0, len(idp) - B + 1, B)]
        post = [tg[i:i + B] for i in range(0, len(tg) - B // 2 + 1, B)]
        return pre + post, len(pre), [0.0] * len(pre) + [1.0] * len(post)
    # p12: 3 pure-source batches, 12 batches with linearly increasing target share, 3 pure-target batches
    fr = [0.0] * 3 + [k / 12 for k in range(1, 13)] + [1.0] * 3
    batches, si, ti = [], 0, 0
    for f in fr:
        nt = int(round(f * B))
        if si + B - nt > len(idp) or ti + nt > len(tg):
            break  # pool exhausted (only on very small cohorts)
        b = np.concatenate([idp[si:si + B - nt], tg[ti:ti + nt]])
        si += B - nt; ti += nt
        batches.append(b)
    return batches, 3, fr[: len(batches)]


def _x4_task(name, data_dir, kind, seed, order):
    df, num, cats, src, targets, _ = load(name, data_dir)
    sp = split_source(df, src, seed)
    X, y = df[num + cats], df["y"].values
    cfg = STREAM[name]
    batches, change, frac = build_stream(name, df, sp, targets, order)
    m0 = fit_model(kind, df, num, cats, sp["train"], sp["val"], seed)
    mon0 = Monitor(m0, X.iloc[sp["cal"]], num, cfg["batch"], null=X.iloc[sp["val"]], seed=seed)
    imp0 = importance(shap_matrix(m0, X.iloc[sp["cal"]]))
    logs, summ = [], []
    for pol in POLICIES:
        model, mon, cmap = m0, mon0, MAPS["none"]()
        labelled, n_upd, last_upd, imps = [], 0, -99, [imp0]
        for t, b in enumerate(batches):
            Xb = X.iloc[b]
            d = mon(Xb)
            p_raw = model.predict(Xb)
            p = cmap(p_raw)
            logs.append({"model": kind, "seed": seed, "order": order, "policy": pol, "t": t, "frac_shift": frac[t],
                         "n": len(b), "d_in": d["d_in"], "d_exp": d["d_exp"], "alarm_in": bool(d["alarm_in"]),
                         "alarm_exp": bool(d["alarm_exp"]), "thr_in": d["thr_in"], "thr_exp": d["thr_exp"],
                         "updated_before": n_upd, **{f"b_{k}": v for k, v in all_metrics(y[b], p).items()}})
            summ.append(pd.DataFrame({"model": kind, "seed": seed, "order": order, "policy": pol, "t": t,
                                      "stay_id": df.index.values[b], "y": y[b], "p": p}))
            labelled.append(b)  # labels of batch t arrive before batch t+1 (one-batch delay)
            win = np.concatenate(labelled[-cfg["window"]:])
            alarm_any = d["alarm_in"] or d["alarm_exp"]
            do_recal = (pol == "recal_always" or (pol == "trig_recal_in" and d["alarm_in"])
                        or (pol == "trig_recal_exp" and d["alarm_exp"]) or (pol == "trig_recal_any" and alarm_any))
            do_retrain = ((pol == "retrain_periodic" and (t + 1) % cfg["period"] == 0)
                          or (pol == "trig_retrain_any" and alarm_any and t - last_upd >= cfg["cooldown"]))
            if do_recal and y[win].sum() >= 2:
                cmap = MAPS["platt"]().fit(model.predict(X.iloc[win]), y[win])
                n_upd += 1
            if do_retrain and y[win].sum() >= 2:
                rec = np.concatenate(labelled[-2 * cfg["window"]:])
                nv = len(rec) // 5
                rec = np.random.default_rng(seed * 100 + t).permutation(rec)
                model = fit_model(kind, df, num, cats, np.concatenate([sp["train"], rec[nv:]]),
                                  np.concatenate([sp["val"], rec[:nv]]), seed)
                cmap, n_upd, last_upd = MAPS["none"](), n_upd + 1, t
                mon = Monitor(model, X.iloc[win], num, cfg["batch"], seed=seed)
                imps.append(importance(shap_matrix(model, X.iloc[sp["cal"]])))
        st = [stability(imps[i], imps[i + 1]) for i in range(len(imps) - 1)]
        stf = stability(imp0, imps[-1])
        logs.append({"model": kind, "seed": seed, "order": order, "policy": pol, "t": -1, "n_updates": n_upd,
                     "n_model_changes": len(imps) - 1,
                     "succ_tau_mean": float(np.mean([s["kendall_tau"] for s in st])) if st else 1.0,
                     "succ_top10_mean": float(np.mean([s["top10_jaccard"] for s in st])) if st else 1.0,
                     "final_vs_initial_tau": stf["kendall_tau"], "final_vs_initial_top10": stf["top10_jaccard"]})
    return pd.DataFrame(logs), pd.concat(summ).assign(change=change)


def run_x4(name, data_dir, out, n_jobs, orders=4):
    res = Parallel(n_jobs=n_jobs)(delayed(_x4_task)(name, data_dir, k, s, o)
                                  for k in ("lr", "lgbm") for s in SEEDS for o in range(orders))
    pd.concat([r[0] for r in res]).to_csv(os.path.join(out, "x4_stream_log.csv.gz"), index=False)
    pd.concat([r[1] for r in res]).to_csv(os.path.join(out, "x4_stream_predictions.csv.gz"), index=False)


# ------------------------------------------------------------------ X5
def _x5_task(data_dir, seed):
    from .gru import GRUModel
    df, num, cats, src, targets, _ = load("p12", data_dir)
    z = np.load(os.path.join(data_dir, "p12_hourly.npz"))
    pos = pd.Series(np.arange(len(z["ids"])), index=z["ids"])
    H = z["X"][pos.reindex(df.index).values]
    S = df[["age", "gender", "height"]].astype(float).values
    S = np.c_[S, np.isnan(S)].astype(np.float32)
    y = df["y"].values
    sp = split_source(df, src, seed)
    g = GRUModel(seed).fit(H[sp["train"]], S[sp["train"]], y[sp["train"]], H[sp["val"]], S[sp["val"]], y[sp["val"]])
    platt = MAPS["platt"]().fit(g.predict(H[sp["cal"]], S[sp["cal"]]), y[sp["cal"]])
    rows = []
    for s, idx in {"id": sp["id"], **{f"tgt:{k}": np.where(v)[0] for k, v in targets.items()}}.items():
        p = g.predict(H[idx], S[idx])
        rows.append(pd.DataFrame({"stay_id": df.index.values[idx], "set": s, "model": "gru", "seed": seed,
                                  "y": y[idx], "p_raw": p, "p_platt": platt(p)}))
    return pd.concat(rows), {"seed": seed, "epochs": g.epochs_run}


def run_x5(data_dir, out, n_jobs):
    res = Parallel(n_jobs=min(n_jobs, 5))(delayed(_x5_task)(data_dir, s) for s in SEEDS)
    pd.concat([r[0] for r in res]).to_csv(os.path.join(out, "x5_gru_predictions.csv.gz"), index=False)
    pd.DataFrame([r[1] for r in res]).to_csv(os.path.join(out, "x5_gru_fitinfo.csv"), index=False)


# ------------------------------------------------------------------ data samples for the paper's data figure
def run_samples(name, data_dir, out):
    """Small descriptive extracts of the real data: per-era / per-unit feature histograms and a few hourly traces."""
    df, num, cats, src, targets, _ = load(name, data_dir)
    grp = np.where(src, "source", np.where(list(targets.values())[0], "target", "other"))
    feats = (["age", "aps_heartrate", "aps_meanbp", "aps_creatinine", "aps_bun", "aps_wbc", "aps_verbal", "lab_lactate_max"]
             if name == "eicu" else ["age", "GCS_min", "BUN_last", "HR_mean", "Urine_sum", "Lactate_max", "Creatinine_max", "MAP_mean"])
    rows = []
    for f in [c for c in feats if c in df.columns]:
        x = pd.to_numeric(df[f], errors="coerce")
        lo, hi = np.nanpercentile(x, 1), np.nanpercentile(x, 99)
        edges = np.linspace(lo, hi, 26)
        for g in ("source", "target"):
            for yv in (0, 1):
                v = x[(grp == g) & (df["y"].values == yv)].dropna()
                h, _ = np.histogram(v.clip(lo, hi), edges)
                rows.append({"feature": f, "group": g, "y": yv, "n": len(v), "missing_frac":
                             float(x[(grp == g) & (df["y"].values == yv)].isna().mean()),
                             "edges": ";".join(f"{e:.4g}" for e in edges), "counts": ";".join(map(str, h))})
    pd.DataFrame(rows).to_csv(os.path.join(out, "samples_hist.csv"), index=False)
    site = df.groupby(["site", "era"]).agg(n=("y", "size"), mort=("y", "mean")).reset_index()
    site.to_csv(os.path.join(out, "samples_site_era.csv"), index=False)
    if name == "p12":
        z = np.load(os.path.join(data_dir, "p12_hourly.npz"))
        names = list(z["names"])
        pos = pd.Series(np.arange(len(z["ids"])), index=z["ids"])
        rng = np.random.default_rng(7)
        tr = []
        for unit in ("MICU", "SICU", "CCU", "CSRU"):
            for yv in (0, 1):
                ids = df.index[(df["site"] == unit) & (df["y"] == yv)]
                rid = int(rng.choice(ids))
                H = z["X"][pos[rid]]
                for v in ("HR", "MAP", "NIMAP", "GCS", "Temp", "RespRate"):
                    for t in range(H.shape[0]):
                        val = H[t, names.index(v)]
                        if np.isfinite(val):
                            tr.append({"unit": unit, "y": yv, "case": f"{unit}-{yv}", "var": v, "hour": t, "value": float(val)})
        pd.DataFrame(tr).to_csv(os.path.join(out, "samples_traces.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", default="eicu,p12")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    M.N_JOBS = 1
    for name in a.datasets.split(","):
        out = os.path.join(a.out, name)
        os.makedirs(out, exist_ok=True)
        load(name, a.data)  # build + cache once before parallel workers read it
        t0 = time.time()
        if a.what in ("samples", "all"):
            log(name, "samples"); run_samples(name, a.data, out)
        if a.what in ("x12", "all"):
            log(name, "x12"); run_x12(name, a.data, out, a.jobs)
        if a.what in ("x3", "all"):
            log(name, "x3"); run_x3(name, a.data, out, a.jobs)
        if a.what in ("x4", "all"):
            log(name, "x4"); run_x4(name, a.data, out, a.jobs)
        if a.what in ("x5", "all") and name == "p12":
            log(name, "x5"); run_x5(a.data, out, a.jobs)
        log(name, "done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
