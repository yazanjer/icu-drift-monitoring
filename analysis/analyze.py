"""Statistics for the paper from the run outputs. Usage: python analysis/analyze.py <results_root> <out_dir>
results_root/<dataset>/{x1_*,x2_*,x3_*,x4_*,x5_*}. Writes CSV tables + summary.json (every number in the paper)."""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from icudrift.metrics import all_metrics, ece  # noqa: E402

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
S = {}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def msd(x):
    x = np.asarray(x, float)
    return f"{np.nanmean(x):.3f} ± {np.nanstd(x, ddof=1):.3f}"


for ds in ("eicu", "p12"):
    d = os.path.join(ROOT, ds)
    if not os.path.isdir(d):
        continue
    S[ds] = {"cohort": json.load(open(os.path.join(d, "cohort.json")))}
    # ---------------- X1 (+X5): per seed metrics
    pr = pd.read_csv(os.path.join(d, "x1_predictions.csv.gz"))
    ref = pd.read_csv(os.path.join(d, "x1_reference_score.csv.gz"))
    parts = [pr, ref.assign(p_platt=np.nan)]
    if os.path.exists(os.path.join(d, "x5_gru_predictions.csv.gz")):
        parts.append(pd.read_csv(os.path.join(d, "x5_gru_predictions.csv.gz")))
    pr = pd.concat(parts)
    rows = []
    for (m, s, st), g in pr.groupby(["model", "seed", "set"]):
        for col in ("p_raw", "p_platt"):
            gg = g.dropna(subset=[col])
            if len(gg) < 20:
                continue
            rows.append({"model": m, "seed": s, "set": st, "cal": col, **all_metrics(gg["y"], gg[col])})
    x1 = pd.DataFrame(rows)
    x1.to_csv(os.path.join(OUT, f"{ds}_x1_per_seed.csv"), index=False)
    agg = x1.groupby(["model", "set", "cal"]).agg(["mean", "std"]).drop(columns=["seed"], level=0)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(os.path.join(OUT, f"{ds}_x1_summary.csv"), index=False)
    S[ds]["x1"] = {f"{r.model}|{r.set}|{r.cal}": {k: round(float(getattr(r, k)), 4) for k in
                   ("auroc_mean", "auroc_std", "auprc_mean", "auprc_std", "brier_mean", "brier_std", "ece_mean", "ece_std",
                    "cal_slope_mean", "cal_slope_std", "cal_intercept_mean", "cal_intercept_std", "prev_mean", "mean_p_mean")
                   if hasattr(r, k)} for r in agg.reset_index().itertuples()}
    # ID -> target change: bootstrap CI of delta (independent resampling), pooled over seeds
    tgt0 = [s for s in pr["set"].unique() if s.startswith("tgt:")][0]
    rng = np.random.default_rng(0)
    drows = []
    for m in pr["model"].unique():
        for col in ("p_raw", "p_platt"):
            dd = {"auroc": [], "ece": [], "brier": []}
            for s in pr["seed"].unique():
                a = pr[(pr.model == m) & (pr.seed == s) & (pr.set == "id")].dropna(subset=[col])
                b = pr[(pr.model == m) & (pr.seed == s) & (pr.set == tgt0)].dropna(subset=[col])
                if len(a) < 20 or len(b) < 20:
                    continue
                for _ in range(200):
                    ia, ib = rng.integers(0, len(a), len(a)), rng.integers(0, len(b), len(b))
                    ya, pa, yb, pb = a.y.values[ia], a[col].values[ia], b.y.values[ib], b[col].values[ib]
                    if ya.sum() == 0 or yb.sum() == 0:
                        continue
                    dd["auroc"].append(roc_auc_score(yb, pb) - roc_auc_score(ya, pa))
                    dd["ece"].append(ece(yb, pb) - ece(ya, pa))
                    dd["brier"].append(np.mean((pb - yb) ** 2) - np.mean((pa - ya) ** 2))
            if dd["auroc"]:
                drows.append({"model": m, "cal": col, "target": tgt0, **{f"d_{k}_mean": float(np.mean(v)) for k, v in dd.items()},
                              **{f"d_{k}_lo": float(np.percentile(v, 2.5)) for k, v in dd.items()},
                              **{f"d_{k}_hi": float(np.percentile(v, 97.5)) for k, v in dd.items()}})
    pd.DataFrame(drows).to_csv(os.path.join(OUT, f"{ds}_x1_shift_delta.csv"), index=False)
    S[ds]["x1_delta"] = drows
    # model comparison on target (paired by stay, per seed AUROC/Brier), Wilcoxon over seeds is underpowered:
    # paired bootstrap on seed-averaged predictions instead
    cmp_rows = []
    avg = pr[pr.set == tgt0].groupby(["model", "stay_id"]).agg(y=("y", "first"), p=("p_raw", "mean")).reset_index()
    piv = avg.pivot(index="stay_id", columns="model", values="p").dropna()
    yv = avg.groupby("stay_id")["y"].first().reindex(piv.index).values
    base = "lgbm"
    others = [c for c in piv.columns if c != base]
    ps = []
    for o in others:
        diffs = []
        for _ in range(1000):
            i = rng.integers(0, len(yv), len(yv))
            if 0 < yv[i].sum() < len(i):
                diffs.append(roc_auc_score(yv[i], piv[base].values[i]) - roc_auc_score(yv[i], piv[o].values[i]))
        diffs = np.array(diffs)
        p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
        cmp_rows.append({"a": base, "b": o, "d_auroc": float(roc_auc_score(yv, piv[base]) - roc_auc_score(yv, piv[o])),
                         "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5)), "p": max(p, 1 / len(diffs))})
        ps.append(cmp_rows[-1]["p"])
    for r, a in zip(cmp_rows, holm(ps)):
        r["p_holm"] = float(a)
    pd.DataFrame(cmp_rows).to_csv(os.path.join(OUT, f"{ds}_x1_model_compare_target.csv"), index=False)
    S[ds]["x1_model_compare"] = cmp_rows

    # ---------------- X2 stability
    st = pd.read_csv(os.path.join(d, "x2_stability.csv.gz"))
    st0 = st[st.target == st.target.unique()[0]] if ds == "eicu" else st[st.target == "CCU+CSRU"]
    sumst = st.groupby(["target", "model", "cmp"])[["kendall_tau", "top10_jaccard", "rbo", "attr_tv"]].agg(["mean", "std"])
    sumst.columns = [f"{a}_{b}" for a, b in sumst.columns]
    sumst.reset_index().to_csv(os.path.join(OUT, f"{ds}_x2_stability_summary.csv"), index=False)
    trows, ps = [], []
    for (tg, m), g in st.groupby(["target", "model"]):
        a = g[g.cmp == "src_vs_src"].sort_values(["seed", "rep"])
        b = g[g.cmp == "src_vs_tgt"].sort_values(["seed", "rep"])
        for met in ("kendall_tau", "attr_tv"):
            # seed-level means (n = 5 seeds) for an honest unit of replication, plus rep-level effect size
            am, bm = a.groupby("seed")[met].mean(), b.groupby("seed")[met].mean()
            w = wilcoxon(am.values, bm.values) if len(am) >= 5 else None
            tt = ttest_rel(am.values, bm.values) if len(am) >= 3 else None
            frac = float((b[met].values < a[met].values).mean()) if met == "kendall_tau" else float((b[met].values > a[met].values).mean())
            trows.append({"target": tg, "model": m, "metric": met, "src_vs_src": float(a[met].mean()),
                          "src_vs_tgt": float(b[met].mean()), "frac_reps_worse": frac,
                          "p_wilcoxon_seeds": float(w.pvalue) if w is not None else np.nan,
                          "p_ttest_seeds": float(tt.pvalue) if tt is not None else np.nan})
            ps.append(trows[-1]["p_ttest_seeds"])
    adj = holm(np.nan_to_num(ps, nan=1.0))
    for r, a in zip(trows, adj):
        r["p_holm"] = float(a)
    pd.DataFrame(trows).to_csv(os.path.join(OUT, f"{ds}_x2_tests.csv"), index=False)
    S[ds]["x2"] = {f"{r['target']}|{r['model']}|{r['cmp']}": {k: round(float(r[k]), 4) for k in r if k not in ("target", "model", "cmp")}
                   for r in sumst.reset_index().to_dict("records")}
    S[ds]["x2_tests"] = trows
    # cross-seed agreement on the target domain (noise floor of model refitting)
    imp = pd.read_csv(os.path.join(d, "x2_importance.csv.gz"))
    from icudrift.explain import stability
    cs = []
    for m in imp.model.unique():
        for setname in imp.set.unique():
            ss = sorted(imp[(imp.model == m) & (imp.set == setname)].seed.unique())
            vec = {s: imp[(imp.model == m) & (imp.set == setname) & (imp.seed == s)].set_index("feature")["imp"] for s in ss}
            for i in range(len(ss)):
                for j in range(i + 1, len(ss)):
                    cs.append({"model": m, "set": setname, **stability(vec[ss[i]], vec[ss[j]])})
    cs = pd.DataFrame(cs).groupby(["model", "set"]).mean().reset_index()
    cs.to_csv(os.path.join(OUT, f"{ds}_x2_cross_seed.csv"), index=False)
    S[ds]["x2_cross_seed"] = cs.round(4).to_dict("records")
    # top features (seed-averaged, normalised)
    top = imp.groupby(["model", "set", "feature"])["imp"].mean().reset_index()
    top.to_csv(os.path.join(OUT, f"{ds}_x2_importance_mean.csv"), index=False)

    # ---------------- X3
    x3 = pd.read_csv(os.path.join(d, "x3_label_budget.csv"))
    # degenerate maps (near-constant output on tiny label sets) make the intercept fit diverge: mask |a| > 10
    S[ds]["x3_masked_intercepts"] = int((x3["cal_intercept"].abs() > 10).sum())
    x3.loc[x3["cal_intercept"].abs() > 10, "cal_intercept"] = np.nan
    s3 = x3.groupby(["model", "method", "n_lab"])[["auroc", "brier", "ece", "cal_slope", "cal_intercept", "logloss"]].agg(["mean", "std", "count"])
    s3.columns = [f"{a}_{b}" for a, b in s3.columns]
    s3.reset_index().to_csv(os.path.join(OUT, f"{ds}_x3_summary.csv"), index=False)
    S[ds]["x3"] = {f"{r['model']}|{r['method']}|{int(r['n_lab'])}": {k: round(float(v), 4) for k, v in r.items()
                   if k.endswith(("_mean", "_std"))} for r in s3.reset_index().to_dict("records")}

    # ---------------- X4
    lg = pd.read_csv(os.path.join(d, "x4_stream_log.csv.gz"))
    pp = pd.read_csv(os.path.join(d, "x4_stream_predictions.csv.gz"))
    change = int(pp["change"].iloc[0])
    post = pp[pp.t >= change]
    rows = []
    for (m, s, o, pol), g in post.groupby(["model", "seed", "order", "policy"]):
        rows.append({"model": m, "seed": s, "order": o, "policy": pol, **all_metrics(g.y, g.p)})
    rep = pd.DataFrame(rows)
    if rep.empty:
        print(ds, "x4: no post-change batches"); continue
    fin = lg[lg.t == -1][["model", "seed", "order", "policy", "n_updates", "n_model_changes", "succ_tau_mean",
                          "final_vs_initial_tau", "final_vs_initial_top10"]]
    rep = rep.merge(fin, on=["model", "seed", "order", "policy"])
    bl = lg[lg.t >= 0]
    al = bl.assign(pre=bl.t < change, any=bl.alarm_in | bl.alarm_exp).groupby(["model", "seed", "order", "policy", "pre"])[
        ["alarm_in", "alarm_exp", "any"]].mean().reset_index()
    rep.to_csv(os.path.join(OUT, f"{ds}_x4_replicates.csv"), index=False)
    al.to_csv(os.path.join(OUT, f"{ds}_x4_alarm_rates.csv"), index=False)
    s4 = rep.groupby(["model", "policy"])[["auroc", "brier", "ece", "logloss", "cal_slope", "cal_intercept", "n_updates",
                                           "succ_tau_mean", "final_vs_initial_tau", "final_vs_initial_top10"]].agg(["mean", "std"])
    s4.columns = [f"{a}_{b}" for a, b in s4.columns]
    s4 = s4.reset_index()
    tests = []
    for m in rep.model.unique():
        ps, rr = [], []
        a = rep[(rep.model == m) & (rep.policy == "static")].sort_values(["seed", "order"])
        for pol in rep.policy.unique():
            if pol == "static":
                continue
            b = rep[(rep.model == m) & (rep.policy == pol)].sort_values(["seed", "order"])
            for met in ("brier", "ece"):
                dlt = b[met].values - a[met].values
                p = wilcoxon(dlt).pvalue if np.any(dlt != 0) else 1.0
                rr.append({"model": m, "policy": pol, "metric": met, "delta_mean": float(dlt.mean()),
                           "delta_sd": float(dlt.std(ddof=1)), "frac_better": float((dlt < 0).mean()), "p": float(p)})
                ps.append(p)
        for r, adj in zip(rr, holm(ps)):
            r["p_holm"] = float(adj)
        tests += rr
    pd.DataFrame(tests).to_csv(os.path.join(OUT, f"{ds}_x4_tests_vs_static.csv"), index=False)
    s4.to_csv(os.path.join(OUT, f"{ds}_x4_summary.csv"), index=False)
    alr = al[al.policy == "static"].groupby(["model", "pre"])[["alarm_in", "alarm_exp", "any"]].mean().reset_index()
    # detection delay (batches after change until first alarm), static policy (monitor of the initial model)
    dl = []
    for (m, s, o), g in bl[bl.policy == "static"].groupby(["model", "seed", "order"]):
        for sig in ("alarm_in", "alarm_exp"):
            ts = g[(g.t >= change) & g[sig]].t
            dl.append({"model": m, "signal": sig, "delay": float(ts.min() - change) if len(ts) else np.nan})
    dl = pd.DataFrame(dl).groupby(["model", "signal"])["delay"].agg(["mean", "std", lambda x: float(x.isna().mean())]).reset_index()
    dl.columns = ["model", "signal", "delay_mean", "delay_std", "frac_never"]
    dl.to_csv(os.path.join(OUT, f"{ds}_x4_detection_delay.csv"), index=False)
    S[ds]["x4"] = {f"{r['model']}|{r['policy']}": {k: round(float(v), 4) for k, v in r.items() if k not in ("model", "policy")}
                   for r in s4.to_dict("records")}
    S[ds]["x4_tests"] = tests
    S[ds]["x4_alarm_rates_static"] = alr.round(4).to_dict("records")
    S[ds]["x4_detection_delay"] = dl.round(3).to_dict("records")
    S[ds]["x4_change_batch"] = change
    S[ds]["x4_n_batches"] = int(pp.t.max() + 1)

json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
print("analysis written to", OUT)
