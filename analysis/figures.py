"""Paper figures from the run outputs and analysis tables.
Usage: python analysis/figures.py <results_root> <analysis_dir> <fig_dir>"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT, AN, FIG = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Times", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "axes.linewidth": 0.6, "lines.linewidth": 1.1})
C = {"blue": "#3b6a8f", "orange": "#c0793a", "green": "#5b8c5a", "red": "#a8464a", "grey": "#7f7f7f",
     "purple": "#7a628f", "sand": "#b8a76a", "teal": "#4c8c8c"}
MOD = {"lr": ("LR", C["blue"]), "lgbm": ("LightGBM", C["orange"]), "xgb": ("XGBoost", C["green"]),
       "gru": ("GRU", C["purple"]), "ref": ("Reference score", C["grey"])}
DSN = {"eicu": "eICU-CRD demo (2014 \u2192 2015)", "p12": "PhysioNet 2012 (MICU+SICU \u2192 CCU+CSRU)"}
TGT = {"eicu": "tgt:2015", "p12": "tgt:CCU+CSRU"}
W1, W2 = 3.45, 7.0
S = json.load(open(os.path.join(AN, "summary.json")))
DS = [d for d in ("eicu", "p12") if d in S]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1 architecture
def fig_arch():
    fig, ax = plt.subplots(figsize=(W2, 3.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    def box(x, y, w, h, t, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#333333", lw=0.6))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.2, linespacing=1.15)

    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=0.6, color="#333333"))
    L = "#e7eef4"; O = "#f4ebe1"; G = "#e8f0e6"; R = "#f3e4e4"; P = "#ece7f1"
    box(1, 31, 15, 12, "Open ICU data\neICU-CRD demo\n(2014/2015, 20 hosp.)\nPhysioNet 2012\n(4 ICU types)", L)
    box(1, 14, 15, 12, "Shift definition\nsource era / units\nvs target era / units\npatient-disjoint", L)
    box(21, 31, 16, 12, "Pre-processing\nfirst-24 h / 48 h\nsummaries; hourly\ntensor + masks\n(fit on train only)", O)
    box(21, 14, 16, 12, "Source split\ntrain / val / cal / ID\n(grouped by patient,\n5 seeds)", O)
    box(42, 31, 17, 12, "Risk models\nLR, LightGBM,\nXGBoost, GRU\n(early stopping)", G)
    box(42, 14, 17, 12, "Explainer\nTreeSHAP / linear SHAP\nglobal mean|\u03c6| profile", G)
    box(64, 31, 17, 12, "Evaluation\nAUROC, AUPRC, Brier,\nECE, slope, intercept\n(ID vs shifted)", P)
    box(64, 14, 17, 12, "Explanation stability\nKendall \u03c4, top-10\nJaccard, RBO, TV\nvs noise floors", P)
    box(84, 22.5, 15, 20.5, "Drift-aware\ndeployment loop\n\nD_in (PSI)\nD_exp (SHAP TV)\nalarm \u2192 Platt\nrecalibration or\nretraining", R)
    box(21, 1, 60, 9, "Label-budget adaptation on the shifted domain:\nintercept / Platt / isotonic recalibration vs pooled or target-only retraining", R)
    for (a, b, c, d) in [(16, 37, 21, 37), (16, 20, 21, 20), (37, 37, 42, 37), (37, 20, 42, 20), (50.5, 31, 50.5, 26),
                         (59, 37, 64, 37), (59, 20, 64, 20), (81, 37, 84, 37), (81, 20, 84, 27), (61.5, 14, 61.5, 10)]:
        arr(a, b, c, d)
    ax.text(91.5, 18.5, "batch t: predict \u2192\nmonitor \u2192 labels\narrive \u2192 update", ha="center", va="top", fontsize=6)
    save(fig, "fig1_architecture")


# ---------------------------------------------------------------- Fig 2 data samples
def fig_data():
    have_tr = os.path.exists(os.path.join(ROOT, "p12", "samples_traces.csv"))
    fig, axs = plt.subplots(2, 4, figsize=(W2, 4.1))
    pretty = {"aps_heartrate": "APACHE heart rate (bpm)", "aps_meanbp": "APACHE mean BP (mmHg)", "aps_bun": "APACHE BUN (mg/dL)",
              "lab_lactate_max": "Max lactate (mmol/L)", "aps_verbal": "GCS verbal", "age": "Age (years)",
              "GCS_min": "Min GCS", "BUN_last": "Last BUN (mg/dL)", "HR_mean": "Mean HR (bpm)", "Urine_sum": "Urine 48 h (mL)"}
    if "eicu" in DS:
        h = pd.read_csv(os.path.join(ROOT, "eicu", "samples_hist.csv"))
        feats = [f for f in ("aps_heartrate", "aps_meanbp", "aps_bun", "lab_lactate_max") if f in h.feature.values][:4]
        for ax, f in zip(axs[0], feats):
            for g, ls in (("source", "-"), ("target", "--")):
                for yv, col in ((0, C["blue"]), (1, C["red"])):
                    r = h[(h.feature == f) & (h.group == g) & (h.y == yv)].iloc[0]
                    e = np.array(r.edges.split(";"), float); c = np.array(r.counts.split(";"), float)
                    c = c / max(c.sum(), 1)
                    ax.step(e[:-1], c, where="post", ls=ls, color=col, lw=0.9,
                            label=f"{'2014' if g == 'source' else '2015'}, {'died' if yv else 'survived'}")
            ax.set_title(pretty.get(f, f)); ax.set_yticks([])
        h_, l_ = axs[0][0].get_legend_handles_labels()
        fig.legend(h_, l_, frameon=False, fontsize=6.5, ncol=4, loc="center", bbox_to_anchor=(0.5, 0.565))
        axs[0][0].set_ylabel("density")
    if have_tr:
        tr = pd.read_csv(os.path.join(ROOT, "p12", "samples_traces.csv"))
        for ax, var in zip(axs[1][:3], ("HR", "MAP", "GCS")):
            for (unit, yv), g in tr[tr["var"] == var].groupby(["unit", "y"]):
                col = {"MICU": C["blue"], "SICU": C["teal"], "CCU": C["orange"], "CSRU": C["sand"]}[unit]
                ax.plot(g.hour, g.value, ls="-" if yv == 0 else "--", color=col, marker=".", ms=2, lw=0.7,
                        label=f"{unit}, {'died' if yv else 'surv.'}")
            ax.set_title(f"P2012: hourly {var}"); ax.set_xlabel("hours since ICU admission")
        h_, l_ = axs[1][0].get_legend_handles_labels()
        fig.legend(h_, l_, frameon=False, fontsize=6.5, ncol=4, loc="center", bbox_to_anchor=(0.5, 0.025))
        se = pd.read_csv(os.path.join(ROOT, "p12", "samples_site_era.csv")).groupby("site").apply(
            lambda d: pd.Series({"n": d.n.sum(), "mort": np.average(d.mort, weights=d.n)}), include_groups=False)
        ax = axs[1][3]
        order = ["MICU", "SICU", "CCU", "CSRU"]
        se = se.reindex(order)
        ax.bar(range(4), se["mort"] * 100, color=[C["blue"], C["teal"], C["orange"], C["sand"]])
        for i, (n, m) in enumerate(zip(se.n, se.mort)):
            ax.text(i, m * 100 + 0.4, f"n={int(n)}", ha="center", fontsize=6)
        ax.set_xticks(range(4)); ax.set_xticklabels(order); ax.set_ylabel("in-hospital mortality (%)")
        ax.set_title("P2012: mortality by unit")
    for a in axs[0]:
        a.set_title("eICU: " + a.get_title(), fontsize=7.5)
    fig.subplots_adjust(hspace=0.75, wspace=0.42, bottom=0.17, top=0.95, left=0.06, right=0.99)
    save(fig, "fig2_data_samples")


# ---------------------------------------------------------------- Fig 3 shift performance
def fig_shift():
    fig, axs = plt.subplots(1, 4, figsize=(W2, 2.1))
    for j, ds in enumerate(DS):
        x1 = pd.read_csv(os.path.join(AN, f"{ds}_x1_summary.csv"))
        x1 = x1[x1.cal == "p_raw"]
        models = [m for m in ("ref", "lr", "lgbm", "xgb", "gru") if m in x1.model.values]
        for k, met in enumerate(("auroc", "ece")):
            ax = axs[2 * j + k]
            for i, m in enumerate(models):
                for s, (st, hatch) in enumerate((("id", None), (TGT[ds], "////"))):
                    r = x1[(x1.model == m) & (x1.set == st)]
                    if r.empty:
                        continue
                    ax.bar(i + (s - 0.5) * 0.38, r[f"{met}_mean"].iloc[0], 0.36, yerr=r[f"{met}_std"].iloc[0],
                           color=MOD[m][1], hatch=hatch, edgecolor="white" if hatch else MOD[m][1], lw=0, error_kw={"lw": 0.6})
            refn = "APACHE IVa" if ds == "eicu" else "SAPS-I"
            ax.set_xticks(range(len(models))); ax.set_xticklabels([MOD[m][0].replace("Reference score", refn) for m in models], rotation=30)
            ax.set_title(f"{'eICU' if ds == 'eicu' else 'PhysioNet 2012'}: {met.upper()}")
            if met == "auroc":
                ax.set_ylim(0.5, 1.0)
    from matplotlib.patches import Patch
    axs[1].legend(handles=[Patch(fc="#999999", label="in-distribution"), Patch(fc="#999999", hatch="////", ec="white", label="shifted")],
                  frameon=False, loc="upper right", fontsize=6)
    fig.tight_layout()
    save(fig, "fig3_shift_performance")


# ---------------------------------------------------------------- Fig 4 calibration curves
def rel_curve(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return np.array([p[idx == b].mean() for b in range(bins)]), np.array([y[idx == b].mean() for b in range(bins)])


def fig_calib():
    fig, axs = plt.subplots(1, len(DS), figsize=(W1 * 1.6, 2.4))
    axs = np.atleast_1d(axs)
    for ax, ds in zip(axs, DS):
        pr = pd.read_csv(os.path.join(ROOT, ds, "x1_predictions.csv.gz"))
        pr = pr[pr.model == "lgbm"]
        x1 = S[ds]["x1"]
        for st, col, lab, c2 in (("id", C["blue"], "in-distribution", "p_raw"), (TGT[ds], C["red"], "shifted, raw", "p_raw"),
                                 (TGT[ds], C["green"], "shifted, source-Platt", "p_platt")):
            g = pr[pr.set == st]
            xs, ys = zip(*[rel_curve(gg.y.values, gg[c2].values) for _, gg in g.groupby("seed")])
            mx, my = np.mean(xs, 0), np.mean(ys, 0)
            k = f"lgbm|{st}|{c2}"
            ax.plot(mx, my, marker="o", ms=2.5, color=col,
                    label=f"{lab} (ECE {x1[k]['ece_mean']:.3f}, slope {x1[k]['cal_slope_mean']:.2f})")
        m = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, m], [0, m], color="#999999", lw=0.6, ls=":")
        ax.set_xlabel("mean predicted risk (decile)"); ax.set_ylabel("observed mortality")
        ax.set_title(DSN[ds]); ax.legend(frameon=False, fontsize=5.6, loc="upper left")
    fig.tight_layout()
    save(fig, "fig4_calibration")


# ---------------------------------------------------------------- Fig 5 SHAP profiles + stability
def fig_shap():
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    for r, ds in enumerate(DS):
        imp = pd.read_csv(os.path.join(AN, f"{ds}_x2_importance_mean.csv"))
        imp = imp[imp.model == "lgbm"]
        a = imp[imp.set == "src_holdout"].set_index("feature")["imp"]; b = imp[imp.set == TGT[ds]].set_index("feature")["imp"]
        a, b = a / a.sum(), b.reindex(a.index).fillna(0) / b.sum()
        top = a.sort_values(ascending=False).index[:12][::-1]
        ax = axs[r][0]
        yy = np.arange(len(top))
        ax.barh(yy + 0.2, a[top], 0.38, color=C["blue"], label="source domain")
        ax.barh(yy - 0.2, b[top], 0.38, color=C["red"], label="shifted domain")
        rk_b = b.rank(ascending=False)
        for i, f in enumerate(top):
            ax.text(max(a[f], b[f]) + 0.003, i, f"#{int(rk_b[f])}", va="center", fontsize=5.5, color=C["red"])
        ax.set_yticks(yy); ax.set_yticklabels(top, fontsize=6); ax.set_xlabel("share of mean |SHAP| (LightGBM, 5 seeds)")
        ax.set_title(f"{DSN[ds]}: top-12 source features (rank in shifted domain)", fontsize=7.5)
        ax.legend(frameon=False, loc="lower right", fontsize=6)
        st = pd.read_csv(os.path.join(ROOT, ds, "x2_stability.csv.gz"))
        st = st[st.target.astype(str) == TGT[ds].split(":")[1]]
        ax = axs[r][1]
        pos, data, cols, labs = [], [], [], []
        for i, m in enumerate(("lr", "lgbm", "xgb")):
            for k, (cmp, col) in enumerate((("src_vs_src", C["blue"]), ("src_vs_tgt", C["red"]), ("srcmodel_vs_tgtmodel", C["purple"]))):
                v = st[(st.model == m) & (st.cmp == cmp)]["kendall_tau"].values
                if len(v):
                    pos.append(i * 4 + k); data.append(v); cols.append(col)
        bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False, medianprops={"color": "black", "lw": 0.7})
        for p_, c_ in zip(bp["boxes"], cols):
            p_.set_facecolor(c_); p_.set_alpha(0.75); p_.set_linewidth(0.5)
        ax.set_xticks([1, 5, 9]); ax.set_xticklabels(["LR", "LightGBM", "XGBoost"]); ax.set_ylabel("Kendall \u03c4 of global rankings")
        from matplotlib.patches import Patch
        hs = [Patch(fc=c_, alpha=0.75, label=l_) for c_, l_ in ((C["blue"], "source vs source (sampling floor)"),
              (C["red"], "source vs shifted (same model)"), (C["purple"], "source model vs shifted-trained model"))]
        ax.legend(handles=hs, frameon=False, fontsize=5.5, loc="center left", bbox_to_anchor=(0.0, 0.62))
        ax.set_ylim(-0.05, 1.05)
        ax.set_title("Explanation stability", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig5_shap_stability")


# ---------------------------------------------------------------- Fig 6 label budget
def fig_budget():
    fig, axs = plt.subplots(1, 2 * len(DS), figsize=(W2, 2.2))
    names = {"intercept": ("intercept update", C["blue"]), "platt": ("Platt", C["green"]), "isotonic": ("isotonic", C["sand"]),
             "retrain_pooled": ("retrain pooled", C["orange"]), "retrain_target_only": ("retrain target-only", C["purple"])}
    for j, ds in enumerate(DS):
        x3 = pd.read_csv(os.path.join(AN, f"{ds}_x3_summary.csv"))
        x3 = x3[x3.model == "lgbm"]
        st = x3[x3.method == "static"].iloc[0]
        for k, met in enumerate(("brier", "ece")):
            ax = axs[2 * j + k]
            ax.axhline(st[f"{met}_mean"], color=C["red"], ls="--", lw=0.8, label="static (source Platt)")
            for mth, (lab, col) in names.items():
                g = x3[x3.method == mth].sort_values("n_lab")
                ax.errorbar(g.n_lab, g[f"{met}_mean"], yerr=g[f"{met}_std"], color=col, marker="o", ms=2.5, lw=0.9, capsize=1.5,
                            elinewidth=0.5, label=lab)
            ax.set_xscale("log"); ax.set_xlabel("labelled shifted-domain stays")
            ax.set_xticks([25, 50, 100, 200, 400]); ax.set_xticklabels(["25", "50", "100", "200", "400"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_title(f"{'eICU' if ds == 'eicu' else 'PhysioNet 2012'}: {met.capitalize() if met == 'brier' else 'ECE'}")
    axs[0].legend(frameon=False, fontsize=5.3, loc="upper right")
    fig.tight_layout()
    save(fig, "fig6_label_budget")


# ---------------------------------------------------------------- Fig 7 stream timeline
def fig_stream():
    fig, axs = plt.subplots(2, len(DS), figsize=(W2, 3.6), sharex="col")
    axs = np.atleast_2d(axs).reshape(2, len(DS))
    for j, ds in enumerate(DS):
        lg = pd.read_csv(os.path.join(ROOT, ds, "x4_stream_log.csv.gz"))
        lg = lg[(lg.model == "lgbm") & (lg.t >= 0)]
        ch = S[ds]["x4_change_batch"]
        st = lg[lg.policy == "static"]
        g = st.groupby("t")
        ax = axs[0][j]
        for col, thr, c_, lab in (("d_in", "thr_in", C["blue"], "input drift D_in / threshold"),
                                  ("d_exp", "thr_exp", C["orange"], "explanation drift D_exp / threshold")):
            r = (st[col] / st[thr]).groupby(st.t)
            ax.plot(r.mean().index, r.mean().values, color=c_, marker="o", ms=2.5, label=lab)
            ax.fill_between(r.mean().index, r.quantile(0.1).values, r.quantile(0.9).values, color=c_, alpha=0.15, lw=0)
        ax.axhline(1, color="black", lw=0.6, ls=":"); ax.axvline(ch - 0.5, color=C["red"], lw=0.8, ls="--")
        ax.text(ch - 0.4, ax.get_ylim()[0] + 0.03 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "shift onset" if ds == "p12" else "2015 begins",
                fontsize=6, color=C["red"], va="bottom")
        if ds == "p12":
            ax2 = ax.twinx(); ax2.plot(g.frac_shift.mean().index, g.frac_shift.mean().values, color=C["grey"], lw=0.7, ls="-.")
            ax2.set_ylabel("share CCU+CSRU", color=C["grey"]); ax2.set_ylim(0, 1.05); ax2.spines["right"].set_visible(True)
        ax.set_ylabel("statistic / alarm threshold"); ax.set_title(DSN[ds]); ax.legend(frameon=False, fontsize=5.5, loc="upper left")
        ax = axs[1][j]
        for pol, c_, lab in (("static", C["red"], "static"), ("trig_recal_any", C["green"], "drift-triggered recalibration"),
                             ("retrain_periodic", C["orange"], "periodic retraining"), ("recal_always", C["blue"], "recalibrate every batch")):
            gg = lg[lg.policy == pol]
            r = (gg["b_mean_p"] - gg["b_prev"]).groupby(gg.t).mean()
            ax.plot(r.index, r.values, color=c_, marker=".", ms=3, label=lab, ls="--" if pol == "trig_recal_any" else "-")
        ax.axvline(ch - 0.5, color=C["red"], lw=0.8, ls="--"); ax.axhline(0, color="black", lw=0.5, ls=":")
        ax.set_xlabel("deployment batch t"); ax.set_ylabel("mean predicted − observed mortality")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.legend(frameon=False, fontsize=5.5, loc="best")
    fig.tight_layout()
    save(fig, "fig7_stream_timeline")


# ---------------------------------------------------------------- Fig 8 trade-off
def fig_tradeoff():
    lab = {"static": "static", "recal_always": "recal. every batch", "trig_recal_in": "trig. recal. (D_in)",
           "trig_recal_exp": "trig. recal. (D_exp)", "trig_recal_any": "trig. recal. (either)",
           "retrain_periodic": "periodic retrain", "trig_retrain_any": "trig. retrain (either)"}
    pols = list(lab)
    fig, axs = plt.subplots(2, len(DS), figsize=(W2, 3.6), sharex=True)
    axs = np.atleast_2d(axs).reshape(2, len(DS))
    for j, ds in enumerate(DS):
        s4 = pd.read_csv(os.path.join(AN, f"{ds}_x4_summary.csv")).set_index(["model", "policy"])
        x = np.arange(len(pols))
        for k, (m, col) in enumerate((("lr", C["blue"]), ("lgbm", C["orange"]))):
            e = [s4.loc[(m, p), "ece_mean"] for p in pols]; es = [s4.loc[(m, p), "ece_std"] for p in pols]
            axs[0][j].bar(x + (k - 0.5) * 0.38, e, 0.36, yerr=es, color=col, label=MOD[m][0], error_kw={"lw": 0.6})
            t = [s4.loc[(m, p), "final_vs_initial_tau_mean"] for p in pols]; ts = [s4.loc[(m, p), "final_vs_initial_tau_std"] for p in pols]
            axs[1][j].bar(x + (k - 0.5) * 0.38, t, 0.36, yerr=ts, color=col, error_kw={"lw": 0.6})
            for i, p in enumerate(pols):
                axs[1][j].text(x[i] + (k - 0.5) * 0.38, 0.03, f"{s4.loc[(m, p), 'n_updates_mean']:.0f}", ha="center", fontsize=5.2,
                               color="white", rotation=90, va="bottom")
        axs[0][j].set_title(DSN[ds]); axs[0][j].set_ylabel("post-shift ECE")
        axs[1][j].set_ylabel("Kendall τ, final vs initial\nexplanation (numbers: updates)"); axs[1][j].set_ylim(0, 1.08)
        axs[1][j].set_xticks(x); axs[1][j].set_xticklabels([lab[p] for p in pols], rotation=35, ha="right")
    axs[0][0].legend(frameon=False, fontsize=6, loc="upper center", ncol=2)
    fig.tight_layout()
    save(fig, "fig8_policy_tradeoff")


for f in (fig_arch, fig_data, fig_shift, fig_calib, fig_shap, fig_budget, fig_stream, fig_tradeoff):
    try:
        f(); print("ok", f.__name__)
    except Exception as e:  # keep going; report
        import traceback; traceback.print_exc(); print("FAILED", f.__name__, e)
