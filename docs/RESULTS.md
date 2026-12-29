# Study results trace

Every number in the manuscript (`paper/SP14_ICUDrift_IJIES.docx`) is read by `paper/nums.py` from
`results/analysis/summary.json` and the CSV files beside it. Those were produced by
`analysis/analyze.py` from `results/raw/` (a copy of branch `r/main`, commit `54d0f07`, without model binaries).

| Item | Value |
|---|---|
| Code commit that produced the raw results | `115f208` (pipeline `848c00c` + fetch fixes) |
| Result branch / commit | `r/main` @ `54d0f07` |
| Seeds | 0, 1, 2, 3, 4 (X1-X3); 5 seeds x 4 stream orders = 20 replicates (X4) |
| Data | eICU-CRD demo v2.0.1 (ODbL 1.0, doi:10.13026/4mxk-na84); PhysioNet/CinC 2012 v1.0.0 (ODC-BY 1.0) |

## Map: manuscript element -> file

| Manuscript | Source file(s) |
|---|---|
| Table 2 (cohorts), Sec. 3.1 counts | `results/raw/*/cohort.json`, `summary.json` -> `<ds>.cohort` |
| Table 3, Fig. 3, Sec. 4.1 (AUROC, AUPRC, ECE, slope, intercept) | `<ds>_x1_summary.csv`, per seed `<ds>_x1_per_seed.csv` |
| ID -> shifted deltas and 95 % bootstrap CIs | `<ds>_x1_shift_delta.csv` |
| Model comparisons on target (paired bootstrap, Holm) | `<ds>_x1_model_compare_target.csv` |
| Fig. 4 reliability curves | `results/raw/<ds>/x1_*` reliability bins |
| Table 4, Fig. 5 (Kendall tau, top-10, RBO, TV) | `<ds>_x2_stability_summary.csv`, tests `<ds>_x2_tests.csv`, cross-seed floor `<ds>_x2_cross_seed.csv`, importances `<ds>_x2_importance_mean.csv` |
| Fig. 6, Sec. 4.3 label budget | `<ds>_x3_summary.csv` (4 P12 runs with abs(intercept) > 10 masked) |
| Table 5, Figs. 7-8, Sec. 4.4 policies | `<ds>_x4_summary.csv`, `<ds>_x4_replicates.csv`, `<ds>_x4_tests_vs_static.csv` (Wilcoxon, Holm) |
| False-alarm rates, detection delays | `<ds>_x4_alarm_rates.csv`, `<ds>_x4_detection_delay.csv` |

## Headline numbers (mean +- SD over seeds)

* eICU 2014 -> 2015, LightGBM AUROC 0.818 +- 0.062 -> 0.802 +- 0.009; delta -0.021 [-0.159, 0.131] (no temporal shift detected).
* PhysioNet MICU+SICU -> CCU+CSRU, LightGBM AUROC 0.849 -> 0.854; calibration intercept 0.15 -> -0.55; ECE 0.022 -> 0.038.
* SHAP Kendall tau (LightGBM, P12): sampling floor 0.979 vs shift 0.887 (paired t on seed means, Holm p < 0.001); model change tau 0.35.
* Label budget (P12 LightGBM): intercept update with 100 stays ECE 0.049 -> 0.020; pooled retraining with 400 stays AUROC 0.873.
* Policies (P12 LightGBM, 20 runs): drift-triggered recalibration ECE 0.011 with 10.9 updates vs 0.012 with 18 for every-batch recalibration; static 0.021 (Holm p < 0.001); tau unchanged (1.00).
* eICU stream: zero alarms; triggered policies identical to static.

Synthetic smoke-test outputs are never reported.
