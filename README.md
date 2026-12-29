# icu-drift-monitoring

Code and results of the article *Drift-Aware and Explanation-Stable Mortality Prediction in Intensive Care under Temporal and Cross-Unit Distribution Shift*.

The study measures how discrimination, calibration and SHAP rankings of mortality models change under temporal and cross-unit shift, and tests drift detectors and recalibration.

## Contents

| Path | Content |
|---|---|
| `src/icudrift/` | data loading, models, drift detection, explanations and recalibration |
| `analysis/` | statistics and figures |
| `configs/` | experiment settings |
| `results/analysis/` | result tables and `summary.json` |
| `docs/RESULTS.md` | trace of the reported values |

## Installation

```
pip install -r requirements.txt
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- eICU-CRD Demo v2.0.1 (https://doi.org/10.13026/4mxk-na84, ODbL 1.0): place `patient`, `apacheApsVar`, `apachePredVar`, `apachePatientResult`, `lab` and `hospital` (`.csv.gz`) in `data/eicu/`
- PhysioNet/CinC Challenge 2012 v1.0.0 (https://physionet.org/content/challenge-2012/1.0.0/, ODC-BY 1.0): place the extracted `set-a`, `set-b`, `set-c` and the `Outcomes-*.txt` files in `data/p12/`

## Use

```
export PYTHONPATH=src
python -m icudrift.exp all --data data --out runs
python analysis/analyze.py runs results/analysis
python analysis/figures.py runs results/analysis figures
```

Patient-level predictions are not included; the commands above regenerate them.

## Archive

Trained models and run outputs are held on Zenodo under the reserved DOI 10.5281/zenodo.25411569. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
