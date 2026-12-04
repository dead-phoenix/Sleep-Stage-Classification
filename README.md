# FIT5149 Assessment 2 — Sleep Stage Classification

Classify each 30-second EEG epoch into one of five sleep stages (`W`, `N1`, `N2`, `N3`, `REM`) for held-out subjects, then use the decoded nights in a small Bayesian network for a triage scenario.

This was part of Monash University's FIT5149 S2 2026 course. The scored metric is **Macro F1**. The report notebook is `FIT5149_Ass2_Notebook.ipynb`; reusable code lives in `sleepcrf/`.

## Problem

- **Train:** ~126k epochs from 50 subjects (98 recordings), 59 EEG feature columns plus IDs / calibration code, with stage labels.
- **Test:** ~69k epochs from 28 unseen subjects (55 recordings), no labels.
- Epochs arrive shuffled; recordings are sequences in time. Subject identity must not leak into validation or features (e.g. `System_Calibration_Code` is a per-subject fingerprint and is always excluded).

## Approach

Sleep staging is a **sequence** problem: stages persist for stretches of the night and change at boundaries. The pipeline therefore:

1. Cleans corruption without dropping epochs (so time order stays intact).
2. Validates with **subject-grouped** folds (both nights of a person stay together).
3. Builds strong **per-epoch** baselines (logistic regression and gradient boosting, with optional rolling context).
4. Fits a **linear-chain CRF** so neighbouring labels interact through a learned 5×5 transition matrix.
5. Stacks boosting probabilities into the CRF when nested CV says that wins — the submitted file is still a CRF decode, as the brief requires.
6. Summarises out-of-fold hypnograms into a **Bayesian network** for referral triage (not diagnosis).

Final selected model (by nested CV Macro F1): **stacked CRF**, ~**0.720 ± 0.017** CV; Kaggle public ~**0.737**. Prefer CV over the public board when choosing what to submit (public uses only 8/28 test subjects).

## How the pipeline works

```
train/test CSV
    → cleaning (stateless)          sleepcrf/cleaning.py
    → subject-grouped folds         sleepcrf/validation.py
    → fold preprocessing            sleepcrf/features.py
    → baselines                     sleepcrf/models.py
    → CRF (+ optional stacking)     sleepcrf/crf.py, stacking.py
    → evaluation / hypnograms       sleepcrf/evaluation.py
    → refit → submission.csv        sleepcrf/submission.py
    → Bayesian network              sleepcrf/network.py
```

| Stage | What happens |
|-------|----------------|
| **Cleaning** | Column-agnostic, fit-free rules: non-numeric strings, sentinels, physical ranges by feature family, Abs/Rel power identity checks. Bad cells → NaN; **rows are never dropped**. Sort by `(Subject_ID, Recording_ID, Epoch_ID)`. |
| **Validation** | 5-fold `StratifiedGroupKFold` on `Subject_ID` (saved in `artifacts/folds.json`). Sequence ops use `(Subject_ID, Recording_ID)` segments so windows/decodes never cross nights or epoch gaps. |
| **Features** | Inside each fold: median impute → skew-aware `log1p` → optional subject norm → correlation clustering + VIF for linear models → standardise. Boosting keeps raw features. Optional rolling context (5 / 21 epochs) and position-in-night features, always within a contiguous segment. |
| **Baselines** | Logistic regression (linear emissions control), HistGradientBoosting per-epoch, and boosting + context (fair non-CRF sequence rival). |
| **CRF** | Shallow `sklearn-crfsuite` chain per segment. Decode with argmax / Viterbi / **marginal** (marginal chosen for Macro F1; Viterbi was wiping short N1 runs). Optional prior correction `α` at decode time. |
| **Stacking** | Stage 1: boosting on context + position. Stage 2: CRF on out-of-fold log-probabilities (+ rolling means), trained with inner subject folds so stage 2 never sees in-sample probabilities. |
| **Submit** | Best CV config refit on all 50 subjects → `artifacts/final_crf.joblib` → decode each test recording → `submission.csv`. |
| **Network** | Variables from CRF hypnograms (N3 share, efficiency, REM latency, fragmentation, confidence) plus external `Age` / `Condition`. Structure and queries support home-study triage; see notebook §§8–10. |

Design rationale in interview form: [`docs/decisions.md`](docs/decisions.md).

## Repository layout

```
Assignment 2/
├── FIT5149_Ass2_Notebook.ipynb   # report + runnable pipeline (run from here)
├── requirements.txt
├── submission.csv                # local predictions (gitignored)
├── data/                         # university CSVs (gitignored; see data/README.md)
├── sleepcrf/                     # pipeline package
├── artifacts/                    # folds, fitted CRF, network JSON
├── tests/                        # cleaning / features / validation checks
├── notebooks/                    # EDA + original template
├── docs/                         # brief, decisions, AI / interview materials
└── archive/                      # earlier versions and zip backups
```

## Progression

| Stage | Where | Notes |
|-------|--------|--------|
| EDA | `notebooks/EDA.ipynb` | Initial data exploration |
| v1–v3 | `archive/v1` … `v3` (+ zips) | Packaged iterations |
| Drafts | `archive/notebooks/` | Notebook ver 3–5 |
| **Current** | project root | Final package, notebook, artifacts |
| Moodle ZIP | `archive/zips/35909684_Ass2_impl.zip` | Submitted implementation package |

## Run

Place the unit CSVs under `data/` (see [`data/README.md`](data/README.md)), then from this folder:

```bash
pip install -r requirements.txt
jupyter notebook FIT5149_Ass2_Notebook.ipynb
```

Relative paths (`./data/…`, `./artifacts/…`, `./submission.csv`) assume the working directory is the project root. Kernel → Restart & Run All before exporting the notebook PDF.
