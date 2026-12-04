# FIT5149 Assessment 2 — Sleep Stage Classification

Current project lives at the root. Earlier iterations are under `archive/`.

## Layout

```
Assignment 2/
├── FIT5149_Ass2_Notebook.ipynb   # current report notebook (run from here)
├── requirements.txt
├── submission.csv                # latest Kaggle predictions
├── data/                         # train / test / sample_submission
├── sleepcrf/                     # pipeline package imported by the notebook
├── artifacts/                    # folds, fitted CRF, network JSON
├── tests/                        # unit checks for cleaning / features / validation
├── notebooks/
│   ├── EDA.ipynb                 # early exploration
│   └── FIT5149_Ass2_Template.ipynb
├── docs/                         # brief, decisions, AI declaration, interview prep, exports
└── archive/
    ├── v1/ … v3/                 # full snapshots of earlier submission packages
    ├── notebooks/                # notebook versions (early → ver 5)
    └── zips/                     # zip backups + Moodle impl zip
```

## Progression

| Stage | Where | Notes |
|-------|--------|--------|
| EDA | `notebooks/EDA.ipynb` | Initial data exploration |
| v1 | `archive/v1/` (+ `archive/zips/files.zip`) | First packaged attempt |
| v2 | `archive/v2/` (+ `files 2.zip`) | Second iteration |
| v3 | `archive/v3/` (+ `files 3.zip`) | Third iteration |
| v4 drafts | `archive/notebooks/` ver 3–5 | Notebook drafts toward final |
| **Current** | project root | Final `sleepcrf/`, notebook, artifacts, `submission.csv` |
| Moodle ZIP | `archive/zips/35909684_Ass2_impl.zip` | Submitted implementation package |

## Run

From this folder (project root):

```bash
pip install -r requirements.txt
jupyter notebook FIT5149_Ass2_Notebook.ipynb
```

Relative paths (`./data/…`, `./artifacts/…`, `./submission.csv`) assume the working directory is the project root.
