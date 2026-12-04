import numpy as np
import pandas as pd

from sleepcrf.io import STAGES
from sleepcrf.models import calibration_ablation, random_row_folds
from sleepcrf.validation import make_folds


def synthetic_cohort(n_subjects=10, n_epochs=40, seed=0):
    rng = np.random.default_rng(seed)
    recordings = []
    for subject in range(1, n_subjects + 1):
        for recording in (1, 2):
            stages = np.array([STAGES[(i // 8) % len(STAGES)] for i in range(n_epochs)])
            stage_code = np.array([STAGES.index(s) for s in stages], dtype=float)
            recordings.append(pd.DataFrame({
                "Row_ID": 0,
                "Subject_ID": subject,
                "Recording_ID": recording,
                "Epoch_ID": np.arange(1, n_epochs + 1),
                "System_Calibration_Code": float(subject),
                "PSD_Rel_Delta": np.clip(0.1 + 0.15 * stage_code + rng.normal(scale=0.05, size=n_epochs), 0, 1),
                "DWT_cD1_Skewness": rng.normal(size=n_epochs),
                "Sleep Stage": stages,
            }))
    df = pd.concat(recordings, ignore_index=True)
    df["Row_ID"] = np.arange(1, len(df) + 1)
    return df


def test_random_row_folds_validate_every_row_once():
    df = synthetic_cohort()
    val_rows = np.concatenate([val for _, val in random_row_folds(df)])
    assert np.array_equal(np.sort(val_rows), np.arange(len(df)))


def test_calibration_ablation_reports_all_four_settings():
    df = synthetic_cohort()
    table = calibration_ablation(df, make_folds(df), n_estimators=10)
    assert table[["split", "calibration code"]].values.tolist() == [
        ["random StratifiedKFold", "with code"],
        ["random StratifiedKFold", "without code"],
        ["StratifiedGroupKFold by subject", "with code"],
        ["StratifiedGroupKFold by subject", "without code"],
    ]
    assert table["Macro F1 mean"].between(0, 1).all()
    assert (table["Macro F1 s.d."] >= 0).all()
