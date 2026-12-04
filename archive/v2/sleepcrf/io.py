"""Loading and column conventions. Column names follow the Kaggle CSVs (underscores)."""
from pathlib import Path

import pandas as pd

ROW_COL = "Row_ID"
SUBJECT_COL = "Subject_ID"
RECORDING_COL = "Recording_ID"
EPOCH_COL = "Epoch_ID"
CALIB_COL = "System_Calibration_Code"
LABEL_COL = "Sleep Stage"
ID_COLS = [ROW_COL, SUBJECT_COL, RECORDING_COL, EPOCH_COL]
STAGES = ["W", "N1", "N2", "N3", "REM"]
REC_KEYS = [SUBJECT_COL, RECORDING_COL]
ARTIFACTS = Path("./artifacts")


def feature_columns(df: pd.DataFrame) -> list:
    """Every column that is not an identifier, the calibration code or the label."""
    skip = set(ID_COLS + [CALIB_COL, LABEL_COL])
    return [c for c in df.columns if c not in skip]


def load_train(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def load_test(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)
