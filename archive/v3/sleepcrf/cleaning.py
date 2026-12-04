"""Stateless cleaning: every rule is a fixed fact about the data, nothing is fitted.

Bad cells become NaN (never dropped rows: a dropped epoch would break the time order).
Imputation is a fitted step and lives inside the fold (features.FoldPreprocessor).
Rules look at column *names by pattern* and at *values*, never at a hard-coded list of
columns, so they apply unchanged to a file whose corrupted columns differ.
"""
import numpy as np
import pandas as pd

from .io import CALIB_COL, EPOCH_COL, ID_COLS, LABEL_COL, REC_KEYS, feature_columns

SENTINELS = {-1, -9, -99, -999, -9999, -99999, 9999, 99999, 999999, 1e9, -1e9}
BANDS = ["Delta", "Theta", "Alpha", "Sigma", "Beta"]

# (name pattern, lower bound, upper bound, reason). Bounds are physical or definitional.
RANGE_RULES = [
    ("PSD_Abs_", 0.0, None, "absolute power is a sum of squares, so >= 0"),
    ("PSD_Rel_", 0.0, 1.0, "relative power = band power / total power, so in [0, 1]"),
    ("Entropy", 0.0, None, "entropy is non-negative"),
    ("Kurtosis", -2.0, None, "kurtosis >= -2 (excess) or >= 1 (Pearson)"),
    ("HjorthMobility", 0.0, None, "ratio of standard deviations, so >= 0"),
    ("HjorthComplexity", 0.0, None, "ratio of mobilities, so >= 0"),
    ("InstEnergy", 0.0, None, "mean squared amplitude, so >= 0"),
    ("InstantaneousEnergy", 0.0, None, "mean squared amplitude, so >= 0"),
    ("HiguchiFD", 1.0, None, "Higuchi FD >= 1 (upper bound NOT enforced: on wavelet sub-bands real values reach ~2.1)"),
    ("KatzFD", 1.0, None, "Katz FD >= 1"),
    ("PetrosianFD", 1.0, None, "Petrosian FD >= 1"),
]


def coerce_numeric(df: pd.DataFrame, split: str):
    """Strings such as SENSOR_ERROR / #REF! -> NaN, found on any column by dtype/parsing."""
    out, rows = df.copy(), []
    for col in feature_columns(df) + [CALIB_COL]:
        if col not in df:
            continue
        num = pd.to_numeric(df[col], errors="coerce")
        bad = num.isna() & df[col].notna()
        if bad.any():
            for s, n in df.loc[bad, col].astype(str).value_counts().items():
                rows.append(dict(split=split, rule="non-numeric string", column=col, detail=s, n_cells=int(n)))
        out[col] = num.astype(float)
    return out, rows


def flag_nonfinite(df: pd.DataFrame, split: str):
    rows = []
    for col in feature_columns(df):
        inf = np.isinf(df[col].to_numpy(dtype=float))
        if inf.any():
            rows.append(dict(split=split, rule="infinite", column=col, detail="inf", n_cells=int(inf.sum())))
            df.loc[inf, col] = np.nan
    return rows


def flag_sentinels(df: pd.DataFrame, split: str):
    """Magic placeholder values (-999, 9999, ...) that repeat inside a column."""
    rows = []
    for col in feature_columns(df):
        mask = df[col].isin(SENTINELS)
        if mask.sum() >= 1:
            rows.append(dict(split=split, rule="sentinel", column=col, detail=str(sorted(float(v) for v in df.loc[mask, col].unique())),
                             n_cells=int(mask.sum())))
            df.loc[mask, col] = np.nan
    return rows


def flag_range_violations(df: pd.DataFrame, split: str):
    rows = []
    for col in feature_columns(df):
        for pattern, lo, hi, why in RANGE_RULES:
            if pattern not in col:
                continue
            x = df[col]
            bad = pd.Series(False, index=df.index)
            if lo is not None:
                bad |= x < lo
            if hi is not None:
                bad |= x > hi
            if bad.any():
                rows.append(dict(split=split, rule="physical range", column=col, detail=why, n_cells=int(bad.sum())))
                df.loc[bad, col] = np.nan
    return rows


def flag_abs_rel_identity(df: pd.DataFrame, split: str, tol: float = 1e-6):
    """Rel_b = Abs_b / TotalPower, so Abs_b / Rel_b is the SAME number for all five bands of an epoch.

    Row-wise median of log(Abs/Rel) over bands is the epoch's total power; a band whose ratio
    departs from it by more than `tol` (in log units) breaks an algebraic identity: proof of corruption.
    Either the Abs or the Rel cell could be at fault, so both are set to NaN.
    """
    pairs = [(f"PSD_Abs_{b}", f"PSD_Rel_{b}") for b in BANDS if f"PSD_Abs_{b}" in df and f"PSD_Rel_{b}" in df]
    if len(pairs) < 3:
        return []
    with np.errstate(divide="ignore", invalid="ignore"):
        logratio = pd.DataFrame({a: np.log(df[a] / df[r]) for a, r in pairs})
    dev = logratio.sub(logratio.median(axis=1), axis=0).abs()
    rows = []
    for a, r in pairs:
        bad = dev[a] > tol
        if bad.any():
            rows.append(dict(split=split, rule="Abs/Rel identity", column=f"{a} & {r}",
                             detail=f"|log(Abs/Rel) - epoch median| > {tol}", n_cells=int(bad.sum())))
            df.loc[bad, [a, r]] = np.nan
    return rows


def sort_by_time(df: pd.DataFrame) -> pd.DataFrame:
    """Time order within recording; the index then equals the position in this order."""
    return df.sort_values(REC_KEYS + [EPOCH_COL]).reset_index(drop=True)


def clean_stateless(df: pd.DataFrame, split: str):
    """Return (clean frame sorted by time, report DataFrame of what each rule touched)."""
    df, rows = coerce_numeric(df, split)
    rows += flag_nonfinite(df, split)
    rows += flag_sentinels(df, split)
    rows += flag_range_violations(df, split)
    rows += flag_abs_rel_identity(df, split)
    dup = int(df.duplicated(subset=[c for c in df.columns if c not in ID_COLS]).sum())
    if dup:
        rows.append(dict(split=split, rule="duplicate feature rows", column="(all)", detail="same features, different ID", n_cells=dup))
    df = sort_by_time(df)
    report = pd.DataFrame(rows, columns=["split", "rule", "column", "detail", "n_cells"])
    if report.empty:
        report.loc[0] = [split, "none found", "-", "-", 0]
    return df, report
