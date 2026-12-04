"""Subject-independent folds, ordering checks and the same-stage-probability sanity check."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .io import ARTIFACTS, EPOCH_COL, LABEL_COL, REC_KEYS, SUBJECT_COL

FOLD_FILE = ARTIFACTS / "folds.json"


def make_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 0) -> dict:
    """Subject -> fold. Grouping key is Subject_ID ALONE (both nights of a person stay together);
    stratified on stage so class mix is similar across folds."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    assign = {}
    for k, (_, val) in enumerate(sgkf.split(df, df[LABEL_COL], groups=df[SUBJECT_COL])):
        for s in df.iloc[val][SUBJECT_COL].unique():
            assign[int(s)] = k
    return assign


def save_folds(subject_folds: dict, path=FOLD_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({str(k): v for k, v in subject_folds.items()}))


def load_folds(path=FOLD_FILE) -> dict:
    return {int(k): v for k, v in json.loads(path.read_text()).items()}


def fold_indices(df: pd.DataFrame, subject_folds: dict) -> list:
    """List of (train_positions, val_positions) per fold. df must have a clean RangeIndex."""
    fold_of = df[SUBJECT_COL].map(subject_folds).to_numpy()
    return [(np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)) for k in sorted(set(subject_folds.values()))]


def assert_no_subject_overlap(df: pd.DataFrame, folds: list) -> None:
    for k, (tr, va) in enumerate(folds):
        both = set(df.iloc[tr][SUBJECT_COL]) & set(df.iloc[va][SUBJECT_COL])
        assert not both, f"fold {k}: subjects on both sides: {sorted(both)[:5]}"


def check_epoch_contiguity(df: pd.DataFrame, strict: bool) -> pd.DataFrame:
    """Per recording: Epoch_ID must be 1..n sorted. strict=True raises; strict=False only reports gaps."""
    g = df.groupby(REC_KEYS)[EPOCH_COL]
    summary = pd.DataFrame({"n": g.size(), "first": g.min(), "last": g.max()})
    summary["n_gaps"] = summary["last"] - summary["first"] + 1 - summary["n"]
    summary["sorted"] = df.groupby(REC_KEYS)[EPOCH_COL].apply(lambda s: bool(s.is_monotonic_increasing))
    bad = summary[(summary["n_gaps"] != 0) | (summary["first"] != 1) | (~summary["sorted"])]
    if strict:
        assert bad.empty, f"{len(bad)} recordings are not exactly 1..n in order"
    return pd.DataFrame({"recordings": [len(summary)], "epochs": [int(summary["n"].sum())],
                         "recordings_with_problems": [len(bad)], "total_gaps": [int(summary["n_gaps"].sum())]})


def segment_ids(df: pd.DataFrame) -> np.ndarray:
    """Integer id of each contiguous run of one recording. A new segment starts when the recording changes
    or Epoch_ID jumps, so no window, lag or decode ever crosses a recording boundary or a gap."""
    rec_change = (df[SUBJECT_COL].ne(df[SUBJECT_COL].shift()) | df[REC_KEYS[1]].ne(df[REC_KEYS[1]].shift()))
    jump = df[EPOCH_COL].diff().ne(1)
    return (rec_change | jump).cumsum().to_numpy()


def same_stage_probability(df: pd.DataFrame, max_gap: int = 40) -> pd.Series:
    """P(epoch t and t+gap share a stage), pooled within recordings. Must fall as gap grows if ordering is right."""
    same, tot = np.zeros(max_gap + 1), np.zeros(max_gap + 1)
    for _, rec in df.groupby(REC_KEYS):
        y = rec.sort_values(EPOCH_COL)[LABEL_COL].to_numpy()
        for g in range(1, max_gap + 1):
            if len(y) > g:
                same[g] += (y[g:] == y[:-g]).sum()
                tot[g] += len(y) - g
    return pd.Series(same[1:] / tot[1:], index=range(1, max_gap + 1), name="P(same stage)")
