"""Metrics, the generic subject-independent CV runner, confusion matrices and failure-mode analysis."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from .io import EPOCH_COL, LABEL_COL, REC_KEYS, STAGES, SUBJECT_COL


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, labels=STAGES, average="macro", zero_division=0)


def per_class_f1(y_true, y_pred) -> dict:
    return dict(zip(STAGES, f1_score(y_true, y_pred, labels=STAGES, average=None, zero_division=0)))


@dataclass
class CVResult:
    name: str
    fold_scores: pd.DataFrame
    oof: pd.Series                      # out-of-fold predicted label, indexed like the training frame
    conf: pd.Series = field(default=None)

    def summary(self) -> pd.Series:
        m, s = self.fold_scores.mean(), self.fold_scores.std(ddof=1)
        return pd.Series({c: f"{m[c]:.3f} ± {s[c]:.3f}" for c in self.fold_scores.columns}, name=self.name)


def run_cv(df: pd.DataFrame, folds: list, make_model, decoders: dict, verbose: bool = True, conf_fn=None, conf_for=None) -> dict:
    """Fit ONE model per fold on the training subjects, then apply every decoder (name -> fn(model, val_df))
    to the held-out subjects. Returns {decoder name: CVResult}."""
    scores = {n: [] for n in decoders}
    oof = {n: pd.Series(index=df.index, dtype=object) for n in decoders}
    conf = pd.Series(index=df.index, dtype=float)
    for k, (tr, va) in enumerate(folds):
        model = make_model().fit(df.iloc[tr])
        val = df.iloc[va]
        if conf_fn is not None:
            conf.iloc[va] = conf_fn(model, val)
        for n, fn in decoders.items():
            pred = fn(model, val)
            oof[n].iloc[va] = pred
            scores[n].append({"macro_f1": macro_f1(val[LABEL_COL], pred), **{f"F1_{k_}": v for k_, v in per_class_f1(val[LABEL_COL], pred).items()}})
        if verbose:
            print(f"fold {k}: " + ", ".join(f"{n}={scores[n][-1]['macro_f1']:.3f}" for n in decoders))
    return {n: CVResult(n, pd.DataFrame(scores[n]).rename_axis("fold"), oof[n], conf if n == conf_for else None) for n in decoders}


def compare_models(results: list) -> pd.DataFrame:
    return pd.DataFrame([r.summary() for r in results])


def confusion_table(y_true, y_pred) -> pd.DataFrame:
    """Row-normalised confusion matrix (recall on the diagonal)."""
    cm = confusion_matrix(y_true, y_pred, labels=STAGES, normalize="true")
    return pd.DataFrame(cm, index=STAGES, columns=STAGES)


def per_subject_f1(df: pd.DataFrame, pred: pd.Series) -> pd.Series:
    return pd.Series({s: macro_f1(g[LABEL_COL], pred.loc[g.index]) for s, g in df.groupby(SUBJECT_COL)}, name="macro_f1")


def boundary_error_report(df: pd.DataFrame, pred: pd.Series, near: int = 2) -> pd.DataFrame:
    """Where do errors happen? Share of errors within `near` epochs of a TRUE stage change vs in stage interiors."""
    rows = []
    for _, rec in df.groupby(REC_KEYS):
        y = rec[LABEL_COL].to_numpy(); p = pred.loc[rec.index].to_numpy()
        change = np.flatnonzero(y[1:] != y[:-1]) + 0.5
        pos = np.arange(len(y))
        dist = np.min(np.abs(pos[:, None] - change[None, :]), axis=1) if len(change) else np.full(len(y), 1e9)
        rows.append(pd.DataFrame({"err": y != p, "near": dist <= near}))
    r = pd.concat(rows)
    return pd.DataFrame({"epochs": [int((r.near).sum()), int((~r.near).sum())],
                         "error_rate": [r[r.near].err.mean(), r[~r.near].err.mean()],
                         "share_of_all_errors": [r[r.near].err.sum() / r.err.sum(), r[~r.near].err.sum() / r.err.sum()]},
                        index=[f"within {near} epochs of a true change", "stage interior"])


def isolated_prediction_rate(pred: pd.Series, df: pd.DataFrame) -> float:
    """Fraction of predicted epochs that differ from BOTH neighbours (flicker the CRF should remove)."""
    n = tot = 0
    for _, rec in df.groupby(REC_KEYS):
        p = pred.loc[rec.index].to_numpy()
        n += int(((p[1:-1] != p[:-2]) & (p[1:-1] != p[2:])).sum()); tot += max(len(p) - 2, 0)
    return n / tot


def representative_recordings(df: pd.DataFrame, pred: pd.Series) -> list:
    """The recording whose macro F1 is the median of all recordings, and the worst one (deterministic, not cherry-picked)."""
    f = pd.Series({k: macro_f1(g[LABEL_COL], pred.loc[g.index]) for k, g in df.groupby(REC_KEYS)}).sort_values()
    return [("median", f.index[len(f) // 2], f.iloc[len(f) // 2]), ("worst", f.index[0], f.iloc[0])]


def rename(res: CVResult, name: str) -> CVResult:
    return CVResult(name, res.fold_scores, res.oof, res.conf)


def cv_epoch_model(df, folds, name, make_model) -> CVResult:
    """Subject-independent CV of a per-epoch (or contextual) classifier."""
    return run_cv(df, folds, make_model, {name: lambda m, d: m.predict(d)}, verbose=False)[name]


def best_params(table, keys: list) -> dict:
    """Top row of a tuning table as plain Python values (numpy scalars -> int/float/bool).
    Accepts a DataFrame or a TuningResult (uses .table)."""
    if hasattr(table, "table"):
        table = table.table
    out = {}
    for k in keys:
        v = table[k].iloc[0]
        if hasattr(v, "item") and not isinstance(v, (tuple, list)):
            v = v.item()
        elif isinstance(v, list):
            v = tuple(v)
        out[k] = v
    return out
