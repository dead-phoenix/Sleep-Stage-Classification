"""Per-epoch and contextual baselines (no label-transition model) and the leakage ablation of section 2."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from .evaluation import CVResult, macro_f1, per_class_f1
from .features import FoldPreprocessor, add_context, add_position
from .io import CALIB_COL, LABEL_COL, SUBJECT_COL, feature_columns


class EpochClassifier:
    """Preprocessing + a classifier that labels each epoch independently of the neighbouring LABELS.
    context=True adds rolling means of neighbouring epochs' FEATURES (still no label transitions)."""

    def __init__(self, estimator, decorrelate=True, scale=True, subject_norm=False, context=False, windows=(5, 21), position=False, stride=1):
        self.estimator, self.context, self.windows, self.position, self.stride = estimator, context, windows, position, stride
        self.pre_kw = dict(decorrelate=decorrelate, scale=scale, subject_norm=subject_norm)

    def _X(self, df):
        Z = self.pre_.transform(df)
        Z = add_context(Z, df, self.windows) if self.context else Z
        return add_position(Z, df) if self.position else Z

    def fit(self, df, preprocessor=None):
        # Reuse a fold preprocessor from section 3 when its settings match (avoids re-clustering / VIF).
        self.pre_ = preprocessor if preprocessor is not None else FoldPreprocessor(**self.pre_kw).fit(df)
        X, y = self._X(df), df[LABEL_COL]
        self.estimator.fit(X.iloc[::self.stride], y.iloc[::self.stride])      # stride > 1: fit on every k-th epoch (features already built on the full recording)
        return self

    def predict(self, df):
        return self.estimator.predict(self._X(df))

    def predict_proba(self, df):
        return self.estimator.predict_proba(self._X(df))


def make_logreg(C=0.1, **kw):
    return EpochClassifier(LogisticRegression(C=C, max_iter=500, class_weight="balanced"), decorrelate=True, scale=True, **kw)


def make_hgb(lr=0.1, max_leaf_nodes=31, l2=1.0, **kw):
    est = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=max_leaf_nodes, l2_regularization=l2,
                                         max_iter=200, class_weight="balanced", random_state=0)
    return EpochClassifier(est, decorrelate=False, scale=False, **kw)    # trees are indifferent to collinearity


def calibration_ablation(train: pd.DataFrame, subject_folds: dict, subsample: int = 6, seed: int = 0) -> pd.DataFrame:
    """Separate the two leakage routes of Appendix F.1 with one fast model (gradient boosting on raw features):
    {subject-independent, random-row split} x {without, with the calibration code}."""
    from sklearn.model_selection import KFold
    df = train.iloc[::subsample].reset_index(drop=True)
    base = feature_columns(df)
    fold_of = df[SUBJECT_COL].map(subject_folds).to_numpy()
    rng_folds = {"random-row split": [(tr, va) for tr, va in KFold(5, shuffle=True, random_state=seed).split(df)],
                 "subject-independent": [(np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)) for k in sorted(set(subject_folds.values()))]}
    rows = []
    for split_name, splits in rng_folds.items():
        for with_code in (False, True):
            cols = base + ([CALIB_COL] if with_code else [])
            sc = []
            for tr, va in splits:
                m = HistGradientBoostingClassifier(max_iter=60, random_state=seed).fit(df.iloc[tr][cols], df.iloc[tr][LABEL_COL])
                sc.append(macro_f1(df.iloc[va][LABEL_COL], m.predict(df.iloc[va][cols])))
            rows.append({"split": split_name, "calibration code": "included" if with_code else "excluded",
                         "macro_f1_mean": np.mean(sc), "macro_f1_sd": np.std(sc, ddof=1)})
    return pd.DataFrame(rows)


def _param_key(kw: dict) -> tuple:
    """Hashable key for a kwargs dict (tuples for lists; sorted items)."""
    items = []
    for k in sorted(kw):
        v = kw[k]
        if isinstance(v, list):
            v = tuple(v)
        items.append((k, v))
    return tuple(items)


@dataclass
class TuningResult:
    """Grid-search summary plus per-config fold scores and out-of-fold predictions (no need to refit winners)."""
    table: pd.DataFrame
    fold_scores: dict = field(default_factory=dict)   # param_key -> DataFrame
    oof: dict = field(default_factory=dict)           # param_key -> Series
    configs: dict = field(default_factory=dict)       # param_key -> kwargs dict

    def round(self, n):
        return self.table.round(n)

    @staticmethod
    def _eq(a, b) -> bool:
        if isinstance(a, list):
            a = tuple(a)
        if isinstance(b, list):
            b = tuple(b)
        if hasattr(a, "item") and not isinstance(a, (tuple, list)):
            a = a.item()
        if hasattr(b, "item") and not isinstance(b, (tuple, list)):
            b = b.item()
        return a == b

    def cv_result(self, params: dict, name: str) -> CVResult:
        """Build a CVResult from stored fold scores / OOF for the config matching `params` (subset OK)."""
        matches = [key for key, kw in self.configs.items()
                   if all(k in kw and self._eq(kw[k], params[k]) for k in params)]
        if not matches:
            raise KeyError(f"no tuning config matches {params}")
        if len(matches) > 1:
            # Prefer the config with the highest mean macro F1 among matches.
            matches.sort(key=lambda k: self.fold_scores[k]["macro_f1"].mean(), reverse=True)
        key = matches[0]
        return CVResult(name, self.fold_scores[key], self.oof[key])


def tune_epoch_model(df, folds, factory, grid: list, preprocessors=None) -> TuningResult:
    """Grid search on the SAME subject folds as the CRF. grid = list of kwargs dicts for `factory`.

    Returns a TuningResult: summary table (best first) plus fold scores and OOF predictions per config
    so section 4 baselines can be assembled without refitting.
    `preprocessors`, if given, is a list aligned with `folds`; reused only when subject_norm is False
    (matching the section-3 CRF FoldPreprocessor settings).
    """
    rows = []
    fold_scores, oof_map, configs = {}, {}, {}
    for kw in grid:
        sc, detail = [], []
        oof = pd.Series(index=df.index, dtype=object)
        for i, (tr, va) in enumerate(folds):
            prep = None
            if preprocessors is not None and not kw.get("subject_norm", False):
                prep = preprocessors[i]
            m = factory(**kw)
            m.fit(df.iloc[tr], preprocessor=prep)
            pred = m.predict(df.iloc[va])
            oof.iloc[va] = pred
            y = df.iloc[va][LABEL_COL]
            f1 = macro_f1(y, pred)
            sc.append(f1)
            detail.append({"macro_f1": f1, **{f"F1_{k_}": v for k_, v in per_class_f1(y, pred).items()}})
        key = _param_key(kw)
        configs[key] = dict(kw)
        fold_scores[key] = pd.DataFrame(detail).rename_axis("fold")
        oof_map[key] = oof
        rows.append({**kw, "macro_f1_mean": np.mean(sc), "macro_f1_sd": np.std(sc, ddof=1)})
    table = pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
    return TuningResult(table, fold_scores, oof_map, configs)
