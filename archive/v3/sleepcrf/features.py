"""Fitted preprocessing. Everything learned (medians, log scales, clusters, VIF drops, scaler) is learned in
`fit` on the training part of ONE fold and only applied by `transform` to the validation / test part."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler

from .io import LABEL_COL, SUBJECT_COL, feature_columns
from .validation import segment_ids


def vif_from_corr(corr: pd.DataFrame) -> pd.Series:
    """VIF_i = [R^-1]_ii for the correlation matrix R (equivalent to 1/(1-R_i^2))."""
    inv = np.linalg.pinv(corr.to_numpy())
    return pd.Series(np.diag(inv), index=corr.index, name="VIF")


class FoldPreprocessor:
    def __init__(self, decorrelate=True, scale=True, corr_threshold=0.90, vif_threshold=10.0,
                 subject_norm=False, skew_threshold=1.0):
        self.decorrelate, self.scale = decorrelate, scale
        self.corr_threshold, self.vif_threshold = corr_threshold, vif_threshold
        self.subject_norm, self.skew_threshold = subject_norm, skew_threshold

    # ---- stateless pieces given fitted parameters
    def _log(self, X):
        X = X.copy()
        for c in self.log_cols_:
            X[c] = np.log1p(np.clip(X[c], 0, None) / self.log_scale_[c])
        return X

    @staticmethod
    def _subject_standardise(X, subjects):
        g = X.groupby(subjects.to_numpy())
        return (X - g.transform("mean")) / g.transform("std").replace(0, 1)

    def _base(self, df):
        X = df[self.features_].astype(float).fillna(self.median_)
        X = self._log(X)
        if self.subject_norm:
            X = self._subject_standardise(X, df[SUBJECT_COL])
        return X

    # ---- fit
    def fit(self, df: pd.DataFrame):
        feats = feature_columns(df)
        X = df[feats].astype(float)
        self.median_ = X.median()
        X = X.fillna(self.median_)
        self.features_ = [c for c in feats if X[c].std() > 0]            # constant columns carry no information
        X = X[self.features_]
        skew = X.skew()
        self.log_cols_ = [c for c in self.features_ if X[c].min() >= 0 and skew[c] > self.skew_threshold]
        self.log_scale_ = {c: float(X.loc[X[c] > 0, c].median()) if (X[c] > 0).any() else 1.0 for c in self.log_cols_}
        X = self._base(df)
        self.abs_corr_ = X.corr().abs().fillna(0)
        self.f_stat_ = (pd.Series(f_classif(X, df[LABEL_COL])[0], index=self.features_)
                        if LABEL_COL in df else pd.Series(1.0, index=self.features_))
        self.vif_all_ = vif_from_corr(X.corr().fillna(0))
        self.clusters_ = None
        if self.decorrelate:
            self.selected_ = self._select(X)
        else:
            self.selected_ = list(self.features_)
        corr_sel = X[self.selected_].corr().fillna(0)
        self.vif_table_ = vif_from_corr(corr_sel)
        self.scaler_ = StandardScaler().fit(X[self.selected_]) if self.scale else None
        return self

    def _select(self, X):
        """1) average-linkage clustering on 1-|corr|, cut at corr_threshold, keep the most stage-informative
        feature (highest ANOVA F) per cluster; 2) drop the highest-VIF feature until all VIF <= threshold."""
        dist = 1 - self.abs_corr_.to_numpy()
        np.fill_diagonal(dist, 0)
        link = linkage(squareform(np.clip((dist + dist.T) / 2, 0, None), checks=False), method="average")
        labels = fcluster(link, t=1 - self.corr_threshold, criterion="distance")
        self.clusters_ = pd.Series(labels, index=self.features_, name="cluster")
        keep = [self.f_stat_[self.clusters_.index[self.clusters_ == k]].idxmax() for k in np.unique(labels)]
        corr = X[keep].corr().fillna(0)
        while len(keep) > 2:
            vif = vif_from_corr(corr.loc[keep, keep])
            if vif.max() <= self.vif_threshold:
                break
            keep.remove(vif.idxmax())
        return keep

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self._base(df)[self.selected_]
        if self.scaler_ is not None:
            X = pd.DataFrame(self.scaler_.transform(X), index=df.index, columns=self.selected_)
        return X

    def magnitude_report(self, df: pd.DataFrame, label: str) -> pd.DataFrame:
        """Sanity check on held-out data after the fitted pipeline: are values in a range the fit has seen?"""
        raw = df[self.features_].astype(float)
        Z = self.transform(df)
        return pd.DataFrame([{"set": label, "rows": len(df), "n_features": Z.shape[1],
                              "cells_imputed": int(raw.isna().sum().sum()),
                              "non_finite_after": int((~np.isfinite(Z.to_numpy())).sum()),
                              "max_abs_z": round(float(np.abs(Z.to_numpy()).max()), 2),
                              "cells_abs_z_gt_6": int((np.abs(Z.to_numpy()) > 6).sum())}])


def drop_list_stability(preps: list) -> pd.DataFrame:
    """Which features were dropped, and in how many folds. A stable list means the selection is not an artefact."""
    feats = preps[0].features_
    kept = pd.DataFrame({f"fold {k}": [f in p.selected_ for f in feats] for k, p in enumerate(preps)}, index=feats)
    out = pd.DataFrame({"n_folds_kept": kept.sum(axis=1), "n_folds": len(preps)})
    out["status"] = np.where(out.n_folds_kept == len(preps), "always kept",
                             np.where(out.n_folds_kept == 0, "always dropped", "unstable"))
    return out[out.status != "always kept"].sort_values("n_folds_kept")


def add_context(Z: pd.DataFrame, df: pd.DataFrame, windows=(5, 21)) -> pd.DataFrame:
    """Centered rolling means over `windows` epochs computed WITHIN contiguous recording segments only."""
    seg = pd.Series(segment_ids(df), index=Z.index)
    parts = [Z]
    for w in windows:
        r = Z.groupby(seg.to_numpy()).rolling(w, center=True, min_periods=1).mean()
        r = r.reset_index(level=0, drop=True).loc[Z.index]
        r.columns = [f"{c}|roll{w}" for c in Z.columns]
        parts.append(r)
    return pd.concat(parts, axis=1)


def add_position(Z: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Where in the night an epoch sits, from Epoch_ID and the recording's own length (both known at test time).
    Computed per contiguous segment. Wake clusters at the start/end, N3 early, REM later: this is hypnogram structure."""
    seg = pd.Series(segment_ids(df), index=Z.index)
    rank = seg.groupby(seg.to_numpy()).cumcount()
    n = seg.groupby(seg.to_numpy()).transform("size")
    out = Z.copy()
    out["pos_frac"] = rank / (n - 1).clip(lower=1) - 0.5
    out["pos_from_start_h"] = rank * 0.5 / 60 / 10
    out["pos_to_end_h"] = (n - 1 - rank) * 0.5 / 60 / 10
    out["pos_length_h"] = n * 0.5 / 60 / 10
    return out
