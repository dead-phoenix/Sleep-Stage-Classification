"""Shallow linear-chain CRF (sklearn-crfsuite) with readable transition matrix and our own decoders.

Score of a label path y over one contiguous recording segment:
    sum_t  w[y_t] . x_t   +   sum_t  A[y_{t-1}, y_t]
w = emission weights (state features), A = 5x5 transition scores. Training is one crfsuite L-BFGS fit on whole
recordings; decoding is done here from (E, A) so that the transition layer can be switched off (argmax of E),
or run as Viterbi (best path) or forward-backward (per-epoch marginals) on identical parameters.
"""
import numpy as np
import pandas as pd
import sklearn_crfsuite
from scipy.special import logsumexp

from .features import FoldPreprocessor, add_context, add_position
from .io import LABEL_COL, REC_KEYS, STAGES
from .validation import segment_ids


def viterbi(E: np.ndarray, A: np.ndarray) -> np.ndarray:
    T, K = E.shape
    delta, back = np.empty((T, K)), np.zeros((T, K), dtype=int)
    delta[0] = E[0]
    for t in range(1, T):
        cand = delta[t - 1][:, None] + A
        back[t] = cand.argmax(0)
        delta[t] = cand.max(0) + E[t]
    path = np.empty(T, dtype=int)
    path[-1] = delta[-1].argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def marginals(E: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Sum-product on the chain (forward-backward in log space): P(y_t = k | x_1..T)."""
    T, K = E.shape
    la, lb = np.empty((T, K)), np.zeros((T, K))
    la[0] = E[0]
    for t in range(1, T):
        la[t] = E[t] + logsumexp(la[t - 1][:, None] + A, axis=0)
    for t in range(T - 2, -1, -1):
        lb[t] = logsumexp(A + (E[t + 1] + lb[t + 1])[None, :], axis=1)
    lp = la + lb
    return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))


class CRFStager:
    def __init__(self, c1=0.0, c2=0.1, max_iter=100, context=False, windows=(5, 21), alpha=0.0,
                 decorrelate=True, subject_norm=False, mode="marginal", position=False):
        self.c1, self.c2, self.max_iter, self.context, self.windows = c1, c2, max_iter, context, windows
        self.alpha, self.mode, self.position = alpha, mode, position
        self.pre_kw = dict(decorrelate=decorrelate, scale=True, subject_norm=subject_norm)

    def _X(self, df):
        Z = self.pre_.transform(df)
        Z = add_context(Z, df, self.windows) if self.context else Z
        return add_position(Z, df) if self.position else Z

    @staticmethod
    def _sequences(X: pd.DataFrame, seg: np.ndarray):
        cols, M = list(X.columns), X.to_numpy()
        for s in np.unique(seg):
            idx = np.flatnonzero(seg == s)
            yield idx, [{**dict(zip(cols, row)), "bias": 1.0} for row in M[idx]]

    def fit(self, df):
        self.pre_ = FoldPreprocessor(**self.pre_kw).fit(df)
        return self._fit_chain(self._X(df), df)

    def _fit_chain(self, X, df):
        seg = segment_ids(df)
        y = df[LABEL_COL].to_numpy()
        xs, ys = [], []
        for idx, seq in self._sequences(X, seg):
            xs.append(seq); ys.append(list(y[idx]))
        self.crf_ = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=self.c1, c2=self.c2, max_iterations=self.max_iter,
                                         all_possible_transitions=True).fit(xs, ys)
        self.attrs_ = list(X.columns) + ["bias"]
        W = np.zeros((len(self.attrs_), len(STAGES)))
        pos, lab = {a: i for i, a in enumerate(self.attrs_)}, {s: i for i, s in enumerate(STAGES)}
        for (a, s), w in self.crf_.state_features_.items():
            W[pos[a], lab[s]] = w
        self.W_ = W
        A = np.zeros((5, 5))
        for (a, b), w in self.crf_.transition_features_.items():
            A[lab[a], lab[b]] = w
        self.A_ = A
        prior = df[LABEL_COL].value_counts(normalize=True).reindex(STAGES).fillna(1e-6)
        self.log_prior_ = np.log(prior.to_numpy())
        return self

    @property
    def transition_matrix_(self) -> pd.DataFrame:
        return pd.DataFrame(self.A_, index=STAGES, columns=STAGES)

    def _emit_from_X(self, X: pd.DataFrame) -> np.ndarray:
        X = X.to_numpy()
        return np.hstack([X, np.ones((len(X), 1))]) @ self.W_

    def emissions(self, df) -> np.ndarray:
        return self._emit_from_X(self._X(df))

    def decode(self, df, mode=None, alpha=None, E=None):
        """mode: 'argmax' (emissions only, NO transition layer), 'viterbi' (best path), 'marginal' (per-epoch argmax of
        forward-backward marginals). alpha shifts emissions by -alpha*log(class prior) to counter class imbalance."""
        mode = mode or self.mode
        alpha = self.alpha if alpha is None else alpha
        E = (self.emissions(df) if E is None else E) - alpha * self.log_prior_
        seg = segment_ids(df)
        out = np.empty(len(df), dtype=int)
        for s in np.unique(seg):
            idx = np.flatnonzero(seg == s)
            if mode == "argmax":
                out[idx] = E[idx].argmax(1)
            elif mode == "viterbi":
                out[idx] = viterbi(E[idx], self.A_)
            elif mode == "marginal":
                out[idx] = marginals(E[idx], self.A_).argmax(1)
            else:
                raise ValueError(mode)
        return np.array(STAGES)[out]

    def predict(self, df):
        return self.decode(df)

    def confidence(self, df, alpha=None, E=None) -> np.ndarray:
        """Posterior probability (forward-backward) of the Viterbi label of each epoch."""
        alpha = self.alpha if alpha is None else alpha
        E = (self.emissions(df) if E is None else E) - alpha * self.log_prior_
        seg = segment_ids(df)
        conf = np.empty(len(df))
        for s in np.unique(seg):
            idx = np.flatnonzero(seg == s)
            conf[idx] = marginals(E[idx], self.A_).max(1)
        return conf


def empirical_transition_matrix(df: pd.DataFrame, pseudo: float = 1.0):
    """Counts of (stage_t -> stage_t+1) WITHIN contiguous recording segments only. Returns (counts, P, logP)."""
    seg = segment_ids(df)
    y = df[LABEL_COL].to_numpy()
    same = seg[1:] == seg[:-1]
    counts = pd.crosstab(pd.Series(y[:-1][same], name="from"), pd.Series(y[1:][same], name="to")).reindex(index=STAGES, columns=STAGES, fill_value=0)
    P = (counts + pseudo).div((counts + pseudo).sum(axis=1), axis=0)
    return counts, P, np.log(P)


def tune_crf(df, folds, grid, alphas=(0.0, 0.05, 0.1, 0.2, 0.3), decode_mode="marginal", **fixed) -> pd.DataFrame:
    """Grid over (c1, c2). Each (c1, c2) is fitted once per fold; alpha only changes DECODING so it is swept for free."""
    from .evaluation import macro_f1
    rows = []
    for c1, c2 in grid:
        sc = {a: [] for a in alphas}
        for tr, va in folds:
            m = CRFStager(c1=c1, c2=c2, **fixed).fit(df.iloc[tr])
            val = df.iloc[va]
            E = m.emissions(val)
            for a in alphas:
                sc[a].append(macro_f1(val[LABEL_COL], m.decode(val, decode_mode, alpha=a, E=E)))
        for a in alphas:
            rows.append({"c1": c1, "c2": c2, "alpha": a, "macro_f1_mean": np.mean(sc[a]), "macro_f1_sd": np.std(sc[a], ddof=1)})
        print(f"c1={c1} c2={c2} done")
    return pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
