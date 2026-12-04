"""Two-stage model: gradient boosting (stage 1) feeds a linear-chain CRF (stage 2).

Stage 1 gives each epoch a vector of class log-probabilities. Stage 2 is the same shallow CRF, but its emission features
are those log-probabilities and their rolling means over neighbouring epochs; it learns how far to trust stage 1 and
learns the transition matrix A. Stage 2 is trained on OUT-OF-FOLD stage-1 probabilities (inner subject-grouped folds),
so it never learns from probabilities of subjects that stage 1 had trained on."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .crf import CRFStager
from .features import add_context, add_position
from .io import STAGES, SUBJECT_COL
from .models import make_hgb


class ScoreCRF(CRFStager):
    def __init__(self, c1=0.0, c2=0.1, max_iter=100, windows=(5, 21), alpha=0.0, mode="marginal", position=False):
        super().__init__(c1=c1, c2=c2, max_iter=max_iter, context=False, alpha=alpha, mode=mode)
        self.score_windows, self.use_position = windows, position

    def _XS(self, df, logp):
        X = add_context(logp, df, self.score_windows)
        return add_position(X, df) if self.use_position else X

    def _scaled(self, df, logp, fit=False):
        X = self._XS(df, logp)
        if fit:
            self.scaler2_ = StandardScaler().fit(X)         # raw log-probabilities reach -14: L-BFGS needs unit scale
        return pd.DataFrame(self.scaler2_.transform(X), index=X.index, columns=X.columns)

    def fit_scores(self, df, logp):
        return self._fit_chain(self._scaled(df, logp, fit=True), df)

    def emissions_scores(self, df, logp):
        return self._emit_from_X(self._scaled(df, logp))


class StackedStager:
    def __init__(self, stage1_kw=None, c1=0.0, c2=0.1, alpha=0.0, mode="marginal", inner_folds=2,
                 score_windows=(5, 21), position=False, max_iter=100):
        self.stage1_kw = stage1_kw or dict(context=True, windows=(5, 21), position=True)
        self.crf_kw = dict(c1=c1, c2=c2, alpha=alpha, mode=mode, windows=score_windows, position=position, max_iter=max_iter)
        self.inner_folds = inner_folds

    @staticmethod
    def _logp(model, df):
        P = model.predict_proba(df)
        cols = [list(model.estimator.classes_).index(s) for s in STAGES]
        return pd.DataFrame(np.log(np.clip(P[:, cols], 1e-6, 1)), index=df.index, columns=[f"lp_{s}" for s in STAGES])

    def fit(self, df):
        oof = pd.DataFrame(index=df.index, columns=[f"lp_{s}" for s in STAGES], dtype=float)
        for tr, va in GroupKFold(self.inner_folds).split(df, groups=df[SUBJECT_COL]):
            oof.iloc[va] = self._logp(make_hgb(**self.stage1_kw).fit(df.iloc[tr]), df.iloc[va]).to_numpy()
        self.stage1_ = make_hgb(**self.stage1_kw).fit(df)
        self.crf_ = ScoreCRF(**self.crf_kw).fit_scores(df, oof)
        return self

    def _E(self, df):
        return self.crf_.emissions_scores(df, self._logp(self.stage1_, df))

    def decode(self, df, mode=None, alpha=None, E=None):
        return self.crf_.decode(df, mode, alpha, E=self._E(df) if E is None else E)

    def predict(self, df):
        return self.decode(df)

    def confidence(self, df, alpha=None):
        return self.crf_.confidence(df, alpha, E=self._E(df))

    @property
    def transition_matrix_(self):
        return self.crf_.transition_matrix_
