"""Dataset overview tables (Appendix C step 1)."""
import pandas as pd

from .io import EPOCH_COL, LABEL_COL, REC_KEYS, STAGES, SUBJECT_COL


def dataset_overview(df: pd.DataFrame) -> pd.DataFrame:
    n_ep = df.groupby(REC_KEYS).size()
    return pd.DataFrame({"subjects": [df[SUBJECT_COL].nunique()], "recordings": [len(n_ep)], "epochs": [len(df)],
                         "epochs/recording (min, median, max)": [f"{n_ep.min()}, {int(n_ep.median())}, {n_ep.max()}"]})


def class_balance(df: pd.DataFrame) -> pd.DataFrame:
    """Overall stage share and its spread ACROSS SUBJECTS: how unequal the people are."""
    per = pd.crosstab(df[SUBJECT_COL], df[LABEL_COL], normalize="index")[STAGES]
    return pd.DataFrame({"overall": df[LABEL_COL].value_counts(normalize=True).reindex(STAGES),
                         "subject min": per.min(), "subject median": per.median(), "subject max": per.max()}).round(3)
