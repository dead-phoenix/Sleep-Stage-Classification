"""Final fit on ALL training subjects, saved bundle, and the Kaggle file writer."""
import joblib
import pandas as pd

from .crf import CRFStager
from .io import ARTIFACTS, LABEL_COL, ROW_COL

BUNDLE_PATH = ARTIFACTS / "final_crf.joblib"


def fit_final(train: pd.DataFrame, params: dict, path=BUNDLE_PATH, model_cls=CRFStager):
    """Fit the selected configuration on every training subject (preprocessing included) and save it."""
    model = model_cls(**params).fit(train)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return model


def load_final(path=BUNDLE_PATH) -> CRFStager:
    return joblib.load(path)


def write_submission(model: CRFStager, test: pd.DataFrame, sample_path: str, out_path: str = "./submission.csv") -> pd.DataFrame:
    """Decode every test recording separately and write the file in the order and with the columns of the sample."""
    sample = pd.read_csv(sample_path)
    pred = pd.Series(model.predict(test), index=test[ROW_COL].to_numpy())
    id_col, label_col = sample.columns[0], sample.columns[1]
    sub = pd.DataFrame({id_col: sample[id_col], label_col: pred.reindex(sample[id_col]).to_numpy()})
    assert sub[label_col].notna().all(), "some Row_IDs in the sample have no prediction"
    assert len(sub) == len(sample) == len(test)
    sub.to_csv(out_path, index=False)
    return sub
