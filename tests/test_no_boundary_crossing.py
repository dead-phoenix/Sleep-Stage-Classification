import numpy as np
import pandas as pd

from sleepcrf.features import add_lag_features
from sleepcrf.validation import same_stage_probability


def recording(subject, recording_id, stage, n_epochs=3):
    return pd.DataFrame({
        "Subject_ID": subject,
        "Recording_ID": recording_id,
        "Epoch_ID": range(1, n_epochs + 1),
        "Sleep Stage": stage,
    })


def test_lagged_labels_never_pair_epochs_from_different_recordings():
    df = pd.concat([recording(1, 1, "W"), recording(1, 2, "N2"), recording(2, 1, "N3")], ignore_index=True)
    probabilities = same_stage_probability(df, max_lag=2)
    assert probabilities.tolist() == [1.0, 1.0]


def test_lags_longer_than_a_recording_produce_no_pairs():
    df = pd.concat([recording(1, 1, "W"), recording(1, 2, "N2")], ignore_index=True)
    probabilities = same_stage_probability(df, max_lag=3)
    assert pd.isna(probabilities.loc[3])


def test_lag_features_are_nan_at_recording_edges():
    df = pd.concat([recording(1, 1, "W"), recording(1, 2, "N2")], ignore_index=True)
    df["Signal"] = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]
    lagged = add_lag_features(df, ["Signal"], offsets=(-2, -1, 1, 2))
    nan = np.nan
    assert np.array_equal(lagged["Signal_lag1"], [nan, 1.0, 2.0, nan, 10.0, 20.0], equal_nan=True)
    assert np.array_equal(lagged["Signal_lag2"], [nan, nan, 1.0, nan, nan, 10.0], equal_nan=True)
    assert np.array_equal(lagged["Signal_lead1"], [2.0, 3.0, nan, 20.0, 30.0, nan], equal_nan=True)
    assert np.array_equal(lagged["Signal_lead2"], [3.0, nan, nan, 30.0, nan, nan], equal_nan=True)
