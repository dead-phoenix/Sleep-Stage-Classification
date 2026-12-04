import os

import numpy as np
import pandas as pd
import pytest

from sleepcrf.cleaning import (
    MagnitudeGuard,
    clean_stateless,
    detect_corruption,
    identity_mask,
    interpolate_within_recording,
    range_mask,
    reconstruct_from_identity,
    sentinel_mask,
)
from sleepcrf.io import ORDER_KEY, feature_columns, load_test, load_train

REL_POWER = {"Delta": 0.4, "Theta": 0.3, "Gamma": 0.2}
TOTAL_POWER = 10.0


def synthetic_recording(subject, recording, n_epochs, start_row=1):
    df = pd.DataFrame({
        "Row_ID": np.arange(start_row, start_row + n_epochs),
        "Epoch_ID": np.arange(1, n_epochs + 1),
        "Subject_ID": subject,
        "Recording_ID": recording,
        "System_Calibration_Code": 1.5,
    })
    for band, rel in REL_POWER.items():
        df[f"PSD_Abs_{band}"] = rel * TOTAL_POWER
        df[f"PSD_Rel_{band}"] = rel
    df["DWT_cD1_HiguchiFD"] = 2.5
    df["DWT_cD1_Skewness"] = -1.5
    df["DWT_cD1_PetrosianFD"] = 1.0446
    df["Sleep Stage"] = "N2"
    return df


def numeric_features(df):
    return df[feature_columns(df)].astype(float)


def flagged_cells(records, rule):
    return {r["column"]: r["count"] for r in records if r["rule"] == rule}


def test_unseen_column_with_sentinel_string_and_out_of_range_is_caught():
    df = synthetic_recording(1, 1, 6)
    df["Novel_Rel_Power"] = pd.Series([0.2, -9999, "BAD_ELECTRODE", 1.7, 0.3, 0.25], dtype=object)
    X, records = detect_corruption(df, feature_columns(df), "synthetic")
    assert flagged_cells(records, "string") == {"Novel_Rel_Power": 1}
    assert flagged_cells(records, "sentinel") == {"Novel_Rel_Power": 1}
    assert flagged_cells(records, "range") == {"Novel_Rel_Power": 1}
    assert X["Novel_Rel_Power"].isna().tolist() == [False, True, True, True, False, False]


def test_sentinel_list_is_a_parameter():
    X = pd.DataFrame({"Any_Feature": [1.0, -555.0, 555.0, 999.0]})
    assert sentinel_mask(X, sentinels=(555,))["Any_Feature"].tolist() == [False, True, True, False]


def test_range_rules_use_name_patterns():
    X = pd.DataFrame({
        "New_TeagerEnergy": [-0.1, 0.0],
        "New_Sample_Entropy": [-1.0, 1.0],
        "New_HjorthMobility": [-1.0, 0.5],
        "New_KatzFD": [0.99, 1.0],
        "PSD_Rel_New": [1.01, 0.0],
    })
    assert range_mask(X).to_numpy().tolist() == [[True] * 5, [False] * 5]


def test_hjorth_mobility_is_bounded_by_two_but_complexity_is_not():
    X = pd.DataFrame({"New_HjorthMobility": [1.9, 2.5], "New_HjorthComplexity": [1.9, 2.5]})
    mask = range_mask(X)
    assert mask["New_HjorthMobility"].tolist() == [False, True]
    assert not mask["New_HjorthComplexity"].any()


def test_expected_feature_quirks_are_not_flagged():
    df = synthetic_recording(1, 1, 5)
    _, records = detect_corruption(df, feature_columns(df), "synthetic")
    assert records == []


def test_identity_flags_only_the_odd_band_including_unseen_bands():
    X = numeric_features(synthetic_recording(1, 1, 4))
    X.loc[2, "PSD_Abs_Gamma"] *= 1.5
    mask = identity_mask(X)
    assert mask.sum().loc[lambda s: s > 0].to_dict() == {"PSD_Abs_Gamma": 1, "PSD_Rel_Gamma": 1}
    assert mask.loc[2, "PSD_Abs_Gamma"]


def test_reconstruction_is_exact():
    X = numeric_features(synthetic_recording(1, 1, 3))
    X.loc[0, "PSD_Abs_Delta"] = np.nan
    X.loc[1, "PSD_Rel_Theta"] = np.nan
    repaired = reconstruct_from_identity(X)
    assert repaired.loc[0, "PSD_Abs_Delta"] == pytest.approx(REL_POWER["Delta"] * TOTAL_POWER, rel=1e-12)
    assert repaired.loc[1, "PSD_Rel_Theta"] == pytest.approx(REL_POWER["Theta"], rel=1e-12)


def test_reconstruction_needs_another_clean_band():
    X = numeric_features(synthetic_recording(1, 1, 2))
    X.loc[0, ["PSD_Abs_Delta", "PSD_Rel_Theta", "PSD_Rel_Gamma"]] = np.nan
    repaired = reconstruct_from_identity(X)
    assert repaired.loc[0, ["PSD_Abs_Delta", "PSD_Rel_Theta", "PSD_Rel_Gamma"]].isna().all()


def two_recordings_with_gaps_at_the_boundary():
    first = synthetic_recording(7, 1, 4)
    second = synthetic_recording(7, 2, 4, start_row=5)
    first["Signal"] = [1.0, np.nan, 3.0, np.nan]
    second["Signal"] = [np.nan, 20.0, np.nan, 40.0]
    return pd.concat([first, second], ignore_index=True)


def test_interpolation_never_crosses_recording_boundary():
    df = two_recordings_with_gaps_at_the_boundary()
    filled = interpolate_within_recording(df, ["Signal"])
    assert filled["Signal"].tolist()[:3] == [1.0, 2.0, 3.0]
    assert np.isnan(filled["Signal"].iloc[3])
    assert np.isnan(filled["Signal"].iloc[4])
    assert filled["Signal"].tolist()[5:] == [20.0, 30.0, 40.0]


def test_interpolation_leaves_gaps_longer_than_max_gap():
    df = synthetic_recording(1, 1, 10)
    df["Signal"] = [0.0, np.nan, np.nan, np.nan, 4.0, np.nan, np.nan, np.nan, np.nan, 9.0]
    filled = interpolate_within_recording(df, ["Signal"], max_gap=3)
    assert filled["Signal"].tolist()[:5] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert filled["Signal"].iloc[5:9].isna().all()


def test_clean_stateless_sorts_and_keeps_every_row():
    df = two_recordings_with_gaps_at_the_boundary().sample(frac=1, random_state=0)
    df["PSD_Abs_Theta"] = df["PSD_Abs_Theta"].astype(object)
    df.loc[df.index[0], "PSD_Abs_Theta"] = "SENSOR_ERROR"
    cleaned, report = clean_stateless(df, "synthetic")
    assert len(cleaned) == len(df)
    assert set(cleaned["Row_ID"]) == set(df["Row_ID"])
    assert cleaned[ORDER_KEY].equals(cleaned[ORDER_KEY].sort_values(ORDER_KEY).reset_index(drop=True))
    assert set(report.columns) == {"file", "column", "rule", "count"}
    assert ((report["rule"] == "repaired_identity") & (report["column"] == "PSD_Abs_Theta")).any()


def test_magnitude_guard_reuses_training_thresholds():
    train = pd.DataFrame({"Energy_X": np.linspace(1.0, 10.0, 1000)})
    test = pd.DataFrame({"Energy_X": [5.0, 2e3, 1e9]})
    guard = MagnitudeGuard(quantile=0.999, factor=100.0).fit(train)
    threshold = guard.thresholds_["Energy_X"]
    assert guard.mask(test)["Energy_X"].tolist() == [False, True, True]
    assert guard.thresholds_["Energy_X"] == threshold


@pytest.mark.skipif(not os.path.exists("data/train.csv"), reason="data/ not present")
@pytest.mark.parametrize("loader", [load_train, load_test])
def test_clean_stateless_runs_on_real_files(loader):
    raw = loader()
    cleaned, _ = clean_stateless(raw, "real")
    cols = feature_columns(cleaned)
    assert len(cleaned) == len(raw)
    assert all(pd.api.types.is_float_dtype(cleaned[c]) for c in cols)
    assert not cleaned[cols].abs().isin([999.0, 9999.0]).any().any()
