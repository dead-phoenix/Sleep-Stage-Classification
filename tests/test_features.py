from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sleepcrf.features import FoldPreprocessor, drop_list_stability, iterative_vif, select_log_columns


def synthetic_split(seed=0, n_subjects=4, n_epochs=150):
    rng = np.random.default_rng(seed)
    n = n_subjects * n_epochs
    abs_power = rng.lognormal(mean=2.0, sigma=1.0, size=n)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    return pd.DataFrame({
        "Row_ID": np.arange(1, n + 1),
        "Subject_ID": np.repeat(np.arange(1, n_subjects + 1), n_epochs),
        "Recording_ID": 1,
        "Epoch_ID": np.tile(np.arange(1, n_epochs + 1), n_subjects),
        "PSD_Abs_Alpha": abs_power,
        "DWT_cD3_TeagerEnergy": abs_power * 1.01 + rng.normal(scale=1e-3, size=n),
        "DWT_cD1_Skewness": x1,
        "DWT_cD2_Kurtosis": x2,
        "DWT_cD3_Kurtosis": x1 + x2 + rng.normal(scale=0.05, size=n),
        "DWT_cD1_HjorthMobility": rng.uniform(1.0, 2.0, size=n),
        "Sleep Stage": "N2",
    })


def test_log_columns_need_name_pattern_non_negativity_and_skew():
    X = synthetic_split().drop(columns=["Row_ID", "Subject_ID", "Recording_ID", "Epoch_ID", "Sleep Stage"])
    X["Mystery_Feature"] = X["PSD_Abs_Alpha"]
    assert select_log_columns(X) == ["PSD_Abs_Alpha", "DWT_cD3_TeagerEnergy"]


def test_correlated_pair_keeps_the_interpretable_psd_member():
    pre = FoldPreprocessor(decorrelate=True, scale=True).fit(synthetic_split())
    assert "PSD_Abs_Alpha" in pre.selected_
    assert "DWT_cD3_TeagerEnergy" in pre.dropped_


def test_iterative_vif_removes_a_linear_combination():
    pre = FoldPreprocessor(decorrelate=True, scale=True).fit(synthetic_split())
    assert len(pre.vif_dropped_) == 1
    assert pre.vif_table_.max() < 10


def test_vif_drops_the_less_preferred_feature_before_psd_abs():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=500), rng.normal(size=500)
    X = pd.DataFrame({
        "PSD_Abs_Alpha": a + b + rng.normal(scale=0.01, size=500),
        "DWT_cD1_Skewness": a,
        "DWT_cD2_TeagerEnergy": b,
    })
    kept, dropped, table = iterative_vif(X)
    assert dropped == ["DWT_cD2_TeagerEnergy"]
    assert "PSD_Abs_Alpha" in kept
    assert table.max() < 10


def test_extra_columns_are_added_to_the_feature_set():
    df = synthetic_split().assign(System_Calibration_Code=1.5)
    assert "System_Calibration_Code" not in FoldPreprocessor().fit(df).columns_
    with_code = FoldPreprocessor(extra_columns=["System_Calibration_Code"]).fit(df)
    assert "System_Calibration_Code" in with_code.transform(df).columns


def test_transform_reuses_training_state_only():
    train, val = synthetic_split(seed=0), synthetic_split(seed=1)
    val["DWT_cD1_Skewness"] += 100.0
    val.loc[0, "DWT_cD2_Kurtosis"] = np.nan
    pre = FoldPreprocessor(log_transform=False).fit(train)
    medians = pre.medians_.copy()
    out = pre.transform(val)
    assert pre.medians_.equals(medians)
    assert out.loc[0, "DWT_cD2_Kurtosis"] == pytest.approx(medians["DWT_cD2_Kurtosis"])


def test_scaler_is_fitted_on_training_rows():
    train, val = synthetic_split(seed=0), synthetic_split(seed=1)
    val["DWT_cD1_Skewness"] += 100.0
    pre = FoldPreprocessor(scale=True).fit(train)
    assert pre.transform(train)["DWT_cD1_Skewness"].mean() == pytest.approx(0.0, abs=1e-9)
    assert pre.transform(val)["DWT_cD1_Skewness"].mean() > 50


def test_magnitude_guard_flags_and_replaces_huge_values():
    train, val = synthetic_split(seed=0), synthetic_split(seed=1)
    val.loc[10, "DWT_cD1_HjorthMobility"] = 1e12
    pre = FoldPreprocessor(log_transform=False).fit(train)
    report = pre.magnitude_report(val, "val")
    assert report[["column", "count"]].values.tolist() == [["DWT_cD1_HjorthMobility", 1]]
    assert pre.transform(val).loc[10, "DWT_cD1_HjorthMobility"] < 2.0
    assert pre.magnitude_report(train, "train").empty


def test_per_recording_standardise_centres_each_recording():
    df = synthetic_split()
    pre = FoldPreprocessor(log_transform=False, per_recording_standardise=True).fit(df)
    means = pre.transform(df).groupby(df["Subject_ID"]).mean()
    assert np.allclose(means.to_numpy(), 0.0, atol=1e-9)


def test_drop_list_stability_separates_every_fold_from_some():
    folds = [SimpleNamespace(dropped_=["a", "b"]), SimpleNamespace(dropped_=["a"]), SimpleNamespace(dropped_=["a", "c"])]
    table = drop_list_stability(folds)
    assert table.values.tolist() == [["a", 3, "every fold"], ["b", 1, "some folds"], ["c", 1, "some folds"]]
