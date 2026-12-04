import logging

import numpy as np
import pandas as pd
import pytest

from sleepcrf.io import STAGES
from sleepcrf.validation import (
    assert_no_subject_overlap,
    check_epoch_contiguity,
    fold_indices,
    load_folds,
    make_folds,
    same_stage_probability,
    save_folds,
)

BLOCK_LENGTH = 10


def block_labels(n_epochs, offset):
    return [STAGES[(offset + i // BLOCK_LENGTH) % len(STAGES)] for i in range(n_epochs)]


def synthetic_cohort(n_subjects=20, n_epochs=60):
    recordings = []
    for subject in range(1, n_subjects + 1):
        for recording in (1, 2):
            recordings.append(pd.DataFrame({
                "Subject_ID": subject,
                "Recording_ID": recording,
                "Epoch_ID": np.arange(1, n_epochs + 1),
                "Sleep Stage": block_labels(n_epochs, offset=subject + recording),
            }))
    return pd.concat(recordings, ignore_index=True)


def test_folds_never_share_a_subject():
    df = synthetic_cohort()
    folds = fold_indices(df, make_folds(df))
    assert len(folds) == 5
    assert_no_subject_overlap(df, folds)


def test_both_recordings_of_a_subject_land_in_the_same_fold():
    df = synthetic_cohort()
    subject_folds = make_folds(df)
    for _, val_idx in fold_indices(df, subject_folds):
        val = df.iloc[val_idx]
        assert (val.groupby("Subject_ID")["Recording_ID"].nunique() == 2).all()


def test_every_row_is_validated_exactly_once():
    df = synthetic_cohort()
    val_rows = np.concatenate([val for _, val in fold_indices(df, make_folds(df))])
    assert np.array_equal(np.sort(val_rows), np.arange(len(df)))


def test_same_seed_gives_same_folds_and_round_trips_to_disk(tmp_path):
    df = synthetic_cohort()
    subject_folds = make_folds(df, seed=1)
    assert subject_folds.equals(make_folds(df, seed=1))
    path = str(tmp_path / "folds.csv")
    save_folds(subject_folds, path)
    assert load_folds(path).equals(subject_folds)


def test_overlap_check_rejects_a_leaky_split():
    df = synthetic_cohort(n_subjects=2)
    leaky = [(np.arange(0, 90), np.arange(90, 240))]
    with pytest.raises(ValueError):
        assert_no_subject_overlap(df, leaky)


def test_fold_indices_rejects_unassigned_subjects():
    df = synthetic_cohort(n_subjects=3)
    with pytest.raises(ValueError):
        fold_indices(df, pd.Series({1: 0, 2: 1}))


def test_epoch_gap_raises_on_train_and_warns_on_test(caplog):
    df = synthetic_cohort(n_subjects=2)
    gappy = df.drop(index=5)
    assert check_epoch_contiguity(df) == []
    with pytest.raises(ValueError):
        check_epoch_contiguity(gappy, strict=True)
    with caplog.at_level(logging.WARNING):
        assert check_epoch_contiguity(gappy, strict=False) == [(1, 1)]
    assert "Epoch_ID" in caplog.text


def test_same_stage_probability_decreases_with_lag():
    n_epochs = 60
    n_block_changes = n_epochs // BLOCK_LENGTH - 1
    probabilities = same_stage_probability(synthetic_cohort(n_epochs=n_epochs), max_lag=BLOCK_LENGTH)
    expected = [1 - n_block_changes * k / (n_epochs - k) for k in range(1, BLOCK_LENGTH + 1)]
    assert probabilities.to_numpy() == pytest.approx(expected, rel=1e-12)
    assert probabilities.is_monotonic_decreasing


def test_same_stage_probability_requires_time_order():
    with pytest.raises(ValueError):
        same_stage_probability(synthetic_cohort().sample(frac=1, random_state=0))
