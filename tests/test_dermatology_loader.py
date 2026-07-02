"""Tests for load_dermatology(): UCI Dermatology (6-class, mixed-type),
leak-free loader contract (RAW + spec, per the Task 3 refactor).

Skips gracefully if the dataset is unavailable offline (no local
dermatology.data cache and no network).
"""

import os
os.environ["KERAS_BACKEND"] = "torch"

import sys
import numpy as np
import pandas as pd
import pytest

EXAMPLES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXAMPLES_DIR)

from experiment_utils.data_loaders import load_dataset, split_data


def _load_or_skip():
    try:
        return load_dataset('dermatology')
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"dermatology dataset unavailable: {e}")


def test_dermatology_registered_and_returns_raw_and_spec():
    data = _load_or_skip()
    n = len(data['y'])
    assert n > 300  # ~366 rows (fewer if Age '?' rows dropped)

    # RAW + spec contract (Task 3 leak-free refactor): loaders return a raw
    # DataFrame plus a spec dict; they do NOT scale/encode.
    assert isinstance(data['X_raw'], pd.DataFrame)
    assert len(data['X_raw']) == n
    assert set(data['spec']['cont_features']) <= set(data['X_raw'].columns)
    assert set(data['spec']['disc_features']) <= set(data['X_raw'].columns)

    # Age is the only continuous feature; 33 clinical/histopathological
    # ordinal scores are discrete (one-hot expanded via full_disc_vocab).
    assert data['cont_dim'] == 1
    assert len(data['spec']['disc_features']) == 33
    assert data['disc_dim'] > 30
    assert data['cont_dim'] == len(data['spec']['cont_features'])


def test_dermatology_is_six_class_zero_indexed():
    data = _load_or_skip()
    classes = np.unique(data['y'])
    assert set(classes.tolist()) == set(range(6))  # 0..5, six classes
    assert data['y'].dtype.kind in ('i', 'u')


def test_dermatology_preprocessing_is_leak_free():
    """StandardScaler must be fit on the train fold only: load_dataset returns
    RAW continuous features (Age), and split_data() fits the scaler per-fold
    via fit_preprocessor/transform. Train-fold Age has ~zero mean after
    standardization; the test fold is standardized with train statistics, so
    its per-fold mean is generally != 0."""
    data = _load_or_skip()
    split = split_data(data, seed=42, test_size=0.2)

    train_mean = split['X_cont_train'].mean(axis=0)
    assert np.allclose(train_mean, 0.0, atol=1e-6)
    # A leak-free pipeline does NOT force the test fold to zero mean.
    test_mean = split['X_cont_test'].mean(axis=0)
    assert not np.allclose(test_mean, 0.0, atol=1e-6)

    # Full split contract (unchanged keys) + one-hot width stability.
    assert split['X_disc_train'].shape[1] == data['disc_dim']
    assert split['X_disc_test'].shape[1] == data['disc_dim']
    assert split['X_combined_train'].shape[1] == data['cont_dim'] + data['disc_dim']
