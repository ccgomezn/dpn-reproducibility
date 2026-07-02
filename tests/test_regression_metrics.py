"""Tests for regression metrics (RMSE, Gaussian NLL, Gaussian CRPS) and the
Auto-MPG continuous-target regression loader (load_auto_mpg_regression).

The loader is called DIRECTLY (not via load_dataset()/split_data()): both
load_dataset() (np.bincount class-balance print) and split_data()
(stratify=y) assume a classification target and raise on a continuous float
y. This keeps this task self-contained regardless of when/if a generic
regression path is added to load_dataset/split_data.

Skips the loader test gracefully if the dataset is unavailable offline (no
local auto-mpg.data cache and no network).
"""

import os
os.environ.setdefault("KERAS_BACKEND", "torch")

import sys
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

EXAMPLES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXAMPLES_DIR)

from experiment_utils.metrics import (
    regression_rmse, gaussian_nll, gaussian_crps, compute_regression_metrics,
)
from experiment_utils.data_loaders import load_auto_mpg_regression


def test_rmse_matches_manual():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 5.0])   # errors 0,0,2 -> mse=4/3
    assert regression_rmse(y_true, y_pred) == pytest.approx(np.sqrt(4.0 / 3.0))


def test_rmse_perfect_prediction_is_zero():
    y = np.array([1.0, 2.0, 3.0])
    assert regression_rmse(y, y) == pytest.approx(0.0)


def test_gaussian_nll_matches_scipy_logpdf():
    y_true = np.array([0.5, -1.0, 2.0])
    mu = np.array([0.0, 0.0, 1.0])
    sigma = 1.5
    expected = float(-np.mean(norm.logpdf(y_true, loc=mu, scale=sigma)))
    assert gaussian_nll(y_true, mu, sigma) == pytest.approx(expected, rel=1e-6)


def test_crps_perfect_prediction_shrinks_with_sigma():
    # y == mu: CRPS = sigma*(2*phi(0) - 1/sqrt(pi))
    y = np.array([3.0]); mu = np.array([3.0])
    c_small = gaussian_crps(y, mu, 0.1)
    c_large = gaussian_crps(y, mu, 1.0)
    assert c_small < c_large
    # closed-form value at z=0: sigma*(2*phi(0) - 1/sqrt(pi))
    z0 = 2 * norm.pdf(0.0) - 1.0 / np.sqrt(np.pi)
    assert gaussian_crps(y, mu, 1.0) == pytest.approx(1.0 * z0, rel=1e-6)
    assert gaussian_crps(y, mu, 1.0) == pytest.approx(0.2336, abs=1e-4)


def test_compute_regression_metrics_keys():
    y = np.array([1.0, 2.0, 3.0]); mu = np.array([1.1, 1.9, 3.2])
    m = compute_regression_metrics(y, mu, sigma=0.5)
    assert set(m.keys()) == {'rmse', 'gaussian_nll', 'crps'}
    assert m['rmse'] > 0 and m['gaussian_nll'] > 0 and m['crps'] > 0


def _load_regression_or_skip():
    try:
        return load_auto_mpg_regression()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"auto-mpg dataset unavailable: {e}")


def test_auto_mpg_regression_loader_continuous_target():
    # Call the loader DIRECTLY: load_dataset()/split_data() crash on a float
    # target (np.bincount + stratify).
    data = _load_regression_or_skip()
    assert data['y'].dtype.kind == 'f'          # continuous target
    assert data['y'].std() > 1.0                # real MPG spread, not binarized 0/1
    assert set(np.unique(data['y']).tolist()) != {0.0, 1.0}
    assert data.get('y_dim', 1) == 1

    # Leak-free RAW+spec loader contract (matches load_auto_mpg / Task 3):
    # raw pandas.DataFrame + spec, no scaling/encoding performed here.
    assert isinstance(data['X_raw'], pd.DataFrame)
    assert set(data['spec']['cont_features']) <= set(data['X_raw'].columns)
    assert set(data['spec']['disc_features']) <= set(data['X_raw'].columns)
    assert data['cont_dim'] == len(data['spec']['cont_features'])

    # Continuous features returned RAW (not standardized in the loader).
    cont_vals = data['X_raw'][data['spec']['cont_features']].astype(float).values
    assert not np.allclose(cont_vals.mean(axis=0), 0.0, atol=1e-6)


def test_auto_mpg_regression_same_features_as_classification_variant():
    data = _load_regression_or_skip()
    assert data['spec']['cont_features'] == [
        'cylinders', 'displacement', 'horsepower', 'weight',
        'acceleration', 'model_year',
    ]
    assert data['spec']['disc_features'] == ['origin']
    assert len(data['y']) == len(data['X_raw'])
