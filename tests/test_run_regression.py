import os
os.environ["KERAS_BACKEND"] = "torch"

import sys
import numpy as np
import pandas as pd
import keras
import pytest

EXAMPLES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXAMPLES_DIR)

from run_regression import (
    build_regression_encoder, run_regression_single_seed, _features,
)


def _linear_data(n=300, d=4, seed=0):
    """y = linear(X) + noise; loader-shaped dict with continuous y (single-branch)."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d).astype(np.float32)
    w = rng.randn(d)
    y = (X @ w * 3.0 + 10.0 + rng.randn(n) * 0.5).astype(float)
    return {
        'X_cont': X, 'X_disc': None, 'X_disc_raw': None,
        'X_combined': X.copy(), 'y': y, 'y_dim': 1,
        'cont_dim': d, 'disc_dim': 0,
        'cont_features': [f'c{i}' for i in range(d)], 'disc_features': [],
    }


def test_encoder_output_shape():
    enc = build_regression_encoder(input_dim=4, encoded_size=8)
    out = enc(np.zeros((3, 4), dtype=np.float32))
    assert tuple(keras.ops.shape(out)) == (3, 8)


def test_regression_single_seed_learns_and_reports_metrics():
    data = _linear_data(seed=0)
    result = run_regression_single_seed(
        data, seed=0, encoded_size=8, n_comp=40, epochs=120, verbose=0)
    m = result['metrics']
    assert set(m.keys()) == {'rmse', 'gaussian_nll', 'crps'}
    # baseline: predicting the mean gives RMSE == std(y_test). Model must beat it.
    baseline_rmse = float(np.std(result['y_true']))
    assert m['rmse'] < baseline_rmse
    assert result['y_pred'].shape == result['y_true'].shape
    assert result['sigma'] > 0
    assert np.all(np.isfinite(result['y_pred']))


def _raw_spec_data(n=50, d=3, seed=0):
    """RAW+spec loader-shaped dict, matching load_auto_mpg_regression()'s
    actual contract (X_raw/spec), NOT the X_cont/X_disc synthetic shape."""
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({f'c{i}': rng.randn(n) for i in range(d)})
    df['origin'] = rng.choice(['1', '2', '3'], size=n)
    y = (df[[f'c{i}' for i in range(d)]].sum(axis=1).values * 2.0
         + rng.randn(n) * 0.1).astype(float)
    spec = {
        'cont_features': [f'c{i}' for i in range(d)],
        'disc_features': ['origin'],
        'full_disc_vocab': {'origin': ['1', '2', '3']},
    }
    return {
        'X_raw': df, 'spec': spec, 'y': y, 'y_dim': 1,
        'cont_dim': d, 'disc_dim': 3,
        'cont_features': spec['cont_features'], 'disc_features': ['origin'],
    }


def test_features_handles_raw_spec_loader_contract():
    # load_auto_mpg_regression() returns X_raw/spec (no 'X_cont'/'X_disc'
    # keys). _features() must build a numeric feature matrix from that
    # contract too (continuous columns + one-hot 'origin'), not just from
    # the X_cont/X_disc synthetic test-dict shape.
    data = _raw_spec_data(n=20, d=3)
    X = _features(data)
    assert X.shape == (20, 3 + 3)  # 3 continuous + 3-level one-hot origin
    assert np.all(np.isfinite(X))
    # Continuous columns must be RAW (unscaled) here -- all standardization
    # happens later, fit on the TRAIN fold only, to stay leak-free.
    raw_cont = data['X_raw'][['c0', 'c1', 'c2']].values.astype(np.float32)
    assert np.allclose(X[:, :3], raw_cont)


def test_run_regression_single_seed_on_raw_spec_data():
    data = _raw_spec_data(n=120, d=3, seed=1)
    result = run_regression_single_seed(
        data, seed=1, encoded_size=8, n_comp=40, epochs=120, verbose=0)
    m = result['metrics']
    assert set(m.keys()) == {'rmse', 'gaussian_nll', 'crps'}
    assert np.all(np.isfinite(result['y_pred']))
    assert result['sigma'] > 0
