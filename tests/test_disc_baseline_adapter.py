"""Tests for the discriminative-baseline adapter in run_repeated_cv.py.

Registers MLP / GradientBoosting / RandomForest / XGBoost / LightGBM (fixed
hyperparameters, via run_baselines.create_baseline_models) under the same
method_fn(split, data, seed) -> (y_pred, y_prob) contract used by the
probabilistic run_X wrappers, so they can be run through protocol.run_protocol
under the identical 50-fold splits as DPN and the probabilistic baselines.

Uses a synthetic tiny split dict -- no dataset loading, no heavy training.
"""

import os
import sys

import numpy as np
import pytest

EX_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EX_DIR)

DISC_METHOD_NAMES = ['MLP', 'GradientBoosting', 'RandomForest', 'XGBoost', 'LightGBM']


def _make_synthetic_split(seed=0, n_train=60, n_test=20, n_features=5):
    """Tiny synthetic leak-free-shaped split dict: only the X_combined/y keys
    that the adapter is allowed to consume."""
    rng = np.random.RandomState(seed)
    X_train = rng.randn(n_train, n_features).astype(np.float64)
    X_test = rng.randn(n_test, n_features).astype(np.float64)
    # Make labels separable-ish from the first feature so fitting is trivial.
    y_train = (X_train[:, 0] > 0).astype(int)
    y_test = (X_test[:, 0] > 0).astype(int)
    # Ensure both classes are present in train (required by sklearn classifiers).
    y_train[0], y_train[1] = 0, 1
    return {
        'X_combined_train': X_train,
        'X_combined_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'seed': seed,
    }


@pytest.mark.parametrize('name', ['RandomForest', 'MLP', 'GradientBoosting'])
def test_make_disc_method_fn_returns_correct_contract(name):
    import run_repeated_cv as drv

    split = _make_synthetic_split(seed=0)
    fn = drv.make_disc_method_fn(name)
    assert callable(fn)

    y_pred, y_prob = fn(split, data=None, seed=0)

    n_test = len(split['y_test'])
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    assert y_pred.shape == (n_test,)
    assert y_prob.shape == (n_test,)
    assert set(np.unique(y_pred)).issubset({0, 1})
    assert np.all(y_prob >= 0.0) and np.all(y_prob <= 1.0)


def test_make_disc_method_fn_sets_dunder_name_to_method_name():
    import run_repeated_cv as drv

    for name in ['RandomForest', 'MLP', 'GradientBoosting']:
        fn = drv.make_disc_method_fn(name)
        assert fn.__name__ == name


def test_make_disc_method_fn_does_not_mutate_input_split():
    """The adapter must only read split['X_combined_train/test'] and
    split['y_train'] -- never re-fit a scaler/encoder or call split_data."""
    import run_repeated_cv as drv

    split = _make_synthetic_split(seed=1)
    split_copy_keys = set(split.keys())
    fn = drv.make_disc_method_fn('RandomForest')
    fn(split, data=None, seed=1)
    assert set(split.keys()) == split_copy_keys


@pytest.mark.parametrize('name', ['XGBoost', 'LightGBM'])
def test_make_disc_method_fn_optional_libs(name):
    pytest.importorskip(name.lower())
    import run_repeated_cv as drv

    split = _make_synthetic_split(seed=2)
    fn = drv.make_disc_method_fn(name)
    y_pred, y_prob = fn(split, data=None, seed=2)

    n_test = len(split['y_test'])
    assert np.asarray(y_pred).shape == (n_test,)
    assert np.asarray(y_prob).shape == (n_test,)
    assert set(np.unique(y_pred)).issubset({0, 1})
    assert np.all(np.asarray(y_prob) >= 0.0) and np.all(np.asarray(y_prob) <= 1.0)


def test_disc_methods_registered_in_methods_dict_and_resolver():
    import run_repeated_cv as drv

    for name in DISC_METHOD_NAMES:
        assert name in drv.METHODS, name
        assert callable(drv.METHODS[name])
        resolved = drv._resolve_method_fn(name, 'heart_disease')
        assert callable(resolved)
        assert resolved.__name__ == name


def test_disc_methods_included_in_all_methods():
    import run_repeated_cv as drv

    for name in DISC_METHOD_NAMES:
        assert name in drv.ALL_METHODS, name
