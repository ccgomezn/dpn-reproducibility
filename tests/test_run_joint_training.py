"""E3b sweep driver smoke test: run_one_lambda returns forward + reverse metrics
for a single (dataset, seed, lambda) cell, and the lambda grid is {0, 0.1, 1}.

The reverse-inference contract reused here is E3's real
`experiment_utils.reverse_inference` module (held_out_features/run_kdm_reverse/
run_kdm_reverse_discrete_feature), NOT a reimplementation -- run_one_lambda only
aggregates per-target outputs of that module into four summary columns
(reverse_rmse, reverse_nll, reverse_acc, reverse_nll_disc). Both heavy pieces
(training and the reverse query) are stubbed here so the test is fast and does
not depend on real datasets/training.
"""

import os
import sys

os.environ["KERAS_BACKEND"] = "torch"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import numpy as np
import pytest

import run_joint_training as rjt


def test_lambda_grid_default():
    assert rjt.DEFAULT_LAMBDAS == [0.0, 0.1, 1.0]


def test_run_one_lambda_returns_forward_and_reverse_keys(monkeypatch):
    """run_one_lambda must attach lambda/seed/dataset and both metric families.

    We stub the heavy pieces (train + reverse eval) so the test is fast and does
    not depend on real training or a dataset with a held_out_features spec.
    """
    # Stub train_kdm to return canned forward predictions.
    def fake_train(model, split, config, verbose=0):
        n = len(split['y_test'])
        return {
            'y_pred': np.zeros(n, dtype=int),
            'y_prob': np.full(n, 0.5, dtype=float),
            'y_true': split['y_test'],
            'history': None,
        }
    monkeypatch.setattr(rjt, 'train_kdm', fake_train)

    # Stub initialize_components (no-op) and the reverse evaluator.
    monkeypatch.setattr(rjt, 'initialize_components', lambda *a, **k: None)
    monkeypatch.setattr(
        rjt, 'evaluate_reverse_metrics',
        lambda dataset_name, split, config, seed, model: {
            'reverse_rmse': 0.7, 'reverse_nll': 1.2,
            'reverse_acc': 0.6, 'reverse_nll_disc': 0.9,
        })

    # Minimal synthetic data dict matching load_dataset()'s single-branch layout.
    rng = np.random.RandomState(0)
    X = rng.randn(30, 8).astype(np.float32)
    data = {
        'X_cont': X, 'X_disc': None, 'X_disc_raw': None,
        'X_combined': X, 'y': (X[:, 0] > 0).astype(int),
        'cont_dim': 8, 'disc_dim': 0,
        'cont_features': [f'c{i}' for i in range(8)], 'disc_features': [],
        'X_raw': None, 'spec': {'cont_features': [f'c{i}' for i in range(8)],
                                 'disc_features': [], 'full_disc_vocab': {}},
    }
    monkeypatch.setattr(
        rjt, 'split_data',
        lambda data, seed, test_size=0.2: {
            'X_cont_train': X[:20], 'X_cont_test': X[20:],
            'X_disc_train': None, 'X_disc_test': None,
            'X_disc_raw_train': None, 'X_disc_raw_test': None,
            'X_combined_train': X[:20], 'X_combined_test': X[20:],
            'y_train': data['y'][:20], 'y_test': data['y'][20:],
        })

    row = rjt.run_one_lambda('pima_diabetes', data, seed=42, lam=0.1, verbose=0)

    assert row['dataset'] == 'pima_diabetes'
    assert row['lambda'] == 0.1
    assert row['seed'] == 42
    # forward metrics present
    for k in ('accuracy', 'auc', 'ece', 'nll'):
        assert k in row
    # reverse metrics present
    for k in ('reverse_rmse', 'reverse_nll', 'reverse_acc', 'reverse_nll_disc'):
        assert k in row
    assert row['reverse_rmse'] == 0.7


def test_run_one_lambda_handles_reverse_failure(monkeypatch):
    """If evaluate_reverse_metrics raises, reverse columns are NaN, not a crash."""
    def fake_train(model, split, config, verbose=0):
        n = len(split['y_test'])
        return {
            'y_pred': np.zeros(n, dtype=int),
            'y_prob': np.full(n, 0.5, dtype=float),
            'y_true': split['y_test'],
            'history': None,
        }
    monkeypatch.setattr(rjt, 'train_kdm', fake_train)
    monkeypatch.setattr(rjt, 'initialize_components', lambda *a, **k: None)

    def boom(*a, **k):
        raise RuntimeError("no held-out spec for this dataset")
    monkeypatch.setattr(rjt, 'evaluate_reverse_metrics', boom)

    rng = np.random.RandomState(0)
    X = rng.randn(30, 8).astype(np.float32)
    data = {
        'X_cont': X, 'X_disc': None, 'X_disc_raw': None,
        'X_combined': X, 'y': (X[:, 0] > 0).astype(int),
        'cont_dim': 8, 'disc_dim': 0,
        'cont_features': [f'c{i}' for i in range(8)], 'disc_features': [],
    }
    monkeypatch.setattr(
        rjt, 'split_data',
        lambda data, seed, test_size=0.2: {
            'X_cont_train': X[:20], 'X_cont_test': X[20:],
            'X_disc_train': None, 'X_disc_test': None,
            'X_disc_raw_train': None, 'X_disc_raw_test': None,
            'X_combined_train': X[:20], 'X_combined_test': X[20:],
            'y_train': data['y'][:20], 'y_test': data['y'][20:],
        })

    row = rjt.run_one_lambda('pima_diabetes', data, seed=42, lam=0.0, verbose=0)
    for k in ('reverse_rmse', 'reverse_nll', 'reverse_acc', 'reverse_nll_disc'):
        assert k in row
        assert np.isnan(row[k])
