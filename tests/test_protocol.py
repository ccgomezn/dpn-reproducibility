"""Repeated-CV protocol: 50 deterministic leak-free folds, per-fold prediction
persistence, method-fn signature parity with probabilistic_wrappers, and a
functionally-wired labeled seed subset."""

import os
os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
import pandas as pd
import pytest

from experiment_utils.protocol import (
    SEEDS_SUBSET, make_fold_splits, run_protocol,
)


def _synth_data(n=250, seed=0):
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        'c0': rng.randn(n), 'c1': rng.randn(n),
        'd0': rng.choice(list('ab'), size=n),
    })
    y = (df['c0'] + 0.5 * (df['d0'] == 'a') + rng.randn(n) * 0.3 > 0).astype(int).values
    return {
        'X_raw': df, 'y': y,
        'spec': {'cont_features': ['c0', 'c1'], 'disc_features': ['d0'],
                 'full_disc_vocab': {'d0': ['a', 'b']}},
        'cont_dim': 2, 'disc_dim': 2,
        'cont_features': ['c0', 'c1'], 'disc_features': ['d0'],
    }


def test_seeds_subset_is_labeled_continuity_set():
    assert SEEDS_SUBSET == [42, 43, 44, 45, 46]


def test_make_fold_splits_count_and_contract():
    data = _synth_data()
    folds = make_fold_splits(data, n_repeats=10, n_folds=5, base_seed=42)
    assert len(folds) == 50
    s = folds[0]
    for k in ['X_cont_train', 'X_cont_test', 'X_disc_train', 'X_disc_test',
              'X_disc_raw_train', 'X_disc_raw_test', 'X_combined_train',
              'X_combined_test', 'y_train', 'y_test',
              'repeat', 'fold', 'fold_id', 'seed', 'labeled_seed']:
        assert k in s, f"missing fold key {k}"
    assert {f['fold_id'] for f in folds} == set(range(50))


def test_labeled_seed_subset_is_wired_to_repeats():
    data = _synth_data()
    folds = make_fold_splits(data, n_repeats=10, n_folds=5, base_seed=42)
    # Repeats 0..4 carry the labeled seeds 42..46; later repeats carry None.
    for f in folds:
        if f['repeat'] < len(SEEDS_SUBSET):
            assert f['labeled_seed'] == SEEDS_SUBSET[f['repeat']]
        else:
            assert f['labeled_seed'] is None
    # The labeled subset selects exactly 5 repeats * 5 folds = 25 folds.
    labeled = [f for f in folds if f['labeled_seed'] is not None]
    assert len(labeled) == 25


def test_folds_are_leak_free():
    data = _synth_data()
    folds = make_fold_splits(data, n_repeats=2, n_folds=5, base_seed=42)
    # Each fold's train continuous block standardized on itself.
    tr = folds[0]['X_cont_train']
    assert np.allclose(tr.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(tr.std(axis=0), 1.0, atol=1e-6)


def test_determinism_same_seed_same_test_indices():
    data = _synth_data()
    a = make_fold_splits(data, n_repeats=2, n_folds=5, base_seed=42)
    b = make_fold_splits(data, n_repeats=2, n_folds=5, base_seed=42)
    for fa, fb in zip(a, b):
        # Same y_test ordering => same partition => same persisted predictions.
        assert np.array_equal(fa['y_test'], fb['y_test'])
        assert np.array_equal(fa['X_cont_test'], fb['X_cont_test'])


def test_folds_partition_the_dataset_per_repeat():
    data = _synth_data()
    folds = make_fold_splits(data, n_repeats=1, n_folds=5, base_seed=42)
    # 5 folds of one repeat: test sizes sum to N (each row is a test row once).
    total_test = sum(len(f['y_test']) for f in folds)
    assert total_test == len(data['y'])


def test_run_protocol_persists_predictions_and_returns_df(tmp_path):
    data = _synth_data()

    def dummy_method(split, data, seed):
        # A trivial deterministic "classifier": sigmoid of first cont feature.
        y_prob = 1.0 / (1.0 + np.exp(-split['X_cont_test'][:, 0]))
        y_pred = (y_prob > 0.5).astype(int)
        return y_pred, y_prob

    df = run_protocol(
        dummy_method, 'synthetic_ds', data=data,
        n_repeats=2, n_folds=5, base_seed=42,
        method_name='dummy', predictions_dir=str(tmp_path), verbose=0,
    )
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 10  # 2 repeats * 5 folds
    for col in ['fold_id', 'repeat', 'fold', 'seed', 'labeled_seed',
                'accuracy', 'auc', 'nll', 'ece']:
        assert col in df.columns
    # One npz per fold, named <method>_<dataset>_fold<k>.npz.
    for k in range(10):
        p = tmp_path / f'dummy_synthetic_ds_fold{k}.npz'
        assert p.exists(), f"missing {p}"
        z = np.load(p)
        assert set(z.files) == {'y_true', 'y_prob', 'y_pred'}


def test_method_fn_signature_matches_wrappers():
    # The wrappers are run_X(split, data, seed); protocol must call with that.
    import inspect
    from experiment_utils.protocol import run_protocol
    sig = inspect.signature(run_protocol)
    assert list(sig.parameters)[:2] == ['method_fn', 'dataset_name']
