"""Regression guard for the leakage fix (spec §4.1): the L=1 graph topology
still builds identically, a forward pass runs end-to-end on leak-free data, and
initialize_components consumes train-fold arrays only. Absolute metrics may
legitimately shift; topology and train-only initialization must not."""

import os
os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
import pandas as pd
import pytest

from experiment_utils.kdm_runner import (
    create_kdm_model, initialize_components, _prepare_inputs,
)
from experiment_utils.data_loaders import split_data
from experiment_utils.preprocessing import fit_preprocessor, transform


def _dual_data(n=160, n_cat=3, seed=1):
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        'c0': rng.randn(n), 'c1': rng.randn(n), 'c2': rng.randn(n),
        'd0': rng.choice(list('xyz')[:n_cat], size=n),
    })
    y = (df['c0'] > 0).astype(int).values
    full_vocab = {'d0': sorted(set(df['d0'].astype(str)))}
    return {
        'X_raw': df, 'y': y,
        'spec': {'cont_features': ['c0', 'c1', 'c2'], 'disc_features': ['d0'],
                 'full_disc_vocab': full_vocab},
        'cont_dim': 3, 'disc_dim': len(full_vocab['d0']),
        'cont_features': ['c0', 'c1', 'c2'], 'disc_features': ['d0'],
    }


def _register_synthetic_config(name):
    """Inject a minimal dual-branch config so create_kdm_model(name, ...) works
    without touching the real DATASET_CONFIGS entries."""
    from experiment_utils import configs
    configs.DATASET_CONFIGS[name] = {
        'architecture': 'dual_branch',
        'dim_y_cont': 4, 'dim_y_disc': 4,
        'n_comp_cont': 8, 'n_comp_disc': 8, 'n_comp_target': 10,
        'epochs': 2, 'batch_size': 16, 'initial_lr': 3e-3,
        'early_stopping_patience': 5, 'warmup_ratio': 0.1,
        'l1_act': 1e-4, 'l1_y': 2e-6, 'l1_x': 5e-6,
        'l1_act_target': 2e-4, 'l1_y_target': 1e-5, 'l1_x_target': 5e-6,
    }


def test_dual_branch_L1_topology_node_order():
    _register_synthetic_config('synthetic_dual')
    data = _dual_data()
    model, config = create_kdm_model('synthetic_dual', data['cont_dim'],
                                     data['disc_dim'])
    node_names = list(model.graph.nodes)
    assert node_names == [
        'continuous_input', 'discrete_input',
        'continuous_processed', 'discrete_processed', 'target',
    ]
    # Final-node contract: target must be last.
    assert node_names[-1] == 'target'


def test_forward_pass_runs_end_to_end_on_leakfree_split():
    _register_synthetic_config('synthetic_dual')
    data = _dual_data()
    split = split_data(data, seed=42, test_size=0.25)
    model, config = create_kdm_model('synthetic_dual', data['cont_dim'],
                                     data['disc_dim'])
    initialize_components(model, split, config, seed=42)
    _, test_inputs = _prepare_inputs(split, is_dual=True)
    probs = model.predict(test_inputs, verbose=0)
    n_test = len(split['y_test'])
    assert probs.shape == (n_test, 2)
    # Rows are valid categorical distributions.
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert np.isfinite(probs).all()


def test_discrete_dim_matches_graph_input_width():
    _register_synthetic_config('synthetic_dual')
    data = _dual_data()
    split = split_data(data, seed=42, test_size=0.25)
    # discrete_processed.dim_x must equal the one-hot width == disc_dim.
    model, _ = create_kdm_model('synthetic_dual', data['cont_dim'],
                                data['disc_dim'])
    assert model.layers_dict['discrete_processed'].dim_x == data['disc_dim']
    assert split['X_disc_train'].shape[1] == data['disc_dim']


def test_initialize_components_is_train_only(monkeypatch):
    """Spec §4.1: KMeans/PCA init in initialize_components must use train arrays
    only. Poison the test-fold arrays with NaN; if init ever reads them the
    KMeans/PCA fit raises, so a clean init proves train-only consumption."""
    _register_synthetic_config('synthetic_dual')
    data = _dual_data()
    split = split_data(data, seed=42, test_size=0.25)
    # Corrupt every test-fold array. init_components must not touch these.
    for k in ['X_cont_test', 'X_disc_test', 'X_disc_raw_test', 'X_combined_test']:
        if split[k] is not None:
            split[k] = np.full_like(np.asarray(split[k], dtype=float), np.nan)
    split['y_test'] = np.full_like(split['y_test'], -1)
    model, config = create_kdm_model('synthetic_dual', data['cont_dim'],
                                     data['disc_dim'])
    # Must complete without error despite NaN-poisoned test arrays.
    initialize_components(model, split, config, seed=42)
    # And the initialized component weights must be finite (no NaN leaked in).
    for name in ['continuous_processed', 'discrete_processed', 'target']:
        layer = model.layers_dict[name]
        assert np.isfinite(np.asarray(layer.c_x)).all()


def test_split_data_uses_train_only_stats_not_pooled():
    """Numeric proof (spec §4.1) that split_data's preprocessing statistics come
    from the TRAIN fold only, not the pooled train+test data.

    Task 3's own train-only test (test_data_loaders_leakfree.py::
    test_scaler_is_train_only) only asserts shapes and that the train block
    self-standardizes to mean~0/std~1 -- it never asserts a NUMERIC difference
    between train-only-fit and pooled-fit statistics. This test closes that gap:
    it fits a scaler on the train slice alone vs. on the pooled (train+test)
    data and asserts the resulting standardized TEST-fold values differ, then
    asserts split_data's actual output equals transform(train_raw, train_fitted)
    byte-for-byte and is NOT the pooled-fit version.
    """
    data = _dual_data(n=160, seed=3)
    X_raw = data['X_raw']
    y = data['y']
    spec = data['spec']

    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    idx_train, idx_test = train_test_split(
        idx, test_size=0.25, random_state=42, stratify=y
    )
    train_raw = X_raw.iloc[idx_train]
    test_raw = X_raw.iloc[idx_test]
    pooled_raw = X_raw  # train + test rows, i.e. the leaky fit set

    # Train-only fit (what split_data is supposed to do).
    train_fitted = fit_preprocessor(train_raw, spec)
    train_only_test_cont = transform(test_raw, train_fitted)['X_cont']

    # Pooled fit (the old, leaky behavior split_data must NOT reproduce).
    pooled_fitted = fit_preprocessor(pooled_raw, spec)
    pooled_test_cont = transform(test_raw, pooled_fitted)['X_cont']

    # Numeric proof: the scaler's fitted mean/scale differ between train-only
    # and pooled fits (pooling in the test rows shifts the statistics), so the
    # standardized test-fold values must differ numerically, not just in shape.
    assert not np.allclose(
        train_fitted['scaler'].mean_, pooled_fitted['scaler'].mean_
    )
    assert not np.allclose(train_only_test_cont, pooled_test_cont)

    # split_data's actual output must equal transform(train_raw, train_fitted)
    # exactly (byte-identical), and must NOT match the pooled-fit version.
    split = split_data(data, seed=42, test_size=0.25)
    np.testing.assert_array_equal(split['X_cont_train'], transform(train_raw, train_fitted)['X_cont'])
    np.testing.assert_array_equal(split['X_cont_test'], train_only_test_cont)
    assert not np.allclose(split['X_cont_test'], pooled_test_cont)
