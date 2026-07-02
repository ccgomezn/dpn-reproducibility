"""Fast contract tests for the reverse-inference driver helpers (E3, Task 42),
including a KDM reverse query over the continuous_processed layer."""

import os
os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pytest

from experiment_utils.reverse_inference import (
    held_out_features, continuous_metrics, discrete_metrics,
    run_impute_reverse, REVERSE_GRID,
)


def test_held_out_features_has_continuous_and_discrete():
    for ds in ['heart_disease', 'australian_credit', 'german_credit', 'crx']:
        feats = held_out_features(ds)
        kinds = {f['kind'] for f in feats}
        assert 'continuous' in kinds
        assert 'discrete' in kinds
        for f in feats:
            assert set(f) >= {'name', 'kind', 'index'}


def test_continuous_metrics_perfect_prediction():
    y = np.array([0.0, 1.0, -0.5])
    grid = np.linspace(-5, 5, 400)
    sigma = 0.3
    # A tight Gaussian centered on the truth => low RMSE, finite NLL, low CRPS.
    density = np.stack([
        np.exp(-(grid - t) ** 2 / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))
        for t in y
    ])
    m = continuous_metrics(y, mean=y.copy(), var=np.full(3, sigma ** 2),
                           grid=grid, density=density)
    assert m['rmse'] == pytest.approx(0.0, abs=1e-6)
    assert np.isfinite(m['gauss_nll'])
    assert m['crps'] >= 0.0


def test_discrete_metrics_perfect_prediction():
    y = np.array([0, 1, 1])
    probs = np.array([[0.99, 0.01], [0.02, 0.98], [0.05, 0.95]])
    m = discrete_metrics(y, probs)
    assert m['accuracy'] == pytest.approx(1.0)
    assert m['nll'] > 0.0


def test_impute_reverse_mean_baseline_shapes():
    rng = np.random.RandomState(0)
    split = {
        'X_cont_train': rng.randn(40, 3).astype(np.float32),
        'X_cont_test': rng.randn(10, 3).astype(np.float32),
        'y_train': (rng.rand(40) > 0.5).astype(int),
        'y_test': (rng.rand(10) > 0.5).astype(int),
        'X_disc_train': None, 'X_disc_test': None,
        'X_disc_raw_train': None, 'X_disc_raw_test': None,
    }
    target = {'name': 'c1', 'kind': 'continuous', 'index': 1}
    out = run_impute_reverse(split, target, kind='continuous', method='mean')
    assert 'rmse' in out and np.isfinite(out['rmse'])


def test_run_kdm_reverse_continuous_uses_continuous_processed_layer():
    """Guard the previously-broken path: a KDM reverse continuous query must run
    end-to-end on the continuous_processed layer and return a finite RMSE on the
    shared standardized grid."""
    from experiment_utils.reverse_inference import run_kdm_reverse
    from experiment_utils.kdm_runner import (
        create_kdm_model, initialize_components, train_kdm,
    )
    from experiment_utils.data_loaders import load_dataset, split_data
    try:
        data = load_dataset('heart_disease')
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"heart_disease unavailable: {e}")
    split = split_data(data, seed=42)
    disc_dim = (split['X_disc_train'].shape[1]
                if split['X_disc_train'] is not None else 0)
    model, config = create_kdm_model('heart_disease', data['cont_dim'], disc_dim)
    initialize_components(model, split, config, seed=42)
    train_kdm(model, split, config, verbose=0)
    target = {'name': 'chol', 'kind': 'continuous', 'index': 2}
    out = run_kdm_reverse('heart_disease', split, config, target, 42, model=model)
    assert np.isfinite(out['rmse'])
    assert np.isfinite(out['crps'])
    # The KDM query must use the shared standardized grid for CRPS comparability.
    assert REVERSE_GRID[0] == -4.0 and REVERSE_GRID[-1] == 4.0
