import os
os.environ["KERAS_BACKEND"] = "torch"

import sys
import numpy as np
import pandas as pd
import keras
import pytest

EXAMPLES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXAMPLES_DIR)

from run_multiclass import run_multiclass_single_seed
from experiment_utils.configs import DATASET_CONFIGS
from experiment_utils.data_loaders import _pack


def _blob_data(n_per_class=50, cont_dim=4, n_classes=3, seed=0):
    """Return a load_dataset()-shaped dict (single-branch, RAW+spec contract)
    of separated blobs, built via the same _pack() helper real loaders use so
    it round-trips through split_data()'s fit_preprocessor/transform path."""
    rng = np.random.RandomState(seed)
    centers = rng.uniform(-6, 6, size=(n_classes, cont_dim))
    Xs, ys = [], []
    for k in range(n_classes):
        Xs.append(rng.randn(n_per_class, cont_dim) * 0.4 + centers[k])
        ys.append(np.full(n_per_class, k, dtype=int))
    X = np.vstack(Xs).astype(np.float32)
    y = np.concatenate(ys).astype(int)
    cont_features = [f'c{i}' for i in range(cont_dim)]
    X_raw = pd.DataFrame(X, columns=cont_features)
    return _pack(X_raw, y, cont_features, [])


def _tiny_cfg():
    # dim_y_cont matches cont_dim (4) so the PCA init in initialize_components
    # doesn't pad with noise columns; n_comp_{cont,target}=12 and 40 epochs were
    # empirically verified (10/10 seeds) to reliably clear chance (1/3) on the
    # 3-class blob fixture below, unlike a smaller tiny config which is flaky
    # (chance-level in ~50% of seeds) for K=3 through the real split_data()
    # (stratified split + StandardScaler) path.
    cfg = DATASET_CONFIGS['pima_diabetes'].copy()
    cfg.update({'dim_y_cont': 4, 'n_comp_cont': 12, 'n_comp_target': 12,
                'epochs': 40, 'batch_size': 16, 'early_stopping_patience': 40})
    return cfg


def test_single_seed_returns_kway_probs_and_metrics():
    K = 3
    data = _blob_data(n_classes=K, seed=0)
    result = run_multiclass_single_seed(
        'pima_diabetes', seed=0, data=data, num_classes=K,
        config_overrides=_tiny_cfg(), verbose=0,
    )
    assert result['y_prob'].shape[1] == K
    assert result['y_prob'].shape[0] == len(result['y_true'])
    # probabilities per row (from dm2discrete) are non-negative and finite
    assert np.all(result['y_prob'] >= 0)
    assert np.all(np.isfinite(result['y_prob']))
    m = result['metrics']
    assert m['n_classes'] == K
    assert set(['accuracy', 'f1_macro', 'nll', 'n_classes']).issubset(m.keys())
    assert m['accuracy'] > 0.6   # separated blobs
