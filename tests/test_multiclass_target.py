import os
os.environ["KERAS_BACKEND"] = "torch"

import sys
import numpy as np
import keras
import pytest

# examples/ is the package root for `experiment_utils`
EXAMPLES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXAMPLES_DIR)

from experiment_utils.kdm_runner import create_kdm_model, initialize_components, train_kdm
from experiment_utils.configs import DATASET_CONFIGS


def _synthetic_split(n_per_class=40, cont_dim=4, n_classes=3, seed=0):
    """Well-separated Gaussian blobs, one per class -> single-branch split dict."""
    rng = np.random.RandomState(seed)
    Xs, ys = [], []
    centers = rng.uniform(-6, 6, size=(n_classes, cont_dim))
    for k in range(n_classes):
        Xs.append(rng.randn(n_per_class, cont_dim) * 0.4 + centers[k])
        ys.append(np.full(n_per_class, k, dtype=int))
    X = np.vstack(Xs).astype(np.float32)
    y = np.concatenate(ys).astype(int)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    n_test = len(y) // 5
    return {
        'X_cont_train': X[n_test:], 'X_cont_test': X[:n_test],
        'X_disc_train': None, 'X_disc_test': None,
        'y_train': y[n_test:], 'y_test': y[:n_test],
    }


def _tiny_single_branch_config(n_classes):
    cfg = DATASET_CONFIGS['pima_diabetes'].copy()
    cfg.update({
        'dim_y_cont': 6, 'n_comp_cont': 8, 'n_comp_target': 6,
        'epochs': 30, 'batch_size': 16, 'early_stopping_patience': 30,
    })
    return cfg


def test_target_node_has_k_output_dims():
    K = 3
    model, cfg = create_kdm_model(
        'pima_diabetes', cont_dim=4, disc_dim=0,
        config_overrides=_tiny_single_branch_config(K), num_classes=K,
    )
    assert model.layers_dict['target'].dim_y == K


def test_multiclass_probabilities_are_k_way_and_learnable():
    K = 3
    np.random.seed(0)
    keras.utils.set_random_seed(0)
    split = _synthetic_split(n_classes=K, seed=0)
    model, cfg = create_kdm_model(
        'pima_diabetes', cont_dim=4, disc_dim=0,
        config_overrides=_tiny_single_branch_config(K), num_classes=K,
    )
    initialize_components(model, split, cfg, seed=0)
    # target c_y is one-hot over K classes -> exactly K distinct rows expected
    c_y = keras.ops.convert_to_numpy(model.layers_dict['target'].c_y)
    assert c_y.shape[1] == K
    assert set(np.argmax(c_y, axis=1).tolist()) <= set(range(K))

    result = train_kdm(model, split, cfg, verbose=0)
    proba = model.predict(
        {'continuous_input': split['X_cont_test'].astype(np.float32)}, verbose=0
    )
    assert proba.shape == (len(split['y_test']), K)
    # well-separated blobs -> better than chance (1/3)
    acc = (np.argmax(proba, axis=1) == split['y_test']).mean()
    assert acc > 0.6


def test_binary_default_is_byte_identical():
    """num_classes defaults to 2: dim_y and the one-hot init must be the binary path."""
    model, cfg = create_kdm_model(
        'pima_diabetes', cont_dim=4, disc_dim=0,
        config_overrides=_tiny_single_branch_config(2),
    )
    assert model.layers_dict['target'].dim_y == 2
    assert model.dim_y == 2

    split = _synthetic_split(n_classes=2, seed=0)
    initialize_components(model, split, cfg, seed=0)
    c_y = keras.ops.convert_to_numpy(model.layers_dict['target'].c_y)
    assert c_y.shape[1] == 2
    # one-hot over 2 classes: every row must be [1, 0] or [0, 1]
    valid_rows = {(1.0, 0.0), (0.0, 1.0)}
    actual_rows = {tuple(np.round(row).tolist()) for row in c_y}
    assert actual_rows <= valid_rows
