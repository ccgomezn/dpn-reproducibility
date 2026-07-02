#!/usr/bin/env python3
"""E6 leakage-audit delta driver.

Runs ONE dataset both ways -- old leaky preprocessing (StandardScaler / one-hot
vocab / LabelEncoder fit on the FULL dataset before the split) vs the new
train-fold-only preprocessing -- with identical seed, model, and init, and
reports the per-metric delta so the numeric effect of removing the leak is
transparent.

Why this file reconstructs the leaky path itself
--------------------------------------------------
This codebase's leakage fix removed the "fit on the full dataset" behavior
entirely: `experiment_utils.data_loaders.split_data` now always calls
`preprocessing.fit_preprocessor(train_raw, spec)` (train fold only). There is
no `leaky=` flag on `load_dataset` / `split_data` to dial the old behavior
back in, and this driver does not add one to those modules -- that would mean
re-introducing a footgun into the fixed code path for the sake of an audit
script.

Instead, `_split_data_pooled_fit` below reproduces the OLD leaky statistics by
calling the exact same `fit_preprocessor` / `transform` pair that
`split_data` uses, but fitting on `data['X_raw']` (every row, train + test)
instead of only the train-fold rows, then transforming both folds with that
pooled fit. This is byte-for-byte the same operation the code used to perform
before the fix (see test_topology_regression.py::
test_split_data_uses_train_only_stats_not_pooled, which proves train-only-fit
and pooled-fit statistics differ numerically for the same split).

`_run_kdm_with_split` duplicates the small tail of
`kdm_runner.run_kdm_single_seed` (create_kdm_model / initialize_components /
train_kdm / compute_all_metrics) but takes an already-built `split` dict
instead of building one itself. Both regimes call this same helper with the
same seed and config, so model architecture, weight initialization, and
training procedure are identical between the two runs -- the ONLY difference
is which split dict (pooled-fit vs train-fit) is passed in.

Usage:
    python run_leakage_audit.py
    python run_leakage_audit.py --dataset heart_disease --seed 42
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

os.environ.setdefault("KERAS_BACKEND", "torch")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)

import numpy as np

from experiment_utils.data_loaders import load_dataset
from experiment_utils.preprocessing import fit_preprocessor, transform
from experiment_utils.kdm_runner import (
    create_kdm_model,
    initialize_components,
    train_kdm,
)
from experiment_utils.metrics import compute_all_metrics

# Metrics reported as percentage-point deltas (all lie in [0, 1]).
_PP_METRICS = ['accuracy', 'precision', 'recall', 'f1', 'auc', 'ece']
# NLL is reported as a raw difference.
_RAW_METRICS = ['nll']


def _split_data_pooled_fit(data, seed, test_size=0.2):
    """Reconstruct the OLD leaky split: preprocessing fit on the FULL dataset.

    Identical to `experiment_utils.data_loaders.split_data` (same split
    indices, same stratification rule) except the preprocessor is fit on
    `data['X_raw']` (every row) instead of the train-fold rows only, so the
    scaler mean/scale, one-hot vocab, and impute medians are computed with
    test-fold rows included -- the train/test leakage the fix removed.

    Args:
        data: Dict from load_dataset() with 'X_raw', 'spec', 'y', 'disc_dim'.
        seed: Random seed for the split (must match the clean run's seed for
            an apples-to-apples comparison).
        test_size: Fraction for the test set.

    Returns:
        Dict with the same shape/keys as split_data()'s return value.
    """
    from sklearn.model_selection import train_test_split

    X_raw = data['X_raw']
    y = np.asarray(data['y'])
    spec = data['spec']
    is_regression = 'y_dim' in data

    idx = np.arange(len(y))
    if is_regression:
        idx_train, idx_test = train_test_split(
            idx, test_size=test_size, random_state=seed
        )
    else:
        idx_train, idx_test = train_test_split(
            idx, test_size=test_size, random_state=seed, stratify=y
        )
    train_raw = X_raw.iloc[idx_train]
    test_raw = X_raw.iloc[idx_test]
    y_train = y[idx_train]
    y_test = y[idx_test]

    # The leak: fit on ALL rows (train + test), not the train fold alone.
    fitted = fit_preprocessor(X_raw, spec)
    tr = transform(train_raw, fitted)
    te = transform(test_raw, fitted)

    return {
        'X_cont_train': tr['X_cont'],
        'X_cont_test': te['X_cont'],
        'X_disc_train': tr['X_disc'],
        'X_disc_test': te['X_disc'],
        'X_disc_raw_train': tr['X_disc_raw'],
        'X_disc_raw_test': te['X_disc_raw'],
        'X_combined_train': tr['X_combined'],
        'X_combined_test': te['X_combined'],
        'y_train': y_train,
        'y_test': y_test,
    }


def _run_kdm_with_split(dataset_name, seed, split, config_overrides=None, verbose=0):
    """Run the create/init/train/evaluate pipeline for an explicit split.

    Mirrors `experiment_utils.kdm_runner.run_kdm_single_seed`, except it
    takes an already-built `split` dict rather than building one from `data`
    via `split_data`. This lets the caller supply either a leak-free
    (train-fold-fit) or leaky (pooled-fit) split while keeping model
    creation, initialization, and training byte-for-byte identical.

    Args:
        dataset_name: Name of the dataset (selects the architecture config).
        seed: Random seed (fixes KDM init/training).
        split: Dict shaped like split_data()'s return value.
        config_overrides: Optional config overrides (e.g. reduced epochs).
        verbose: Keras verbosity forwarded to training.

    Returns:
        Dict with 'metrics', 'y_true', 'y_pred', 'y_prob'.
    """
    import keras

    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

    cont_dim = split['X_cont_train'].shape[1] if split['X_cont_train'] is not None else 0
    disc_dim = split['X_disc_train'].shape[1] if split['X_disc_train'] is not None else 0

    model, config = create_kdm_model(dataset_name, cont_dim, disc_dim, config_overrides)
    initialize_components(model, split, config, seed=seed)
    results = train_kdm(model, split, config, verbose=verbose)

    metrics_dict = compute_all_metrics(results['y_true'], results['y_pred'], results['y_prob'])
    metrics_dict['seed'] = seed

    return {
        'metrics': metrics_dict,
        'y_true': results['y_true'],
        'y_pred': results['y_pred'],
        'y_prob': results['y_prob'],
    }


def run_leakage_audit(dataset_name='heart_disease', seed=42, verbose=0, config_overrides=None):
    """Run one dataset under leaky and clean preprocessing; return the delta.

    Both regimes use the identical seed, model architecture, component
    initialization, and train/test split indices -- the ONLY difference is
    whether preprocessing statistics are fit on the full dataset (leaky) or on
    the train fold only (clean).

    Args:
        dataset_name: Dataset key registered in data_loaders._LOADERS.
        seed: Random seed (fixes both the split and the KDM init/training).
        verbose: Keras verbosity forwarded to the runner.
        config_overrides: Optional dict to override DATASET_CONFIGS entries
            (e.g. {'epochs': 15} for a fast smoke run). Applied identically
            to both regimes.

    Returns:
        Dict with keys 'dataset', 'seed', 'leaky', 'clean', 'delta_pp'.
        'leaky' / 'clean' are metric dicts (accuracy, precision, recall, f1,
        auc, ece, nll). 'delta_pp' is (clean - leaky) in percentage points for
        _PP_METRICS and a raw difference for nll.
    """
    from experiment_utils.data_loaders import split_data

    data = load_dataset(dataset_name)

    # Leaky: preprocessing fit on the FULL dataset (old behavior).
    leaky_split = _split_data_pooled_fit(data, seed)
    res_leaky = _run_kdm_with_split(dataset_name, seed, leaky_split,
                                     config_overrides=config_overrides, verbose=verbose)

    # Clean: preprocessing fit on the train fold only (new default).
    clean_split = split_data(data, seed)
    res_clean = _run_kdm_with_split(dataset_name, seed, clean_split,
                                     config_overrides=config_overrides, verbose=verbose)

    leaky = {k: float(v) for k, v in res_leaky['metrics'].items() if k != 'seed'}
    clean = {k: float(v) for k, v in res_clean['metrics'].items() if k != 'seed'}

    delta_pp = {}
    for key in _PP_METRICS:
        delta_pp[key] = (clean[key] - leaky[key]) * 100.0
    for key in _RAW_METRICS:
        delta_pp[key] = clean[key] - leaky[key]

    return {
        'dataset': dataset_name,
        'seed': seed,
        'leaky': leaky,
        'clean': clean,
        'delta_pp': delta_pp,
    }


def format_audit_report(result):
    """Render an audit result dict as a fixed-width plain-text table.

    Args:
        result: Dict returned by run_leakage_audit().

    Returns:
        Multi-line string suitable for stdout and for embedding in
        REPRODUCIBILITY.md.
    """
    lines = []
    lines.append("=" * 64)
    lines.append(f"LEAKAGE AUDIT  dataset={result['dataset']}  seed={result['seed']}")
    lines.append("=" * 64)
    lines.append(f"{'metric':<12}{'leaky':>14}{'clean':>14}{'delta':>14}")
    lines.append("-" * 64)
    for key in _PP_METRICS:
        unit = 'pp'
        lines.append(
            f"{key:<12}{result['leaky'][key]:>14.4f}"
            f"{result['clean'][key]:>14.4f}"
            f"{result['delta_pp'][key]:>11.2f} {unit}"
        )
    for key in _RAW_METRICS:
        lines.append(
            f"{key:<12}{result['leaky'][key]:>14.4f}"
            f"{result['clean'][key]:>14.4f}"
            f"{result['delta_pp'][key]:>11.4f}   "
        )
    lines.append("-" * 64)
    lines.append("delta = clean - leaky (positive => clean regime higher).")
    lines.append("Removing the leak legitimately shifts absolute numbers.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description='E6 leakage-audit delta (one dataset, both ways)')
    parser.add_argument('--dataset', default='heart_disease',
                        help='Dataset key (default: heart_disease)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--verbose', type=int, default=0, help='Keras verbosity')
    args = parser.parse_args()

    result = run_leakage_audit(args.dataset, args.seed, args.verbose)
    print(format_audit_report(result))


if __name__ == '__main__':
    main()
