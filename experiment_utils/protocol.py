"""Repeated stratified k-fold evaluation protocol (spec §4.2).

10 repeats x 5 folds = 50 leak-free estimates per (method, dataset). Identical
folds across all methods (same base_seed) enable paired significance tests.
Per-fold predictions are persisted to examples/results/predictions/ so E1/E4 are
pure analysis over the saved arrays. The fixed seeds 42-46 are retained as a
labeled continuity subset via the 'labeled_seed' column (spec §4.2).
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from .configs import SEEDS
from .preprocessing import fit_preprocessor, transform
from .metrics import compute_all_metrics

# Labeled continuity subset (kept from the prior n=5 tables).
SEEDS_SUBSET = list(SEEDS)

# Default location for persisted per-fold predictions.
_EXAMPLES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PREDICTIONS_DIR = os.path.join(_EXAMPLES_DIR, 'results', 'predictions')


def _leakfree_split_from_indices(data, idx_train, idx_test):
    """Build a split dict (split_data contract) from row indices, fitting
    preprocessing on the train indices only. The one-hot column layout is fixed
    by data['spec']['full_disc_vocab'], so every fold has width == disc_dim."""
    X_raw = data['X_raw']
    y = np.asarray(data['y'])
    spec = data['spec']

    train_raw = X_raw.iloc[idx_train]
    test_raw = X_raw.iloc[idx_test]

    fitted = fit_preprocessor(train_raw, spec)
    tr = transform(train_raw, fitted)
    te = transform(test_raw, fitted)

    return {
        'X_cont_train': tr['X_cont'], 'X_cont_test': te['X_cont'],
        'X_disc_train': tr['X_disc'], 'X_disc_test': te['X_disc'],
        'X_disc_raw_train': tr['X_disc_raw'], 'X_disc_raw_test': te['X_disc_raw'],
        'X_combined_train': tr['X_combined'], 'X_combined_test': te['X_combined'],
        'y_train': y[idx_train], 'y_test': y[idx_test],
    }


def make_fold_splits(data, n_repeats=10, n_folds=5, base_seed=42):
    """Deterministic list of n_repeats*n_folds leak-free split dicts.

    Args:
        data: Dict from load_dataset() (must have X_raw, spec, y, disc_dim).
        n_repeats, n_folds: RepeatedStratifiedKFold parameters (default 10x5=50).
        base_seed: Fixed random_state so the same call reproduces the same folds.

    Returns:
        list of split dicts (split_data contract) each augmented with
        'repeat' (0-based), 'fold' (0-based within repeat), 'fold_id'
        (0..n_repeats*n_folds-1), 'seed' (== base_seed), and 'labeled_seed'
        (SEEDS_SUBSET[repeat] for the first len(SEEDS_SUBSET) repeats, else None).
    """
    y = np.asarray(data['y'])
    X_index = np.arange(len(y))
    rskf = RepeatedStratifiedKFold(
        n_splits=n_folds, n_repeats=n_repeats, random_state=base_seed
    )
    splits = []
    for fold_id, (idx_train, idx_test) in enumerate(rskf.split(X_index, y)):
        split = _leakfree_split_from_indices(data, idx_train, idx_test)
        repeat = fold_id // n_folds
        split['repeat'] = repeat
        split['fold'] = fold_id % n_folds
        split['fold_id'] = fold_id
        split['seed'] = base_seed
        split['labeled_seed'] = (
            SEEDS_SUBSET[repeat] if repeat < len(SEEDS_SUBSET) else None
        )
        splits.append(split)
    return splits


def run_protocol(method_fn, dataset_name, data=None, n_repeats=10, n_folds=5,
                 base_seed=42, method_name=None, predictions_dir=None, verbose=0):
    """Run a method over the repeated-CV protocol and persist per-fold predictions.

    Args:
        method_fn: callable(split, data, seed) -> (y_pred, y_prob), matching the
            probabilistic_wrappers.run_X signature.
        dataset_name: dataset name (used in the persisted filename and, if
            `data` is None, to load_dataset()).
        data: optional preloaded load_dataset() dict; if None it is loaded.
        n_repeats, n_folds, base_seed: protocol parameters.
        method_name: label for filenames/columns; defaults to method_fn.__name__.
        predictions_dir: where to write <method>_<dataset>_fold<k>.npz;
            defaults to examples/results/predictions/.
        verbose: if truthy, prints per-fold accuracy.

    Returns:
        pandas.DataFrame, one row per fold: fold_id, repeat, fold, seed,
        labeled_seed + all compute_all_metrics keys.
    """
    if data is None:
        from .data_loaders import load_dataset
        data = load_dataset(dataset_name)
    if method_name is None:
        method_name = getattr(method_fn, '__name__', 'method')
    if predictions_dir is None:
        predictions_dir = DEFAULT_PREDICTIONS_DIR
    os.makedirs(predictions_dir, exist_ok=True)

    folds = make_fold_splits(data, n_repeats=n_repeats, n_folds=n_folds,
                             base_seed=base_seed)
    rows = []
    for split in folds:
        fold_id = split['fold_id']
        y_pred, y_prob = method_fn(split, data, split['seed'])
        y_true = split['y_test']

        metrics = compute_all_metrics(y_true, np.asarray(y_pred),
                                      np.asarray(y_prob))
        metrics.update({
            'fold_id': fold_id, 'repeat': split['repeat'],
            'fold': split['fold'], 'seed': split['seed'],
            'labeled_seed': split['labeled_seed'],
        })
        rows.append(metrics)

        np.savez(
            os.path.join(predictions_dir,
                         f'{method_name}_{dataset_name}_fold{fold_id}.npz'),
            y_true=np.asarray(y_true), y_prob=np.asarray(y_prob),
            y_pred=np.asarray(y_pred),
        )
        if verbose:
            print(f"  fold {fold_id:>2}: acc={metrics['accuracy']:.4f}")

    return pd.DataFrame(rows)
