#!/usr/bin/env python3
"""E2 -- Repeated-CV re-run of DPN (KDM) + all baselines on the leak-free pipeline.

Re-evaluates every (dataset, method) cell under the repeated stratified k-fold
protocol (protocol.run_protocol: 10 repeats x 5 folds = 50 estimates per cell,
spec 4.2) on the leakage-free per-fold preprocessing (spec 4.1). Each cell's 50
per-fold metrics are aggregated into mean + 95% CI via aggregate_cv, and written
to results/repeated_cv_results.csv (aggregated) and results/repeated_cv_per_fold.csv
(raw folds; E1/E4 analyze these). run_protocol also persists per-fold predictions
(y_true, y_prob, y_pred) to results/predictions/ for E1/E4.

Compute cost (honest): Adult Income (~30k rows) dominates. A single DPN fit on
Adult is minutes; 50 folds x DPN is on the order of hours on CPU. Heart/PIMA/
Australian/German/CRX are cheap (<1 min/fold). The driver writes results
incrementally per cell and merges with any existing CSV, so an interrupted Adult
run resumes without recomputing finished cells. Subset with --datasets/--methods
to run the cheap cells first.

Usage:
    python run_repeated_cv.py
    python run_repeated_cv.py --datasets heart_disease german_credit
    python run_repeated_cv.py --methods DPN KDM_Flat EiNet
    python run_repeated_cv.py --datasets adult_income --methods DPN  # the expensive cell
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                    # scripts/ (for sibling drivers, e.g. run_baselines)

from experiment_utils.protocol import run_protocol
from experiment_utils.cv_aggregate import aggregate_cv
from experiment_utils.probabilistic_wrappers import (
    run_kdm_flat, run_mspn, run_bn_disc, run_einet, run_cc, run_pfc,
)
from run_baselines import create_baseline_models

# Metrics aggregated into mean + 95% CI (keys emitted by compute_all_metrics).
METRIC_KEYS = ['accuracy', 'auc', 'ece', 'nll', 'precision', 'recall', 'f1']

# Non-DPN methods: the existing run_X(split, data, seed) wrappers.
METHODS = {
    'KDM_Flat': run_kdm_flat,
    'MSPN': run_mspn,
    'BN_Disc': run_bn_disc,
    'EiNet': run_einet,
    'CC': run_cc,
    'PFC': run_pfc,
}

# Discriminative baselines (spec: same 50-fold protocol as DPN/probabilistic
# baselines, fixed hyperparameters -- no per-fold GridSearch). XGBoost/LightGBM
# are optionally-installed; create_baseline_models() already guards their
# imports and simply omits the key if unavailable, so we only register the
# names that are actually available in this environment.
DISC_METHOD_NAMES = ['MLP', 'GradientBoosting', 'RandomForest', 'XGBoost', 'LightGBM']


def make_disc_method_fn(name):
    """Build a method_fn(split, data, seed) -> (y_pred, y_prob) for a fixed-
    hyperparameter discriminative baseline (MLP, GradientBoosting,
    RandomForest, XGBoost, LightGBM), matching the SAME contract the
    probabilistic run_X wrappers use so it plugs into run_protocol unchanged.

    Only consumes split['X_combined_train'], split['X_combined_test'], and
    split['y_train'] -- the per-fold split from run_protocol is already
    leak-free (preprocessing fit train-only), so this adapter must NOT re-fit
    any scaler/encoder or call split_data itself.
    """

    def method_fn(split, data, seed):
        models = create_baseline_models(seed, use_tuning=False)
        if name not in models:
            raise RuntimeError(
                f"Discriminative baseline '{name}' is unavailable in this "
                f"environment (optional dependency not installed)."
            )
        model = models[name][0]
        model.fit(split['X_combined_train'], split['y_train'])
        y_prob = model.predict_proba(split['X_combined_test'])[:, 1]
        y_pred = (y_prob > 0.5).astype(int)
        return y_pred, y_prob

    method_fn.__name__ = name
    return method_fn


def _available_disc_methods():
    """Discriminative method names actually available in this environment,
    skipping optionally-installed libraries (XGBoost/LightGBM) gracefully."""
    probe = create_baseline_models(seed=0, use_tuning=False)
    available = []
    for name in DISC_METHOD_NAMES:
        if name in probe:
            available.append(name)
        else:
            print(f"NOTE: discriminative baseline '{name}' unavailable "
                  f"(optional dependency not installed) -- skipping.")
    return available


for _name in _available_disc_methods():
    METHODS[_name] = make_disc_method_fn(_name)

ALL_METHODS = ['DPN'] + list(METHODS.keys())
ALL_DATASETS = ['heart_disease', 'german_credit', 'pima_diabetes',
                'adult_income', 'australian_credit',
                'crx', 'auto_mpg', 'wine_quality']


def make_dpn_method_fn(dataset_name, config_overrides=None):
    """Build a method_fn(split, data, seed) -> (y_pred, y_prob) for DPN (KDM).

    Thin adapter wrapping the existing kdm_runner pipeline so DPN plugs into the
    same protocol.run_protocol contract as the baseline run_X wrappers. The
    per-fold `split` is produced by run_protocol (leak-free), so this adapter
    does NOT re-split -- it only seeds, builds, initializes, and trains.
    """
    import keras
    from experiment_utils.kdm_runner import (
        create_kdm_model, initialize_components, train_kdm,
    )

    def method_fn(split, data, seed):
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)
        model, config = create_kdm_model(
            dataset_name, data['cont_dim'], data['disc_dim'], config_overrides
        )
        initialize_components(model, split, config, seed=seed)
        results = train_kdm(model, split, config, verbose=0)
        return results['y_pred'], results['y_prob']

    return method_fn


def _resolve_method_fn(method_name, dataset_name):
    """Return the (split, data, seed) -> (y_pred, y_prob) fn for a method."""
    if method_name == 'DPN':
        return make_dpn_method_fn(dataset_name)
    if method_name == 'CC':
        # CC wrapper needs the dataset name to build its prediction filename.
        run_cc._current_dataset = dataset_name
    return METHODS[method_name]


def _aggregate_cell(per_fold_df):
    """Aggregate one cell's per-fold frame into a single mean+CI row dict."""
    row = {}
    n_valid = None
    for key in METRIC_KEYS:
        if key not in per_fold_df.columns:
            continue
        agg = aggregate_cv(per_fold_df[key].tolist())
        row[f'{key}_mean'] = agg['mean']
        row[f'{key}_std'] = agg['std']
        row[f'{key}_ci_low'] = agg['ci_low']
        row[f'{key}_ci_high'] = agg['ci_high']
        if key == 'accuracy':
            n_valid = agg['n']
    row['n_folds_valid'] = n_valid if n_valid is not None else len(per_fold_df)
    return row


def _merge_and_write(new_df, path, key_cols):
    """Write new_df to `path`, dropping any existing rows for the same cells."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        existing = pd.read_csv(path)
        ran = set(map(tuple, new_df[key_cols].values.tolist()))
        keep = ~existing.apply(
            lambda r: tuple(r[c] for c in key_cols) in ran, axis=1)
        existing = existing[keep]
        new_df = pd.concat([existing, new_df], ignore_index=True)
    new_df.to_csv(path, index=False)
    return new_df


def run_repeated_cv(datasets, methods, n_repeats=10, n_folds=5,
                    output_dir='results', predictions_dir=None):
    """Run repeated CV for every (dataset, method) cell and aggregate to mean+CI.

    Args:
        datasets: list of dataset names (members of ALL_DATASETS).
        methods: list including 'DPN' and/or keys of METHODS.
        n_repeats, n_folds: protocol dims (default 10 x 5 = 50 estimates).
        output_dir: directory for the two output CSVs.
        predictions_dir: if set, passed to run_protocol to persist per-fold
            predictions (defaults to <output_dir>/predictions).

    Returns:
        Aggregated DataFrame (one row per dataset x method).
    """
    if predictions_dir is None:
        predictions_dir = os.path.join(output_dir, 'predictions')

    per_fold_path = os.path.join(output_dir, 'repeated_cv_per_fold.csv')
    agg_path = os.path.join(output_dir, 'repeated_cv_results.csv')

    agg_rows = []

    for dataset_name in datasets:
        for method_name in methods:
            print(f"\n{'='*60}\n[repeated-CV] {dataset_name} x {method_name}\n{'='*60}")
            method_fn = _resolve_method_fn(method_name, dataset_name)
            per_fold = run_protocol(
                method_fn, dataset_name,
                n_repeats=n_repeats, n_folds=n_folds,
                predictions_dir=predictions_dir, method_name=method_name,
            )
            per_fold = per_fold.copy()
            per_fold['dataset'] = dataset_name
            per_fold['method'] = method_name

            cell = _aggregate_cell(per_fold)
            cell['dataset'] = dataset_name
            cell['method'] = method_name
            agg_rows.append(cell)

            # Incremental per-cell persistence so an interrupted (e.g. Adult)
            # run resumes without recomputing finished cells.
            _merge_and_write(per_fold, per_fold_path,
                             key_cols=['dataset', 'method', 'repeat', 'fold'])
            _merge_and_write(pd.DataFrame([cell]), agg_path,
                             key_cols=['dataset', 'method'])
            acc = cell.get('accuracy_mean', float('nan'))
            print(f"    accuracy mean={acc:.4f} "
                  f"[{cell.get('accuracy_ci_low', float('nan')):.4f}, "
                  f"{cell.get('accuracy_ci_high', float('nan')):.4f}] "
                  f"over {cell['n_folds_valid']} folds")

    agg_df = pd.DataFrame(agg_rows)
    print(f"\nAggregated results -> {agg_path}")
    print(f"Raw per-fold estimates -> {per_fold_path}")
    return agg_df


def main():
    parser = argparse.ArgumentParser(description='E2 repeated-CV re-run')
    parser.add_argument('--datasets', nargs='+', default=ALL_DATASETS)
    parser.add_argument('--methods', nargs='+', default=ALL_METHODS)
    parser.add_argument('--n-repeats', type=int, default=10)
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--output-dir', default='results')
    args = parser.parse_args()

    print("=" * 70)
    print("E2: REPEATED-CV RE-RUN (DPN + baselines, leak-free)")
    print("=" * 70)
    print(f"Datasets: {args.datasets}")
    print(f"Methods:  {args.methods}")
    print(f"Protocol: {args.n_repeats} repeats x {args.n_folds} folds "
          f"= {args.n_repeats * args.n_folds} estimates/cell")

    run_repeated_cv(
        datasets=args.datasets, methods=args.methods,
        n_repeats=args.n_repeats, n_folds=args.n_folds,
        output_dir=args.output_dir,
    )

    print("\n" + "=" * 70)
    print("E2 REPEATED-CV COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    main()
