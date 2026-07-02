#!/usr/bin/env python3
"""
Inference-Latency Measurement (all datasets)

Measures per-sample inference latency for KDM and representative baselines on every
dataset. Models aren't persisted by the harness, so this is a standalone pass: each
method is trained once (seed 42), then inference over the test set is timed across
many repeats with time.perf_counter().

Extends the previous Heart-Disease-only timing (Appendix app:timing) to all datasets.
Addresses Reviewer t41B Q4/Q5.1.

Caveat: CC runs as a Julia subprocess; its measured time is dominated by process
startup + structure learning and is NOT a per-sample inference number comparable to
the in-process methods. It is reported separately and flagged in the table caption.

Usage:
    python measure_latency.py
    python measure_latency.py --datasets heart_disease german_credit
    python measure_latency.py --methods KDM XGBoost MLP --repeats 200
"""

import os
import sys
import time
import argparse
import warnings
warnings.filterwarnings('ignore')

os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)

from experiment_utils.data_loaders import load_dataset, split_data
from experiment_utils.configs import DATASET_CONFIGS
from experiment_utils.kdm_runner import (
    create_kdm_model, initialize_components, train_kdm, _prepare_inputs,
)

ALL_DATASETS = ['heart_disease', 'german_credit', 'pima_diabetes',
                'adult_income', 'australian_credit', 'crx', 'auto_mpg', 'wine_quality']
ALL_METHODS = ['KDM', 'XGBoost', 'MLP']
SEED = 42


def _time_predict(predict_fn, n_test, repeats):
    """Time a no-arg predict callable; return (total_ms_per_call, per_sample_ms)."""
    predict_fn()  # warmup (JIT / lazy graph build)
    start = time.perf_counter()
    for _ in range(repeats):
        predict_fn()
    elapsed = time.perf_counter() - start
    per_call_ms = (elapsed / repeats) * 1e3
    return per_call_ms, per_call_ms / n_test


def measure_kdm(dataset_name, data, repeats):
    import keras
    np.random.seed(SEED)
    keras.utils.set_random_seed(SEED)
    split = split_data(data, SEED)
    model, config = create_kdm_model(dataset_name, data['cont_dim'], data['disc_dim'])
    initialize_components(model, split, config, seed=SEED)
    train_kdm(model, split, config, verbose=0)
    is_dual = config['architecture'] != 'single_branch'
    _, test_inputs = _prepare_inputs(split, is_dual)
    n_test = len(split['y_test'])
    return _time_predict(lambda: model.predict(test_inputs, verbose=0), n_test, repeats)


def measure_sklearn(dataset_name, data, repeats, kind):
    from sklearn.neural_network import MLPClassifier
    split = split_data(data, SEED)
    X_train, X_test = split['X_combined_train'], split['X_combined_test']
    y_train = split['y_train']
    n_test = len(split['y_test'])

    if kind == 'XGBoost':
        try:
            from xgboost import XGBClassifier
        except Exception as e:
            raise RuntimeError(f'xgboost unavailable: {e}')
        clf = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1,
                            random_state=SEED, n_jobs=1, verbosity=0)
    elif kind == 'MLP':
        clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                            random_state=SEED)
    else:
        raise ValueError(kind)

    clf.fit(X_train, y_train)
    return _time_predict(lambda: clf.predict_proba(X_test), n_test, repeats)


def main():
    parser = argparse.ArgumentParser(description='Inference-latency measurement')
    parser.add_argument('--datasets', nargs='+', default=ALL_DATASETS)
    parser.add_argument('--methods', nargs='+', default=ALL_METHODS)
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('--output-dir', default='results')
    args = parser.parse_args()

    print('=' * 70)
    print('INFERENCE-LATENCY MEASUREMENT')
    print('=' * 70)
    print(f'Datasets: {args.datasets}')
    print(f'Methods:  {args.methods}')
    print(f'Repeats:  {args.repeats}')

    rows = []
    for dataset_name in args.datasets:
        print(f'\n{"=" * 70}\nDATASET: {dataset_name}\n{"=" * 70}')
        data = load_dataset(dataset_name)
        for method in args.methods:
            try:
                if method == 'KDM':
                    total_ms, per_sample_ms = measure_kdm(dataset_name, data, args.repeats)
                else:
                    total_ms, per_sample_ms = measure_sklearn(
                        dataset_name, data, args.repeats, method)
                status = f'{total_ms:.3f} ms/call, {per_sample_ms*1e3:.3f} us/sample'
            except Exception as e:
                total_ms, per_sample_ms = float('nan'), float('nan')
                status = f'FAILED ({e})'
            rows.append({'dataset': dataset_name, 'method': method,
                         'total_ms': total_ms, 'per_sample_ms': per_sample_ms})
            print(f'  {method:<10}: {status}')

    df = pd.DataFrame(rows)
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, 'inference_latency.csv')
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        ran = set(zip(df['dataset'], df['method']))
        mask = ~prev.apply(lambda r: (r['dataset'], r['method']) in ran, axis=1)
        df = pd.concat([prev[mask], df], ignore_index=True)
    df.to_csv(out_path, index=False)
    print(f'\nResults saved to {out_path}')


if __name__ == '__main__':
    main()
