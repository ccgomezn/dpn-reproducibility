#!/usr/bin/env python3
"""
Sigma (Bandwidth) Sensitivity Sweep

Evaluates KDM accuracy when the RBF bandwidth is deliberately mis-set around the
median-pairwise-distance heuristic: factors {0.5, 1.0, 2.0}. This disentangles
"the heuristic is near-optimal" from "the model is insensitive to sigma over a
wide range."

Two regimes per factor:
  - trainable sigma (default): sigma is scaled at init, then free to adapt during
    training (measures end-to-end sensitivity to the starting bandwidth).
  - frozen sigma (--frozen): sigma is scaled at init and held fixed (measures pure
    sensitivity to the bandwidth value itself).

Addresses Reviewer pJs8 Q5.1 (sec:sigma planned sweep).

Usage:
    python run_sigma_sweep.py
    python run_sigma_sweep.py --datasets heart_disease german_credit
    python run_sigma_sweep.py --factors 0.5 1.0 2.0 --seeds 42 43 44 45 46
    python run_sigma_sweep.py --frozen      # also run the frozen-sigma regime
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)

from experiment_utils.data_loaders import load_dataset, split_data
from experiment_utils.configs import SEEDS
from experiment_utils.metrics import compute_all_metrics
from experiment_utils.kdm_runner import (
    create_kdm_model, initialize_components, train_kdm,
    scale_rbf_sigmas, set_rbf_sigma_trainable,
)

DEFAULT_DATASETS = ['heart_disease', 'german_credit']
DEFAULT_FACTORS = [0.5, 1.0, 2.0]


def run_one(dataset_name, data, seed, factor, frozen, verbose=0):
    """Build, init, scale sigma, (optionally freeze), train, and score one run."""
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

    split = split_data(data, seed)
    model, config = create_kdm_model(dataset_name, data['cont_dim'], data['disc_dim'])

    initialize_components(model, split, config, seed=seed)
    scale_rbf_sigmas(model, factor)
    if frozen:
        set_rbf_sigma_trainable(model, False)

    results = train_kdm(model, split, config, verbose=verbose)
    metrics = compute_all_metrics(results['y_true'], results['y_pred'], results['y_prob'])
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Sigma sensitivity sweep')
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--factors', nargs='+', type=float, default=DEFAULT_FACTORS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--frozen', action='store_true',
                        help='Also run the frozen-sigma regime.')
    parser.add_argument('--output-dir', default='results')
    args = parser.parse_args()

    regimes = [False] + ([True] if args.frozen else [])

    print('=' * 70)
    print('SIGMA SENSITIVITY SWEEP')
    print('=' * 70)
    print(f'Datasets: {args.datasets}')
    print(f'Factors:  {args.factors}')
    print(f'Seeds:    {args.seeds}')
    print(f'Regimes:  {"trainable + frozen" if args.frozen else "trainable"}')

    rows = []
    for dataset_name in args.datasets:
        print(f'\n{"=" * 70}\nDATASET: {dataset_name}\n{"=" * 70}')
        data = load_dataset(dataset_name)
        for frozen in regimes:
            for factor in args.factors:
                accs = []
                for seed in args.seeds:
                    try:
                        m = run_one(dataset_name, data, seed, factor, frozen)
                        accs.append(m['accuracy'])
                    except Exception as e:
                        m = {k: float('nan') for k in
                             ['accuracy', 'precision', 'recall', 'f1', 'auc', 'ece', 'nll']}
                        print(f'    factor={factor} seed={seed} FAILED ({e})')
                    m.update({'dataset': dataset_name, 'sigma_factor': factor,
                              'regime': 'frozen' if frozen else 'trainable', 'seed': seed})
                    rows.append(m)
                if accs:
                    print(f'  {"frozen" if frozen else "trainable":<9} '
                          f'sigma x {factor}: Acc={np.mean(accs)*100:.2f}% '
                          f'+/- {np.std(accs)*100:.2f}%')

    df = pd.DataFrame(rows)
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, 'sigma_sweep_results.csv')
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        ran = set(zip(df['dataset'], df['regime']))
        mask = ~prev.apply(lambda r: (r['dataset'], r['regime']) in ran, axis=1)
        df = pd.concat([prev[mask], df], ignore_index=True)
    df.to_csv(out_path, index=False)
    print(f'\nResults saved to {out_path}')


if __name__ == '__main__':
    main()
