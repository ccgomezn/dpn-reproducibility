#!/usr/bin/env python3
"""
CC minclustersize Sweep

Runs the Characteristic Circuits (CC) Bayes classifier across a sweep of the
structure-learning `minclustersize` parameter in {20, 50, 100, 200}, on the four
datasets shared with the CC paper (Adult, Australian, German, PIMA), using the same
seeds/splits as all other experiments. Reports mean +/- std for Accuracy, AUC, ECE.

Addresses Reviewer Cc6U Q5.2 (single value 50 was used previously).

Usage:
    python run_cc_minclustersize_sweep.py
    python run_cc_minclustersize_sweep.py --datasets german_credit pima_diabetes
    python run_cc_minclustersize_sweep.py --minclustersizes 20 50 100 200 --seeds 42 43
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)

from experiment_utils.data_loaders import load_dataset, split_data
from experiment_utils.configs import SEEDS
from experiment_utils.metrics import compute_all_metrics
from experiment_utils.probabilistic_wrappers import run_cc

# CC paper shares these four datasets with us.
DEFAULT_DATASETS = ['adult_income', 'australian_credit', 'german_credit', 'pima_diabetes']
DEFAULT_MINCLUSTERSIZES = [20, 50, 100, 200]


def main():
    parser = argparse.ArgumentParser(description='CC minclustersize sweep')
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--minclustersizes', nargs='+', type=int,
                        default=DEFAULT_MINCLUSTERSIZES)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--output-dir', default='results')
    args = parser.parse_args()

    print('=' * 70)
    print('CC minclustersize SWEEP')
    print('=' * 70)
    print(f'Datasets: {args.datasets}')
    print(f'minclustersizes: {args.minclustersizes}')
    print(f'Seeds: {args.seeds}')

    rows = []
    for dataset_name in args.datasets:
        print(f'\n{"=" * 70}\nDATASET: {dataset_name}\n{"=" * 70}')
        data = load_dataset(dataset_name)

        for mcs in args.minclustersizes:
            for seed in args.seeds:
                split = split_data(data, seed)
                # Configure CC wrapper for this run (function-attribute pattern).
                run_cc._current_dataset = f'{dataset_name}_mcs{mcs}'
                run_cc._minclustersize = mcs
                run_cc._leaftype = 'Normal'
                run_cc._use_rdc = False
                try:
                    y_pred, y_prob = run_cc(split, data, seed)
                    m = compute_all_metrics(split['y_test'], y_pred, y_prob)
                    status = (f"Acc={m['accuracy']*100:.2f}% "
                              f"AUC={m['auc']:.4f} ECE={m['ece']:.4f}")
                except Exception as e:
                    m = {k: float('nan') for k in
                         ['accuracy', 'precision', 'recall', 'f1', 'auc', 'ece', 'nll']}
                    status = f'FAILED ({e})'
                m.update({'dataset': dataset_name, 'minclustersize': mcs, 'seed': seed})
                rows.append(m)
                print(f'  mcs={mcs:>3} seed={seed}: {status}')

    df = pd.DataFrame(rows)
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, 'cc_minclustersize_results.csv')

    # Merge with existing (don't clobber other datasets/sizes already run).
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        ran = set(zip(df['dataset'], df['minclustersize']))
        mask = ~prev.apply(lambda r: (r['dataset'], r['minclustersize']) in ran, axis=1)
        df = pd.concat([prev[mask], df], ignore_index=True)
    df.to_csv(out_path, index=False)
    print(f'\nResults saved to {out_path}')

    # Summary table
    print('\n' + '=' * 70)
    print('SUMMARY (mean +/- std over seeds)')
    print('=' * 70)
    print(f'{"Dataset":<20}{"mcs":>6}{"Accuracy":>22}{"AUC":>22}')
    print('-' * 70)
    for dataset_name in args.datasets:
        for mcs in args.minclustersizes:
            sub = df[(df['dataset'] == dataset_name) &
                     (df['minclustersize'] == mcs)].dropna(subset=['accuracy'])
            if len(sub) == 0:
                continue
            acc = f"{sub['accuracy'].mean()*100:.2f} +/- {sub['accuracy'].std(ddof=0)*100:.2f}%"
            auc = f"{sub['auc'].mean():.4f} +/- {sub['auc'].std(ddof=0):.4f}"
            print(f'{dataset_name:<20}{mcs:>6}{acc:>22}{auc:>22}')


if __name__ == '__main__':
    main()
