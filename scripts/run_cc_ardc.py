#!/usr/bin/env python3
"""
CC-A^RDC Experiment (alpha-stable leaves + RDC structure learning)

Runs the Characteristic Circuits configuration matching Yu et al. (alpha-stable
continuous leaves, RDC-based structure learning, threshold 0.3, minclustersize 100)
on the four datasets shared with the CC paper (Adult, Australian, German, PIMA).

Reports BOTH metrics:
  - "Their" metric: mean joint test log-likelihood, log P(X, Y=y_true).
  - "Our" metric:    classification NLL + accuracy.

For context, the default CC config (Normal leaves, G-test splitting) is also run.

Addresses Reviewer Cc6U Q5.2.

Usage:
    python run_cc_ardc.py
    python run_cc_ardc.py --datasets german_credit pima_diabetes --seeds 42 43
    python run_cc_ardc.py --configs ardc            # only the CC-A^RDC config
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

DEFAULT_DATASETS = ['adult_income', 'australian_credit', 'german_credit', 'pima_diabetes']

# config name -> (leaftype, use_rdc, rdc_threshold, minclustersize)
CONFIGS = {
    'cc_default': ('Normal', False, 0.3, 50),
    'ardc': ('AlphaStable', True, 0.3, 100),  # matches Yu et al.
}


def _mean_joint_ll(y_test):
    """Mean joint test log-likelihood from the LL columns stashed by run_cc."""
    ll = run_cc._last_ll
    if ll is None:
        return float('nan')
    lj_true = np.where(np.asarray(y_test) == 1, ll['log_joint_1'], ll['log_joint_0'])
    return float(np.mean(lj_true))


def main():
    parser = argparse.ArgumentParser(description='CC-A^RDC experiment')
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--configs', nargs='+', default=list(CONFIGS.keys()),
                        choices=list(CONFIGS.keys()))
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--output-dir', default='results')
    args = parser.parse_args()

    print('=' * 70)
    print('CC-A^RDC EXPERIMENT (dual metrics: joint LL + NLL/accuracy)')
    print('=' * 70)
    print(f'Datasets: {args.datasets}')
    print(f'Configs:  {args.configs}')
    print(f'Seeds:    {args.seeds}')

    rows = []
    for dataset_name in args.datasets:
        print(f'\n{"=" * 70}\nDATASET: {dataset_name}\n{"=" * 70}')
        data = load_dataset(dataset_name)
        for cfg_name in args.configs:
            leaftype, use_rdc, threshold, mcs = CONFIGS[cfg_name]
            for seed in args.seeds:
                split = split_data(data, seed)
                run_cc._current_dataset = f'{dataset_name}_{cfg_name}'
                run_cc._minclustersize = mcs
                run_cc._leaftype = leaftype
                run_cc._use_rdc = use_rdc
                run_cc._rdc_threshold = threshold
                try:
                    y_pred, y_prob = run_cc(split, data, seed)
                    m = compute_all_metrics(split['y_test'], y_pred, y_prob)
                    m['joint_ll'] = _mean_joint_ll(split['y_test'])
                    status = (f"Acc={m['accuracy']*100:.2f}% NLL={m['nll']:.4f} "
                              f"jointLL={m['joint_ll']:.3f}")
                except Exception as e:
                    m = {k: float('nan') for k in
                         ['accuracy', 'precision', 'recall', 'f1', 'auc', 'ece',
                          'nll', 'joint_ll']}
                    status = f'FAILED ({e})'
                m.update({'dataset': dataset_name, 'config': cfg_name, 'seed': seed})
                rows.append(m)
                print(f'  [{cfg_name}] seed={seed}: {status}')

    df = pd.DataFrame(rows)
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, 'cc_ardc_results.csv')
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        ran = set(zip(df['dataset'], df['config']))
        mask = ~prev.apply(lambda r: (r['dataset'], r['config']) in ran, axis=1)
        df = pd.concat([prev[mask], df], ignore_index=True)
    df.to_csv(out_path, index=False)
    print(f'\nResults saved to {out_path}')

    # Summary
    print('\n' + '=' * 70)
    print('SUMMARY (mean +/- std over seeds)')
    print('=' * 70)
    print(f'{"Dataset":<18}{"Config":<12}{"Acc%":>10}{"NLL":>10}{"JointLL":>12}')
    print('-' * 62)
    for dataset_name in args.datasets:
        for cfg_name in args.configs:
            sub = df[(df['dataset'] == dataset_name) &
                     (df['config'] == cfg_name)].dropna(subset=['accuracy'])
            if len(sub) == 0:
                continue
            print(f'{dataset_name:<18}{cfg_name:<12}'
                  f'{sub["accuracy"].mean()*100:>10.2f}'
                  f'{sub["nll"].mean():>10.4f}'
                  f'{sub["joint_ll"].mean():>12.3f}')


if __name__ == '__main__':
    main()
