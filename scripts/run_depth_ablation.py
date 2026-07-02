#!/usr/bin/env python3
"""
Depth Ablation: L in {1, 2, 3, 4}

Inserts L-1 intermediate RBF KDM layers between the branch fan-in and the final
2-class target node. L=1 is the original single-layer model = the Gonzalez et al.
(2024/2025) instantiation. Runs multi-seed on Heart Disease and German Credit and
reports mean +/- std for Accuracy, AUC, ECE.

Addresses Reviewer HrX1 Q5.1.

Defaults (overridable via config in configs.py per dataset):
  hidden_dim    = dim_y_cont        (width of intermediate layers)
  n_comp_hidden = n_comp_target     (components per intermediate layer)

Usage:
    python run_depth_ablation.py
    python run_depth_ablation.py --datasets heart_disease --depths 1 2 3 4 --seeds 42
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)

from experiment_utils.data_loaders import load_dataset
from experiment_utils.configs import SEEDS
from experiment_utils.kdm_runner import run_kdm_single_seed

DEFAULT_DATASETS = ['heart_disease', 'german_credit']
DEFAULT_DEPTHS = [1, 2, 3, 4]


def main():
    parser = argparse.ArgumentParser(description='KDM depth ablation')
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--depths', nargs='+', type=int, default=DEFAULT_DEPTHS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--verbose', type=int, default=0)
    args = parser.parse_args()

    print('=' * 70)
    print('DEPTH ABLATION  (L=1 is the Gonzalez et al. single-layer instantiation)')
    print('=' * 70)
    print(f'Datasets: {args.datasets}')
    print(f'Depths:   {args.depths}')
    print(f'Seeds:    {args.seeds}')

    rows = []
    for dataset_name in args.datasets:
        print(f'\n{"=" * 70}\nDATASET: {dataset_name}\n{"=" * 70}')
        data = load_dataset(dataset_name)
        for L in args.depths:
            accs = []
            for seed in args.seeds:
                try:
                    r = run_kdm_single_seed(
                        dataset_name, seed, data,
                        config_overrides={'depth': L}, verbose=args.verbose,
                    )
                    m = dict(r['metrics'])
                    accs.append(m['accuracy'])
                except Exception as e:
                    m = {k: float('nan') for k in
                         ['accuracy', 'precision', 'recall', 'f1', 'auc', 'ece', 'nll']}
                    print(f'    L={L} seed={seed} FAILED ({e})')
                m.update({'dataset': dataset_name, 'depth': L, 'seed': seed})
                rows.append(m)
            if accs:
                print(f'  L={L}: Acc={np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}%  '
                      f'(n={len(accs)})')

    df = pd.DataFrame(rows)
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, 'depth_ablation_results.csv')
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        ran = set(df['dataset'])
        df = pd.concat([prev[~prev['dataset'].isin(ran)], df], ignore_index=True)
    df.to_csv(out_path, index=False)
    print(f'\nResults saved to {out_path}')


if __name__ == '__main__':
    main()
