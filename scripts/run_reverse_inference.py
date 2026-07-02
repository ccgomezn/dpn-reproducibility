#!/usr/bin/env python3
"""E3 reverse / any-direction inference experiment.

Runs KDM reverse queries p(x_missing | x_observed, y) against imputation, k-NN,
MSPN conditional marginals, and EiNet conditional marginals on Heart, Australian,
German, and CRX. Emits examples/results/reverse_inference_results.csv and a LaTeX
table under examples/paper/.

Usage:
    python run_reverse_inference.py
    python run_reverse_inference.py --datasets heart_disease --seeds 42 43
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

from experiment_utils.data_loaders import load_dataset, split_data
from experiment_utils.configs import SEEDS
from experiment_utils.kdm_runner import (
    create_kdm_model, initialize_components, train_kdm,
)
from experiment_utils.reverse_inference import (
    held_out_features, run_kdm_reverse, run_kdm_reverse_discrete_feature,
    run_impute_reverse, run_mspn_reverse, run_einet_reverse,
)

DATASETS = ['heart_disease', 'australian_credit', 'german_credit', 'crx']


def _nan_row(dataset, method, seed, target):
    return {'dataset': dataset, 'method': method, 'seed': seed,
            'target_feature': target['name'], 'target_kind': target['kind'],
            'rmse': np.nan, 'gauss_nll': np.nan, 'crps': np.nan,
            'accuracy': np.nan, 'nll': np.nan}


def run_dataset(dataset_name, seeds):
    data = load_dataset(dataset_name)
    targets = held_out_features(dataset_name)
    rows = []
    for seed in seeds:
        np.random.seed(seed)
        split = split_data(data, seed)
        disc_dim = (split['X_disc_train'].shape[1]
                    if split['X_disc_train'] is not None else 0)

        # Train ONE KDM per seed, reuse it for every target query.
        model, config = create_kdm_model(dataset_name, data['cont_dim'], disc_dim)
        initialize_components(model, split, config, seed=seed)
        train_kdm(model, split, config, verbose=0)

        for target in targets:
            # --- KDM reverse ---
            try:
                if target['kind'] == 'discrete_feature':
                    m = run_kdm_reverse_discrete_feature(
                        dataset_name, split, config, target, seed, model=model)
                else:
                    m = run_kdm_reverse(dataset_name, split, config, target, seed,
                                        model=model)
                row = _nan_row(dataset_name, 'KDM', seed, target); row.update(m)
            except Exception as e:
                print(f"  KDM {target['name']} FAILED: {e}")
                row = _nan_row(dataset_name, 'KDM', seed, target)
            rows.append(row)

            # The genuine discrete-FEATURE reverse query (E3, Task 43) is a
            # KDM-specific Cosine-branch conditional; the imputation / MSPN /
            # EiNet baselines here answer only continuous features and the label,
            # so we emit just the KDM discrete_feature row and skip the baselines.
            if target['kind'] == 'discrete_feature':
                continue

            # --- Imputation baselines ---
            for method_name, impute in [('Mean/Mode', 'mean'), ('kNN', 'knn')]:
                try:
                    m = run_impute_reverse(split, target, target['kind'], impute)
                    row = _nan_row(dataset_name, method_name, seed, target); row.update(m)
                except Exception as e:
                    print(f"  {method_name} {target['name']} FAILED: {e}")
                    row = _nan_row(dataset_name, method_name, seed, target)
                rows.append(row)

            # --- MSPN conditional marginals ---
            try:
                m = run_mspn_reverse(split, data, target, seed)
                row = _nan_row(dataset_name, 'MSPN', seed, target); row.update(m)
            except Exception as e:
                print(f"  MSPN {target['name']} FAILED: {e}")
                row = _nan_row(dataset_name, 'MSPN', seed, target)
            rows.append(row)

            # --- EiNet conditional marginals (None -> N/A row) ---
            try:
                m = run_einet_reverse(split, data, target, seed)
            except Exception as e:
                print(f"  EiNet {target['name']} FAILED: {e}")
                m = None
            row = _nan_row(dataset_name, 'EiNet', seed, target)
            if m is not None:
                row.update(m)
            rows.append(row)

    return pd.DataFrame(rows)


def emit_latex(df, path):
    """Write a LaTeX table: per dataset x method, continuous RMSE and label NLL."""
    lines = ["\\begin{table}[h]", "\\centering",
             "\\caption{Reverse inference: continuous RMSE (held-out feature) and "
             "label NLL. Lower is better; N/A where a baseline cannot answer the query.}",
             "\\label{tab:reverse_inference}",
             "\\begin{tabular}{llcc}", "\\toprule",
             "Dataset & Method & Cont.\\ RMSE $\\downarrow$ & Label NLL $\\downarrow$ \\\\",
             "\\midrule"]
    for ds in df['dataset'].unique():
        for method in ['KDM', 'Mean/Mode', 'kNN', 'MSPN', 'EiNet']:
            sub = df[(df['dataset'] == ds) & (df['method'] == method)]
            if len(sub) == 0:
                continue
            cont = sub[sub['target_kind'] == 'continuous']['rmse'].dropna()
            disc = sub[sub['target_kind'] == 'discrete']['nll'].dropna()
            rmse_s = (f"{cont.mean():.3f} $\\pm$ {cont.std(ddof=0):.3f}"
                      if len(cont) else "N/A")
            nll_s = (f"{disc.mean():.3f} $\\pm$ {disc.std(ddof=0):.3f}"
                     if len(disc) else "N/A")
            lines.append(f"{ds} & {method} & {rmse_s} & {nll_s} \\\\")
        lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description='E3 reverse inference')
    parser.add_argument('--datasets', nargs='+', default=DATASETS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--output-dir', default='results')
    args = parser.parse_args()

    all_dfs = []
    for ds in args.datasets:
        print(f"\n{'='*60}\nReverse inference: {ds}\n{'='*60}")
        all_dfs.append(run_dataset(ds, args.seeds))

    df = pd.concat(all_dfs, ignore_index=True)
    out_csv = os.path.join(args.output_dir, 'reverse_inference_results.csv')
    os.makedirs(args.output_dir, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")

    tex = os.path.join('paper', 'reverse_inference_table.tex')
    emit_latex(df, tex)
    print(f"LaTeX table saved to {tex}")


if __name__ == '__main__':
    main()
