#!/usr/bin/env python3
"""
Probabilistic Baseline Experiments: KDM Flat, MSPN, SPBN, EiNet

Runs probabilistic graphical model baselines on all datasets using the same
seeds and train-test splits as the KDM and discriminative experiments.

Usage:
    python run_probabilistic_baselines.py
    python run_probabilistic_baselines.py --datasets heart_disease german_credit
    python run_probabilistic_baselines.py --methods KDM_Flat MSPN
    python run_probabilistic_baselines.py --seeds 42 43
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


def _try_import(method_name):
    """Check if the required library for a method is available."""
    try:
        if method_name == 'KDM_Flat':
            os.environ["KERAS_BACKEND"] = "torch"
            from kdm.models import KDMGraphModel
            return True
        elif method_name == 'MSPN':
            from spn.algorithms.LearningWrappers import learn_mspn
            return True
        elif method_name == 'BN_Disc':
            from pgmpy.models import BayesianNetwork
            return True
        elif method_name == 'EiNet':
            from simple_einet.einet import Einet
            return True
        elif method_name == 'CC':
            import subprocess
            result = subprocess.run(['julia', '+1.8.5', '--version'],
                                    capture_output=True, timeout=10)
            return result.returncode == 0
        elif method_name == 'PFC':
            import torch  # noqa: F401
            repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pfc_repo')
            return os.path.isdir(repo)
    except Exception as e:
        print(f"WARNING: {method_name} not available ({e}). Skipping.")
        return False
    return False


def get_runner(method_name):
    """Get the runner function for a method (lazy import)."""
    from experiment_utils.probabilistic_wrappers import (
        run_kdm_flat, run_mspn, run_bn_disc, run_einet, run_cc, run_pfc,
    )
    runners = {
        'KDM_Flat': run_kdm_flat,
        'MSPN': run_mspn,
        'BN_Disc': run_bn_disc,
        'EiNet': run_einet,
        'CC': run_cc,
        'PFC': run_pfc,
    }
    return runners[method_name]


ALL_METHODS = ['KDM_Flat', 'MSPN', 'BN_Disc', 'EiNet', 'CC', 'PFC']
ALL_DATASETS = ['heart_disease', 'german_credit', 'pima_diabetes',
                'adult_income', 'australian_credit',
                'crx', 'auto_mpg', 'wine_quality']


def run_probabilistic_baselines_on_dataset(data, dataset_name, seeds, methods,
                                            save_predictions=None):
    """Run probabilistic baselines on a single dataset with multiple seeds."""
    print(f"\n{'='*60}")
    print(f"Running Probabilistic Baselines on {dataset_name}")
    print(f"{'='*60}")

    all_rows = []

    for i, seed in enumerate(seeds):
        print(f"\n  [{i+1}/{len(seeds)}] Seed={seed}")

        split = split_data(data, seed)

        for method_name in methods:
            try:
                # Set dataset name for CC wrapper
                if method_name == 'CC':
                    from experiment_utils.probabilistic_wrappers import run_cc
                    run_cc._current_dataset = dataset_name

                runner_fn = get_runner(method_name)
                y_pred, y_prob = runner_fn(split, data, seed)
                y_test = split['y_test']

                metrics = compute_all_metrics(y_test, y_pred, y_prob)
                metrics['seed'] = seed
                metrics['method'] = method_name
                metrics['dataset'] = dataset_name
                all_rows.append(metrics)

                # Save predictions
                if save_predictions:
                    os.makedirs(save_predictions, exist_ok=True)
                    np.savez(
                        os.path.join(save_predictions,
                                     f'{method_name.lower()}_{dataset_name}_seed{seed}.npz'),
                        y_true=y_test, y_pred=y_pred, y_prob=y_prob,
                    )

                print(f"    {method_name}: Acc={metrics['accuracy']*100:.2f}%, "
                      f"AUC={metrics['auc']:.4f}, ECE={metrics['ece']:.4f}")

            except Exception as e:
                print(f"    {method_name}: FAILED ({e})")
                metrics = {k: float('nan')
                           for k in ['accuracy', 'precision', 'recall', 'f1', 'auc', 'ece']}
                metrics['seed'] = seed
                metrics['method'] = method_name
                metrics['dataset'] = dataset_name
                all_rows.append(metrics)

    # Build summary
    df = pd.DataFrame(all_rows)
    summary = {}

    for method in df['method'].unique():
        method_df = df[df['method'] == method]
        valid = method_df.dropna(subset=['accuracy'])
        if len(valid) > 0:
            summary[method] = {
                'accuracy_mean': valid['accuracy'].mean(),
                'accuracy_std': valid['accuracy'].std(ddof=0),
                'auc_mean': valid['auc'].mean(),
                'auc_std': valid['auc'].std(ddof=0),
                'ece_mean': valid['ece'].mean(),
                'ece_std': valid['ece'].std(ddof=0),
            }

    # Print summary
    if summary:
        print(f"\n  Summary for {dataset_name}:")
        for method, s in summary.items():
            print(f"  {method}:")
            print(f"    Accuracy: {s['accuracy_mean']*100:.2f}% +/- {s['accuracy_std']*100:.2f}%")
            print(f"    AUC:      {s['auc_mean']:.4f} +/- {s['auc_std']:.4f}")
            print(f"    ECE:      {s['ece_mean']:.4f} +/- {s['ece_std']:.4f}")

    return df, summary


def main():
    parser = argparse.ArgumentParser(description='Run probabilistic baselines')
    parser.add_argument('--datasets', nargs='+', default=ALL_DATASETS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--methods', nargs='+', default=ALL_METHODS)
    parser.add_argument('--output-dir', default='results')
    args = parser.parse_args()

    print("=" * 70)
    print("PROBABILISTIC BASELINE EXPERIMENTS")
    print("=" * 70)
    print(f"Datasets: {args.datasets}")
    print(f"Seeds: {args.seeds}")
    print(f"Methods: {args.methods}")

    # Check method availability
    available_methods = []
    for method in args.methods:
        if _try_import(method):
            available_methods.append(method)
    args.methods = available_methods

    if not args.methods:
        print("ERROR: No methods available. Install required packages.")
        sys.exit(1)

    print(f"Available methods: {args.methods}")

    all_results = []
    summaries = {}

    for dataset_name in args.datasets:
        print(f"\n{'='*70}")
        print(f"DATASET: {dataset_name}")
        print(f"{'='*70}")

        data = load_dataset(dataset_name)
        predictions_dir = os.path.join(args.output_dir, 'predictions')

        df, summary = run_probabilistic_baselines_on_dataset(
            data, dataset_name, args.seeds, args.methods,
            save_predictions=predictions_dir,
        )

        all_results.append(df)
        summaries[dataset_name] = summary

    # Save results
    results_df = pd.concat(all_results, ignore_index=True)
    results_path = os.path.join(args.output_dir, 'probabilistic_baseline_results.csv')

    # Merge with existing results (don't overwrite other datasets/methods)
    if os.path.exists(results_path):
        existing_df = pd.read_csv(results_path)
        ran_combos = set(zip(results_df['dataset'], results_df['method']))
        mask = ~existing_df.apply(
            lambda r: (r['dataset'], r['method']) in ran_combos, axis=1
        )
        existing_df = existing_df[mask]
        results_df = pd.concat([existing_df, results_df], ignore_index=True)

    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to {results_path}")

    # Print final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"\n{'Dataset':<20} {'Method':<15} {'Accuracy':<25} {'AUC':<25}")
    print("-" * 85)
    for dataset_name, summary in summaries.items():
        for method, s in summary.items():
            acc_str = f"{s['accuracy_mean']*100:.2f} +/- {s['accuracy_std']*100:.2f}%"
            auc_str = f"{s['auc_mean']:.4f} +/- {s['auc_std']:.4f}"
            print(f"{dataset_name:<20} {method:<15} {acc_str:<25} {auc_str:<25}")

    print("\n" + "=" * 70)
    print("EXPERIMENTS COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    main()
