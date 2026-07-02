#!/usr/bin/env python3
"""
KDM Multi-Seed Experiments

Runs KDM on all datasets with multiple seeds, reports mean +/- std,
and saves per-seed predictions for calibration analysis.

Usage:
    python run_kdm_experiments.py
    python run_kdm_experiments.py --datasets heart_disease german_credit
    python run_kdm_experiments.py --seeds 42 43 44 45 46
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
from experiment_utils.configs import SEEDS, DATASET_CONFIGS
from experiment_utils.kdm_runner import run_kdm_multi_seed
from experiment_utils.latex_tables import format_mean_std


def main():
    parser = argparse.ArgumentParser(description='Run KDM experiments with multiple seeds')
    parser.add_argument('--datasets', nargs='+',
                        default=['heart_disease', 'german_credit', 'pima_diabetes', 'adult_income',
                                 'australian_credit', 'crx', 'auto_mpg', 'wine_quality'],
                        help='Datasets to run')
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS,
                        help='Random seeds')
    parser.add_argument('--output-dir', default='results',
                        help='Output directory for results')
    parser.add_argument('--verbose', type=int, default=0,
                        help='Keras verbosity level')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    predictions_dir = os.path.join(args.output_dir, 'predictions')
    os.makedirs(predictions_dir, exist_ok=True)

    print("=" * 70)
    print("KDM MULTI-SEED EXPERIMENTS")
    print("=" * 70)
    print(f"Datasets: {args.datasets}")
    print(f"Seeds: {args.seeds}")
    print(f"Output: {args.output_dir}")

    all_results = []
    summaries = {}

    for dataset_name in args.datasets:
        print(f"\n{'=' * 70}")
        print(f"DATASET: {dataset_name}")
        print(f"{'=' * 70}")

        data = load_dataset(dataset_name)
        df, summary, predictions = run_kdm_multi_seed(
            dataset_name, args.seeds, data,
            verbose=args.verbose,
            save_predictions=predictions_dir,
        )

        df['dataset'] = dataset_name
        df['method'] = 'KDM'
        all_results.append(df)
        summaries[dataset_name] = summary

    # Save results to CSV (merge with existing results for other datasets)
    results_df = pd.concat(all_results, ignore_index=True)
    results_path = os.path.join(args.output_dir, 'kdm_results.csv')
    if os.path.exists(results_path):
        existing_df = pd.read_csv(results_path)
        # Remove rows for datasets we just re-ran
        ran_datasets = results_df['dataset'].unique()
        existing_df = existing_df[~existing_df['dataset'].isin(ran_datasets)]
        results_df = pd.concat([existing_df, results_df], ignore_index=True)
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to {results_path}")

    # Print final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"\n{'Dataset':<20} {'Accuracy':<25} {'AUC':<25} {'ECE':<20}")
    print("-" * 90)

    for dataset_name in args.datasets:
        s = summaries[dataset_name]
        acc_str = f"{s['accuracy_mean']*100:.2f} +/- {s['accuracy_std']*100:.2f}%"
        auc_str = f"{s['auc_mean']:.4f} +/- {s['auc_std']:.4f}"
        ece_str = f"{s['ece_mean']:.4f} +/- {s['ece_std']:.4f}"
        print(f"{dataset_name:<20} {acc_str:<25} {auc_str:<25} {ece_str:<20}")

    # Print LaTeX rows
    print("\n% LaTeX table rows:")
    for dataset_name in args.datasets:
        s = summaries[dataset_name]
        acc = format_mean_std(s['accuracy_mean']*100, s['accuracy_std']*100, precision=2, bold=True)
        auc = format_mean_std(s['auc_mean'], s['auc_std'], precision=4)
        ece = format_mean_std(s['ece_mean'], s['ece_std'], precision=4)
        print(f"% {dataset_name}")
        print(f"\\textbf{{KDM (Ours)}} & {acc} & {auc} & {ece} \\\\")

    print("\n" + "=" * 70)
    print("EXPERIMENTS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
