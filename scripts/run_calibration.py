#!/usr/bin/env python3
"""
Calibration Analysis: ECE and Reliability Diagrams

Loads saved predictions from KDM and baseline experiments, computes ECE,
and generates reliability (calibration) diagrams.

Prerequisites:
    Run run_kdm_experiments.py and run_baselines.py first to generate predictions.

Usage:
    python run_calibration.py
    python run_calibration.py --datasets heart_disease german_credit
"""

import os
import sys
import argparse
import glob
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)

from experiment_utils.metrics import expected_calibration_error, compute_all_metrics
from experiment_utils.plotting import plot_reliability_diagram


def load_predictions(predictions_dir, dataset_name):
    """Load all saved predictions for a dataset.

    Args:
        predictions_dir: Directory containing .npz files.
        dataset_name: Name of the dataset.

    Returns:
        Dict of {method_name: {'seeds': {seed: (y_true, y_pred, y_prob)}}}.
    """
    methods = {}
    pattern = os.path.join(predictions_dir, f'*_{dataset_name}_seed*.npz')
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"  WARNING: No prediction files found for {dataset_name} in {predictions_dir}")
        return methods

    for filepath in files:
        filename = os.path.basename(filepath)
        # Parse: method_dataset_seedN.npz
        parts = filename.replace('.npz', '').split(f'_{dataset_name}_seed')
        if len(parts) != 2:
            continue
        method_name = parts[0]
        seed = int(parts[1])

        data = np.load(filepath)
        y_true = data['y_true']
        y_prob = data['y_prob']
        y_pred = data.get('y_pred', (y_prob > 0.5).astype(int))

        if method_name not in methods:
            methods[method_name] = {'seeds': {}}
        methods[method_name]['seeds'][seed] = (y_true, y_pred, y_prob)

    return methods


def compute_calibration_table(methods_data):
    """Compute ECE for all methods across seeds.

    Args:
        methods_data: Dict from load_predictions().

    Returns:
        Dict of {method: {'ece_mean', 'ece_std', 'ece_values'}}.
    """
    results = {}

    for method, data in methods_data.items():
        ece_values = []
        for seed, (y_true, y_pred, y_prob) in data['seeds'].items():
            ece = expected_calibration_error(y_true, y_prob)
            ece_values.append(ece)

        results[method] = {
            'ece_mean': np.mean(ece_values),
            'ece_std': np.std(ece_values),
            'ece_values': ece_values,
        }

    return results


def generate_reliability_diagrams(methods_data, dataset_name, output_dir):
    """Generate reliability diagrams using predictions from the best seed.

    Uses the seed with median performance for the most representative plot.

    Args:
        methods_data: Dict from load_predictions().
        dataset_name: Dataset name.
        output_dir: Directory to save figures.
    """
    # For the reliability diagram, use predictions from seed with median ECE
    plot_data = {}

    for method, data in methods_data.items():
        # Pick the seed with median ECE for the most representative plot
        ece_by_seed = {}
        for seed, (y_true, y_pred, y_prob) in data['seeds'].items():
            ece_by_seed[seed] = expected_calibration_error(y_true, y_prob)

        if not ece_by_seed:
            continue

        # Sort by ECE and pick middle seed
        sorted_seeds = sorted(ece_by_seed.keys(), key=lambda s: ece_by_seed[s])
        median_seed = sorted_seeds[len(sorted_seeds) // 2]

        y_true, _, y_prob = data['seeds'][median_seed]
        plot_data[method] = (y_true, y_prob)

    if plot_data:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f'reliability_{dataset_name}.png')
        plot_reliability_diagram(plot_data, dataset_name, save_path)


def main():
    parser = argparse.ArgumentParser(description='Run calibration analysis')
    parser.add_argument('--datasets', nargs='+',
                        default=['heart_disease', 'german_credit', 'pima_diabetes', 'adult_income'],
                        help='Datasets to analyze')
    parser.add_argument('--predictions-dir', default='results/predictions',
                        help='Directory with .npz prediction files')
    parser.add_argument('--output-dir', default='results/figures',
                        help='Output directory for figures')
    args = parser.parse_args()

    print("=" * 70)
    print("CALIBRATION ANALYSIS")
    print("=" * 70)

    all_calibration = {}

    for dataset_name in args.datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*60}")

        methods_data = load_predictions(args.predictions_dir, dataset_name)

        if not methods_data:
            print(f"  Skipping {dataset_name} - no predictions found")
            continue

        print(f"  Found methods: {list(methods_data.keys())}")
        for method, data in methods_data.items():
            print(f"    {method}: {len(data['seeds'])} seeds")

        # Compute ECE table
        calibration = compute_calibration_table(methods_data)
        all_calibration[dataset_name] = calibration

        print(f"\n  ECE Results:")
        print(f"  {'Method':<20} {'ECE (lower=better)':<25}")
        print(f"  {'-'*45}")
        for method, cal in sorted(calibration.items(), key=lambda x: x[1]['ece_mean']):
            print(f"  {method:<20} {cal['ece_mean']:.4f} +/- {cal['ece_std']:.4f}")

        # Generate reliability diagram
        generate_reliability_diagrams(methods_data, dataset_name, args.output_dir)

    # Print combined calibration table (LaTeX)
    print("\n" + "=" * 70)
    print("COMBINED CALIBRATION TABLE (LaTeX)")
    print("=" * 70)
    print("\\begin{tabular}{l" + "c" * len(args.datasets) + "}")
    print("\\toprule")
    header = "Method & " + " & ".join([d.replace('_', ' ').title() for d in args.datasets if d in all_calibration])
    print(header + " \\\\")
    print("\\midrule")

    # Collect all methods across datasets
    all_methods = set()
    for cal in all_calibration.values():
        all_methods.update(cal.keys())

    for method in sorted(all_methods):
        row = [method]
        for dataset_name in args.datasets:
            if dataset_name in all_calibration and method in all_calibration[dataset_name]:
                cal = all_calibration[dataset_name][method]
                row.append(f"{cal['ece_mean']:.4f} $\\pm$ {cal['ece_std']:.4f}")
            else:
                row.append("--")
        print(" & ".join(row) + " \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")

    print("\n" + "=" * 70)
    print("CALIBRATION ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
