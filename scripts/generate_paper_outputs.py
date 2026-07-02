#!/usr/bin/env python3
"""
Generate Paper-Ready LaTeX Tables and Figures

Aggregates results from KDM, baseline, ablation, and calibration experiments
and generates LaTeX tables ready for the paper.

Prerequisites:
    Run run_kdm_experiments.py, run_baselines.py, run_ablations.py,
    and run_calibration.py first.

Usage:
    python generate_paper_outputs.py
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)

from experiment_utils.latex_tables import (
    generate_dataset_table, generate_ablation_table,
    generate_depth_table, generate_latency_table,
    generate_ci_dataset_table,
)


DATASETS = ['heart_disease', 'german_credit', 'pima_diabetes', 'adult_income',
            'australian_credit', 'crx', 'auto_mpg', 'wine_quality']
DATASET_DISPLAY_NAMES = {
    'heart_disease': 'Heart Disease',
    'german_credit': 'German Credit',
    'pima_diabetes': 'PIMA Diabetes',
    'adult_income': 'Adult Income',
    'australian_credit': 'Australian Credit',
    'crx': 'Credit Approval (CRX)',
    'auto_mpg': 'Auto MPG',
    'wine_quality': 'Wine Quality',
}

# Datasets that have a depth-ablation table (one .tex each).
DEPTH_DATASETS = ['heart_disease', 'german_credit']


def load_results(results_dir):
    """Load all CSV result files.

    Returns:
        Tuple of (kdm_df, baseline_df, ablation_df) - each may be None.
    """
    kdm_df = None
    baseline_df = None
    ablation_df = None

    kdm_path = os.path.join(results_dir, 'kdm_results.csv')
    if os.path.exists(kdm_path):
        kdm_df = pd.read_csv(kdm_path)
        print(f"Loaded KDM results: {len(kdm_df)} rows")

    baseline_path = os.path.join(results_dir, 'baseline_results.csv')
    if os.path.exists(baseline_path):
        baseline_df = pd.read_csv(baseline_path)
        print(f"Loaded baseline results: {len(baseline_df)} rows")

    ablation_path = os.path.join(results_dir, 'ablation_results.csv')
    if os.path.exists(ablation_path):
        ablation_df = pd.read_csv(ablation_path)
        print(f"Loaded ablation results: {len(ablation_df)} rows")

    return kdm_df, baseline_df, ablation_df


def build_comparison_table_data(kdm_df, baseline_df, dataset_name):
    """Build comparison data for one dataset.

    Returns:
        Dict of {method: {'accuracy': [vals], 'auc': [vals], 'ece': [vals]}}.
    """
    all_results = {}

    # Add baseline results
    if baseline_df is not None:
        ds_baselines = baseline_df[baseline_df['dataset'] == dataset_name]
        for method in ds_baselines['method'].unique():
            method_df = ds_baselines[ds_baselines['method'] == method]
            all_results[method] = {
                'accuracy': method_df['accuracy'].tolist(),
                'auc': method_df['auc'].tolist(),
                'ece': method_df['ece'].tolist(),
            }

    # Add KDM results (listed last to appear at the bottom)
    if kdm_df is not None:
        ds_kdm = kdm_df[kdm_df['dataset'] == dataset_name]
        if len(ds_kdm) > 0:
            all_results['KDM (Ours)'] = {
                'accuracy': ds_kdm['accuracy'].tolist(),
                'auc': ds_kdm['auc'].tolist(),
                'ece': ds_kdm['ece'].tolist(),
            }

    return all_results


def build_ci_table_data(per_fold_df, dataset_name):
    """Build {method: {'accuracy':[...], 'auc':[...], 'ece':[...], 'nll':[...]}}
    from the E2 repeated-CV per-fold frame for one dataset. DPN listed last."""
    ds = per_fold_df[per_fold_df['dataset'] == dataset_name]
    all_results = {}
    # Non-DPN methods first, DPN/KDM last (to render at the table bottom).
    methods = [m for m in ds['method'].unique() if str(m).upper() != 'DPN']
    methods += [m for m in ds['method'].unique() if str(m).upper() == 'DPN']
    for method in methods:
        md = ds[ds['method'] == method]
        label = 'DPN (Ours)' if str(method).upper() == 'DPN' else method
        all_results[label] = {
            'accuracy': md['accuracy'].tolist(),
            'auc': md['auc'].tolist(),
            'ece': md['ece'].tolist(),
            'nll': md['nll'].tolist() if 'nll' in md.columns else [],
        }
    return all_results


def build_ablation_table_data(ablation_df):
    """Build ablation comparison data.

    Returns:
        Dict of {config: {'accuracy': [vals], 'auc': [vals]}}.
    """
    all_results = {}

    for ablation in ablation_df['ablation'].unique():
        abl_df = ablation_df[ablation_df['ablation'] == ablation]
        all_results[ablation] = {
            'accuracy': abl_df['accuracy'].tolist(),
            'auc': abl_df['auc'].tolist(),
        }

    return all_results


def main():
    parser = argparse.ArgumentParser(description='Generate paper outputs')
    parser.add_argument('--results-dir', default='results',
                        help='Directory with result CSVs')
    parser.add_argument('--output-dir', default='paper',
                        help='Output directory for LaTeX files')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("GENERATING PAPER OUTPUTS")
    print("=" * 70)

    kdm_df, baseline_df, ablation_df = load_results(args.results_dir)

    if kdm_df is None and baseline_df is None:
        print("ERROR: No results found. Run experiments first.")
        return

    # Generate per-dataset comparison tables
    for dataset_name in DATASETS:
        display_name = DATASET_DISPLAY_NAMES[dataset_name]
        all_results = build_comparison_table_data(kdm_df, baseline_df, dataset_name)

        if not all_results:
            print(f"\n  Skipping {display_name} - no results")
            continue

        caption = f"Classification Results on {display_name} Dataset"
        table = generate_dataset_table(all_results, display_name, caption)

        output_path = os.path.join(args.output_dir, f'results_{dataset_name}.tex')
        with open(output_path, 'w') as f:
            f.write(table)
        print(f"\n  Saved: {output_path}")
        print(table)

    # Generate ablation table
    if ablation_df is not None:
        ablation_data = build_ablation_table_data(ablation_df)
        if ablation_data:
            table = generate_ablation_table(ablation_data)
            output_path = os.path.join(args.output_dir, 'ablation_table.tex')
            with open(output_path, 'w') as f:
                f.write(table)
            print(f"\n  Saved: {output_path}")
            print(table)

    # Generate depth-ablation tables (one per DEPTH_DATASETS dataset)
    depth_path = os.path.join(args.results_dir, 'depth_ablation_results.csv')
    if os.path.exists(depth_path):
        depth_df = pd.read_csv(depth_path)
        print(f"\nLoaded depth-ablation results: {len(depth_df)} rows")
        for dataset_name in DEPTH_DATASETS:
            ds = depth_df[depth_df['dataset'] == dataset_name]
            if len(ds) == 0:
                continue
            depth_results = {}
            for L in sorted(ds['depth'].unique()):
                sub = ds[ds['depth'] == L]
                depth_results[int(L)] = {
                    'accuracy': sub['accuracy'].tolist(),
                    'auc': sub['auc'].tolist(),
                    'ece': sub['ece'].tolist(),
                }
            table = generate_depth_table(depth_results, DATASET_DISPLAY_NAMES[dataset_name])
            output_path = os.path.join(args.output_dir, f'depth_table_{dataset_name}.tex')
            with open(output_path, 'w') as f:
                f.write(table)
            print(f"  Saved: {output_path}")
            print(table)

    # Generate inference-latency table (all datasets, methods as rows)
    latency_path = os.path.join(args.results_dir, 'inference_latency.csv')
    if os.path.exists(latency_path):
        latency_df = pd.read_csv(latency_path)
        print(f"\nLoaded inference-latency results: {len(latency_df)} rows")
        ds_cols = [(d, DATASET_DISPLAY_NAMES.get(d, d))
                   for d in DATASETS if d in latency_df['dataset'].unique()]
        latency_results = {}
        for method in latency_df['method'].unique():
            md = latency_df[latency_df['method'] == method]
            latency_results[method] = {
                row['dataset']: row['per_sample_ms'] for _, row in md.iterrows()
            }
        table = generate_latency_table(latency_results, ds_cols)
        output_path = os.path.join(args.output_dir, 'latency_table.tex')
        with open(output_path, 'w') as f:
            f.write(table)
        print(f"  Saved: {output_path}")
        print(table)

    # Generate E2 mean +/- 95% CI tables from the repeated-CV per-fold frame.
    cv_path = os.path.join(args.results_dir, 'repeated_cv_per_fold.csv')
    if os.path.exists(cv_path):
        cv_df = pd.read_csv(cv_path)
        print(f"\nLoaded repeated-CV per-fold results: {len(cv_df)} rows")
        for dataset_name in DATASETS:
            if dataset_name not in cv_df['dataset'].unique():
                continue
            display_name = DATASET_DISPLAY_NAMES[dataset_name]
            ci_data = build_ci_table_data(cv_df, dataset_name)
            if not ci_data:
                continue
            table = generate_ci_dataset_table(ci_data, display_name)
            output_path = os.path.join(args.output_dir, f'cv_results_{dataset_name}.tex')
            with open(output_path, 'w') as f:
                f.write(table)
            print(f"  Saved: {output_path}")
            print(table)

    # Generate summary table (all datasets, key methods)
    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\caption{Summary of Results Across All Datasets}")
    print("\\label{tab:summary}")
    print("\\begin{tabular}{llcc}")
    print("\\toprule")
    print("Dataset & Method & Accuracy (\\%) & AUC \\\\")
    print("\\midrule")

    for dataset_name in DATASETS:
        display_name = DATASET_DISPLAY_NAMES[dataset_name]
        all_results = build_comparison_table_data(kdm_df, baseline_df, dataset_name)

        if not all_results:
            continue

        first = True
        for method, metrics in all_results.items():
            acc_mean = np.mean(metrics['accuracy']) * 100
            acc_std = np.std(metrics['accuracy']) * 100
            auc_mean = np.mean(metrics['auc'])
            auc_std = np.std(metrics['auc'])

            ds_col = f"\\multirow{{{len(all_results)}}}{{*}}{{{display_name}}}" if first else ""
            is_kdm = 'KDM' in method
            if is_kdm:
                print(f"{ds_col} & \\textbf{{{method}}} & "
                      f"\\textbf{{{acc_mean:.2f} $\\pm$ {acc_std:.2f}}} & "
                      f"\\textbf{{{auc_mean:.4f} $\\pm$ {auc_std:.4f}}} \\\\")
            else:
                print(f"{ds_col} & {method} & "
                      f"{acc_mean:.2f} $\\pm$ {acc_std:.2f} & "
                      f"{auc_mean:.4f} $\\pm$ {auc_std:.4f} \\\\")
            first = False

        print("\\midrule")

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")

    print("\n" + "=" * 70)
    print("PAPER OUTPUTS COMPLETE")
    print("=" * 70)
    print(f"\nAll LaTeX files saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
