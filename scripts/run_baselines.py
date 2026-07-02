#!/usr/bin/env python3
"""
Baseline Experiments: MLP, GradientBoosting, RandomForest, XGBoost, LightGBM

Runs all baselines on Heart Disease, German Credit, PIMA Diabetes, and Adult Income
datasets using the same seeds and train-test splits as the KDM experiments.

Each baseline uses GridSearchCV for hyperparameter tuning on the training set.

Usage:
    python run_baselines.py
    python run_baselines.py --datasets heart_disease german_credit
    python run_baselines.py --seeds 42 43 44 45 46
    python run_baselines.py --no-tuning  # Skip GridSearchCV, use defaults
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)

from experiment_utils.data_loaders import load_dataset, split_data
from experiment_utils.configs import SEEDS, BASELINE_GRIDS
from experiment_utils.metrics import compute_all_metrics


def _try_import_xgboost():
    try:
        from xgboost import XGBClassifier
        return XGBClassifier
    except Exception as e:
        print(f"WARNING: xgboost not available ({e}). Skipping XGBoost baseline.")
        print("  Install with: pip install xgboost && brew install libomp")
        return None


def _try_import_lightgbm():
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier
    except Exception as e:
        print(f"WARNING: lightgbm not available ({e}). Skipping LightGBM baseline.")
        print("  Install with: pip install lightgbm")
        return None


def create_baseline_models(seed, use_tuning=True):
    """Create baseline model definitions.

    Args:
        seed: Random seed.
        use_tuning: If True, return (model, param_grid) for GridSearchCV.
                    If False, return (model, None) with reasonable defaults.

    Returns:
        Dict of {name: (model, param_grid_or_None)}.
    """
    models = {}

    # MLP
    if use_tuning:
        models['MLP'] = (
            MLPClassifier(max_iter=500, early_stopping=True,
                          validation_fraction=0.1, random_state=seed, verbose=False),
            BASELINE_GRIDS['MLP'],
        )
    else:
        models['MLP'] = (
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                          early_stopping=True, validation_fraction=0.1,
                          random_state=seed, verbose=False),
            None,
        )

    # Gradient Boosting
    if use_tuning:
        models['GradientBoosting'] = (
            GradientBoostingClassifier(random_state=seed),
            BASELINE_GRIDS['GradientBoosting'],
        )
    else:
        models['GradientBoosting'] = (
            GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                       learning_rate=0.1, random_state=seed),
            None,
        )

    # Random Forest
    if use_tuning:
        models['RandomForest'] = (
            RandomForestClassifier(random_state=seed),
            BASELINE_GRIDS['RandomForest'],
        )
    else:
        models['RandomForest'] = (
            RandomForestClassifier(n_estimators=200, max_depth=10,
                                    random_state=seed),
            None,
        )

    # XGBoost
    XGBClassifier = _try_import_xgboost()
    if XGBClassifier is not None:
        if use_tuning:
            models['XGBoost'] = (
                XGBClassifier(random_state=seed, eval_metric='logloss',
                              verbosity=0, use_label_encoder=False),
                BASELINE_GRIDS['XGBoost'],
            )
        else:
            models['XGBoost'] = (
                XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                              random_state=seed, eval_metric='logloss',
                              verbosity=0, use_label_encoder=False),
                None,
            )

    # LightGBM
    LGBMClassifier = _try_import_lightgbm()
    if LGBMClassifier is not None:
        if use_tuning:
            models['LightGBM'] = (
                LGBMClassifier(random_state=seed, verbose=-1),
                BASELINE_GRIDS['LightGBM'],
            )
        else:
            models['LightGBM'] = (
                LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                               random_state=seed, verbose=-1),
                None,
            )

    return models


def run_baselines_on_dataset(data, dataset_name, seeds, use_tuning=True,
                             save_predictions=None):
    """Run all baselines on a dataset with multiple seeds.

    Args:
        data: Dict from load_dataset().
        dataset_name: Name of the dataset.
        seeds: List of random seeds.
        use_tuning: Whether to use GridSearchCV.
        save_predictions: Directory to save .npz prediction files.

    Returns:
        Tuple of (results_list, summary_dict).
    """
    print(f"\n{'='*60}")
    print(f"Running Baselines on {dataset_name}")
    print(f"{'='*60}")

    all_rows = []

    for i, seed in enumerate(seeds):
        print(f"\n  [{i+1}/{len(seeds)}] Seed={seed}")

        split = split_data(data, seed)
        X_train = split['X_combined_train']
        X_test = split['X_combined_test']
        y_train = split['y_train']
        y_test = split['y_test']

        models = create_baseline_models(seed, use_tuning=use_tuning)

        for model_name, (model, param_grid) in models.items():
            # Fit with or without tuning
            if param_grid is not None:
                gs = GridSearchCV(
                    model, param_grid, cv=3, scoring='accuracy',
                    n_jobs=-1, verbose=0, refit=True,
                )
                gs.fit(X_train, y_train)
                best_model = gs.best_estimator_
            else:
                model.fit(X_train, y_train)
                best_model = model

            y_pred = best_model.predict(X_test)
            y_prob = best_model.predict_proba(X_test)[:, 1]

            metrics = compute_all_metrics(y_test, y_pred, y_prob)
            metrics['seed'] = seed
            metrics['method'] = model_name
            metrics['dataset'] = dataset_name
            all_rows.append(metrics)

            # Save predictions
            if save_predictions:
                os.makedirs(save_predictions, exist_ok=True)
                np.savez(
                    os.path.join(save_predictions,
                                 f'{model_name.lower()}_{dataset_name}_seed{seed}.npz'),
                    y_true=y_test, y_pred=y_pred, y_prob=y_prob,
                )

            print(f"    {model_name}: Acc={metrics['accuracy']*100:.2f}%, "
                  f"AUC={metrics['auc']:.4f}, ECE={metrics['ece']:.4f}")

    # Build summary
    df = pd.DataFrame(all_rows)
    summary = {}

    for method in df['method'].unique():
        method_df = df[df['method'] == method]
        summary[method] = {}
        for col in ['accuracy', 'auc', 'precision', 'recall', 'f1', 'ece']:
            summary[method][f'{col}_mean'] = method_df[col].mean()
            summary[method][f'{col}_std'] = method_df[col].std()

    # Print summary
    print(f"\n{'='*60}")
    print(f"RESULTS SUMMARY: {dataset_name}")
    print(f"{'='*60}")
    for method, s in summary.items():
        print(f"\n  {method}:")
        print(f"    Accuracy: {s['accuracy_mean']*100:.2f}% +/- {s['accuracy_std']*100:.2f}%")
        print(f"    AUC:      {s['auc_mean']:.4f} +/- {s['auc_std']:.4f}")
        print(f"    ECE:      {s['ece_mean']:.4f} +/- {s['ece_std']:.4f}")

    return df, summary


def main():
    parser = argparse.ArgumentParser(description='Run baseline experiments')
    parser.add_argument('--datasets', nargs='+',
                        default=['heart_disease', 'german_credit', 'pima_diabetes', 'adult_income',
                                 'australian_credit', 'crx', 'auto_mpg', 'wine_quality'],
                        help='Datasets to run')
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS,
                        help='Random seeds')
    parser.add_argument('--output-dir', default='results',
                        help='Output directory')
    parser.add_argument('--no-tuning', action='store_true',
                        help='Skip GridSearchCV, use default hyperparameters')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    predictions_dir = os.path.join(args.output_dir, 'predictions')

    print("=" * 70)
    print("BASELINE EXPERIMENTS")
    print("=" * 70)
    print(f"Datasets: {args.datasets}")
    print(f"Seeds: {args.seeds}")
    print(f"Tuning: {'OFF' if args.no_tuning else 'ON (GridSearchCV)'}")

    all_dfs = []
    all_summaries = {}

    for dataset_name in args.datasets:
        print(f"\n{'=' * 70}")
        print(f"DATASET: {dataset_name}")
        print(f"{'=' * 70}")

        data = load_dataset(dataset_name)
        df, summary = run_baselines_on_dataset(
            data, dataset_name, args.seeds,
            use_tuning=not args.no_tuning,
            save_predictions=predictions_dir,
        )
        all_dfs.append(df)
        all_summaries[dataset_name] = summary

    # Save combined results
    results_df = pd.concat(all_dfs, ignore_index=True)
    results_path = os.path.join(args.output_dir, 'baseline_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to {results_path}")

    # Print final summary table
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    for dataset_name in args.datasets:
        print(f"\n  {dataset_name}:")
        print(f"    {'Method':<20} {'Accuracy':<22} {'AUC':<22} {'ECE':<18}")
        print(f"    {'-'*80}")
        for method, s in all_summaries[dataset_name].items():
            acc = f"{s['accuracy_mean']*100:.2f} +/- {s['accuracy_std']*100:.2f}%"
            auc = f"{s['auc_mean']:.4f} +/- {s['auc_std']:.4f}"
            ece = f"{s['ece_mean']:.4f} +/- {s['ece_std']:.4f}"
            print(f"    {method:<20} {acc:<22} {auc:<22} {ece:<18}")

    # Print LaTeX rows
    print("\n% LaTeX table rows:")
    for dataset_name in args.datasets:
        print(f"\n% {dataset_name}")
        for method, s in all_summaries[dataset_name].items():
            acc_m = s['accuracy_mean'] * 100
            acc_s = s['accuracy_std'] * 100
            auc_m = s['auc_mean']
            auc_s = s['auc_std']
            ece_m = s['ece_mean']
            ece_s = s['ece_std']
            print(f"{method} & {acc_m:.2f} $\\pm$ {acc_s:.2f} & "
                  f"{auc_m:.4f} $\\pm$ {auc_s:.4f} & "
                  f"{ece_m:.4f} $\\pm$ {ece_s:.4f} \\\\")

    print("\n" + "=" * 70)
    print("EXPERIMENTS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
