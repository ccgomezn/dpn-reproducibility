#!/usr/bin/env python3
"""E5 multi-class KDM driver (Dermatology, 6 classes).

Reuses create_kdm_model/initialize_components/train_kdm from kdm_runner, but
keeps the full (N, K) softmax matrix and scores it with the K-way multiclass
metrics instead of the binary path in run_kdm_single_seed.

Usage:
    python run_multiclass.py
    python run_multiclass.py --dataset dermatology --seeds 42 43 44 45 46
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
from experiment_utils.kdm_runner import (
    create_kdm_model, initialize_components, train_kdm, _prepare_inputs,
)
from experiment_utils.metrics import compute_multiclass_metrics, format_mean_std


def run_multiclass_single_seed(dataset_name, seed, data, num_classes,
                               config_overrides=None, verbose=0):
    """Run one multi-class KDM seed and return full-matrix probabilities + metrics.

    Returns:
        dict(metrics, y_true, y_pred, y_prob) where y_prob is (N, num_classes).
    """
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

    split = split_data(data, seed)
    model, config = create_kdm_model(
        dataset_name, data['cont_dim'], data['disc_dim'],
        config_overrides=config_overrides, num_classes=num_classes,
    )
    initialize_components(model, split, config, seed=seed)

    # train_kdm fits + returns a binary y_prob we ignore; we recompute the full
    # (N, K) matrix from the model directly.
    train_kdm(model, split, config, verbose=verbose)

    is_dual = config['architecture'] != 'single_branch'
    _, test_inputs = _prepare_inputs(split, is_dual)
    # dm2discrete already returns a normalized K-way distribution per row
    # (w sums to 1, each v row is L2-normalized), so no renormalization is needed.
    y_prob = np.asarray(model.predict(test_inputs, verbose=0))
    y_pred = np.argmax(y_prob, axis=1)
    y_true = split['y_test']

    metrics_dict = compute_multiclass_metrics(y_true, y_pred, y_prob)
    metrics_dict['seed'] = seed
    return {'metrics': metrics_dict, 'y_true': y_true,
            'y_pred': y_pred, 'y_prob': y_prob}


def run_multiclass_multi_seed(dataset_name, seeds, data, num_classes,
                              config_overrides=None, verbose=0, save_predictions=None):
    """Run multi-class KDM over seeds; return (df, summary, all_predictions)."""
    all_metrics, all_predictions = [], {}
    for i, seed in enumerate(seeds):
        print(f"\n  [{i+1}/{len(seeds)}] Seed={seed}")
        result = run_multiclass_single_seed(
            dataset_name, seed, data, num_classes, config_overrides, verbose)
        all_metrics.append(result['metrics'])
        all_predictions[seed] = {
            'y_true': result['y_true'], 'y_pred': result['y_pred'],
            'y_prob': result['y_prob'],
        }
        m = result['metrics']
        print(f"    Accuracy: {m['accuracy']*100:.2f}%, "
              f"macro-F1: {m['f1_macro']:.4f}, NLL: {m['nll']:.4f}")
        if save_predictions:
            os.makedirs(save_predictions, exist_ok=True)
            np.savez(
                os.path.join(save_predictions, f'kdm_{dataset_name}_seed{seed}.npz'),
                y_true=result['y_true'], y_pred=result['y_pred'],
                y_prob=result['y_prob'],
            )

    df = pd.DataFrame(all_metrics)
    summary = {}
    for col in ['accuracy', 'f1_macro', 'nll']:
        summary[f'{col}_mean'] = df[col].mean()
        summary[f'{col}_std'] = df[col].std(ddof=0)

    print(f"\n  Summary for {dataset_name} (KDM multi-class):")
    print(f"    Accuracy: {summary['accuracy_mean']*100:.2f} "
          f"+/- {summary['accuracy_std']*100:.2f}%")
    print(f"    macro-F1: {summary['f1_macro_mean']:.4f} "
          f"+/- {summary['f1_macro_std']:.4f}")
    print(f"    NLL:      {summary['nll_mean']:.4f} "
          f"+/- {summary['nll_std']:.4f}")
    return df, summary, all_predictions


def main():
    parser = argparse.ArgumentParser(description='Run E5 multi-class KDM experiment')
    parser.add_argument('--dataset', default='dermatology')
    parser.add_argument('--num-classes', type=int, default=6)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--verbose', type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    predictions_dir = os.path.join(args.output_dir, 'predictions')
    os.makedirs(predictions_dir, exist_ok=True)

    print("=" * 70)
    print(f"E5 MULTI-CLASS KDM: {args.dataset} ({args.num_classes} classes)")
    print("=" * 70)

    data = load_dataset(args.dataset)
    df, summary, _ = run_multiclass_multi_seed(
        args.dataset, args.seeds, data, args.num_classes,
        verbose=args.verbose, save_predictions=predictions_dir,
    )
    df['dataset'] = args.dataset
    df['method'] = 'KDM'
    out = os.path.join(args.output_dir, 'multiclass_results.csv')
    df.to_csv(out, index=False)
    print(f"\nResults saved to {out}")

    acc = format_mean_std(df['accuracy'].values, as_percentage=True, precision=2)
    nll = format_mean_std(df['nll'].values, as_percentage=False, precision=4)
    print("\n% LaTeX row (accuracy | NLL):")
    print(f"\\textbf{{KDM (Ours)}} & {acc} & {nll} \\\\")


if __name__ == "__main__":
    main()
