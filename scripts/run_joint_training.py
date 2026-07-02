#!/usr/bin/env python3
"""
E3b: Jointly-trained DPN (lambda generative sweep). CONDITIONAL EXPERIMENT.

  *** GATE: run this ONLY if E3's reverse-inference result is weak. ***
  E3 (examples/run_reverse_inference.py, over KDMGraphModel.query /
  query_discrete_feature) already reports KDM reverse-inference metrics against
  imputation / MSPN / EiNet baselines on Heart, Australian, German, and CRX. If
  that result is already competitive, DO NOT run this sweep's main() -- the code
  below is built and tested (Tasks 60-62) but left DORMANT. This driver is the
  "planned and ready" fallback for if reverse quality needs a discriminative +
  generative hybrid objective to close the gap.

What it does: sweeps the generative coefficient lambda in {0, 0.1, 1} on the
target KDMLayer (via config_overrides={'generative': lam}, wired in Task 60:
see experiment_utils/kdm_runner.py's _depth_chain target_node builder). For
each (dataset, lambda, seed) it trains ONE fresh KDM and reports:
  - FORWARD metrics (accuracy/auc/ece/nll via compute_all_metrics) -- expected
    to be ~preserved as lambda grows (adding -lambda*log p(x,y) trades a little
    discriminative accuracy for a lot of generative quality).
  - REVERSE-inference metrics, reusing E3's real query machinery in
    experiment_utils/reverse_inference.py (held_out_features, run_kdm_reverse,
    run_kdm_reverse_discrete_feature) UNMODIFIED -- this driver does not
    reimplement or touch the (variance-correct, T40/41) reverse query or the
    generative knob itself, it only aggregates per-target outputs into four
    summary columns -- expected to IMPROVE as lambda grows, since the model is
    now trained to also explain p(x, y) and not just discriminate y.

Datasets without a held_out_features() spec (e.g. pima_diabetes, adult_income)
have no reverse target and get NaN reverse columns; the four E3 dual-branch
datasets (heart_disease, australian_credit, german_credit, crx) are the
DEFAULT_DATASETS for this sweep.

COMPUTE POLICY: main() trains one fresh KDM per (dataset, lambda, seed) cell --
this is compute-heavy (len(datasets) * len(lambdas) * len(seeds) trainings).
Task 62 builds and smoke-tests this driver; the full sweep across all default
datasets/seeds is deferred and is the user's to run, and only if E3's own
reverse-inference report (results/reverse_inference_results.csv) shows weak
KDM reverse quality relative to the baselines.

Usage:
    python run_joint_training.py
    python run_joint_training.py --datasets heart_disease australian_credit
    python run_joint_training.py --lambdas 0 0.1 1 --seeds 42 43 44 45 46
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
from experiment_utils.metrics import compute_all_metrics
from experiment_utils.kdm_runner import (
    create_kdm_model, initialize_components, train_kdm,
)
# E3's real reverse-inference machinery (query() wrappers). Reused as-is; this
# driver does not modify or reimplement the reverse query or the generative knob.
from experiment_utils.reverse_inference import (
    held_out_features, run_kdm_reverse, run_kdm_reverse_discrete_feature,
)

# E3 chose these four datasets for reverse inference (Heart, Australian, German, CRX).
DEFAULT_DATASETS = ['heart_disease', 'australian_credit', 'german_credit', 'crx']
DEFAULT_LAMBDAS = [0.0, 0.1, 1.0]

_REVERSE_KEYS = ('reverse_rmse', 'reverse_nll', 'reverse_acc', 'reverse_nll_disc')


def evaluate_reverse_metrics(dataset_name, split, config, seed, model):
    """Aggregate E3's per-target reverse query outputs into 4 summary columns.

    Iterates held_out_features(dataset_name) and dispatches each target to the
    matching E3 evaluator (run_kdm_reverse for 'continuous'/'discrete' targets,
    run_kdm_reverse_discrete_feature for the genuine categorical-feature target),
    reusing the already-trained `model` for every target (no retraining). This
    function is a thin aggregator: it does not touch the reverse query math.

    Returns:
        dict(reverse_rmse, reverse_nll, reverse_acc, reverse_nll_disc). A column
        is float('nan') if the dataset has no matching held-out target or the
        query failed for this (dataset, seed).

    Column mapping (one dataset may define at most one target per kind, per
    experiment_utils/reverse_inference.py's _HELD_OUT spec):
        reverse_rmse      <- the 'continuous' target's RMSE (held-out numeric
                             feature, e.g. cholesterol for heart_disease).
        reverse_nll       <- the 'continuous' target's Gaussian NLL.
        reverse_acc       <- the 'discrete' (label) target's forward accuracy,
                             i.e. how well the trained model still predicts y
                             (see reverse_inference.py's module docstring: the
                             label reverse query is answered via the ordinary
                             forward pass, which is mathematically equivalent to
                             querying the target node's discrete output).
        reverse_nll_disc  <- the 'discrete_feature' target's categorical NLL
                             (a genuinely held-out discrete FEATURE, distinct
                             from the label -- e.g. 'sex' for heart_disease),
                             answered via the Cosine-branch query. NaN for
                             datasets with no discrete branch.
    """
    out = {k: float('nan') for k in _REVERSE_KEYS}
    try:
        targets = held_out_features(dataset_name)
    except ValueError:
        return out  # no reverse spec for this dataset (e.g. pima_diabetes)

    for target in targets:
        if target['kind'] == 'continuous':
            m = run_kdm_reverse(dataset_name, split, config, target, seed,
                                model=model)
            out['reverse_rmse'] = m['rmse']
            out['reverse_nll'] = m['gauss_nll']
        elif target['kind'] == 'discrete':
            m = run_kdm_reverse(dataset_name, split, config, target, seed,
                                model=model)
            out['reverse_acc'] = m['accuracy']
        elif target['kind'] == 'discrete_feature':
            m = run_kdm_reverse_discrete_feature(
                dataset_name, split, config, target, seed, model=model)
            out['reverse_nll_disc'] = m['nll']
    return out


def run_one_lambda(dataset_name, data, seed, lam, verbose=0):
    """Train DPN with target generative=lam and score forward + reverse metrics.

    Args:
        dataset_name: dataset key in DATASET_CONFIGS.
        data: dict from load_dataset().
        seed: random seed (also fixes the fold via split_data).
        lam: generative coefficient (lambda) on the target KDMLayer.
        verbose: keras verbosity.

    Returns:
        dict with dataset/lambda/seed plus forward metrics (accuracy, auc, ece,
        nll, ...) and reverse metrics (reverse_rmse, reverse_nll, reverse_acc,
        reverse_nll_disc). Reverse values are float('nan') if the query was
        infeasible/failed or not defined for this dataset.
    """
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

    split = split_data(data, seed)
    model, config = create_kdm_model(
        dataset_name, data['cont_dim'], data['disc_dim'],
        config_overrides={'generative': float(lam)},
    )
    initialize_components(model, split, config, seed=seed)

    # Forward pass (discriminative + generative loss both active when lam>0).
    results = train_kdm(model, split, config, verbose=verbose)
    row = compute_all_metrics(results['y_true'], results['y_pred'], results['y_prob'])

    # Reverse-inference via E3's query() over the same trained model + fold.
    try:
        reverse = evaluate_reverse_metrics(dataset_name, split, config, seed, model)
    except Exception as e:
        print(f"    [reverse] {dataset_name} lam={lam} seed={seed} FAILED ({e})")
        reverse = {k: float('nan') for k in _REVERSE_KEYS}
    for k in _REVERSE_KEYS:
        row[k] = reverse.get(k, float('nan'))

    row.update({'dataset': dataset_name, 'lambda': float(lam), 'seed': seed})
    return row


def main():
    parser = argparse.ArgumentParser(
        description='E3b jointly-trained DPN lambda sweep (CONDITIONAL on E3).')
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--lambdas', nargs='+', type=float, default=DEFAULT_LAMBDAS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--verbose', type=int, default=0)
    args = parser.parse_args()

    print('=' * 70)
    print('E3b: JOINTLY-TRAINED DPN -- LAMBDA SWEEP (conditional on E3 outcome)')
    print('=' * 70)
    print(f'Datasets: {args.datasets}')
    print(f'Lambdas:  {args.lambdas}')
    print(f'Seeds:    {args.seeds}')

    rows = []
    for dataset_name in args.datasets:
        print(f'\n{"=" * 70}\nDATASET: {dataset_name}\n{"=" * 70}')
        data = load_dataset(dataset_name)
        for lam in args.lambdas:
            accs, rmses = [], []
            for seed in args.seeds:
                row = run_one_lambda(dataset_name, data, seed, lam,
                                     verbose=args.verbose)
                rows.append(row)
                accs.append(row.get('accuracy', float('nan')))
                rmses.append(row.get('reverse_rmse', float('nan')))
            print(f'  lambda={lam}: '
                  f'fwd Acc={np.nanmean(accs) * 100:.2f}% '
                  f'| reverse RMSE={np.nanmean(rmses):.4f}')

    df = pd.DataFrame(rows)
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, 'joint_training_results.csv')
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        ran = set(df['dataset'])
        prev = prev[~prev['dataset'].isin(ran)]
        df = pd.concat([prev, df], ignore_index=True)
    df.to_csv(out_path, index=False)
    print(f'\nResults saved to {out_path}')
    print('Interpretation: forward accuracy should be ~flat across lambda; '
          'reverse metrics should improve (RMSE/NLL down, acc up) as lambda grows.')


if __name__ == '__main__':
    main()
