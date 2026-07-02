#!/usr/bin/env python3
"""
Ablation Study on Heart Disease Dataset (Multi-Seed)

Runs ablation experiments to validate the architectural choices of the KDM
graph model. Each ablation is run with multiple seeds and reports mean +/- std.

Ablations:
1. Full KDM model (baseline)
2. Single branch (concatenate all features)
3. No Cartesian product (concatenate branch outputs)
4. RBF kernel for all features (including discrete)
5. Cosine kernel for all features (including continuous)
6. Fixed bandwidth (sigma=1, not trainable)
7. Half components (12/12/17)
8. Double components (50/50/70)
9. Uniform weights (fixed, not trainable)

Usage:
    python run_ablations.py
    python run_ablations.py --seeds 42 43 44 45 46
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import optimizers, losses, metrics as keras_metrics
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kdm.models import KDMGraphModel
from kdm.layers import RBFKernelLayer, CosineKernelLayer

from experiment_utils.data_loaders import load_dataset, split_data
from experiment_utils.configs import SEEDS
from experiment_utils.metrics import compute_all_metrics
from experiment_utils.kdm_runner import initialize_components, train_kdm


# Heart Disease baseline config
HEART_CONFIG = {
    'architecture': 'dual_branch',
    'dim_y_cont': 14,
    'dim_y_disc': 14,
    'n_comp_cont': 25,
    'n_comp_disc': 25,
    'n_comp_target': 35,
    'epochs': 300,
    'batch_size': 32,
    'initial_lr': 3e-3,
    'early_stopping_patience': 20,
    'warmup_ratio': 0.1,
    'l1_act': 1e-4,
    'l1_y': 2e-6,
    'l1_x': 5e-6,
    'l1_act_target': 2e-4,
    'l1_y_target': 1e-5,
    'l1_x_target': 5e-6,
}


def build_full_model(cont_dim, disc_dim, config):
    """Ablation 1: Full KDM model (baseline)."""
    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {'name': 'discrete_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': cont_dim, 'dim_y': config['dim_y_cont'],
            'kernel': RBFKernelLayer(sigma=1.0, dim=cont_dim, trainable=True),
            'n_comp': config['n_comp_cont'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
        },
        {
            'name': 'discrete_processed',
            'dim_x': disc_dim, 'dim_y': config['dim_y_disc'],
            'kernel': CosineKernelLayer(),
            'n_comp': config['n_comp_disc'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
        },
        {
            'name': 'target',
            'dim_x': config['dim_y_cont'] * config['dim_y_disc'], 'dim_y': 2,
            'kernel': RBFKernelLayer(sigma=1.0, dim=config['dim_y_cont'] * config['dim_y_disc'], trainable=True),
            'n_comp': config['n_comp_target'],
            'l1_act': config['l1_act_target'], 'l1_y': config['l1_y_target'],
            'l1_x': config['l1_x_target'],
        },
    ]
    edges = [
        ('continuous_input', 'continuous_processed'),
        ('discrete_input', 'discrete_processed'),
        ('continuous_processed', 'target'),
        ('discrete_processed', 'target'),
    ]
    model = KDMGraphModel(encoded_size=2, dim_y=2, encoder=None,
                          n_comp=config['n_comp_target'], sigma=1.0,
                          nodes=nodes, edges=edges)
    return model, config


def build_single_branch(cont_dim, disc_dim, config):
    """Ablation 2: Single branch (concatenate all features, RBF kernel)."""
    total_dim = cont_dim + disc_dim
    cfg = config.copy()
    cfg['architecture'] = 'single_branch'
    cfg['dim_y_cont'] = 20

    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': total_dim, 'dim_y': 20,
            'kernel': RBFKernelLayer(sigma=1.0, dim=total_dim, trainable=True),
            'n_comp': 40,
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
        },
        {
            'name': 'target',
            'dim_x': 20, 'dim_y': 2,
            'kernel': RBFKernelLayer(sigma=1.0, dim=20, trainable=True),
            'n_comp': config['n_comp_target'],
            'l1_act': config['l1_act_target'], 'l1_y': config['l1_y_target'],
            'l1_x': config['l1_x_target'],
        },
    ]
    edges = [('continuous_input', 'continuous_processed'),
             ('continuous_processed', 'target')]

    model = KDMGraphModel(encoded_size=2, dim_y=2, encoder=None,
                          n_comp=config['n_comp_target'], sigma=1.0,
                          nodes=nodes, edges=edges)
    cfg['n_comp_cont'] = 40
    cfg['n_comp_target'] = config['n_comp_target']
    return model, cfg


def build_no_cartesian(cont_dim, disc_dim, config):
    """Ablation 3: No Cartesian product (concatenate branch outputs)."""
    dim_y_cont = config['dim_y_cont']
    dim_y_disc = config['dim_y_disc']
    target_dim = dim_y_cont + dim_y_disc

    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {'name': 'discrete_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': cont_dim, 'dim_y': dim_y_cont,
            'kernel': RBFKernelLayer(sigma=1.0, dim=cont_dim, trainable=True),
            'n_comp': config['n_comp_cont'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
        },
        {
            'name': 'discrete_processed',
            'dim_x': disc_dim, 'dim_y': dim_y_disc,
            'kernel': CosineKernelLayer(),
            'n_comp': config['n_comp_disc'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
        },
        {
            'name': 'target',
            'dim_x': target_dim, 'dim_y': 2,
            'kernel': RBFKernelLayer(sigma=1.0, dim=target_dim, trainable=True),
            'n_comp': config['n_comp_target'],
            'l1_act': config['l1_act_target'], 'l1_y': config['l1_y_target'],
            'l1_x': config['l1_x_target'],
        },
    ]
    edges = [
        ('continuous_input', 'continuous_processed'),
        ('discrete_input', 'discrete_processed'),
        ('continuous_processed', 'target'),
        ('discrete_processed', 'target'),
    ]
    model = KDMGraphModel(encoded_size=2, dim_y=2, encoder=None,
                          n_comp=config['n_comp_target'], sigma=1.0,
                          nodes=nodes, edges=edges, merge_mode='concat')
    return model, config


def build_rbf_all(cont_dim, disc_dim, config):
    """Ablation 4: RBF kernel for all features (including discrete)."""
    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {'name': 'discrete_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': cont_dim, 'dim_y': config['dim_y_cont'],
            'kernel': RBFKernelLayer(sigma=1.0, dim=cont_dim, trainable=True),
            'n_comp': config['n_comp_cont'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
        },
        {
            'name': 'discrete_processed',
            'dim_x': disc_dim, 'dim_y': config['dim_y_disc'],
            'kernel': RBFKernelLayer(sigma=1.0, dim=disc_dim, trainable=True),
            'n_comp': config['n_comp_disc'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
        },
        {
            'name': 'target',
            'dim_x': config['dim_y_cont'] * config['dim_y_disc'], 'dim_y': 2,
            'kernel': RBFKernelLayer(sigma=1.0, dim=config['dim_y_cont'] * config['dim_y_disc'], trainable=True),
            'n_comp': config['n_comp_target'],
            'l1_act': config['l1_act_target'], 'l1_y': config['l1_y_target'],
            'l1_x': config['l1_x_target'],
        },
    ]
    edges = [
        ('continuous_input', 'continuous_processed'),
        ('discrete_input', 'discrete_processed'),
        ('continuous_processed', 'target'),
        ('discrete_processed', 'target'),
    ]
    model = KDMGraphModel(encoded_size=2, dim_y=2, encoder=None,
                          n_comp=config['n_comp_target'], sigma=1.0,
                          nodes=nodes, edges=edges)
    return model, config


def build_cosine_all(cont_dim, disc_dim, config):
    """Ablation 5: Cosine kernel for all features."""
    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {'name': 'discrete_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': cont_dim, 'dim_y': config['dim_y_cont'],
            'kernel': CosineKernelLayer(),
            'n_comp': config['n_comp_cont'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
        },
        {
            'name': 'discrete_processed',
            'dim_x': disc_dim, 'dim_y': config['dim_y_disc'],
            'kernel': CosineKernelLayer(),
            'n_comp': config['n_comp_disc'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
        },
        {
            'name': 'target',
            'dim_x': config['dim_y_cont'] * config['dim_y_disc'], 'dim_y': 2,
            'kernel': CosineKernelLayer(),
            'n_comp': config['n_comp_target'],
            'l1_act': config['l1_act_target'], 'l1_y': config['l1_y_target'],
            'l1_x': config['l1_x_target'],
        },
    ]
    edges = [
        ('continuous_input', 'continuous_processed'),
        ('discrete_input', 'discrete_processed'),
        ('continuous_processed', 'target'),
        ('discrete_processed', 'target'),
    ]
    model = KDMGraphModel(encoded_size=2, dim_y=2, encoder=None,
                          n_comp=config['n_comp_target'], sigma=1.0,
                          nodes=nodes, edges=edges)
    return model, config


def build_fixed_bandwidth(cont_dim, disc_dim, config):
    """Ablation 6: Fixed bandwidth (sigma=1, not trainable)."""
    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {'name': 'discrete_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': cont_dim, 'dim_y': config['dim_y_cont'],
            'kernel': RBFKernelLayer(sigma=1.0, dim=cont_dim, trainable=False),
            'n_comp': config['n_comp_cont'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
        },
        {
            'name': 'discrete_processed',
            'dim_x': disc_dim, 'dim_y': config['dim_y_disc'],
            'kernel': CosineKernelLayer(),
            'n_comp': config['n_comp_disc'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
        },
        {
            'name': 'target',
            'dim_x': config['dim_y_cont'] * config['dim_y_disc'], 'dim_y': 2,
            'kernel': RBFKernelLayer(sigma=1.0, dim=config['dim_y_cont'] * config['dim_y_disc'], trainable=False),
            'n_comp': config['n_comp_target'],
            'l1_act': config['l1_act_target'], 'l1_y': config['l1_y_target'],
            'l1_x': config['l1_x_target'],
        },
    ]
    edges = [
        ('continuous_input', 'continuous_processed'),
        ('discrete_input', 'discrete_processed'),
        ('continuous_processed', 'target'),
        ('discrete_processed', 'target'),
    ]
    model = KDMGraphModel(encoded_size=2, dim_y=2, encoder=None,
                          n_comp=config['n_comp_target'], sigma=1.0,
                          nodes=nodes, edges=edges)
    return model, config


def build_half_components(cont_dim, disc_dim, config):
    """Ablation 7: Half components (12/12/17)."""
    cfg = config.copy()
    cfg['n_comp_cont'] = 12
    cfg['n_comp_disc'] = 12
    cfg['n_comp_target'] = 17
    return build_full_model(cont_dim, disc_dim, cfg)


def build_double_components(cont_dim, disc_dim, config):
    """Ablation 8: Double components (50/50/70)."""
    cfg = config.copy()
    cfg['n_comp_cont'] = 50
    cfg['n_comp_disc'] = 50
    cfg['n_comp_target'] = 70
    return build_full_model(cont_dim, disc_dim, cfg)


def build_uniform_weights(cont_dim, disc_dim, config):
    """Ablation 9: Uniform weights (fixed, not trainable)."""
    target_dim = config['dim_y_cont'] * config['dim_y_disc']
    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {'name': 'discrete_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': cont_dim, 'dim_y': config['dim_y_cont'],
            'kernel': RBFKernelLayer(sigma=1.0, dim=cont_dim, trainable=True),
            'n_comp': config['n_comp_cont'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
            'w_train': False,
        },
        {
            'name': 'discrete_processed',
            'dim_x': disc_dim, 'dim_y': config['dim_y_disc'],
            'kernel': CosineKernelLayer(),
            'n_comp': config['n_comp_disc'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
            'w_train': False,
        },
        {
            'name': 'target',
            'dim_x': target_dim, 'dim_y': 2,
            'kernel': RBFKernelLayer(sigma=1.0, dim=target_dim, trainable=True),
            'n_comp': config['n_comp_target'],
            'l1_act': config['l1_act_target'], 'l1_y': config['l1_y_target'],
            'l1_x': config['l1_x_target'],
            'w_train': False,
        },
    ]
    edges = [
        ('continuous_input', 'continuous_processed'),
        ('discrete_input', 'discrete_processed'),
        ('continuous_processed', 'target'),
        ('discrete_processed', 'target'),
    ]
    model = KDMGraphModel(encoded_size=2, dim_y=2, encoder=None,
                          n_comp=config['n_comp_target'], sigma=1.0,
                          nodes=nodes, edges=edges)
    return model, config


# Registry of all ablation builders
ABLATIONS = {
    'Full KDM Model': build_full_model,
    'Single Branch (RBF all)': build_single_branch,
    'No Cartesian Product': build_no_cartesian,
    'RBF for All Features': build_rbf_all,
    'Cosine for All Features': build_cosine_all,
    'Fixed Bandwidth': build_fixed_bandwidth,
    'Half Components (12/12/17)': build_half_components,
    'Double Components (50/50/70)': build_double_components,
    'Uniform Weights (Fixed)': build_uniform_weights,
}


def run_single_ablation(ablation_name, builder_fn, data, seed, cont_dim, disc_dim):
    """Run a single ablation with one seed."""
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

    split = split_data(data, seed)
    model, cfg = builder_fn(cont_dim, disc_dim, HEART_CONFIG)

    # For single-branch, combine features into continuous_input
    if cfg.get('architecture') == 'single_branch':
        split = split.copy()
        split['X_cont_train'] = split['X_combined_train'].astype(np.float32)
        split['X_cont_test'] = split['X_combined_test'].astype(np.float32)
        split['X_disc_train'] = None
        split['X_disc_test'] = None

    try:
        initialize_components(model, split, cfg, seed=seed)
    except Exception as e:
        print(f"      Init warning: {e}")

    results = train_kdm(model, split, cfg, verbose=0)
    metrics = compute_all_metrics(results['y_true'], results['y_pred'], results['y_prob'])
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Run ablation study')
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS,
                        help='Random seeds')
    parser.add_argument('--output-dir', default='results',
                        help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("ABLATION STUDY: KDM Graph Model on Heart Disease")
    print("=" * 70)
    print(f"Seeds: {args.seeds}")
    print(f"Ablations: {list(ABLATIONS.keys())}")

    data = load_dataset('heart_disease')
    cont_dim = data['cont_dim']
    disc_dim = data['disc_dim']

    all_rows = []
    summaries = {}

    for ablation_name, builder_fn in ABLATIONS.items():
        print(f"\n{'='*60}")
        print(f"ABLATION: {ablation_name}")
        print(f"{'='*60}")

        seed_metrics = []

        for i, seed in enumerate(args.seeds):
            print(f"  [{i+1}/{len(args.seeds)}] Seed={seed}", end=" ")
            try:
                metrics = run_single_ablation(
                    ablation_name, builder_fn, data, seed, cont_dim, disc_dim
                )
                metrics['seed'] = seed
                metrics['ablation'] = ablation_name
                seed_metrics.append(metrics)
                all_rows.append(metrics)
                print(f"-> Acc={metrics['accuracy']*100:.2f}%, AUC={metrics['auc']:.4f}")
            except Exception as e:
                print(f"-> FAILED: {e}")

        if seed_metrics:
            accs = [m['accuracy'] for m in seed_metrics]
            aucs = [m['auc'] for m in seed_metrics]
            summaries[ablation_name] = {
                'accuracy_mean': np.mean(accs),
                'accuracy_std': np.std(accs),
                'auc_mean': np.mean(aucs),
                'auc_std': np.std(aucs),
            }
            print(f"  -> Mean: {np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}%")

    # Save results
    if all_rows:
        df = pd.DataFrame(all_rows)
        results_path = os.path.join(args.output_dir, 'ablation_results.csv')
        df.to_csv(results_path, index=False)
        print(f"\nResults saved to {results_path}")

    # Print summary table
    print("\n" + "=" * 70)
    print("ABLATION STUDY SUMMARY")
    print("=" * 70)
    print(f"\n{'Configuration':<35} {'Accuracy':<25} {'AUC':<25}")
    print("-" * 85)
    for name, s in summaries.items():
        acc = f"{s['accuracy_mean']*100:.2f} +/- {s['accuracy_std']*100:.2f}%"
        auc = f"{s['auc_mean']:.4f} +/- {s['auc_std']:.4f}"
        print(f"{name:<35} {acc:<25} {auc:<25}")

    # LaTeX table
    print("\n% LaTeX Ablation Table:")
    print("\\begin{tabular}{lcc}")
    print("\\toprule")
    print("Configuration & Accuracy (\\%) & AUC \\\\")
    print("\\midrule")
    for i, (name, s) in enumerate(summaries.items()):
        acc_str = f"{s['accuracy_mean']*100:.2f} $\\pm$ {s['accuracy_std']*100:.2f}"
        auc_str = f"{s['auc_mean']:.4f} $\\pm$ {s['auc_std']:.4f}"
        if i == 0:
            print(f"\\textbf{{{name}}} & \\textbf{{{acc_str}}} & \\textbf{{{auc_str}}} \\\\")
        else:
            print(f"{name} & {acc_str} & {auc_str} \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")

    print("\n" + "=" * 70)
    print("ABLATION STUDY COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
