"""Plotting utilities for calibration diagrams and experiment visualizations."""

import numpy as np
import matplotlib.pyplot as plt
from .metrics import compute_reliability_data

# Publication-quality method name mapping
METHOD_DISPLAY_NAMES = {
    'kdm': 'KDM (Ours)',
    'mlp': 'MLP',
    'gradientboosting': 'Gradient Boosting',
    'randomforest': 'Random Forest',
    'xgboost': 'XGBoost',
    'lightgbm': 'LightGBM',
    'kdm_flat': 'KDM (Flat)',
    'mspn': 'MSPN',
    'bn_disc': 'BN (Discrete)',
    'einet': 'EiNet',
    'cc': 'CC (NeurIPS23)',
}

# Publication-quality dataset name mapping
DATASET_DISPLAY_NAMES = {
    'heart_disease': 'Heart Disease',
    'german_credit': 'German Credit',
    'pima_diabetes': 'PIMA Diabetes',
    'adult_income': 'Adult Income',
    'australian_credit': 'Australian Credit',
}


def plot_reliability_diagram(methods_data, dataset_name, save_path, n_bins=10):
    """Generate reliability (calibration) diagram comparing multiple methods.

    Args:
        methods_data: Dict of {method_name: (y_true, y_prob)}.
        dataset_name: Name of the dataset (for title).
        save_path: Path to save the figure.
        n_bins: Number of bins for calibration curve.
    """
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 11,
        'axes.labelsize': 13,
        'axes.titlesize': 14,
        'legend.fontsize': 10,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
    })

    fig, ax = plt.subplots(1, 1, figsize=(6, 5.5))

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration',
            alpha=0.6, linewidth=1.2, zorder=1)

    # Method-specific styles for consistent, distinguishable appearance
    method_styles = {
        'kdm':              {'color': '#e74c3c', 'marker': 'o', 'linewidth': 2.2, 'markersize': 7, 'zorder': 10},
        'mlp':              {'color': '#3498db', 'marker': 's', 'linewidth': 1.4, 'markersize': 5, 'zorder': 5},
        'gradientboosting': {'color': '#2ecc71', 'marker': '^', 'linewidth': 1.4, 'markersize': 5, 'zorder': 5},
        'randomforest':     {'color': '#9b59b6', 'marker': 'D', 'linewidth': 1.4, 'markersize': 5, 'zorder': 5},
        'xgboost':          {'color': '#f39c12', 'marker': 'v', 'linewidth': 1.4, 'markersize': 5, 'zorder': 5},
        'lightgbm':         {'color': '#1abc9c', 'marker': 'P', 'linewidth': 1.4, 'markersize': 5, 'zorder': 5},
        'kdm_flat':         {'color': '#e67e22', 'marker': 'H', 'linewidth': 1.4, 'markersize': 5, 'zorder': 5},
        'mspn':             {'color': '#2c3e50', 'marker': '*', 'linewidth': 1.4, 'markersize': 6, 'zorder': 5},
        'bn_disc':          {'color': '#16a085', 'marker': 'p', 'linewidth': 1.4, 'markersize': 5, 'zorder': 5},
        'einet':            {'color': '#8e44ad', 'marker': 'h', 'linewidth': 1.4, 'markersize': 5, 'zorder': 5},
    }
    default_style = {'color': '#7f8c8d', 'marker': 'x', 'linewidth': 1.2, 'markersize': 5, 'zorder': 3}

    # Sort methods so KDM is plotted last (on top)
    sorted_methods = sorted(methods_data.keys(), key=lambda m: m == 'kdm')

    for method_name in sorted_methods:
        y_true, y_prob = methods_data[method_name]
        fraction_pos, mean_pred, _ = compute_reliability_data(y_true, y_prob, n_bins)
        style = method_styles.get(method_name, default_style)
        display_name = METHOD_DISPLAY_NAMES.get(method_name, method_name)
        ax.plot(mean_pred, fraction_pos, linestyle='-', label=display_name,
                color=style['color'], marker=style['marker'],
                markersize=style['markersize'], linewidth=style['linewidth'],
                zorder=style['zorder'], alpha=0.9)

    display_dataset = DATASET_DISPLAY_NAMES.get(dataset_name, dataset_name)
    ax.set_xlabel('Mean Predicted Probability')
    ax.set_ylabel('Fraction of Positives')
    ax.set_title(f'Reliability Diagram \u2014 {display_dataset}')
    ax.legend(loc='lower right', framealpha=0.9, edgecolor='0.8')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2, linestyle='-')

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    plt.rcParams.update(plt.rcParamsDefault)
    print(f"Reliability diagram saved to '{save_path}'")


def plot_ablation_bar_chart(results, save_path):
    """Generate bar chart comparing ablation results.

    Args:
        results: Dict of {ablation_name: {'accuracy_mean': float, 'accuracy_std': float}}.
        save_path: Path to save the figure.
    """
    names = list(results.keys())
    means = [results[n]['accuracy_mean'] * 100 for n in names]
    stds = [results[n]['accuracy_std'] * 100 for n in names]

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    colors = ['#2ca02c' if i == 0 else '#1f77b4' for i in range(len(names))]
    bars = ax.bar(range(len(names)), means, yerr=stds, capsize=4,
                  color=colors, edgecolor='black', linewidth=0.5, alpha=0.85)

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha='right', fontsize=9)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Ablation Study - Heart Disease', fontsize=13)
    ax.grid(True, axis='y', alpha=0.3)

    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.5,
                f'{mean:.1f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Ablation chart saved to '{save_path}'")
