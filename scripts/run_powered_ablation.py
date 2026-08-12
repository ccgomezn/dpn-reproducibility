#!/usr/bin/env python3
"""E4 — Powered multi-dataset ablation.

Runs the four required ablations (no-Cartesian-product, single-branch, kernel
choice, prototype count) plus a full-model baseline, on all five primary
datasets, under the repeated-CV protocol (protocol.run_protocol) for statistical
power. Each ablation is realized by an explicit KDMGraphModel graph builder
(mirroring run_ablations.py) so the single-branch input width and the concat
target dim_x are correct at forward time.

For every (dataset, ablation) it records per-fold metrics (accuracy, auc, ece,
nll, ...) via protocol.run_protocol, which also persists per-fold predictions
so the collapse metric (Task 70's is_collapsed/count_collapses) can be computed
downstream (Task 72) from the saved .npz arrays, and emits
examples/results/powered_ablation_results.csv.

Task 72's `collapse_counts_from_predictions` reads those persisted
<method>_<dataset>_fold<k>.npz files back off disk and calls count_collapses on
the real per-fold predictions, so `main()`'s n_collapsed reflects actual
majority-class-collapse behavior rather than reading 0 for every config.

Usage:
    python run_powered_ablation.py                       # all 5 datasets, 10x5 CV
    python run_powered_ablation.py --datasets heart_disease --n-repeats 2 --n-folds 3
"""

import os
import sys
import glob
import argparse
import warnings
warnings.filterwarnings('ignore')

os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kdm.models import KDMGraphModel
from kdm.layers import RBFKernelLayer, CosineKernelLayer

from experiment_utils.configs import DATASET_CONFIGS
from experiment_utils.metrics import compute_all_metrics
from experiment_utils.kdm_runner import initialize_components, train_kdm
from experiment_utils.data_loaders import load_dataset
from experiment_utils.protocol import run_protocol, DEFAULT_PREDICTIONS_DIR
from experiment_utils.powered_ablation_lib import (
    ABLATION_CONFIGS, is_collapsed, count_collapses, majority_base_rate,
)
from experiment_utils.stats import paired_tests

PRIMARY_DATASETS = [
    'heart_disease', 'german_credit', 'pima_diabetes',
    'adult_income', 'australian_credit',
]

# n_comp keys that a prototype-count ablation scales.
_N_COMP_KEYS = ('n_comp_cont', 'n_comp_disc', 'n_comp_target')

# Dataset input dims are needed at build time; cache them once per dataset.
_DIMS = {}


def _ensure_dims(dataset_name):
    if dataset_name not in _DIMS:
        data = load_dataset(dataset_name)
        _DIMS[dataset_name] = {
            'cont_dim': data['cont_dim'],
            'disc_dim': data['disc_dim'],
        }
    return _DIMS[dataset_name]


def _scaled_config(dataset_name, n_comp_scale):
    """Return a copy of the dataset config with dims filled in and n_comp scaled."""
    dims = _ensure_dims(dataset_name)
    cfg = dict(DATASET_CONFIGS[dataset_name])
    cfg['cont_dim'] = dims['cont_dim']
    cfg['disc_dim'] = dims['disc_dim']
    if n_comp_scale != 1.0:
        for k in _N_COMP_KEYS:
            if k in cfg:
                cfg[k] = max(1, int(round(cfg[k] * n_comp_scale)))
    return cfg


def _build_full(cont_dim, disc_dim, cfg):
    """Full dual-branch graph: cosine discrete, RBF continuous, cartesian target."""
    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {'name': 'discrete_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': cont_dim, 'dim_y': cfg['dim_y_cont'],
            'kernel': RBFKernelLayer(sigma=1.0, dim=cont_dim, trainable=True),
            'n_comp': cfg['n_comp_cont'],
            'l1_act': cfg['l1_act'], 'l1_y': cfg['l1_y'], 'l1_x': cfg['l1_x'],
        },
        {
            'name': 'discrete_processed',
            'dim_x': disc_dim, 'dim_y': cfg['dim_y_disc'],
            'kernel': CosineKernelLayer(),
            'n_comp': cfg['n_comp_disc'],
            'l1_act': cfg['l1_act'], 'l1_y': cfg['l1_y'], 'l1_x': cfg['l1_x'],
        },
        {
            'name': 'target',
            'dim_x': cfg['dim_y_cont'] * cfg['dim_y_disc'], 'dim_y': 2,
            'kernel': RBFKernelLayer(
                sigma=1.0, dim=cfg['dim_y_cont'] * cfg['dim_y_disc'], trainable=True),
            'n_comp': cfg['n_comp_target'],
            'l1_act': cfg['l1_act_target'], 'l1_y': cfg['l1_y_target'],
            'l1_x': cfg['l1_x_target'],
        },
    ]
    edges = [
        ('continuous_input', 'continuous_processed'),
        ('discrete_input', 'discrete_processed'),
        ('continuous_processed', 'target'),
        ('discrete_processed', 'target'),
    ]
    return KDMGraphModel(encoded_size=2, dim_y=2, encoder=None,
                         n_comp=cfg['n_comp_target'], sigma=1.0,
                         nodes=nodes, edges=edges,
                         merge_mode=os.environ.get('DPN_MERGE_MODE', 'cartesian'))


def _build_no_cartesian(cont_dim, disc_dim, cfg):
    """Concat branch outputs: target dim_x = dim_y_cont + dim_y_disc, merge='concat'."""
    target_dim = cfg['dim_y_cont'] + cfg['dim_y_disc']
    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {'name': 'discrete_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': cont_dim, 'dim_y': cfg['dim_y_cont'],
            'kernel': RBFKernelLayer(sigma=1.0, dim=cont_dim, trainable=True),
            'n_comp': cfg['n_comp_cont'],
            'l1_act': cfg['l1_act'], 'l1_y': cfg['l1_y'], 'l1_x': cfg['l1_x'],
        },
        {
            'name': 'discrete_processed',
            'dim_x': disc_dim, 'dim_y': cfg['dim_y_disc'],
            'kernel': CosineKernelLayer(),
            'n_comp': cfg['n_comp_disc'],
            'l1_act': cfg['l1_act'], 'l1_y': cfg['l1_y'], 'l1_x': cfg['l1_x'],
        },
        {
            'name': 'target',
            'dim_x': target_dim, 'dim_y': 2,
            'kernel': RBFKernelLayer(sigma=1.0, dim=target_dim, trainable=True),
            'n_comp': cfg['n_comp_target'],
            'l1_act': cfg['l1_act_target'], 'l1_y': cfg['l1_y_target'],
            'l1_x': cfg['l1_x_target'],
        },
    ]
    edges = [
        ('continuous_input', 'continuous_processed'),
        ('discrete_input', 'discrete_processed'),
        ('continuous_processed', 'target'),
        ('discrete_processed', 'target'),
    ]
    return KDMGraphModel(encoded_size=2, dim_y=2, encoder=None,
                         n_comp=cfg['n_comp_target'], sigma=1.0,
                         nodes=nodes, edges=edges, merge_mode='concat')


def _build_single_branch(cont_dim, disc_dim, cfg):
    """One branch over concatenated features: continuous_processed dim_x = total."""
    total_dim = cont_dim + disc_dim
    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': total_dim, 'dim_y': cfg['dim_y_cont'],
            'kernel': RBFKernelLayer(sigma=1.0, dim=total_dim, trainable=True),
            'n_comp': cfg['n_comp_cont'],
            'l1_act': cfg['l1_act'], 'l1_y': cfg['l1_y'], 'l1_x': cfg['l1_x'],
        },
        {
            'name': 'target',
            'dim_x': cfg['dim_y_cont'], 'dim_y': 2,
            'kernel': RBFKernelLayer(sigma=1.0, dim=cfg['dim_y_cont'], trainable=True),
            'n_comp': cfg['n_comp_target'],
            'l1_act': cfg['l1_act_target'], 'l1_y': cfg['l1_y_target'],
            'l1_x': cfg['l1_x_target'],
        },
    ]
    edges = [('continuous_input', 'continuous_processed'),
             ('continuous_processed', 'target')]
    return KDMGraphModel(encoded_size=2, dim_y=2, encoder=None,
                         n_comp=cfg['n_comp_target'], sigma=1.0,
                         nodes=nodes, edges=edges,
                         merge_mode=os.environ.get('DPN_MERGE_MODE', 'cartesian'))


def _build_rbf_all(cont_dim, disc_dim, cfg):
    """Full dual-branch but the discrete branch uses an RBF kernel (built up front)."""
    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {'name': 'discrete_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': cont_dim, 'dim_y': cfg['dim_y_cont'],
            'kernel': RBFKernelLayer(sigma=1.0, dim=cont_dim, trainable=True),
            'n_comp': cfg['n_comp_cont'],
            'l1_act': cfg['l1_act'], 'l1_y': cfg['l1_y'], 'l1_x': cfg['l1_x'],
        },
        {
            'name': 'discrete_processed',
            'dim_x': disc_dim, 'dim_y': cfg['dim_y_disc'],
            'kernel': RBFKernelLayer(sigma=1.0, dim=disc_dim, trainable=True),
            'n_comp': cfg['n_comp_disc'],
            'l1_act': cfg['l1_act'], 'l1_y': cfg['l1_y'], 'l1_x': cfg['l1_x'],
        },
        {
            'name': 'target',
            'dim_x': cfg['dim_y_cont'] * cfg['dim_y_disc'], 'dim_y': 2,
            'kernel': RBFKernelLayer(
                sigma=1.0, dim=cfg['dim_y_cont'] * cfg['dim_y_disc'], trainable=True),
            'n_comp': cfg['n_comp_target'],
            'l1_act': cfg['l1_act_target'], 'l1_y': cfg['l1_y_target'],
            'l1_x': cfg['l1_x_target'],
        },
    ]
    edges = [
        ('continuous_input', 'continuous_processed'),
        ('discrete_input', 'discrete_processed'),
        ('continuous_processed', 'target'),
        ('discrete_processed', 'target'),
    ]
    return KDMGraphModel(encoded_size=2, dim_y=2, encoder=None,
                         n_comp=cfg['n_comp_target'], sigma=1.0,
                         nodes=nodes, edges=edges,
                         merge_mode=os.environ.get('DPN_MERGE_MODE', 'cartesian'))


_BUILDERS = {
    'full': _build_full,
    'no_cartesian': _build_no_cartesian,
    'single_branch': _build_single_branch,
    'rbf_all': _build_rbf_all,
}

# Builders that require a discrete branch (dual_branch topology). 'full' is
# included because the prototype_count_* ablations reuse builder='full'.
_DUAL_BRANCH_BUILDERS = {'full', 'no_cartesian', 'rbf_all'}


def _ablation_applies(ablation_key, dataset_name):
    """Whether `ablation_key` is structurally defined for `dataset_name`.

    no_cartesian and rbf_all are kernel/merge choices on the discrete branch,
    and full/prototype_count_* build a discrete branch via cfg['dim_y_disc'];
    none of these are meaningful (or even constructible) for a single_branch
    dataset like pima_diabetes, which has no discrete branch at all. Only the
    'single_branch' ablation applies there — the dataset's own topology.
    """
    if DATASET_CONFIGS[dataset_name]['architecture'] != 'single_branch':
        return True
    builder = ABLATION_CONFIGS[ablation_key]['builder']
    return builder not in _DUAL_BRANCH_BUILDERS


def build_ablation_model(dataset_name, ablation_key):
    """Construct (do not train) the explicit ablation graph.

    Returns (model, config) where config carries cont_dim/disc_dim and the
    (possibly scaled) n_comp_* keys for downstream initialize_components/train.
    """
    entry = ABLATION_CONFIGS[ablation_key]
    cfg = _scaled_config(dataset_name, entry['n_comp_scale'])
    builder = _BUILDERS[entry['builder']]
    model = builder(cfg['cont_dim'], cfg['disc_dim'], cfg)
    # single_branch trains over the combined-feature matrix, not the two branches.
    cfg = dict(cfg)
    cfg['architecture'] = 'single_branch' if entry['builder'] == 'single_branch' else 'dual_branch'
    return model, cfg


def build_ablation_method_fn(dataset_name, ablation_key):
    """Return method_fn(split, data, seed) -> (y_pred, y_prob) for run_protocol."""
    def method_fn(split, data, seed):
        model, config = build_ablation_model(dataset_name, ablation_key)
        if config['architecture'] == 'single_branch':
            # Feed the single branch the concatenated feature matrix.
            split = dict(split)
            split['X_cont_train'] = np.asarray(split['X_combined_train'], dtype=np.float32)
            split['X_cont_test'] = np.asarray(split['X_combined_test'], dtype=np.float32)
            split['X_disc_train'] = None
            split['X_disc_test'] = None
        initialize_components(model, split, config, seed=seed)
        results = train_kdm(model, split, config, verbose=0)
        return results['y_pred'], results['y_prob']

    return method_fn


def run_all_ablations(datasets, n_repeats, n_folds, out_csv):
    """Run every ablation x dataset under repeated CV; write powered_ablation_results.csv.

    Uses protocol.run_protocol, which persists per-fold .npz predictions and
    returns a per-fold metrics DataFrame. Returns a per-fold DataFrame with:
        dataset, ablation, label, fold_id, repeat, fold, accuracy, auc, ece, nll.

    Inapplicable (dataset, ablation) pairs (dual-branch ablations on a
    single-branch dataset) are skipped. Each cell is wrapped in try/except so
    one failure does not abort the run, and successful cells are appended to
    `out_csv` incrementally so a crash/interruption preserves completed work.
    """
    if out_csv is not None:
        out_dir = os.path.dirname(out_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        # Start from a clean file so incremental appends are not mixed with
        # stale results from a previous run.
        if os.path.exists(out_csv):
            os.remove(out_csv)

    all_rows = []
    for dataset_name in datasets:
        _ensure_dims(dataset_name)
        data = load_dataset(dataset_name)
        for ablation_key, entry in ABLATION_CONFIGS.items():
            if ablation_key == 'prototype_count':
                continue  # alias of prototype_count_double; skip the duplicate

            if not _ablation_applies(ablation_key, dataset_name):
                print(f"[skip] ablation '{ablation_key}' not applicable to "
                      f"single-branch dataset '{dataset_name}'")
                continue

            print(f"\n=== {dataset_name} :: {entry['label']} ===")
            try:
                method_fn = build_ablation_method_fn(dataset_name, ablation_key)
                method_fn.__name__ = f'ablation_{ablation_key}'
                per_fold_df = run_protocol(
                    method_fn, dataset_name, data=data,
                    n_repeats=n_repeats, n_folds=n_folds,
                )
            except Exception as exc:
                print(f"[error] dataset='{dataset_name}' ablation='{ablation_key}' "
                      f"failed: {exc}")
                continue

            per_fold_df = per_fold_df.copy()
            per_fold_df['dataset'] = dataset_name
            per_fold_df['ablation'] = ablation_key
            per_fold_df['label'] = entry['label']
            all_rows.append(per_fold_df)

            if out_csv is not None:
                write_header = not os.path.exists(out_csv)
                per_fold_df.to_csv(out_csv, mode='a', header=write_header, index=False)

    if all_rows:
        df = pd.concat(all_rows, ignore_index=True)
    else:
        df = pd.DataFrame()

    if out_csv is not None:
        print(f"\nSaved per-fold ablation results to {out_csv}")

    return df


def collapse_counts_from_predictions(predictions_dir, ablation_method_names,
                                     datasets, tol=0.02):
    """Compute real per-(dataset, ablation) collapse counts from persisted npz files.

    protocol.run_protocol (via run_all_ablations / build_ablation_method_fn,
    which sets ``method_fn.__name__ = f'ablation_{ablation_key}'`` and lets
    method_name default to that) persists one file per fold at:
        <predictions_dir>/ablation_<ablation_key>_<dataset_name>_fold<fold_id>.npz
    with arrays y_true, y_prob, y_pred.

    This function globs those files for every (dataset, ablation) pair, loads
    y_true/y_pred per fold, and calls count_collapses on the resulting
    per-seed record list -- i.e. it operationalizes the collapse count on the
    ACTUAL trained-model predictions rather than on a fabricated/absent column.

    Args:
        predictions_dir: directory containing the persisted <method>_<dataset>_
            fold<k>.npz files (protocol.DEFAULT_PREDICTIONS_DIR by default).
        ablation_method_names: mapping {ablation_key: method_name} (method_name
            is the exact filename prefix used by run_protocol, e.g.
            'ablation_no_cartesian'). Callers typically pass
            {key: f'ablation_{key}' for key in ABLATION_CONFIGS}.
        datasets: iterable of dataset names to look up.
        tol: accuracy tolerance forwarded to is_collapsed/count_collapses.

    Returns:
        dict mapping (dataset, ablation_key) -> int number of collapsed folds.
        Pairs with no matching npz files on disk are omitted (not zero-filled)
        so callers can distinguish "not run" from "run, zero collapses".
    """
    counts = {}
    for dataset_name in datasets:
        for ablation_key, method_name in ablation_method_names.items():
            pattern = os.path.join(
                predictions_dir, f'{method_name}_{dataset_name}_fold*.npz')
            fold_files = sorted(glob.glob(pattern))
            if not fold_files:
                continue
            records = []
            for fpath in fold_files:
                with np.load(fpath) as npz:
                    records.append({
                        'y_true': npz['y_true'],
                        'y_pred': npz['y_pred'],
                    })
            counts[(dataset_name, ablation_key)] = count_collapses(records, tol=tol)
    return counts


def summarize_ablation(df, collapse_counts=None):
    """Aggregate the per-fold ablation DataFrame to one row per (dataset, ablation).

    Columns: dataset, ablation, label, median_acc, mean_acc, n_folds, n_collapsed.

    n_collapsed resolution order per (dataset, ablation) group:
      1. If `collapse_counts` (a dict keyed by (dataset, ablation), as produced
         by `collapse_counts_from_predictions` from the REAL persisted npz
         predictions) has an entry for the group, that value is used.
      2. Otherwise, if a 'collapsed' boolean column is present on the group
         (each row is one fold), its sum is used -- this keeps the existing
         unit-test path (which injects a synthetic 'collapsed' column) working.
      3. Otherwise it defaults to 0.
    """
    collapse_counts = collapse_counts or {}
    out = []
    grouped = df.groupby(['dataset', 'ablation'], sort=False)
    for (ds, ab), g in grouped:
        if (ds, ab) in collapse_counts:
            n_collapsed = int(collapse_counts[(ds, ab)])
        elif 'collapsed' in g.columns:
            n_collapsed = int(g['collapsed'].sum())
        else:
            n_collapsed = 0
        out.append({
            'dataset': ds,
            'ablation': ab,
            'label': g['label'].iloc[0],
            'median_acc': float(np.median(g['accuracy'])),
            'mean_acc': float(np.mean(g['accuracy'])),
            'n_folds': int(len(g)),
            'n_collapsed': n_collapsed,
        })
    return pd.DataFrame(out)


def paired_vs_full(df, metric='accuracy'):
    """Paired significance test of each ablation vs the full model, per dataset.

    Pairs on identical (repeat, fold) folds (the protocol guarantees the same
    fold assignment across method_fns for a given dataset). mean_diff is
    full - ablation, so positive means the full model is better.

    Columns: dataset, ablation, label, mean_diff, ci_low, ci_high,
             wilcoxon_p, ttest_p, n, significant.
    """
    rows = []
    for ds, g in df.groupby('dataset', sort=False):
        full = g[g['ablation'] == 'full'].set_index(['repeat', 'fold'])
        for ab, gab in g.groupby('ablation', sort=False):
            if ab == 'full':
                continue
            abi = gab.set_index(['repeat', 'fold'])
            shared = full.index.intersection(abi.index)
            a_full = full.loc[shared, metric].to_numpy()
            a_ab = abi.loc[shared, metric].to_numpy()
            res = paired_tests(a_full, a_ab)
            rows.append({
                'dataset': ds,
                'ablation': ab,
                'label': gab['label'].iloc[0],
                'mean_diff': res['mean_diff'],
                'ci_low': res['ci_low'],
                'ci_high': res['ci_high'],
                'wilcoxon_p': res['wilcoxon_p'],
                'ttest_p': res['ttest_p'],
                'n': res['n'],
                'significant': bool(res['wilcoxon_p'] < 0.05),
            })
    return pd.DataFrame(rows)


def generate_powered_ablation_table(summary_df, paired_df, caption=None):
    """LaTeX table: rows = ablation, columns grouped per dataset.

    Each cell shows median accuracy (%), collapse count, and a significance mark
    (* if the full model beats the ablation at p<0.05 on that dataset).
    """
    if caption is None:
        caption = ("Powered ablation across all five primary datasets under "
                   "repeated 5-fold CV. Each cell: median accuracy (\\%), "
                   "\\#collapsed folds (accuracy pinned at the majority base "
                   "rate), and $*$ where the full model significantly "
                   "outperforms the ablation (paired Wilcoxon, $p<0.05$).")

    datasets = list(dict.fromkeys(summary_df['dataset']))
    ablations = list(dict.fromkeys(summary_df['ablation']))
    labels = {ab: summary_df[summary_df.ablation == ab]['label'].iloc[0]
              for ab in ablations}

    def _sig(ds, ab):
        r = paired_df[(paired_df.dataset == ds) & (paired_df.ablation == ab)]
        return '$^{*}$' if (len(r) and bool(r['significant'].iloc[0])) else ''

    def _cell(ds, ab):
        r = summary_df[(summary_df.dataset == ds) & (summary_df.ablation == ab)]
        if not len(r):
            return '--'
        med = r['median_acc'].iloc[0] * 100
        nc = int(r['n_collapsed'].iloc[0])
        return f"{med:.1f} ({nc}c){_sig(ds, ab)}"

    col_spec = "l" + "c" * len(datasets)
    header = "Ablation & " + " & ".join(
        d.replace('_', ' ').title() for d in datasets) + " \\\\"

    lines = [
        "\\begin{table}[h]", "\\centering",
        f"\\caption{{{caption}}}", "\\label{tab:powered_ablation}",
        f"\\begin{{tabular}}{{{col_spec}}}", "\\toprule",
        header, "\\midrule",
    ]
    for ab in ablations:
        name = labels[ab]
        if ab == 'full':
            name = f"\\textbf{{{name}}}"
        cells = " & ".join(_cell(ds, ab) for ds in datasets)
        lines.append(f"{name} & {cells} \\\\")

    lines += [
        "\\bottomrule", "\\end{tabular}",
        "\\vspace{2pt}\\\\ \\footnotesize{``$n$c'' = number of collapsed folds.}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description='E4 powered multi-dataset ablation')
    parser.add_argument('--datasets', nargs='+', default=PRIMARY_DATASETS)
    parser.add_argument('--n-repeats', type=int, default=10)
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--predictions-dir', default=DEFAULT_PREDICTIONS_DIR,
                        help='Directory of persisted per-fold npz predictions '
                             '(as written by protocol.run_protocol) used to '
                             'compute real collapse counts.')
    args = parser.parse_args()

    out_csv = os.path.join(args.output_dir, 'powered_ablation_results.csv')
    df = run_all_ablations(args.datasets, args.n_repeats, args.n_folds, out_csv)

    # Compute REAL collapse counts from the persisted per-fold npz predictions
    # (not a fabricated/absent 'collapsed' column) -- this is what makes E4's
    # "collapse-seed count per config" claim reflect actual model behavior.
    ablation_method_names = {
        key: f'ablation_{key}' for key in ABLATION_CONFIGS if key != 'prototype_count'
    }
    collapse_counts = collapse_counts_from_predictions(
        args.predictions_dir, ablation_method_names, args.datasets)

    summary = summarize_ablation(df, collapse_counts=collapse_counts)
    paired = paired_vs_full(df, metric='accuracy')
    summary.to_csv(os.path.join(args.output_dir, 'powered_ablation_summary.csv'),
                   index=False)
    paired.to_csv(os.path.join(args.output_dir, 'powered_ablation_paired.csv'),
                  index=False)
    tex = generate_powered_ablation_table(summary, paired)
    tex_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'paper', 'powered_ablation_table.tex')
    os.makedirs(os.path.dirname(tex_path), exist_ok=True)
    with open(tex_path, 'w') as fh:
        fh.write(tex)
    print(f"Saved LaTeX table to {tex_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
