import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_powered_ablation import (
    summarize_ablation, paired_vs_full, generate_powered_ablation_table,
    collapse_counts_from_predictions,
)


def _toy_df():
    # Two datasets x two ablations (full, no_cartesian) x 4 folds.
    rows = []
    for ds in ['heart_disease', 'german_credit']:
        for ab, label, accs, collapses in [
            ('full', 'Full DPN', [0.85, 0.86, 0.84, 0.87], [False, False, False, False]),
            ('no_cartesian', 'No Cartesian product (concat)',
             [0.70, 0.55, 0.71, 0.54], [False, True, False, True]),
        ]:
            for f, (a, c) in enumerate(zip(accs, collapses)):
                rows.append({
                    'dataset': ds, 'ablation': ab, 'label': label,
                    'repeat': 0, 'fold': f, 'accuracy': a, 'auc': a,
                    'ece': 0.1, 'nll': 0.4, 'collapsed': c,
                })
    return pd.DataFrame(rows)


def test_summarize_counts_collapses_and_median():
    df = _toy_df()
    s = summarize_ablation(df)
    nc = s[(s.dataset == 'heart_disease') & (s.ablation == 'no_cartesian')]
    assert int(nc['n_collapsed'].iloc[0]) == 2
    assert nc['median_acc'].iloc[0] == pytest.approx(np.median([0.70, 0.55, 0.71, 0.54]))
    full = s[(s.dataset == 'heart_disease') & (s.ablation == 'full')]
    assert int(full['n_collapsed'].iloc[0]) == 0


def test_paired_vs_full_flags_difference():
    df = _toy_df()
    p = paired_vs_full(df, metric='accuracy')
    row = p[(p.dataset == 'heart_disease') & (p.ablation == 'no_cartesian')].iloc[0]
    # full clearly > no_cartesian on every fold -> mean_diff (full - ablation) > 0.
    assert row['mean_diff'] > 0
    # 'full' itself must not appear as an ablation row.
    assert 'full' not in set(p['ablation'])


def test_latex_table_mentions_datasets_and_collapse():
    df = _toy_df()
    tex = generate_powered_ablation_table(summarize_ablation(df), paired_vs_full(df))
    assert '\\begin{tabular}' in tex and '\\end{tabular}' in tex
    assert 'collapse' in tex.lower()
    assert 'Full DPN' in tex


# --- Fix (High): real npz -> count_collapses wiring -------------------------
# The previous implementation only summed a pre-existing 'collapsed' DataFrame
# column, which run_all_ablations (Task 71) never attaches -- so n_collapsed
# silently read 0 on real experiment output. These tests exercise the actual
# on-disk npz -> count_collapses path, following the EXACT filename convention
# used by protocol.run_protocol when invoked from run_all_ablations:
#   method_fn.__name__ = f'ablation_{ablation_key}'   (build_ablation_method_fn)
#   '{method_name}_{dataset_name}_fold{fold_id}.npz'  (protocol.run_protocol)
# i.e. 'ablation_<key>_<dataset>_fold<k>.npz' with arrays y_true/y_prob/y_pred.

def _write_fold_npz(predictions_dir, method_name, dataset_name, fold_id,
                    y_true, y_pred, y_prob=None):
    if y_prob is None:
        y_prob = y_pred.astype(float)
    path = os.path.join(
        predictions_dir, f'{method_name}_{dataset_name}_fold{fold_id}.npz')
    np.savez(path, y_true=y_true, y_prob=y_prob, y_pred=y_pred)
    return path


def _collapsed_fold(n=100, majority_frac=0.7, seed=0):
    # y_pred == majority class for every sample -> accuracy pinned at the
    # majority base rate and single-class predictions: a genuine collapse.
    rng = np.random.RandomState(seed)
    n_majority = int(round(n * majority_frac))
    y_true = np.array([0] * n_majority + [1] * (n - n_majority))
    rng.shuffle(y_true)
    y_pred = np.zeros(n, dtype=int)  # always predicts the majority class (0)
    return y_true, y_pred


def _discriminating_fold(n=100, seed=0):
    # A genuinely discriminating classifier: mostly-correct, mixed-class
    # predictions, accuracy well above the majority base rate (~0.7).
    rng = np.random.RandomState(seed)
    y_true = np.array([0] * 70 + [1] * 30)
    rng.shuffle(y_true)
    y_pred = y_true.copy()
    # Flip a small number of predictions so it isn't a trivially perfect
    # classifier, while staying well above the 0.7 base rate and using both
    # classes substantially.
    flip_idx = rng.choice(n, size=5, replace=False)
    y_pred[flip_idx] = 1 - y_pred[flip_idx]
    return y_true, y_pred


def test_collapse_counts_from_predictions_reads_real_npz(tmp_path):
    predictions_dir = str(tmp_path)
    dataset = 'heart_disease'
    n_folds = 4

    # 'no_cartesian' ablation: every fold collapses to majority-class prediction.
    for fold_id in range(n_folds):
        y_true, y_pred = _collapsed_fold(seed=fold_id)
        _write_fold_npz(predictions_dir, 'ablation_no_cartesian', dataset,
                        fold_id, y_true, y_pred)

    # 'full' ablation: every fold is a genuinely discriminating classifier.
    for fold_id in range(n_folds):
        y_true, y_pred = _discriminating_fold(seed=fold_id)
        _write_fold_npz(predictions_dir, 'ablation_full', dataset,
                        fold_id, y_true, y_pred)

    method_names = {'full': 'ablation_full', 'no_cartesian': 'ablation_no_cartesian'}
    counts = collapse_counts_from_predictions(
        predictions_dir, method_names, [dataset])

    assert counts[(dataset, 'no_cartesian')] == n_folds
    assert counts[(dataset, 'full')] == 0


def test_collapse_counts_from_predictions_skips_missing_pairs(tmp_path):
    predictions_dir = str(tmp_path)
    dataset = 'heart_disease'
    y_true, y_pred = _collapsed_fold(seed=0)
    _write_fold_npz(predictions_dir, 'ablation_full', dataset, 0, y_true, y_pred)

    method_names = {'full': 'ablation_full', 'kernel_choice': 'ablation_kernel_choice'}
    counts = collapse_counts_from_predictions(
        predictions_dir, method_names, [dataset])

    assert (dataset, 'full') in counts
    # No npz files exist for kernel_choice -> the pair is omitted, not 0-filled.
    assert (dataset, 'kernel_choice') not in counts


def test_summarize_ablation_uses_real_collapse_counts_over_column(tmp_path):
    predictions_dir = str(tmp_path)
    dataset = 'heart_disease'
    n_folds = 4

    for fold_id in range(n_folds):
        y_true, y_pred = _collapsed_fold(seed=fold_id)
        _write_fold_npz(predictions_dir, 'ablation_no_cartesian', dataset,
                        fold_id, y_true, y_pred)
    for fold_id in range(n_folds):
        y_true, y_pred = _discriminating_fold(seed=fold_id)
        _write_fold_npz(predictions_dir, 'ablation_full', dataset,
                        fold_id, y_true, y_pred)

    method_names = {'full': 'ablation_full', 'no_cartesian': 'ablation_no_cartesian'}
    collapse_counts = collapse_counts_from_predictions(
        predictions_dir, method_names, [dataset])

    # Per-fold metrics DataFrame WITHOUT any 'collapsed' column, matching what
    # run_all_ablations actually returns on real data (the gap under test).
    rows = []
    for ab, accs in [('full', [0.90, 0.92, 0.89, 0.91]),
                     ('no_cartesian', [0.70, 0.70, 0.70, 0.70])]:
        for f, a in enumerate(accs):
            rows.append({
                'dataset': dataset, 'ablation': ab, 'label': ab,
                'repeat': 0, 'fold': f, 'accuracy': a,
            })
    df = pd.DataFrame(rows)
    assert 'collapsed' not in df.columns

    summary = summarize_ablation(df, collapse_counts=collapse_counts)
    nc_row = summary[(summary.dataset == dataset) & (summary.ablation == 'no_cartesian')]
    full_row = summary[(summary.dataset == dataset) & (summary.ablation == 'full')]
    assert int(nc_row['n_collapsed'].iloc[0]) == n_folds
    assert int(full_row['n_collapsed'].iloc[0]) == 0
