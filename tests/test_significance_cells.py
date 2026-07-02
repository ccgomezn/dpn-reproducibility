"""Tests for E1 per-cell significance computation."""
import os
import numpy as np
import pytest

from experiment_utils.significance import (
    run_significance_cell,
    run_significance_table,
)


def _write_npz(pred_dir, method, dataset, fold, y_true, y_pred, y_prob):
    os.makedirs(pred_dir, exist_ok=True)
    np.savez(
        os.path.join(pred_dir, f"{method}_{dataset}_fold{fold}.npz"),
        y_true=np.asarray(y_true),
        y_pred=np.asarray(y_pred),
        y_prob=np.asarray(y_prob, dtype=np.float32),
    )


def _fold_with_accuracy(acc, fold_seed):
    """Build a 10-sample fold whose accuracy is exactly `acc`."""
    rng = np.random.default_rng(fold_seed)
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    n_correct = int(round(acc * 10))
    correct_mask = np.zeros(10, dtype=bool)
    correct_mask[rng.permutation(10)[:n_correct]] = True
    y_pred = np.where(correct_mask, y_true, 1 - y_true)
    # Confident probs consistent with y_pred.
    y_prob = np.where(y_pred == 1, 0.9, 0.1)
    return y_true, y_pred, y_prob


# ---- Synthetic fixtures: a KNOWN accuracy gap and an IDENTICAL-prediction case.

def _write_gap_dataset(pred_dir, dataset, n_folds=8):
    """DPN accuracy averages 0.90, baseline averages 0.70 (mean gap 0.20).

    Per-fold accuracies vary fold-to-fold (rather than being pinned to the
    same constant every fold) so the paired difference has genuine
    fold-to-fold variance -- exercising the real Wilcoxon/t-test path in
    stats.paired_tests rather than its degenerate constant-difference guard
    -- while the *mean* gap across folds is still exactly 0.20.
    """
    assert n_folds == 8
    kdm_accs = [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 1.0]
    weak_accs = [0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.8, 0.6]
    for k in range(n_folds):
        _write_npz(pred_dir, "kdm", dataset, k, *_fold_with_accuracy(kdm_accs[k], 1000 + k))
        _write_npz(pred_dir, "weak", dataset, k, *_fold_with_accuracy(weak_accs[k], 2000 + k))


def _write_identical_dataset(pred_dir, dataset, n_folds=8):
    """DPN and baseline produce the EXACT same predictions on every fold."""
    for k in range(n_folds):
        fold = _fold_with_accuracy(0.80, 3000 + k)
        _write_npz(pred_dir, "kdm", dataset, k, *fold)
        _write_npz(pred_dir, "twin", dataset, k, *fold)


def test_known_gap_is_flagged_significant(tmp_path):
    pred_dir = str(tmp_path / "predictions")
    _write_gap_dataset(pred_dir, "heart_disease")
    cell = run_significance_cell(
        pred_dir, "heart_disease", "kdm", "weak", "accuracy"
    )
    assert cell["table"] == "discriminative"
    assert cell["n"] == 8
    assert cell["dpn_mean"] == pytest.approx(0.90, abs=1e-9)
    assert cell["baseline_mean"] == pytest.approx(0.70, abs=1e-9)
    assert cell["diff_mean"] == pytest.approx(0.20, abs=1e-9)
    # A 0.20 gap held constant across 8 folds must be flagged.
    assert cell["significant"] is True
    assert cell["ci_low"] > 0.0  # CI on the difference excludes zero


def test_identical_predictions_not_significant(tmp_path):
    pred_dir = str(tmp_path / "predictions")
    _write_identical_dataset(pred_dir, "german_credit")
    cell = run_significance_cell(
        pred_dir, "german_credit", "kdm", "twin", "accuracy"
    )
    # Method vs itself: zero difference, zero-width CI, not significant.
    # (Depends on the foundation's paired_tests guarding the all-zero case;
    # see the header contract.)
    assert cell["diff_mean"] == pytest.approx(0.0, abs=1e-12)
    assert cell["ci_low"] == pytest.approx(0.0, abs=1e-12)
    assert cell["ci_high"] == pytest.approx(0.0, abs=1e-12)
    assert cell["wilcoxon_p"] == pytest.approx(1.0)
    assert cell["significant"] is False


def test_run_significance_table_one_row_per_baseline(tmp_path):
    pred_dir = str(tmp_path / "predictions")
    _write_gap_dataset(pred_dir, "australian_credit")
    _write_identical_dataset(pred_dir, "australian_credit")  # adds 'twin'
    rows = run_significance_table(
        pred_dir, "australian_credit", "kdm",
        baselines=["weak", "twin"], table="discriminative",
    )
    assert [r["baseline"] for r in rows] == ["weak", "twin"]
    assert all(r["table"] == "discriminative" for r in rows)
    by_base = {r["baseline"]: r for r in rows}
    assert by_base["weak"]["significant"] is True
    assert by_base["twin"]["significant"] is False
