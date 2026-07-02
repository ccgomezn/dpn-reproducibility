"""Tests for examples/experiment_utils/significance.py fold-score loading."""
import os
import numpy as np
import pytest

from experiment_utils.significance import (
    METRIC_FAMILIES,
    load_fold_scores,
    paired_score_vectors,
)


def _write_npz(pred_dir, method, dataset, fold, y_true, y_pred, y_prob):
    os.makedirs(pred_dir, exist_ok=True)
    np.savez(
        os.path.join(pred_dir, f"{method}_{dataset}_fold{fold}.npz"),
        y_true=np.asarray(y_true),
        y_pred=np.asarray(y_pred),
        y_prob=np.asarray(y_prob, dtype=np.float32),
    )


def _perfect_fold():
    # 4 samples, perfectly classified and calibrated -> accuracy 1.0, auc 1.0
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    y_prob = np.array([0.01, 0.02, 0.98, 0.99])
    return y_true, y_pred, y_prob


def _half_fold():
    # 4 samples, half wrong -> accuracy 0.5 (auc happens to be 0.75; only
    # accuracy is asserted on this fixture)
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_prob = np.array([0.10, 0.60, 0.40, 0.90])
    return y_true, y_pred, y_prob


def test_metric_families_cover_three_tables():
    assert METRIC_FAMILIES == {
        "discriminative": "accuracy",
        "probabilistic": "auc",
        "nll": "nll",
    }


def test_load_fold_scores_returns_per_fold_scalar(tmp_path):
    pred_dir = str(tmp_path / "predictions")
    yt, yp, pr = _perfect_fold()
    _write_npz(pred_dir, "kdm", "heart_disease", 0, yt, yp, pr)
    _write_npz(pred_dir, "kdm", "heart_disease", 1, *_half_fold())

    scores = load_fold_scores(pred_dir, "heart_disease", "kdm", "accuracy")
    assert scores == {0: 1.0, 1: 0.5}


def test_paired_score_vectors_align_on_shared_folds(tmp_path):
    pred_dir = str(tmp_path / "predictions")
    # kdm has folds 0,1,2 ; einet has folds 0,2,3 -> shared = {0, 2}
    for fold in (0, 1, 2):
        _write_npz(pred_dir, "kdm", "german_credit", fold, *_perfect_fold())
    for fold in (0, 2, 3):
        _write_npz(pred_dir, "einet", "german_credit", fold, *_half_fold())

    a, b, folds = paired_score_vectors(
        pred_dir, "german_credit", "kdm", "einet", "accuracy"
    )
    assert folds == [0, 2]
    np.testing.assert_array_equal(a, np.array([1.0, 1.0]))
    np.testing.assert_array_equal(b, np.array([0.5, 0.5]))


def test_paired_score_vectors_missing_method_raises(tmp_path):
    pred_dir = str(tmp_path / "predictions")
    _write_npz(pred_dir, "kdm", "pima_diabetes", 0, *_perfect_fold())
    with pytest.raises(FileNotFoundError):
        paired_score_vectors(pred_dir, "pima_diabetes", "kdm", "nope", "accuracy")


def _zero_fold():
    # 4 samples, all wrong -> accuracy 0.0
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 0])
    y_prob = np.array([0.99, 0.98, 0.02, 0.01])
    return y_true, y_pred, y_prob


def test_paired_score_vectors_pairs_values_by_fold_id(tmp_path):
    """Test that paired_score_vectors aligns scores by fold_id, not by file order.

    Uses per-fold-varying accuracy values and writes method B's files in reverse
    order to catch naive glob/positional-zip misalignment bugs.
    - Method A: fold0 -> 1.0, fold1 -> 0.5, fold2 -> 0.0 (written in order 0,1,2)
    - Method B: fold0 -> 0.0, fold1 -> 0.5, fold2 -> 1.0 (written in reverse 2,1,0)
    """
    pred_dir = str(tmp_path / "predictions")

    # Method A: perfect, half, zero accuracies for folds 0, 1, 2
    _write_npz(pred_dir, "method_a", "test_data", 0, *_perfect_fold())
    _write_npz(pred_dir, "method_a", "test_data", 1, *_half_fold())
    _write_npz(pred_dir, "method_a", "test_data", 2, *_zero_fold())

    # Method B: zero, half, perfect accuracies for folds 0, 1, 2
    # Write in reverse order (2, 1, 0) to test that pairing is by fold_id not position
    _write_npz(pred_dir, "method_b", "test_data", 2, *_perfect_fold())
    _write_npz(pred_dir, "method_b", "test_data", 1, *_half_fold())
    _write_npz(pred_dir, "method_b", "test_data", 0, *_zero_fold())

    a, b, fold_ids = paired_score_vectors(
        pred_dir, "test_data", "method_a", "method_b", "accuracy"
    )

    # Should align by fold_id [0, 1, 2] regardless of file write order
    assert fold_ids == [0, 1, 2]
    np.testing.assert_array_almost_equal(a, np.array([1.0, 0.5, 0.0]))
    np.testing.assert_array_almost_equal(b, np.array([0.0, 0.5, 1.0]))
