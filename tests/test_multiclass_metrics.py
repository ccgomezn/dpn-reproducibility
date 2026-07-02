import numpy as np
import pytest

import os, sys
EXAMPLES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXAMPLES_DIR)

from experiment_utils.metrics import (
    multiclass_negative_log_likelihood,
    compute_multiclass_metrics,
)


def test_perfect_confident_predictions_zero_nll():
    y_true = np.array([0, 1, 2])
    y_prob = np.array([[1.0, 0.0, 0.0],
                       [0.0, 1.0, 0.0],
                       [0.0, 0.0, 1.0]])
    nll = multiclass_negative_log_likelihood(y_true, y_prob)
    assert nll == pytest.approx(0.0, abs=1e-6)


def test_uniform_predictions_nll_is_log_k():
    K = 4
    y_true = np.array([0, 1, 2, 3])
    y_prob = np.full((4, K), 1.0 / K)
    nll = multiclass_negative_log_likelihood(y_true, y_prob)
    assert nll == pytest.approx(np.log(K), abs=1e-6)


def test_nll_only_scores_the_true_class_column():
    # Same true-class prob, different wrong-class spread -> identical NLL.
    y_true = np.array([1])
    a = multiclass_negative_log_likelihood(y_true, np.array([[0.3, 0.5, 0.2]]))
    b = multiclass_negative_log_likelihood(y_true, np.array([[0.1, 0.5, 0.4]]))
    assert a == pytest.approx(b, abs=1e-9)


def test_compute_multiclass_metrics_keys_and_values():
    y_true = np.array([0, 1, 2, 2, 0])
    y_prob = np.array([[0.7, 0.2, 0.1],
                       [0.1, 0.8, 0.1],
                       [0.2, 0.2, 0.6],
                       [0.3, 0.3, 0.4],
                       [0.6, 0.3, 0.1]])
    y_pred = np.argmax(y_prob, axis=1)
    m = compute_multiclass_metrics(y_true, y_pred, y_prob)
    assert set(m.keys()) == {'accuracy', 'f1_macro', 'nll', 'n_classes'}
    assert m['n_classes'] == 3
    assert m['accuracy'] == pytest.approx(1.0)   # all argmaxes correct here
    assert m['nll'] > 0.0
