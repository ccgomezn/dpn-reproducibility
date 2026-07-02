import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiment_utils.powered_ablation_lib import (
    ABLATION_CONFIGS,
    majority_base_rate,
    is_collapsed,
    count_collapses,
)


def test_majority_base_rate():
    # 7 zeros, 3 ones -> majority rate 0.7
    y = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    assert majority_base_rate(y) == pytest.approx(0.7)


def test_all_majority_prediction_is_collapsed():
    # 70% class-0 base rate; model predicts all-0 -> acc == base rate AND one class.
    y_true = np.array([0] * 70 + [1] * 30)
    y_pred = np.zeros(100, dtype=int)
    assert is_collapsed(y_pred, y_true) is True


def test_balanced_correct_model_not_collapsed():
    # 50/50 base rate; a perfect model scores 1.0 (far above base rate) -> not collapsed.
    y_true = np.array([0] * 50 + [1] * 50)
    y_pred = y_true.copy()
    assert is_collapsed(y_pred, y_true) is False


def test_near_base_rate_but_two_classes_not_collapsed():
    # Model scores near the 70% base rate but predicts BOTH classes substantially
    # -> not a collapse (it is a real, if mediocre, classifier).
    y_true = np.array([0] * 70 + [1] * 30)
    y_pred = np.array([0] * 55 + [1] * 15 + [0] * 15 + [1] * 15)
    assert is_collapsed(y_pred, y_true) is False


def test_count_collapses():
    y_true = np.array([0] * 70 + [1] * 30)
    collapsed = {'y_pred': np.zeros(100, dtype=int), 'y_true': y_true}
    good = {'y_pred': y_true.copy(), 'y_true': y_true}
    records = [collapsed, good, collapsed]
    assert count_collapses(records) == 2


def test_ablation_configs_shape():
    # Must define at least the four required ablations plus a full baseline.
    required = {'no_cartesian', 'single_branch', 'kernel_choice', 'prototype_count'}
    assert required.issubset(set(ABLATION_CONFIGS.keys()))
    valid_builders = {'full', 'no_cartesian', 'single_branch', 'rbf_all'}
    for name, cfg in ABLATION_CONFIGS.items():
        assert set(cfg.keys()) == {'label', 'builder', 'n_comp_scale'}
        assert cfg['builder'] in valid_builders
        assert isinstance(cfg['n_comp_scale'], float)


def test_no_cartesian_uses_no_cartesian_builder():
    assert ABLATION_CONFIGS['no_cartesian']['builder'] == 'no_cartesian'
    assert ABLATION_CONFIGS['no_cartesian']['n_comp_scale'] == 1.0


def test_single_branch_uses_single_branch_builder():
    assert ABLATION_CONFIGS['single_branch']['builder'] == 'single_branch'


def test_prototype_count_scales_components():
    assert ABLATION_CONFIGS['prototype_count']['builder'] == 'full'
    assert ABLATION_CONFIGS['prototype_count']['n_comp_scale'] != 1.0
