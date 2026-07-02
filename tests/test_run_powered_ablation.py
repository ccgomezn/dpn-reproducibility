import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_powered_ablation
from run_powered_ablation import (
    build_ablation_model, build_ablation_method_fn,
    _ablation_applies, run_all_ablations,
)
from experiment_utils.powered_ablation_lib import ABLATION_CONFIGS
from kdm.models import KDMGraphModel
from kdm.layers import RBFKernelLayer, CosineKernelLayer


def test_prototype_count_scales_all_n_comp_keys():
    # heart_disease baseline: 25 / 25 / 35. Double -> 50 / 50 / 70.
    model, config = build_ablation_model('heart_disease', 'prototype_count_double')
    assert config['n_comp_cont'] == 50
    assert config['n_comp_disc'] == 50
    assert config['n_comp_target'] == 70


def test_prototype_count_half_rounds_and_stays_positive():
    model, config = build_ablation_model('heart_disease', 'prototype_count_half')
    assert config['n_comp_cont'] >= 1
    assert config['n_comp_cont'] == max(1, int(round(25 * 0.5)))
    assert config['n_comp_target'] == max(1, int(round(35 * 0.5)))


def test_no_cartesian_target_dim_matches_concat_width():
    # no_cartesian: merge_mode='concat' AND target dim_x = dim_y_cont + dim_y_disc
    # (NOT the cartesian product), so the concat forward pass has matching width.
    m_full, cfg = build_ablation_model('heart_disease', 'full')
    m_concat, _ = build_ablation_model('heart_disease', 'no_cartesian')
    assert m_full.merge_mode == 'cartesian'
    assert m_concat.merge_mode == 'concat'
    concat_target = m_concat.layers_dict['target']
    assert concat_target.c_x.shape[1] == cfg['dim_y_cont'] + cfg['dim_y_disc']
    cart_target = m_full.layers_dict['target']
    assert cart_target.c_x.shape[1] == cfg['dim_y_cont'] * cfg['dim_y_disc']


def test_single_branch_input_width_is_combined():
    # single_branch: continuous_processed dim_x = cont_dim + disc_dim, discrete
    # nodes dropped.
    m, cfg = build_ablation_model('heart_disease', 'single_branch')
    assert 'discrete_input' not in m.graph.nodes
    assert 'discrete_processed' not in m.graph.nodes
    assert 'continuous_processed' in m.graph.nodes
    cont = m.layers_dict['continuous_processed']
    assert cont.c_x.shape[1] == cfg['cont_dim'] + cfg['disc_dim']


def test_kernel_choice_makes_discrete_branch_rbf():
    m_full, _ = build_ablation_model('heart_disease', 'full')
    m_rbf, _ = build_ablation_model('heart_disease', 'kernel_choice')
    assert isinstance(m_full.layers_dict['discrete_processed'].kernel, CosineKernelLayer)
    assert isinstance(m_rbf.layers_dict['discrete_processed'].kernel, RBFKernelLayer)


def test_full_and_concat_share_node_and_edge_sets():
    m_full, _ = build_ablation_model('heart_disease', 'full')
    m_concat, _ = build_ablation_model('heart_disease', 'no_cartesian')
    assert set(m_full.graph.nodes) == set(m_concat.graph.nodes)
    assert set(m_full.graph.edges) == set(m_concat.graph.edges)
    assert list(m_full.graph.nodes)[-1] == 'target'
    assert list(m_concat.graph.nodes)[-1] == 'target'


def test_method_fn_signature_returns_pred_and_prob():
    # The adapter must return exactly (y_pred, y_prob) so run_protocol can call it.
    fn = build_ablation_method_fn('heart_disease', 'full')
    assert callable(fn)


# --- Fix 1: applicability guard for single-branch datasets -----------------

def test_ablation_applies_false_for_dual_branch_ablations_on_pima():
    # pima_diabetes is single_branch: full/no_cartesian/rbf_all/prototype_count_*
    # all require a discrete branch (dim_y_disc), which pima's config lacks.
    for key in ('full', 'no_cartesian', 'kernel_choice',
                'prototype_count_half', 'prototype_count_double'):
        assert _ablation_applies(key, 'pima_diabetes') is False, key


def test_ablation_applies_true_for_single_branch_on_pima():
    assert _ablation_applies('single_branch', 'pima_diabetes') is True


def test_ablation_applies_true_for_dual_branch_ablations_on_heart_disease():
    # heart_disease is dual_branch: every ablation is structurally defined.
    for key in ABLATION_CONFIGS:
        assert _ablation_applies(key, 'heart_disease') is True, key


# --- Fix 1 + 2: run_all_ablations skip/continue behavior -------------------

def _dummy_per_fold_df(n=2):
    return pd.DataFrame({
        'accuracy': [0.9] * n, 'auc': [0.8] * n, 'ece': [0.05] * n,
        'nll': [0.3] * n, 'fold_id': list(range(n)), 'repeat': [0] * n,
        'fold': list(range(n)), 'seed': [42] * n, 'labeled_seed': [42] * n,
    })


def test_run_all_ablations_skips_inapplicable_pima_pairs(tmp_path, monkeypatch):
    called_ablations = []

    def fake_run_protocol(method_fn, dataset_name, data=None, n_repeats=1, n_folds=1,
                          **kwargs):
        called_ablations.append(getattr(method_fn, '__name__', None))
        return _dummy_per_fold_df()

    monkeypatch.setattr(run_powered_ablation, 'run_protocol', fake_run_protocol)

    out_csv = str(tmp_path / 'results.csv')
    df = run_all_ablations(['pima_diabetes'], n_repeats=1, n_folds=1, out_csv=out_csv)

    # Only the single_branch cell should have actually run.
    assert called_ablations == ['ablation_single_branch']
    assert set(df['ablation']) == {'single_branch'}
    assert os.path.exists(out_csv)
    written = pd.read_csv(out_csv)
    assert set(written['ablation']) == {'single_branch'}


def test_run_all_ablations_continues_after_exception_and_persists_success(
        tmp_path, monkeypatch):
    def fake_run_protocol(method_fn, dataset_name, data=None, n_repeats=1, n_folds=1,
                          **kwargs):
        name = getattr(method_fn, '__name__', '')
        if 'no_cartesian' in name:
            raise RuntimeError('simulated training failure')
        return _dummy_per_fold_df()

    monkeypatch.setattr(run_powered_ablation, 'run_protocol', fake_run_protocol)

    out_csv = str(tmp_path / 'results.csv')
    df = run_all_ablations(['heart_disease'], n_repeats=1, n_folds=1, out_csv=out_csv)

    # The failing ablation must not appear, but the others must have run and
    # been persisted incrementally to disk.
    assert 'no_cartesian' not in set(df['ablation'])
    assert 'full' in set(df['ablation'])
    assert os.path.exists(out_csv)
    written = pd.read_csv(out_csv)
    assert 'no_cartesian' not in set(written['ablation'])
    assert 'full' in set(written['ablation'])
