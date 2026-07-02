"""Tests for the E2 repeated-CV driver (run_repeated_cv.py).

These tests stub experiment_utils.protocol.run_protocol so no model is trained
and no dataset is loaded; they check wiring, aggregation, and output files. The
DPN-adapter signature test only inspects the returned closure (its kdm_runner
import chain is imported but no model is trained).
"""

import os
import sys
import types
import inspect

import numpy as np
import pandas as pd
import pytest

EX_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EX_DIR)


def _install_fake_protocol(monkeypatch, per_fold_frame_factory):
    """Install a fake experiment_utils.protocol whose run_protocol returns a
    caller-supplied per-fold DataFrame and records how it was called."""
    calls = []

    def fake_run_protocol(method_fn, dataset_name, data=None, n_repeats=10,
                          n_folds=5, base_seed=42, method_name=None,
                          predictions_dir=None, verbose=0):
        calls.append({'dataset': dataset_name, 'method_name': method_name,
                      'n_repeats': n_repeats, 'n_folds': n_folds,
                      'predictions_dir': predictions_dir,
                      'method_fn': method_fn})
        return per_fold_frame_factory(n_repeats, n_folds)

    fake_mod = types.ModuleType('experiment_utils.protocol')
    fake_mod.run_protocol = fake_run_protocol
    monkeypatch.setitem(sys.modules, 'experiment_utils.protocol', fake_mod)
    return calls


def _fifty_row_frame(n_repeats, n_folds):
    rng = np.random.RandomState(0)
    rows = []
    fold_id = 0
    for r in range(n_repeats):
        for f in range(n_folds):
            rows.append({
                'fold_id': fold_id, 'repeat': r, 'fold': f,
                'seed': 42 + r, 'labeled_seed': -1,
                'accuracy': 0.80 + rng.rand() * 0.02,
                'auc': 0.85 + rng.rand() * 0.02,
                'ece': 0.05 + rng.rand() * 0.01,
                'nll': 0.40 + rng.rand() * 0.02,
                'precision': 0.8, 'recall': 0.8, 'f1': 0.8,
            })
            fold_id += 1
    return pd.DataFrame(rows)


def test_dpn_adapter_returns_callable_with_split_data_seed_signature():
    import run_repeated_cv as drv
    fn = drv.make_dpn_method_fn('heart_disease')
    assert callable(fn)
    params = list(inspect.signature(fn).parameters)
    assert params == ['split', 'data', 'seed']


def test_methods_map_to_real_wrappers():
    import run_repeated_cv as drv
    from experiment_utils import probabilistic_wrappers as pw
    # Every non-DPN method resolves to an actual run_X wrapper callable.
    assert drv.METHODS['KDM_Flat'] is pw.run_kdm_flat
    assert drv.METHODS['MSPN'] is pw.run_mspn
    assert drv.METHODS['EiNet'] is pw.run_einet
    for name, fn in drv.METHODS.items():
        assert callable(fn), name


def test_run_repeated_cv_aggregates_and_writes(monkeypatch, tmp_path):
    calls = _install_fake_protocol(monkeypatch, _fifty_row_frame)
    import importlib
    import run_repeated_cv as drv
    importlib.reload(drv)  # rebind the fake protocol inside the driver

    out_dir = str(tmp_path / 'results')
    agg = drv.run_repeated_cv(
        datasets=['heart_disease'],
        methods=['DPN', 'KDM_Flat'],
        n_repeats=10, n_folds=5,
        output_dir=out_dir,
    )

    # 2 cells (DPN, KDM_Flat) x 1 dataset -> 2 aggregated rows.
    assert len(agg) == 2
    assert set(agg['method']) == {'DPN', 'KDM_Flat'}
    # Aggregated columns exist for each metric.
    for col in ['accuracy_mean', 'accuracy_ci_low', 'accuracy_ci_high',
                'auc_mean', 'ece_mean', 'nll_mean', 'n_folds_valid']:
        assert col in agg.columns, col
    # Each cell aggregated exactly 50 fold estimates.
    assert (agg['n_folds_valid'] == 50).all()

    # protocol.run_protocol was called once per cell with n_repeats/n_folds passed through.
    assert len(calls) == 2
    for c in calls:
        assert c['n_repeats'] == 10 and c['n_folds'] == 5
        assert c['dataset'] == 'heart_disease'
        # predictions_dir is threaded through for §4.2 persistence.
        assert c['predictions_dir'] is not None

    # Output files written.
    assert os.path.exists(os.path.join(out_dir, 'repeated_cv_results.csv'))
    assert os.path.exists(os.path.join(out_dir, 'repeated_cv_per_fold.csv'))
    per_fold = pd.read_csv(os.path.join(out_dir, 'repeated_cv_per_fold.csv'))
    # 2 cells x 50 folds = 100 raw rows persisted.
    assert len(per_fold) == 100


def test_aggregate_matches_aggregate_cv_on_the_fold_values(monkeypatch, tmp_path):
    calls = _install_fake_protocol(monkeypatch, _fifty_row_frame)
    import importlib
    import run_repeated_cv as drv
    importlib.reload(drv)
    from experiment_utils.cv_aggregate import aggregate_cv

    agg = drv.run_repeated_cv(
        datasets=['heart_disease'], methods=['DPN'],
        n_repeats=10, n_folds=5, output_dir=str(tmp_path / 'r'),
    )
    per_fold = pd.read_csv(os.path.join(str(tmp_path / 'r'),
                                        'repeated_cv_per_fold.csv'))
    acc_vals = per_fold[per_fold['method'] == 'DPN']['accuracy'].tolist()
    expected = aggregate_cv(acc_vals)
    row = agg[agg['method'] == 'DPN'].iloc[0]
    assert row['accuracy_mean'] == pytest.approx(expected['mean'])
    assert row['accuracy_ci_low'] == pytest.approx(expected['ci_low'])
    assert row['accuracy_ci_high'] == pytest.approx(expected['ci_high'])
