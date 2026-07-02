"""Tests for the leakage-audit delta driver (E6).

The repo has no `load_dataset(name, leaky=True)` foundation contract (that
API belongs to a different snapshot of this codebase) -- the leakage fix
here lives entirely in `experiment_utils.preprocessing.fit_preprocessor` /
`transform`, which `data_loaders.split_data` calls with the TRAIN fold only.
`run_leakage_audit.py` reconstructs the OLD leaky behavior itself, by
fitting the same `fit_preprocessor` on the FULL (pooled) raw dataframe
instead of the train fold, and transforming both folds with that pooled
fit -- see `run_leakage_audit._split_data_pooled_fit`.

Test strategy (per the E6 compute policy -- this is a one-shot audit, not a
sweep):
  * `test_split_data_pooled_fit_differs_from_train_fit_leakage_audit` is the
    FAST, deterministic test. It proves the two regimes actually differ at
    the preprocessing level (pooled-fit scaler mean/scale != train-fit
    scaler mean/scale on the same split), without training any model. This
    is what CI should run by default.
  * `test_run_leakage_audit_returns_numeric_delta_dict` /
    `test_format_audit_report_mentions_both_regimes` are the brief's
    end-to-end tests. They train two small real KDM models (heart_disease,
    reduced epochs via config_overrides) and assert the audit's dict/report
    shape. Marked `@pytest.mark.slow` (still collected by default -- only
    excluded if the caller passes `-m "not slow"`), matching the pattern
    already used by test_generative_loss.py / test_protocol_estimate_count.py
    / test_reverse_query_discrete_feature.py in this suite.
"""
import math

import pytest

from run_leakage_audit import (
    run_leakage_audit,
    format_audit_report,
    _split_data_pooled_fit,
)

# Metrics where a "percentage point" delta is meaningful (all are in [0,1]).
_PP_METRICS = ['accuracy', 'precision', 'recall', 'f1', 'auc', 'ece']

# Fast config: enough epochs to exercise the real training path with early
# stopping, without paying for the full 500-epoch heart_disease budget.
_FAST_OVERRIDES = {'epochs': 15, 'early_stopping_patience': 5}


def test_split_data_pooled_fit_differs_from_train_fit_leakage_audit():
    """Fast, deterministic proof that the pooled (leaky) fit differs from the
    train-fold-only (clean) fit on the same split -- no model training.
    """
    from experiment_utils.data_loaders import load_dataset, split_data

    try:
        data = load_dataset('heart_disease')
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"heart_disease unavailable: {e}")

    seed = 42
    clean_split = split_data(data, seed)
    leaky_split = _split_data_pooled_fit(data, seed)

    # Same split indices/shapes, only the preprocessing FIT set differs.
    assert clean_split['X_cont_train'].shape == leaky_split['X_cont_train'].shape
    assert clean_split['X_cont_test'].shape == leaky_split['X_cont_test'].shape
    import numpy as np
    np.testing.assert_array_equal(clean_split['y_train'], leaky_split['y_train'])
    np.testing.assert_array_equal(clean_split['y_test'], leaky_split['y_test'])

    # The numeric proof: pooling the test rows into the fit shifts the
    # scaler's statistics, so the standardized continuous test-fold values
    # must differ between the two regimes.
    assert not np.allclose(clean_split['X_cont_test'], leaky_split['X_cont_test'])


@pytest.mark.slow
def test_run_leakage_audit_returns_numeric_delta_dict():
    """Heart Disease, seed 42: audit returns leaky/clean/delta with numeric pp deltas."""
    result = run_leakage_audit(dataset_name='heart_disease', seed=42, verbose=0,
                                config_overrides=_FAST_OVERRIDES)

    # Top-level shape.
    assert set(result.keys()) == {'dataset', 'seed', 'leaky', 'clean', 'delta_pp'}
    assert result['dataset'] == 'heart_disease'
    assert result['seed'] == 42

    # Both metric dicts carry the standard metric keys and are numeric floats.
    for regime in ('leaky', 'clean'):
        for key in _PP_METRICS + ['nll']:
            assert key in result[regime], f"{regime} missing metric {key}"
            assert isinstance(result[regime][key], float)

    # delta_pp is fully numeric and consistent with the two regimes.
    for key in _PP_METRICS:
        expected = (result['clean'][key] - result['leaky'][key]) * 100.0
        assert isinstance(result['delta_pp'][key], float)
        assert result['delta_pp'][key] == pytest.approx(expected, abs=1e-9)
    # NLL delta is a raw difference (not a percentage point).
    assert result['delta_pp']['nll'] == pytest.approx(
        result['clean']['nll'] - result['leaky']['nll'], abs=1e-9)


@pytest.mark.slow
def test_format_audit_report_mentions_both_regimes():
    """The printable report names the dataset and both regimes."""
    result = run_leakage_audit(dataset_name='heart_disease', seed=42, verbose=0,
                                config_overrides=_FAST_OVERRIDES)
    report = format_audit_report(result)
    assert isinstance(report, str)
    assert 'heart_disease' in report
    assert 'leaky' in report.lower()
    assert 'clean' in report.lower()
    assert 'accuracy' in report.lower()
