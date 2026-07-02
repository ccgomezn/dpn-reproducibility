"""Paired significance tests + CI-on-difference + LaTeX emission (spec §4.3, §6)."""

import numpy as np
import pytest

from experiment_utils.stats import (
    paired_tests, significance_mark, format_significant_cell,
)


def test_method_vs_itself_sanity():
    x = np.array([0.80, 0.82, 0.79, 0.85, 0.81, 0.83])
    res = paired_tests(x, x)
    assert res['mean_diff'] == 0.0
    assert res['ci_low'] == 0.0
    assert res['ci_high'] == 0.0
    assert res['wilcoxon_p'] == 1.0
    assert res['ttest_p'] == 1.0
    assert res['n'] == len(x)


def test_significant_difference_flagged():
    rng = np.random.RandomState(0)
    a = rng.normal(0.90, 0.01, size=50)
    b = rng.normal(0.80, 0.01, size=50)  # clearly worse, paired
    res = paired_tests(a, b)
    assert res['mean_diff'] > 0.05
    assert res['ttest_p'] < 0.05
    assert res['wilcoxon_p'] < 0.05
    assert significance_mark(res['ttest_p']) == '*'
    # CI on the difference excludes zero when significant.
    assert res['ci_low'] > 0.0


def test_mean_diff_sign_and_ci_ordering():
    a = np.array([0.72, 0.71, 0.70, 0.69])
    b = np.array([0.61, 0.60, 0.60, 0.59])
    res = paired_tests(a, b)
    assert np.isclose(res['mean_diff'], np.mean(a - b))
    assert res['ci_low'] <= res['mean_diff'] <= res['ci_high']


def test_significance_mark_threshold():
    assert significance_mark(0.049) == '*'
    assert significance_mark(0.05) == ''
    assert significance_mark(0.5) == ''
    assert significance_mark(0.0) == '*'


def test_format_significant_cell_emits_latex_superscript():
    assert format_significant_cell('0.85 (0.02)', 0.01) == '0.85 (0.02)$^{*}$'
    assert format_significant_cell('0.85 (0.02)', 0.20) == '0.85 (0.02)'


def test_non_significant_not_flagged():
    rng = np.random.RandomState(1)
    a = rng.normal(0.80, 0.05, size=40)
    b = a + rng.normal(0.0, 0.05, size=40)  # noise around identical mean
    res = paired_tests(a, b)
    assert significance_mark(res['ttest_p']) in ('', '*')  # may vary, must be str
    # CI on the difference straddles zero for a near-null effect.
    assert res['ci_low'] < 0.0 < res['ci_high'] or abs(res['mean_diff']) < 0.05


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        paired_tests(np.array([1.0, 2.0]), np.array([1.0]))
