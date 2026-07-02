"""Tests for aggregate_cv: mean + 95% CI over per-fold CV estimates."""

import os
import sys

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiment_utils.cv_aggregate import aggregate_cv


def test_mean_matches_numpy_mean():
    vals = [0.80, 0.82, 0.78, 0.85, 0.79]
    out = aggregate_cv(vals)
    assert out['mean'] == pytest.approx(np.mean(vals))
    assert out['n'] == 5


def test_ci_matches_student_t_formula():
    # Known array; CI computed independently via scipy.stats.t.
    vals = np.array([0.90, 0.88, 0.92, 0.85, 0.91, 0.89, 0.87, 0.93, 0.86, 0.90])
    out = aggregate_cv(vals, confidence=0.95)

    n = len(vals)
    mean = vals.mean()
    sem = vals.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, df=n - 1)
    expected_low = mean - t_crit * sem
    expected_high = mean + t_crit * sem

    assert out['mean'] == pytest.approx(mean)
    assert out['ci_low'] == pytest.approx(expected_low)
    assert out['ci_high'] == pytest.approx(expected_high)
    assert out['half_width'] == pytest.approx(t_crit * sem)
    # CI is symmetric about the mean.
    assert (out['ci_high'] - out['mean']) == pytest.approx(out['mean'] - out['ci_low'])


def test_constant_array_has_zero_width_ci():
    vals = [0.75] * 8
    out = aggregate_cv(vals)
    assert out['mean'] == pytest.approx(0.75)
    assert out['ci_low'] == pytest.approx(0.75)
    assert out['ci_high'] == pytest.approx(0.75)
    assert out['half_width'] == pytest.approx(0.0)


def test_nans_are_dropped():
    vals = [0.80, np.nan, 0.82, np.nan, 0.78]
    out = aggregate_cv(vals)
    assert out['n'] == 3
    assert out['mean'] == pytest.approx(np.mean([0.80, 0.82, 0.78]))


def test_single_valid_value_gives_nan_ci():
    out = aggregate_cv([0.80, np.nan, np.nan])
    assert out['n'] == 1
    assert out['mean'] == pytest.approx(0.80)
    assert np.isnan(out['ci_low'])
    assert np.isnan(out['ci_high'])
    assert np.isnan(out['half_width'])


def test_empty_gives_all_nan():
    out = aggregate_cv([])
    assert out['n'] == 0
    assert np.isnan(out['mean'])
    assert np.isnan(out['ci_low'])
    assert np.isnan(out['ci_high'])
