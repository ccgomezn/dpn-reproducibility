"""Aggregation of repeated-CV per-fold metrics into mean + 95% CI.

Used by the E2 repeated-CV driver (run_repeated_cv.py) and the mean+/-CI LaTeX
tables. The confidence interval is the Student-t interval on the mean of the
per-fold estimates (default 50 estimates = 10 repeats x 5 folds, spec 4.2).
"""

import numpy as np
from scipy import stats


def aggregate_cv(metric_lists, confidence=0.95):
    """Aggregate per-fold metric values into mean and a two-sided t CI.

    Args:
        metric_lists: 1-D sequence of per-fold metric values (e.g. the 50
            accuracy estimates for one (dataset, method) cell). NaNs are
            dropped (baselines emit NaN for failed folds).
        confidence: Two-sided confidence level for the CI (default 0.95).

    Returns:
        dict with:
            mean: float mean of the valid values (nan if none).
            ci_low, ci_high: Student-t CI bounds on the mean (nan if n < 2).
            half_width: ci_high - mean (nan if n < 2).
            std: sample std (ddof=1) of the valid values (nan if n < 2).
            n: int number of valid (non-NaN) values.
    """
    arr = np.asarray(metric_lists, dtype=float).ravel()
    arr = arr[~np.isnan(arr)]
    n = int(arr.size)

    if n == 0:
        return {'mean': float('nan'), 'ci_low': float('nan'),
                'ci_high': float('nan'), 'half_width': float('nan'),
                'std': float('nan'), 'n': 0}

    mean = float(arr.mean())

    if n < 2:
        return {'mean': mean, 'ci_low': float('nan'), 'ci_high': float('nan'),
                'half_width': float('nan'), 'std': float('nan'), 'n': n}

    std = float(arr.std(ddof=1))
    sem = std / np.sqrt(n)
    t_crit = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
    half_width = t_crit * sem

    return {'mean': mean, 'ci_low': mean - half_width,
            'ci_high': mean + half_width, 'half_width': half_width,
            'std': std, 'n': n}
