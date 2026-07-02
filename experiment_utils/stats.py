"""Paired significance tests, CI-on-difference, and LaTeX cell emission (spec §4.3).

Given a per-fold metric for two methods on the SAME folds, compute a paired
Wilcoxon signed-rank test, a paired t-test, and a 95% t-interval on the
difference (a - b). significance_mark emits '*' at p < 0.05, and
format_significant_cell wraps a mean±std cell with a LaTeX superscript for the
companion / augmented result tables.
"""

import numpy as np
from scipy import stats


def paired_tests(pred_a, pred_b):
    """Paired Wilcoxon + paired t + 95% CI on the difference (a - b).

    Args:
        pred_a, pred_b: equal-length 1-D array-likes of a per-fold metric for
            two methods evaluated on identical folds.

    Returns:
        dict with wilcoxon_p, ttest_p, mean_diff (mean of a-b), ci_low, ci_high
        (95% t-interval on a-b), n.

    Raises:
        ValueError: if the inputs have different lengths.
    """
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(
            f"paired_tests requires equal-length inputs, got {a.shape} vs {b.shape}"
        )

    diff = a - b
    n = int(diff.size)
    mean_diff = float(np.mean(diff))

    # Sanity / degenerate case: all paired differences identical (e.g. a == b).
    # scipy.wilcoxon raises when every difference is zero; define the null result.
    if n < 2 or np.allclose(diff, diff[0]):
        if np.allclose(diff, 0.0):
            return {
                'wilcoxon_p': 1.0, 'ttest_p': 1.0, 'mean_diff': mean_diff,
                'ci_low': 0.0, 'ci_high': 0.0, 'n': n,
            }
        # Constant non-zero difference: t-test undefined (zero variance);
        # report a zero-width CI at the mean and non-significant p=1.
        return {
            'wilcoxon_p': 1.0, 'ttest_p': 1.0, 'mean_diff': mean_diff,
            'ci_low': mean_diff, 'ci_high': mean_diff, 'n': n,
        }

    # Paired t-test.
    t_stat, ttest_p = stats.ttest_rel(a, b)
    ttest_p = float(ttest_p)

    # Wilcoxon signed-rank (zero-difference pairs dropped by default 'wilcox').
    try:
        _, wilcoxon_p = stats.wilcoxon(a, b)
        wilcoxon_p = float(wilcoxon_p)
    except ValueError:
        # Raised when all differences are zero after filtering; treat as null.
        wilcoxon_p = 1.0

    # 95% t-interval on the difference.
    sd = float(np.std(diff, ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_low = mean_diff - t_crit * se
    ci_high = mean_diff + t_crit * se

    return {
        'wilcoxon_p': wilcoxon_p, 'ttest_p': ttest_p, 'mean_diff': mean_diff,
        'ci_low': float(ci_low), 'ci_high': float(ci_high), 'n': n,
    }


def significance_mark(p):
    """Return '*' when p < 0.05 (LaTeX significance marker), else ''."""
    try:
        return '*' if float(p) < 0.05 else ''
    except (TypeError, ValueError):
        return ''


def format_significant_cell(mean_str, p):
    """Wrap a preformatted mean(std) cell with a LaTeX significance superscript.

    Args:
        mean_str: preformatted cell string (e.g. '0.85 (0.02)' from
            metrics.format_mean_std).
        p: p-value driving the mark.

    Returns:
        mean_str with '$^{*}$' appended when significance_mark(p) == '*',
        else mean_str unchanged.
    """
    return f"{mean_str}$^{{*}}$" if significance_mark(p) == '*' else mean_str
