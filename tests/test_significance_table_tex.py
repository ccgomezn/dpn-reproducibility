"""Tests for the E1 companion LaTeX significance table."""
from experiment_utils.latex_tables import (
    significance_mark,
    generate_significance_table,
)


def _cell(baseline, table, diff, lo, hi, sig):
    return {
        "dataset": "heart_disease",
        "baseline": baseline,
        "metric": {"discriminative": "accuracy",
                   "probabilistic": "auc",
                   "nll": "nll"}[table],
        "table": table,
        "n": 50,
        "dpn_mean": 0.85,
        "baseline_mean": 0.85 - diff,
        "diff_mean": diff,
        "ci_low": lo,
        "ci_high": hi,
        "wilcoxon_p": 0.01 if sig else 0.9,
        "ttest_p": 0.01 if sig else 0.9,
        "significant": sig,
    }


def test_significance_mark():
    assert significance_mark(_cell("einet", "probabilistic", 0.08, 0.02, 0.14, True)) == "*"
    assert significance_mark(_cell("einet", "discriminative", 0.01, -0.02, 0.04, False)) == ""


def test_generate_significance_table_structure_and_marks():
    cells_by_table = {
        "discriminative": [
            _cell("einet", "discriminative", 0.010, -0.020, 0.040, False),
        ],
        "probabilistic": [
            _cell("einet", "probabilistic", 0.080, 0.020, 0.140, True),
        ],
        "nll": [
            _cell("einet", "nll", -0.050, -0.090, -0.010, True),
        ],
    }
    tex = generate_significance_table(cells_by_table, "Heart Disease")

    # Well-formed LaTeX table scaffold.
    assert "\\begin{table}" in tex and "\\end{table}" in tex
    assert "\\label{tab:significance_heart_disease}" in tex
    assert "Baseline & $\\Delta$ Acc & $\\Delta$ AUC & $\\Delta$ NLL \\\\" in tex

    # One row per baseline, marks only on the significant families.
    row = [ln for ln in tex.splitlines() if ln.startswith("einet")][0]
    assert "0.010 [-0.020, 0.040]" in row  # discriminative, no star
    assert "0.080 [0.020, 0.140]*" in row  # probabilistic, starred
    assert "-0.050 [-0.090, -0.010]*" in row  # nll, starred
    # The non-significant discriminative delta is NOT starred.
    assert "0.040]*" not in row.split("&")[1]
