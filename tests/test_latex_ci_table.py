"""Tests for the mean +/- 95% CI LaTeX table (E2)."""

import os
import sys

import numpy as np
import pytest

EX_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EX_DIR)

from experiment_utils.latex_tables import generate_ci_dataset_table
from experiment_utils.cv_aggregate import aggregate_cv


def _cell(vals):
    return {'accuracy': vals, 'auc': vals, 'ece': vals, 'nll': vals}


def test_table_has_ci_caption_and_four_metric_columns():
    results = {
        'EiNet': _cell([0.80, 0.81, 0.79, 0.82, 0.78]),
        'DPN (Ours)': _cell([0.85, 0.86, 0.84, 0.87, 0.85]),
    }
    tex = generate_ci_dataset_table(results, 'Heart Disease')
    assert '95\\% CI' in tex
    assert 'Accuracy' in tex and 'AUC' in tex and 'ECE' in tex and 'NLL' in tex
    # 4 metric columns -> column spec lcccc.
    assert 'lcccc' in tex
    assert '\\begin{table}' in tex and '\\end{table}' in tex


def test_cell_renders_mean_plus_minus_ci_halfwidth():
    acc = [0.85, 0.86, 0.84, 0.87, 0.85]
    results = {'DPN (Ours)': _cell(acc)}
    tex = generate_ci_dataset_table(results, 'Heart Disease')

    agg = aggregate_cv(acc)
    mean_pct = agg['mean'] * 100
    hw_pct = agg['half_width'] * 100
    expected = f"{mean_pct:.2f} $\\pm$ {hw_pct:.2f}"
    assert expected in tex


def test_best_accuracy_row_is_bolded():
    results = {
        'EiNet': _cell([0.70, 0.71, 0.69, 0.72, 0.70]),
        'DPN (Ours)': _cell([0.90, 0.91, 0.89, 0.92, 0.90]),
    }
    tex = generate_ci_dataset_table(results, 'Heart Disease')
    # DPN has the higher accuracy -> its method label is bolded.
    assert '\\textbf{DPN (Ours)}' in tex
    assert '\\textbf{EiNet}' not in tex


def test_all_nan_metric_renders_emdash_not_nan():
    # A baseline whose NLL failed on every fold has no valid NLL values.
    results = {'CC': {'accuracy': [0.70, 0.71, 0.69],
                      'auc': [0.72, 0.73, 0.71],
                      'ece': [0.10, 0.11, 0.09],
                      'nll': [float('nan'), float('nan'), float('nan')]}}
    tex = generate_ci_dataset_table(results, 'Heart Disease')
    assert 'nan' not in tex
    assert '--' in tex
