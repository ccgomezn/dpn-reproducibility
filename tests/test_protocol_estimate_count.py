"""Integration checks for the repeated-CV protocol (spec 4.2 / 6).

Fast tests use a trivial constant method_fn so no model is trained. They verify
the 50-estimate count, full repeat/fold grid coverage, same-seed determinism,
and that per-fold prediction files are persisted and reproduced byte-for-byte on
a same-seed rerun (spec 4.2 / 6). One slow test runs a real DPN fold end-to-end.
"""

import os
import sys
import glob

import numpy as np
import pytest

EX_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EX_DIR)

from experiment_utils.protocol import run_protocol
from experiment_utils.data_loaders import load_dataset


def _majority_method_fn(split, data, seed):
    """Zero-cost predictor: predict the train-majority class, prob 0.5.

    Exercises the protocol's fold loop + metric computation without training.
    """
    y_train = split['y_train']
    maj = int(np.bincount(y_train).argmax())
    n_test = len(split['y_test'])
    y_pred = np.full(n_test, maj, dtype=int)
    y_prob = np.full(n_test, 0.5, dtype=float)
    return y_pred, y_prob


def test_protocol_produces_fifty_estimates_per_cell():
    # Heart is the cheapest dataset; the constant method_fn adds ~no time.
    df = run_protocol(_majority_method_fn, 'heart_disease',
                      n_repeats=10, n_folds=5)
    assert len(df) == 50, f"expected 50 per-fold estimates, got {len(df)}"
    # Every metric column compute_all_metrics emits is present.
    for col in ['accuracy', 'auc', 'ece', 'nll']:
        assert col in df.columns, col
    # Protocol bookkeeping columns present.
    for col in ['fold_id', 'repeat', 'fold', 'seed']:
        assert col in df.columns, col
    # 10 distinct repeats x 5 distinct folds cover the grid exactly once.
    assert set(df['repeat'].unique()) == set(range(10))
    assert set(df['fold'].unique()) == set(range(5))
    assert df.groupby(['repeat', 'fold']).size().max() == 1


def test_protocol_is_deterministic_across_reruns():
    df1 = run_protocol(_majority_method_fn, 'heart_disease',
                       n_repeats=2, n_folds=5, base_seed=42)
    df2 = run_protocol(_majority_method_fn, 'heart_disease',
                       n_repeats=2, n_folds=5, base_seed=42)
    # Same seed -> identical fold assignment -> identical per-fold accuracy.
    np.testing.assert_allclose(df1['accuracy'].values, df2['accuracy'].values)


def test_protocol_persists_predictions_identically(tmp_path):
    """Spec 4.2/6: per-fold predictions are written and are byte-identical on a
    same-seed rerun."""
    dir1 = str(tmp_path / 'run1')
    dir2 = str(tmp_path / 'run2')

    run_protocol(_majority_method_fn, 'heart_disease',
                 n_repeats=2, n_folds=5, base_seed=42,
                 method_name='maj', predictions_dir=dir1)
    run_protocol(_majority_method_fn, 'heart_disease',
                 n_repeats=2, n_folds=5, base_seed=42,
                 method_name='maj', predictions_dir=dir2)

    files1 = sorted(os.path.basename(p) for p in glob.glob(os.path.join(dir1, '*.npz')))
    files2 = sorted(os.path.basename(p) for p in glob.glob(os.path.join(dir2, '*.npz')))
    # 2 repeats x 5 folds = 10 per-fold prediction files, named per method/dataset/fold.
    assert len(files1) == 10
    assert files1 == files2
    # Each persisted file has the required arrays and is reproduced exactly.
    for name in files1:
        a = np.load(os.path.join(dir1, name))
        b = np.load(os.path.join(dir2, name))
        for arr in ['y_true', 'y_prob', 'y_pred']:
            assert arr in a.files, arr
            np.testing.assert_array_equal(a[arr], b[arr])


@pytest.mark.slow
def test_dpn_runs_through_protocol_end_to_end():
    """One real DPN fold through the protocol (slow; not run by default)."""
    from run_repeated_cv import make_dpn_method_fn
    method_fn = make_dpn_method_fn('heart_disease')
    # Single repeat x 2 folds keeps this to two short DPN fits.
    df = run_protocol(method_fn, 'heart_disease', n_repeats=1, n_folds=2)
    assert len(df) == 2
    assert (df['accuracy'] > 0.4).all()  # sane, better-than-degenerate
