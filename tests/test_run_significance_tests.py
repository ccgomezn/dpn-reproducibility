"""Tests for the examples/run_significance_tests.py driver."""
import os
import sys
import numpy as np
import pandas as pd

import run_significance_tests as rst


def _write_npz(pred_dir, method, dataset, fold, acc):
    os.makedirs(pred_dir, exist_ok=True)
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    n_correct = int(round(acc * 10))
    rng = np.random.default_rng(hash((method, dataset, fold)) % (2**32))
    mask = np.zeros(10, dtype=bool)
    mask[rng.permutation(10)[:n_correct]] = True
    y_pred = np.where(mask, y_true, 1 - y_true)
    y_prob = np.where(y_pred == 1, 0.9, 0.1).astype(np.float32)
    np.savez(
        os.path.join(pred_dir, f"{method}_{dataset}_fold{fold}.npz"),
        y_true=y_true, y_pred=y_pred, y_prob=y_prob,
    )


# Per-fold accuracies that vary fold-to-fold (rather than a constant value on
# every fold) so the paired kdm-vs-einet difference has genuine variance and
# exercises the real Wilcoxon/t-test path in stats.paired_tests, rather than
# its degenerate constant-difference guard (see
# test_significance_cells.py::_write_gap_dataset for the same pattern). Mean
# accuracy across the 8 folds is still exactly 0.90 / 0.70 (a 0.20 gap).
_KDM_ACCS = [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 1.0]
_EINET_ACCS = [0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.8, 0.6]


def _make_predictions(pred_dir, dataset, n_folds=8):
    assert n_folds == 8
    for k in range(n_folds):
        _write_npz(pred_dir, "kdm", dataset, k, _KDM_ACCS[k])   # DPN strong
        _write_npz(pred_dir, "einet", dataset, k, _EINET_ACCS[k])  # clear gap
        _write_npz(pred_dir, "kdm_twin", dataset, k, _KDM_ACCS[k])  # tie with DPN pattern


def test_discover_baselines_excludes_dpn(tmp_path):
    pred_dir = str(tmp_path / "predictions")
    _make_predictions(pred_dir, "heart_disease")
    baselines = rst.discover_baselines(pred_dir, "heart_disease", "kdm")
    assert "kdm" not in baselines
    assert set(baselines) == {"einet", "kdm_twin"}
    assert baselines == sorted(baselines)


def test_build_all_cells_covers_three_tables(tmp_path):
    pred_dir = str(tmp_path / "predictions")
    _make_predictions(pred_dir, "heart_disease")
    cells = rst.build_all_cells(pred_dir, ["heart_disease"], "kdm")
    tables = {c["table"] for c in cells}
    assert tables == {"discriminative", "probabilistic", "nll"}
    # einet has a clear accuracy gap -> discriminative cell significant.
    einet_disc = [c for c in cells
                  if c["baseline"] == "einet" and c["table"] == "discriminative"][0]
    assert einet_disc["significant"] is True


def test_default_dpn_method_matches_run_repeated_cv_producer(tmp_path, monkeypatch):
    """Guards the --dpn-method default against the producer's file prefix.

    examples/run_repeated_cv.py labels the DPN method 'DPN' and passes it to
    experiment_utils.protocol.run_protocol, which persists per-fold
    predictions as `DPN_<dataset>_fold<k>.npz` (protocol.py:134). This test
    writes synthetic per-fold npz using that SAME producer prefix (plus a
    baseline prefix, `EiNet_<dataset>_fold<k>.npz`), then invokes
    run_significance_tests.main() itself via argv with NO --dpn-method
    override, so the real argparse default is what gets exercised end to
    end. Before the fix, main()'s default was "kdm", discover_baselines
    would glob `kdm_<dataset>_fold*.npz` (matching nothing), and
    paired_score_vectors would raise FileNotFoundError; this test fails
    the same way if that regresses.
    """
    pred_dir = tmp_path / "predictions"
    dataset = "heart_disease"
    accs_dpn = [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 1.0]
    accs_baseline = [0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.8, 0.6]
    for k in range(8):
        _write_npz(str(pred_dir), "DPN", dataset, k, accs_dpn[k])
        _write_npz(str(pred_dir), "EiNet", dataset, k, accs_baseline[k])

    out_csv = tmp_path / "significance_results.csv"
    tex_dir = tmp_path / "paper"
    argv = [
        "run_significance_tests.py",
        "--predictions-dir", str(pred_dir),
        "--datasets", dataset,
        "--out-csv", str(out_csv),
        "--tex-dir", str(tex_dir),
        # Note: no --dpn-method override -- this is the whole point of the
        # test, it must work with the argparse default as-is.
    ]
    monkeypatch.setattr(sys, "argv", argv)

    rst.main()  # must not raise FileNotFoundError

    assert out_csv.exists()
    df = pd.read_csv(out_csv)
    assert set(df["baseline"]) == {"EiNet"}, (
        "expected the DPN-vs-EiNet cells to be discovered using the default "
        "--dpn-method; got baselines "
        f"{set(df['baseline'])} instead (default dpn_method may not match "
        "the 'DPN_<dataset>_fold<k>.npz' prefix run_repeated_cv.py produces)"
    )
    disc = df[(df["baseline"] == "EiNet") & (df["table"] == "discriminative")]
    assert len(disc) == 1
    assert bool(disc.iloc[0]["significant"]) is True


def test_write_outputs_creates_csv_and_tex(tmp_path):
    pred_dir = str(tmp_path / "predictions")
    _make_predictions(pred_dir, "heart_disease")
    cells = rst.build_all_cells(pred_dir, ["heart_disease"], "kdm")
    out_csv = str(tmp_path / "significance_results.csv")
    tex_dir = str(tmp_path / "paper")
    rst.write_outputs(cells, out_csv, tex_dir)

    df = pd.read_csv(out_csv)
    assert set(["dataset", "baseline", "table", "diff_mean",
                "ci_low", "ci_high", "wilcoxon_p", "ttest_p",
                "significant"]).issubset(df.columns)
    assert os.path.exists(os.path.join(tex_dir, "significance_table.tex"))
    with open(os.path.join(tex_dir, "significance_table.tex")) as f:
        tex = f.read()
    assert "\\begin{table}" in tex
    assert "$\\Delta$ AUC" in tex
