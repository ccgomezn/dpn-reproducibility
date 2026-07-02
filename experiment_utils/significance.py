"""E1 paired significance analysis over persisted per-fold predictions.

Pure analysis: consumes the .npz files written by the repeated-CV protocol
(examples/results/predictions/<method>_<dataset>_fold<k>.npz, each with keys
y_true / y_pred / y_prob) and the foundation stats module
(experiment_utils.stats.paired_tests). No retraining.
"""
import glob
import os

import numpy as np

from experiment_utils.metrics import compute_all_metrics
from experiment_utils.stats import paired_tests

# The three tables E1 covers (spec section 5, E1: tab:discriminative,
# tab:probabilistic, tab:nll) mapped to the metric each one is tested on.
METRIC_FAMILIES = {
    "discriminative": "accuracy",
    "probabilistic": "auc",
    "nll": "nll",
}


def _fold_files(predictions_dir, dataset, method):
    """Return {fold_id: filepath} for one (method, dataset)."""
    pattern = os.path.join(predictions_dir, f"{method}_{dataset}_fold*.npz")
    out = {}
    for filepath in glob.glob(pattern):
        stem = os.path.basename(filepath)[: -len(".npz")]
        fold_token = stem.split(f"_{dataset}_fold")[-1]
        out[int(fold_token)] = filepath
    return out


def load_fold_scores(predictions_dir, dataset, method, metric):
    """Compute a per-fold scalar score for one (method, dataset, metric).

    Args:
        predictions_dir: Directory with <method>_<dataset>_fold<k>.npz files.
        dataset: Dataset key (e.g. 'heart_disease').
        method: Method key (e.g. 'kdm', 'einet', 'mspn').
        metric: A key of compute_all_metrics (e.g. 'accuracy', 'auc', 'nll').

    Returns:
        Dict {fold_id: score}. Empty if no files match.
    """
    scores = {}
    for fold, filepath in _fold_files(predictions_dir, dataset, method).items():
        data = np.load(filepath)
        y_true = data["y_true"]
        y_prob = data["y_prob"]
        y_pred = data["y_pred"] if "y_pred" in data.files else (y_prob > 0.5).astype(int)
        scores[fold] = float(compute_all_metrics(y_true, y_pred, y_prob)[metric])
    return scores


def paired_score_vectors(predictions_dir, dataset, method_a, method_b, metric):
    """Aligned per-fold score vectors for two methods on shared folds.

    Args:
        predictions_dir: Directory with the .npz prediction files.
        dataset: Dataset key.
        method_a: First method (DPN/kdm in E1).
        method_b: Second method (a baseline).
        metric: Metric key of compute_all_metrics.

    Returns:
        (scores_a, scores_b, fold_ids): 1-D float arrays aligned on the
        sorted intersection of fold ids present for both methods, plus the
        list of those fold ids.

    Raises:
        FileNotFoundError: if either method has no fold files, or the two
        methods share no common fold.
    """
    a_scores = load_fold_scores(predictions_dir, dataset, method_a, metric)
    b_scores = load_fold_scores(predictions_dir, dataset, method_b, metric)
    if not a_scores:
        raise FileNotFoundError(
            f"No prediction files for method={method_a!r} dataset={dataset!r} "
            f"in {predictions_dir}"
        )
    if not b_scores:
        raise FileNotFoundError(
            f"No prediction files for method={method_b!r} dataset={dataset!r} "
            f"in {predictions_dir}"
        )
    shared = sorted(set(a_scores) & set(b_scores))
    if not shared:
        raise FileNotFoundError(
            f"No shared folds between {method_a!r} and {method_b!r} "
            f"on {dataset!r}"
        )
    a = np.array([a_scores[f] for f in shared], dtype=float)
    b = np.array([b_scores[f] for f in shared], dtype=float)
    return a, b, shared


def run_significance_cell(predictions_dir, dataset, dpn_method, baseline,
                          metric, alpha=0.05):
    """Paired significance for one (dataset, baseline, metric) cell.

    DPN (`dpn_method`) is compared against `baseline` on the shared folds via
    experiment_utils.stats.paired_tests (paired Wilcoxon + paired t + 95% CI
    on the difference). A cell is significant when either paired test rejects
    at `alpha`: min(wilcoxon_p, ttest_p) < alpha.

    Returns:
        Dict with keys: dataset, baseline, metric, table, n, dpn_mean,
        baseline_mean, diff_mean, ci_low, ci_high, wilcoxon_p, ttest_p,
        significant.
    """
    table = next(t for t, m in METRIC_FAMILIES.items() if m == metric)
    a, b, _folds = paired_score_vectors(
        predictions_dir, dataset, dpn_method, baseline, metric
    )
    stats = paired_tests(a, b)
    wilcoxon_p = float(stats["wilcoxon_p"])
    ttest_p = float(stats["ttest_p"])
    return {
        "dataset": dataset,
        "baseline": baseline,
        "metric": metric,
        "table": table,
        "n": int(stats["n"]),
        "dpn_mean": float(np.mean(a)),
        "baseline_mean": float(np.mean(b)),
        "diff_mean": float(stats["mean_diff"]),
        "ci_low": float(stats["ci_low"]),
        "ci_high": float(stats["ci_high"]),
        "wilcoxon_p": wilcoxon_p,
        "ttest_p": ttest_p,
        "significant": bool(min(wilcoxon_p, ttest_p) < alpha),
    }


def run_significance_table(predictions_dir, dataset, dpn_method, baselines,
                           table, alpha=0.05):
    """Run one significance table (a metric family) for one dataset.

    Args:
        table: A key of METRIC_FAMILIES ('discriminative'|'probabilistic'|'nll').

    Returns:
        List of cell dicts (see run_significance_cell), one per baseline.
    """
    metric = METRIC_FAMILIES[table]
    return [
        run_significance_cell(
            predictions_dir, dataset, dpn_method, baseline, metric, alpha=alpha
        )
        for baseline in baselines
    ]
