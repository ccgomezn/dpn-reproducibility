"""E1: paired significance tests over persisted per-fold predictions.

Pure analysis (no retraining). For every dataset and every baseline present in
the predictions directory, computes DPN-vs-baseline paired Wilcoxon + paired t
+ 95% CI on the difference (via experiment_utils.significance) for the
three tables named in the design spec (discriminative=accuracy,
probabilistic=AUC, nll=NLL), writes a flat results CSV, and emits a companion
LaTeX significance table (paper/significance_table.tex).

Run after the repeated-CV protocol has persisted predictions:
    KERAS_BACKEND=torch python run_significance_tests.py
"""
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")
# Mirror the other drivers so experiment_utils.* resolves regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)

import argparse
import glob

import pandas as pd

from experiment_utils.latex_tables import generate_significance_table
from experiment_utils.significance import METRIC_FAMILIES, run_significance_table

# Default datasets covered by the E1 tables (spec section 5, E1 / section 4).
DEFAULT_DATASETS = [
    "heart_disease",
    "german_credit",
    "pima_diabetes",
    "adult_income",
    "australian_credit",
    "crx",
    "auto_mpg",
]

# Display names for LaTeX captions/labels.
DATASET_DISPLAY = {
    "heart_disease": "Heart Disease",
    "german_credit": "German Credit",
    "pima_diabetes": "PIMA Diabetes",
    "adult_income": "Adult Income",
    "australian_credit": "Australian Credit",
    "crx": "CRX",
}


def discover_baselines(predictions_dir, dataset, dpn_method):
    """Every method with persisted folds for `dataset`, minus the DPN method."""
    methods = set()
    for filepath in glob.glob(
        os.path.join(predictions_dir, f"*_{dataset}_fold*.npz")
    ):
        stem = os.path.basename(filepath)[: -len(".npz")]
        method = stem.split(f"_{dataset}_fold")[0]
        methods.add(method)
    methods.discard(dpn_method)
    return sorted(methods)


def build_all_cells(predictions_dir, datasets, dpn_method, alpha=0.05):
    """Flat list of significance cell dicts across datasets/baselines/tables."""
    cells = []
    for dataset in datasets:
        baselines = discover_baselines(predictions_dir, dataset, dpn_method)
        if not baselines:
            print(f"  WARNING: no baselines found for {dataset}; skipping")
            continue
        for table in METRIC_FAMILIES:
            cells.extend(
                run_significance_table(
                    predictions_dir, dataset, dpn_method, baselines,
                    table, alpha=alpha,
                )
            )
    return cells


def write_outputs(cells, out_csv, tex_dir):
    """Write the flat cells CSV and per-dataset + combined LaTeX tables."""
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    os.makedirs(tex_dir, exist_ok=True)

    pd.DataFrame(cells).to_csv(out_csv, index=False)

    # Group cells: dataset -> table -> [cells].
    by_dataset = {}
    for cell in cells:
        by_dataset.setdefault(cell["dataset"], {}).setdefault(
            cell["table"], []
        ).append(cell)

    combined = []
    for dataset in sorted(by_dataset):
        cells_by_table = by_dataset[dataset]
        display = DATASET_DISPLAY.get(dataset, dataset)
        tex = generate_significance_table(cells_by_table, display)
        with open(os.path.join(tex_dir, f"significance_{dataset}.tex"), "w") as f:
            f.write(tex)
        combined.append(tex)

    with open(os.path.join(tex_dir, "significance_table.tex"), "w") as f:
        f.write("\n\n".join(combined))


def main():
    parser = argparse.ArgumentParser(
        description="E1 paired significance tests over persisted predictions"
    )
    parser.add_argument("--predictions-dir", default="results/predictions",
                        help="Directory with <method>_<dataset>_fold<k>.npz files")
    parser.add_argument("--dpn-method", default="DPN",
                        help="Prediction prefix for DPN/KDM (must match the "
                             "method_name run_repeated_cv/run_protocol used "
                             "when persisting <method>_<dataset>_fold<k>.npz)")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--out-csv", default="results/significance_results.csv")
    parser.add_argument("--tex-dir", default="paper")
    args = parser.parse_args()

    cells = build_all_cells(
        args.predictions_dir, args.datasets, args.dpn_method, alpha=args.alpha
    )
    if not cells:
        print("No significance cells produced (no predictions found).")
        return
    write_outputs(cells, args.out_csv, args.tex_dir)

    n_sig = sum(1 for c in cells if c["significant"])
    print(f"Computed {len(cells)} cells ({n_sig} significant at "
          f"alpha={args.alpha}).")
    print(f"CSV -> {args.out_csv}")
    print(f"LaTeX -> {os.path.join(args.tex_dir, 'significance_table.tex')}")


if __name__ == "__main__":
    main()
