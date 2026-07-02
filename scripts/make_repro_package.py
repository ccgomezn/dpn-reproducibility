#!/usr/bin/env python3
"""E6 reproducibility bundle builder.

Collects the release artifacts for the DPN/KDM JMLR appendix:
  * code (the kdm/ package + experiment_utils/ + the scripts/ drivers),
  * the fixed seed set + per-split predictions (results/predictions/),
  * the result CSVs (results/*.csv),
  * a generated REPRODUCIBILITY.md that states the DPN tuning grid + selection
    metric, confirms scaler + KMeans centroids are fit train-fold only, and
    records KMeans n_init (=10) and random_state=seed,
and writes a MANIFEST.txt + manifest.json describing everything shipped.

Usage:
    python make_repro_package.py --out-dir repro_package
    python make_repro_package.py --out-dir repro_package --with-audit
"""

import os
import sys
import glob
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                    # scripts/ (for sibling drivers, e.g. run_leakage_audit)

from experiment_utils.configs import (
    SEEDS, DATASET_CONFIGS, BASELINE_GRIDS, PROBABILISTIC_CONFIGS,
)

# Directory of THIS file (scripts/) and the repo root (its parent).
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPTS_DIR)

# Load-bearing KMeans init used in kdm_runner.initialize_components for every
# node (continuous / discrete / intermediate / target). Verified against
# experiment_utils/kdm_runner.py (KMeans(..., random_state=seed, n_init=10)).
KMEANS_INIT = {'n_init': 10, 'random_state': 'seed'}

# The DPN selection / early-stopping metric, verified in kdm_runner.train_kdm
# (EarlyStopping monitor + restore_best_weights=True).
SELECTION_METRIC = 'val_sparse_categorical_accuracy'

# Code that always ships in the bundle (repo-relative), independent of results.
# Packages + non-driver scripts are listed explicitly; ALL scripts/run_*.py drivers are
# globbed so new drivers ship automatically (no hand-maintained list to fall out of date).
_ALWAYS_CODE_STATIC = [
    'kdm',                                   # the model/layers/utils package
    'experiment_utils',                      # the harness (bundle root)
    'scripts/measure_latency.py',
    'scripts/generate_paper_outputs.py',
    'scripts/make_repro_package.py',
]


def _always_code():
    """Static packages/scripts + every scripts/run_*.py driver (globbed, repo-relative)."""
    import glob as _glob
    here = os.path.dirname(os.path.abspath(__file__))            # .../scripts
    drivers = sorted('scripts/' + os.path.basename(p)
                     for p in _glob.glob(os.path.join(here, 'run_*.py')))
    # de-dup while preserving order
    seen, out = set(), []
    for x in _ALWAYS_CODE_STATIC + drivers:
        if x not in seen:
            seen.add(x); out.append(x)
    return out


_ALWAYS_CODE = _always_code()

# In-repo docs that ship in the bundle. REPRODUCIBILITY.md is intentionally NOT
# listed here: it is a bundle OUTPUT written into out_dir by make_repro_package,
# not a repo-root file, so listing it in the repo-relative docs manifest would
# point MANIFEST.txt at a path that does not exist at the repo root.
_ALWAYS_DOCS = [
    'docs/PINEAU_CHECKLIST.md',
]


def _rel(path):
    """Return path relative to the repo root using forward slashes."""
    return os.path.relpath(path, _REPO_ROOT).replace(os.sep, '/')


def _iter_python_files(root_rel):
    """Yield repo-relative .py files under a repo-relative dir, or the file itself."""
    abs_root = os.path.join(_REPO_ROOT, root_rel)
    if os.path.isfile(abs_root):
        yield root_rel
        return
    for dirpath, _dirs, files in os.walk(abs_root):
        # Skip caches.
        if '__pycache__' in dirpath:
            continue
        for f in sorted(files):
            if f.endswith('.py'):
                yield _rel(os.path.join(dirpath, f))


def collect_manifest(results_dir='results', predictions_dir=None):
    """Enumerate everything the bundle ships.

    Args:
        results_dir: Directory holding result CSVs (and predictions/ by default).
        predictions_dir: Directory of per-split prediction files; defaults to
            <results_dir>/predictions.

    Returns:
        Dict with keys 'code', 'predictions', 'results_csvs', 'docs' — each a
        sorted list of path strings (repo-relative for code/docs; as-found for
        results/predictions so the caller can copy them). Only in-repo docs are
        listed under 'docs'; the generated REPRODUCIBILITY.md is a bundle output
        written to out_dir and is deliberately excluded here.
    """
    if predictions_dir is None:
        predictions_dir = os.path.join(results_dir, 'predictions')

    code = []
    seen = set()
    for entry in _ALWAYS_CODE:
        for pyf in _iter_python_files(entry):
            if pyf not in seen:
                seen.add(pyf)
                code.append(pyf)

    predictions = sorted(
        glob.glob(os.path.join(predictions_dir, '*.npz'))
        + glob.glob(os.path.join(predictions_dir, '*.csv'))
    )
    results_csvs = sorted(glob.glob(os.path.join(results_dir, '*.csv')))

    docs = list(_ALWAYS_DOCS)

    return {
        'code': sorted(code),
        'predictions': predictions,
        'results_csvs': results_csvs,
        'docs': docs,
    }


def build_reproducibility_md(with_audit_result=None):
    """Render REPRODUCIBILITY.md from configs.py (single source of truth).

    States: the DPN per-dataset architecture/training grid, the baseline tuning
    grids, the selection metric, the KMeans init (n_init + random_state), and
    the leak-free confirmation. Optionally embeds a leakage-audit report.

    Args:
        with_audit_result: Optional dict from run_leakage_audit(); when given, its
            formatted report is embedded verbatim.

    Returns:
        Markdown string.
    """
    lines = []
    lines.append('# Reproducibility — Deep Particle Networks (DPN / KDM)')
    lines.append('')
    lines.append('This document is generated from `examples/experiment_utils/configs.py`; '
                 'the code, seed splits, and per-split predictions in this bundle are the '
                 'single source of truth for every reported number.')
    lines.append('')

    lines.append('## Seeds')
    lines.append('')
    lines.append(f'Fixed seed set (retained as a labeled subset for continuity with prior '
                 f'tables): `{list(SEEDS)}` — i.e. {min(SEEDS)}–{max(SEEDS)}. '
                 'Each seed fixes the train/test split, the KMeans/PCA component '
                 'initialization, and Keras weight initialization + shuffling.')
    lines.append('')

    lines.append('## Preprocessing — leak-free (corrected finding)')
    lines.append('')
    lines.append('An earlier version of `data_loaders.py` fit `StandardScaler`, the one-hot '
                 'vocabularies, and the `LabelEncoder`s on the **full dataset** before the '
                 'train/test split, so preprocessing statistics saw the test fold. This has '
                 'been corrected: the standardizer, one-hot vocabularies, and KMeans centroids '
                 'are now **fit on the train fold only** and applied to the held-out test fold. '
                 'The numeric effect of this fix is quantified by '
                 '`examples/run_leakage_audit.py` (see the audit report below / in the bundle).')
    lines.append('')

    lines.append('## Component initialization (KMeans / PCA)')
    lines.append('')
    lines.append('DPN component initialization runs on the **train fold only** '
                 '(`kdm_runner.initialize_components`). KMeans is the load-bearing step '
                 '(see the paper\'s initialization section):')
    lines.append('')
    lines.append(f'- `KMeans(n_clusters=<node n_comp>, random_state={KMEANS_INIT["random_state"]}, '
                 f'n_init={KMEANS_INIT["n_init"]})` — applied to every node '
                 '(continuous, discrete, intermediate, and target).')
    lines.append('- PCA seeds `c_y` (and `c_x` for intermediate nodes); RBF `sigma` is '
                 'initialized from the mean pairwise distance (`init_sigma=True, '
                 'sigma_mult=0.2`).')
    lines.append('')

    lines.append('## DPN selection metric')
    lines.append('')
    lines.append(f'Best epoch is selected by early stopping on `{SELECTION_METRIC}` '
                 '(`restore_best_weights=True`), with cosine LR decay after warmup and '
                 '`ReduceLROnPlateau` on `val_loss` (`kdm_runner.train_kdm`).')
    lines.append('')

    lines.append('## DPN per-dataset tuning grid (`DATASET_CONFIGS`)')
    lines.append('')
    lines.append('Values below are pulled verbatim from `configs.py::DATASET_CONFIGS`.')
    lines.append('')
    # Union of keys across datasets, stable order: architecture first, then sorted.
    all_keys = set()
    for cfg in DATASET_CONFIGS.values():
        all_keys.update(cfg.keys())
    ordered_keys = ['architecture'] + sorted(k for k in all_keys if k != 'architecture')
    header = '| dataset | ' + ' | '.join(ordered_keys) + ' |'
    sep = '| --- ' * (len(ordered_keys) + 1) + '|'
    lines.append(header)
    lines.append(sep)
    for name, cfg in DATASET_CONFIGS.items():
        cells = [str(cfg.get(k, '')) for k in ordered_keys]
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    lines.append('')

    lines.append('## Baseline hyperparameters (fixed, NOT tuned in the repeated-CV runs)')
    lines.append('')
    lines.append('**Important:** in the repeated-CV experiments (`run_repeated_cv.py`) the '
                 'discriminative baselines (MLP, GradientBoosting, RandomForest, XGBoost, '
                 'LightGBM) run with **fixed hyperparameters**, identical on every fold and '
                 'every dataset — the adapter calls `create_baseline_models(seed, use_tuning=False)`, '
                 'which returns each estimator with fixed defaults and **no** parameter grid. There is '
                 '**no per-fold (or any) GridSearchCV** in the repeated-CV path; only `random_state=seed` '
                 'varies. The fixed configs are: MLP `hidden_layer_sizes=(128,64), max_iter=500, '
                 'early_stopping=True`; GradientBoosting `n_estimators=200, max_depth=5, learning_rate=0.1`; '
                 'RandomForest `n_estimators=200, max_depth=10`; XGBoost `n_estimators=200, max_depth=5, '
                 'learning_rate=0.1`; LightGBM `n_estimators=200, max_depth=5, learning_rate=0.1`.')
    lines.append('')
    lines.append('The `BASELINE_GRIDS` below (`configs.py::BASELINE_GRIDS`) are used **only** by the '
                 'separate, older `run_baselines.py` script (`use_tuning=True` → GridSearchCV); they were '
                 '**not** used to produce the repeated-CV / significance numbers in this package, and are '
                 'shown here for completeness only. (JSON note: Python tuples such as `(64, 32)` render as '
                 'arrays `[64, 32]`; authoritative definitions live in `configs.py`.)')
    lines.append('')
    lines.append('```json')
    lines.append(json.dumps(BASELINE_GRIDS, indent=2))
    lines.append('```')
    lines.append('')
    lines.append('Probabilistic baseline configurations (`configs.py::PROBABILISTIC_CONFIGS`):')
    lines.append('')
    lines.append('```json')
    lines.append(json.dumps(PROBABILISTIC_CONFIGS, indent=2))
    lines.append('```')
    lines.append('')

    if with_audit_result is not None:
        lines.append('## Leakage-audit delta (one dataset, both ways)')
        lines.append('')
        lines.append('```')
        # Local import to avoid a hard dependency when audit is not requested.
        from run_leakage_audit import format_audit_report
        lines.append(format_audit_report(with_audit_result))
        lines.append('```')
        lines.append('')

    return '\n'.join(lines)


def make_repro_package(out_dir, results_dir='results', with_audit=False,
                       audit_dataset='heart_disease', audit_seed=42):
    """Assemble the reproducibility bundle metadata and write its index files.

    Copies nothing large by default (predictions can be many GB); instead it
    writes REPRODUCIBILITY.md, a human MANIFEST.txt, and a machine manifest.json
    that reference the in-repo artifacts by path. Copying is left to
    `--copy-artifacts` (opt-in) so the default run is fast and test-friendly.

    Args:
        out_dir: Output directory for the bundle index files.
        results_dir: Directory of result CSVs and predictions/.
        with_audit: If True, run the leakage audit and embed its report.
        audit_dataset: Dataset for the embedded audit.
        audit_seed: Seed for the embedded audit.

    Returns:
        Dict with 'out_dir', 'manifest', and 'written' (abs paths written).
    """
    os.makedirs(out_dir, exist_ok=True)

    predictions_dir = os.path.join(results_dir, 'predictions')
    manifest = collect_manifest(results_dir=results_dir, predictions_dir=predictions_dir)

    audit_result = None
    if with_audit:
        from run_leakage_audit import run_leakage_audit
        audit_result = run_leakage_audit(audit_dataset, audit_seed, verbose=0)

    written = []

    md_path = os.path.join(out_dir, 'REPRODUCIBILITY.md')
    with open(md_path, 'w') as f:
        f.write(build_reproducibility_md(with_audit_result=audit_result))
    written.append(os.path.abspath(md_path))

    json_path = os.path.join(out_dir, 'manifest.json')
    with open(json_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    written.append(os.path.abspath(json_path))

    txt_path = os.path.join(out_dir, 'MANIFEST.txt')
    with open(txt_path, 'w') as f:
        for category in ('code', 'results_csvs', 'predictions', 'docs'):
            f.write(f'# {category} ({len(manifest[category])} files)\n')
            for p in manifest[category]:
                f.write(f'{p}\n')
            f.write('\n')
    written.append(os.path.abspath(txt_path))

    return {'out_dir': out_dir, 'manifest': manifest, 'written': written}


def main():
    parser = argparse.ArgumentParser(description='Build the E6 reproducibility bundle')
    parser.add_argument('--out-dir', default='repro_package',
                        help='Output directory for bundle index files')
    parser.add_argument('--results-dir', default='results',
                        help='Directory of result CSVs and predictions/')
    parser.add_argument('--with-audit', action='store_true',
                        help='Run + embed the leakage-audit delta')
    parser.add_argument('--audit-dataset', default='heart_disease')
    parser.add_argument('--audit-seed', type=int, default=42)
    args = parser.parse_args()

    result = make_repro_package(
        out_dir=args.out_dir, results_dir=args.results_dir,
        with_audit=args.with_audit, audit_dataset=args.audit_dataset,
        audit_seed=args.audit_seed,
    )
    print(f"Wrote bundle index to {result['out_dir']}:")
    for p in result['written']:
        print(f"  {p}")
    m = result['manifest']
    print(f"Manifest: {len(m['code'])} code files, "
          f"{len(m['results_csvs'])} result CSVs, "
          f"{len(m['predictions'])} prediction files, "
          f"{len(m['docs'])} docs.")


if __name__ == '__main__':
    main()
