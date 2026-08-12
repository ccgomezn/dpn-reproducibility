# Deep Particle Networks (DPN) — Reproducibility Package

This repository is a **standalone, self-contained** bundle for reproducing the experiments in
the JMLR paper on **Deep Particle Networks (DPN)**. DPN is a probabilistic deep-learning model
built on *kernel density matrices*; it is referred to as **KDM** throughout the source code
(the `kdm/` package). A DPN is a graph of kernel-density-matrix nodes (continuous RBF branches,
discrete branches, and target nodes) trained end to end, which yields a calibrated joint
distribution over features and labels and supports both forward prediction and reverse inference.

The bundle contains the model implementation, the experiment harness, the raw datasets, **all
result CSVs, every per-fold prediction**, and the generated LaTeX tables — enough to regenerate
every number and table in the paper, and (given the compute budget) to re-run the experiments
from scratch.


---

## ⚠ Version 2.0.0 — the genuine tensor-product model

**The model reported in the paper combines the two branches by the genuine
tensor product of the branch distributions**: the target layer marginalizes
over the D = d'_c x d'_d joint atoms (weights a_i * b_j, one-hot outer-product
locations), implemented as `merge_mode='tensor'` in
`kdm/models/kdm_graph_model.py` (`tensor_product_dm` in `kdm/utils.py`).
Every number in the paper comes from this model; **all v2 results live in
`results_tensor/`**. The v1 `results/` directory is kept for the baseline
per-fold predictions (unchanged by the merge; the paired significance tests
pair DPN-tensor folds against them) and as the legacy cartesian record.

To re-run ANY experiment under the paper's model, set the environment switch
first:

```bash
export DPN_MERGE_MODE=tensor
```

All commands run **from the package root** with the root on the import path
(datasets and `experiment_utils/` resolve from there), e.g.:

```bash
PYTHONPATH=. python scripts/run_repeated_cv.py --methods DPN
```

(v2 fix: in v1.0.0 the scripts could not find `experiment_utils` when invoked
as `python scripts/<driver>.py`; the `PYTHONPATH=.` prefix above is the
supported invocation.)

(Without it, drivers fall back to the legacy single-point 'cartesian' merge.)

### Paper table -> script -> result file

| Paper section / table | Script (`scripts/`) | Result file (`results_tensor/`) |
|---|---|---|
| Primary accuracy + NLL (6 datasets) | `run_repeated_cv.py --methods DPN` | `repeated_cv_results.csv`, `repeated_cv_per_fold.csv` |
| Adult Income (3x5 reduced) | `run_repeated_cv.py --methods DPN --datasets adult_income --n-repeats 3` | `adult_repeated_cv_results.csv` |
| Paired significance tallies | `run_significance_tests.py` over combined predictions (see below) | `significance_results.csv` |
| Powered ablation | `run_powered_ablation.py` | `powered_ablation_results.csv` |
| Structure comparison (flat vs learned, 7 datasets) | `run_structured_cv.py --datasets <all 7>` | `structured_cv_results.csv` |
| Multi-class (Dermatology) | `run_multiclass.py` | `multiclass_results.csv` |
| Regression (Auto MPG) | `run_regression.py` | `regression_results.csv` |
| Reverse inference (incl. discrete-feature query) | `run_reverse_inference.py` | `reverse_inference_results.csv` |
| Sparsity of the tensor measure (ESS / k95 / k*) | `run_joint_sparsity_tensor.py` | `joint_sparsity_stats.csv`, `joint_sparsity_sweep.csv` |
| Tensor-vs-cartesian sanity A/B | `ab_tensor_vs_cartesian.py` | (console) |

`results_tensor/TENSOR_RESULTS_SUMMARY.md` is a human-readable summary of all
of the above. Per-fold DPN predictions are in `results_tensor/predictions/`
(primary + Adult + structured) and `results_tensor/predictions_ablation/`.

**Recomputing the paired significance tests** pairs the DPN-tensor folds with
the (unchanged) baseline folds:

```bash
mkdir -p /tmp/sig/predictions
cp results/predictions/{EiNet,MSPN,CC,KDM_Flat,BN_Disc,PFC,RandomForest,XGBoost,LightGBM,GradientBoosting,MLP}_*fold*.npz /tmp/sig/predictions/
cp results_tensor/predictions/DPN_*fold*.npz /tmp/sig/predictions/
PYTHONPATH=. python scripts/run_significance_tests.py --predictions-dir /tmp/sig/predictions \
    --datasets heart_disease german_credit pima_diabetes australian_credit crx auto_mpg
```

## Directory layout

```
dpn-reproducibility/
├── README.md                  # this file
├── REPRODUCIBILITY.md         # tuning grid, seeds, KMeans/PCA init, preprocessing (generated from configs.py)
├── CITATION.cff               # citation metadata (has TODO placeholders — fill in before release)
├── LICENSE                    # GNU LGPL 2.1
├── requirements.txt           # original kdm package deps (TensorFlow/tf-keras stack)
├── requirements-repro.txt     # deps to actually RUN this bundle (Keras 3 + PyTorch backend)
├── pyproject.toml             # package metadata
├── setup_check.py             # quick environment verifier (prints versions + "environment OK")
├── manifest.json              # machine-readable manifest of the bundled artifacts
├── MANIFEST.txt               # human-readable manifest
│
├── kdm/                       # the DPN/KDM model package (layers, models, utils)
├── experiment_utils/          # experiment harness (data loaders, CV protocol, metrics, stats, tables)
├── scripts/                   # all experiment drivers (run_*.py) + latency/paper-output/packaging tools
├── tests/                     # pytest suite (35 test modules — reproducibility/quality evidence)
│
├── results/                   # all 23 result CSVs + human-readable report .md files
│   └── predictions/           # 5,271 per-fold prediction files (npz + csv) — regenerate tables WITHOUT retraining
├── paper_tables/              # 32 generated LaTeX tables (results_*.tex, significance_*.tex, ablation, latency, ...)
├── docs/                      # PINEAU_CHECKLIST, complexity/sparsity study, final JMLR experiments report
│
└── *.data / *.dat / *.csv     # raw datasets at the root (loaders read these by bare filename from the run dir)
```

The raw dataset files live at the repository root because `experiment_utils/data_loaders.py`
reads them by bare filename from the current working directory (falling back to a UCI download
only if the file is absent). Shipping them here makes the bundle **run offline**. Datasets
included: `processed.cleveland.data` (heart disease), `german.data`, `pima-indians-diabetes.csv`,
`adult.data`, `australian.dat`, `crx.data`, `auto-mpg.data`, `winequality-red.csv`,
`winequality-white.csv`, `dermatology.data`.

---

## Setup

Use **Python 3.10+** (the shipped results were produced and verified on Python 3.12).

```bash
# from the dpn-reproducibility/ directory
python -m venv .venv && source .venv/bin/activate

# install the runtime deps for this bundle (Keras 3 + PyTorch backend)
pip install -r requirements-repro.txt

# verify the environment (imports keras w/ torch backend, numpy, sklearn, pandas, scipy;
# confirms the local kdm/ + experiment_utils/ resolve)
python setup_check.py            # prints versions and "environment OK"
```

**Backend note.** Every experiment driver sets `os.environ["KERAS_BACKEND"] = "torch"` itself,
so you do **not** need to export it — but you do need a working `torch` install (see
`requirements-repro.txt`). The `requirements.txt` file is the *original* `kdm` package's declared
dependency set (TensorFlow / tf-keras); it is kept for provenance but is **not** what runs these
drivers.

**Optional baselines.** The discriminative baselines `XGBoost`/`LightGBM`
(`scripts/run_baselines.py`) and the probabilistic-circuit baselines MSPN/BN/EiNet/CC/PFC
(`experiment_utils/probabilistic_wrappers.py`) are **lazily imported and skipped with a warning**
if their libraries are absent. The DPN core and the scikit-learn baselines need nothing beyond
`requirements-repro.txt`. See the commented lines in `requirements-repro.txt` to enable the
optional baselines.

---

## Reproducing the results

**Run every command from the `dpn-reproducibility/` root** — the drivers read the datasets and
write outputs using paths relative to the current working directory (`results/`, `paper_tables/`).
Invoke drivers as `python scripts/<name>.py`; the scripts add the repo root to `sys.path`
themselves, so `kdm` and `experiment_utils` resolve.

| Paper experiment | Command(s) |
| --- | --- |
| **E1/E2 — Repeated-CV tables + significance** | `python scripts/run_repeated_cv.py` then `python scripts/run_significance_tests.py` |
| **E3 — Reverse inference** | `python scripts/run_reverse_inference.py` |
| **E3b — Joint training** | `python scripts/run_joint_training.py` |
| **E4 — Powered ablation** | `python scripts/run_powered_ablation.py` |
| **E5 — Multi-class** | `python scripts/run_multiclass.py` (default dataset: `dermatology`) |
| **E5 — Regression** | `python scripts/run_regression.py` |
| **Sparsity / complexity study** | `python scripts/run_joint_sparsity.py` and `python scripts/run_sparse_timing.py` |
| **Inference latency** | `python scripts/measure_latency.py` |
| **Generate LaTeX tables** | `python scripts/generate_paper_outputs.py --output-dir paper_tables` |

Additional drivers in `scripts/` (`run_baselines.py`, `run_probabilistic_baselines.py`,
`run_ablations.py`, `run_depth_ablation.py`, `run_sigma_sweep.py`, `run_calibration.py`,
`run_leakage_audit.py`, `run_cc_ardc.py`, `run_cc_minclustersize_sweep.py`,
`run_kdm_experiments.py`) reproduce supporting sweeps, baselines, and audits. Each writes to
`results/` by default and accepts `--help` for its options.

### Regenerating tables WITHOUT retraining

The 5,271 per-fold prediction files in `results/predictions/` are the frozen model outputs behind
every reported metric. You can regenerate the significance tables and paper LaTeX directly from
them, with **no retraining**:

```bash
# significance tests read results/predictions/ by default
python scripts/run_significance_tests.py --tex-dir paper_tables

# LaTeX tables are built from results/*.csv
python scripts/generate_paper_outputs.py --output-dir paper_tables
```

### Seeds, tuning grid, and initialization

See **`REPRODUCIBILITY.md`** for the exact fixed seed set (42–46), the per-dataset tuning grid
(`experiment_utils/configs.py::DATASET_CONFIGS`), the leak-free preprocessing protocol, and the
KMeans/PCA component-initialization configuration. See **`docs/PINEAU_CHECKLIST.md`** for the
JMLR/Pineau reproducibility-checklist responses, and **`docs/FINAL_JMLR_EXPERIMENTS_REPORT.md`**
for the full experiments write-up.

### Tests

```bash
python -m pytest tests -q            # fast suite
python -m pytest tests -q -m slow    # include end-to-end tests that train a real model
```

(`tests/pytest.ini` defines the `slow` marker; slow tests are deselected by default.)

---

## Hardware / runtime

The reported results were produced on **CPU, single-threaded** (deterministic, machine-robust).
No GPU is required. Individual quick experiments (reverse inference, sparsity, multi-class,
regression) run in minutes, but a **full repeated-CV sweep (`run_repeated_cv.py`,
`run_powered_ablation.py`) is multi-hour** — the **Adult** dataset dominates the wall-clock time.
Because the per-fold predictions ship with the bundle, reviewers who only need the tables can
skip retraining entirely (see "Regenerating tables WITHOUT retraining" above).

---

## Citation

If you use this package, please cite it via **`CITATION.cff`**. That file is valid Citation File
Format 1.2.0 but contains clearly-marked `TODO` placeholders (author list and Zenodo DOI) that the
authors must fill in before release.

---

## Publishing this bundle (note for the authors)

This folder is assembled on disk only — it has **not** been git-initialized, committed, or
uploaded. Two publishing options:

1. **GitHub repository.** Push this folder as a repo. The included `.gitignore` keeps caches out
   while intentionally **tracking** `results/` and `results/predictions/` (they are deliverables).
   Caveat: `results/predictions/` is **~69 MB** across 5,271 files; for a plain Git repo consider
   [Git LFS](https://git-lfs.com/) for the `.npz`/`.csv` predictions, or host `predictions/`
   separately (see below).

2. **GitHub + Zenodo (for a DOI).** Zenodo mints a citable DOI from a GitHub release (or a direct
   zip upload). The full bundle (**~75 MB total**) is well within Zenodo's per-file/record limits,
   so the 69 MB `predictions/` folder is fine as part of the Zenodo archive. After minting the DOI,
   fill it into `CITATION.cff` (and optionally into a repo release note).

Whichever route you choose: fill in the `TODO`s in `CITATION.cff` first.
