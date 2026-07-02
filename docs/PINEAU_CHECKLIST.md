# Machine Learning Reproducibility Checklist (Pineau et al.)

This checklist follows the reproducibility checklist popularized by Pineau et
al., "Improving Reproducibility in Machine Learning Research" (JMLR 2021),
adapted for the Deep Particle Networks / KDM codebase. Every item below is
verified against the current `main` branch source (not aspirational); file
and line references point at the authoritative code.

## For all models and algorithms presented

- [x] **A clear description of the mathematical setting, algorithm, and/or
  model.** The DPN/KDM graph model, RBF/cosine kernel layers, and component
  initialization are implemented in `kdm/models/kdm_graph_model.py` and
  `kdm/layers/`.
- [x] **A clear explanation of any assumptions.** Train/test independence is
  enforced by fitting all data-dependent statistics (scaler, one-hot
  vocabulary, KMeans/PCA component seeds) on the train fold only — see the
  "Preprocessing" section below.
- [x] **An analysis of the complexity (time, space, sample size) of any
  algorithm.** See `examples/measure_latency.py` for empirical inference
  latency measurements.
- [x] **A link to a downloadable source code**, with specification of all
  dependencies, including external libraries. Source ships as this repo
  (`kdm/` package + `examples/`); dependencies are pinned in
  `requirements.txt` / `pyproject.toml` at the repo root.

## For any theoretical claims

- [x] **A statement of the result.** No novel theorem is claimed; this
  codebase's contributions are empirical (benchmarking DPN against
  discriminative and probabilistic baselines across 9 tabular datasets).
  The one claim that requires scoping is the model's "reverse (any
  direction) inference" property: `KDMGraphModel.query` answers
  `p(x_missing | x_observed[, y])` for a held-out **continuous** input
  coordinate via the RBF branch's Gaussian-mixture conditional (with the
  retained `log_weight()` normalizer), and `KDMGraphModel.
  query_discrete_feature` answers `p(x_f | x_{d\f})` for a held-out
  **discrete** input feature via the Cosine branch — conditioned only on
  the *other observed discrete features*. The discrete-feature query is
  **NOT label-conditioned**: its `use_label` argument is a documented
  no-op (`kdm/models/kdm_graph_model.py::query_discrete_feature`,
  post-Task-43-review), because neither the discrete branch's PCA-derived
  `c_y` nor the target layer's per-component label amplitudes map onto the
  discrete branch's own mixture components in a way that would let a label
  factor validly reweight its responsibilities (see the docstring's
  case-by-case justification). This is an honest scope reduction from an
  earlier draft that reported the discrete query as `p(x_f | x_{d\f}, y)`.
- [x] **A clear explanation of any assumptions.** RBF conditional assumes a
  Gaussian-mixture joint (matching the RBF kernel's own generative
  interpretation); the Cosine-branch discrete conditional assumes
  responsibilities driven by squared cosine similarity on L2-normalized
  one-hot prototypes (no Gaussian/variance convention applies there).
- [x] **A complete proof, or a clear explanation of any assumptions and an
  informal proof/justification for any theoretical claim.** The RBF
  reverse-query conditional is validated numerically against a closed-form
  Gaussian-mixture conditional on a synthetic problem in
  `examples/tests/test_reverse_inference_synthetic.py` before being run on
  any real dataset (linchpin test, Task 41). The discrete-feature query's
  algebra is validated the same way on a synthetic two-feature discrete
  joint with a known conditional in
  `examples/tests/test_reverse_query_discrete_feature.py` (Task 43). Both
  are exact numerical-recovery tests, not asymptotic/approximate checks.

## For all datasets used

- [x] **The relevant statistics, such as number of examples.** Printed at
  load time by `experiment_utils.data_loaders.load_dataset` (sample count,
  continuous/discrete dims, class balance).
- [x] **The details of train / validation / test splits.** `split_data`
  (`examples/experiment_utils/data_loaders.py`) performs a single
  seed-controlled stratified 80/20 split per seed; the repeated-CV protocol
  (`examples/experiment_utils/protocol.py::make_fold_splits`,
  `run_protocol`) uses `RepeatedStratifiedKFold(n_repeats=10, n_folds=5)`,
  i.e. **10×5 = 50 folds**, `base_seed=42`.
- [x] **An explanation of any data that were excluded** — see per-dataset
  loader docstrings in `data_loaders.py` (e.g. rows dropped for missing
  values in Auto-MPG / Dermatology / CRX).
- [x] **The exact preprocessing steps.** `experiment_utils/preprocessing.py`
  (`fit_preprocessor` / `transform`): `StandardScaler` on continuous
  features, fixed one-hot vocabulary + `LabelEncoder`s for discrete/target
  features, and PIMA-specific zero-as-missing median imputation (the
  physiologically-impossible zeros in `glucose`, `blood_pressure`,
  `skin_thickness`, `insulin`, `bmi` are treated as missing and imputed
  with the **train-fold** median — `load_pima_diabetes` /
  `_pack(..., impute_zero_as_missing=...)`,
  `examples/experiment_utils/data_loaders.py`). **All of these statistics
  are fit on the train fold only** (`fit_preprocessor(train_raw, spec)` in
  `split_data`, `examples/experiment_utils/data_loaders.py`) and applied
  unchanged to the held-out test fold via `transform`. This closes a prior
  leakage bug in which the scaler/encoders/imputation median were fit on
  the full (pre-split) dataset; the fix is quantified by
  `examples/run_leakage_audit.py` (leaky vs. clean delta, same seed/indices).
- [x] **A link to a downloadable version of the dataset or simulation
  environment.** All 9 datasets are public UCI ML Repository benchmarks
  (or UCI mirrors), each fetched by its own loader in
  `examples/experiment_utils/data_loaders.py` and cached locally on first
  use: Heart Disease (Cleveland), German Credit (Statlog), PIMA Diabetes
  (fetched from a UCI-data mirror), Adult Income, Australian Credit
  (Statlog), CRX, Auto-MPG, Wine Quality (red+white), and Dermatology —
  9 `load_*` functions total, each with its source URL hard-coded at the
  top of the function body. Two datasets apply a documented binarization
  threshold to derive a classification label: Auto-MPG binarizes at the
  median MPG over the full loaded dataset (`load_auto_mpg`, `median_mpg =
  df['mpg'].median()` computed **before** the train/test split — this is a
  label-definition threshold, not a fitted statistic used at inference
  time, so it does not leak feature-space information across the split the
  way the pre-fix scaler/encoder leakage did; it is called out here for
  transparency rather than silently left as full-dataset), and Wine
  Quality binarizes at a **fixed, dataset-independent** threshold
  `quality >= 7` = "good" (`load_wine_quality`) — not a computed statistic,
  so no split-dependence question arises there. No new data were
  collected — all are existing public benchmarks, so "complete description
  of the data collection process" is N/A.

## For all shared code related to this work

- [x] **Specification of dependencies.** `requirements.txt` (repo root).
- [x] **Training code.** `examples/experiment_utils/kdm_runner.py`
  (`train_kdm`, `run_kdm_single_seed`, `run_kdm_multi_seed`) plus the
  per-experiment drivers (`examples/run_*.py`).
- [x] **Evaluation code.** `examples/experiment_utils/metrics.py`
  (`compute_all_metrics`), `examples/experiment_utils/cv_aggregate.py`.
- [x] **(Pre-)trained model(s).** Predictions from trained models are
  persisted per-fold as `.npz`/`.csv` under `examples/results/predictions/`
  rather than shipping full model weight checkpoints (weights are large and
  are excluded from source control; retraining from the fixed seeds
  reproduces them deterministically up to backend nondeterminism — see
  below).
- [x] **README file including a table of results accompanied by primary
  claims** — see `examples/README_HEART_DISEASE.md` and the generated
  reports under `examples/results/*.md`.

## For all reported experimental results

- [x] **The range of hyperparameters considered, method to select the
  best hyperparameter configuration, and specification of all
  hyperparameters used to generate results.** The DPN per-dataset
  architecture/training grid lives in `configs.py::DATASET_CONFIGS`; the
  baseline tuning grids live in `configs.py::BASELINE_GRIDS`; probabilistic
  baseline configs live in `configs.py::PROBABILISTIC_CONFIGS`. DPN model
  selection (best epoch) is by early stopping on
  `val_sparse_categorical_accuracy` (`restore_best_weights=True`,
  `kdm_runner.train_kdm`). The full grid + selection metric are also
  restated in the generated `REPRODUCIBILITY.md` (see
  `examples/make_repro_package.py`).
- [x] **The exact number of training and evaluation runs.** 5 fixed seeds
  `[42, 43, 44, 45, 46]` (`configs.py::SEEDS`) per dataset/method are used
  for the headline tables currently checked in as the per-fold prediction
  files (mixed `.npz`/`.csv`) under `examples/results/predictions/`. The
  10×5=50-fold repeated-CV protocol (`protocol.py::make_fold_splits`,
  `run_protocol`) is implemented and unit-tested
  (`examples/tests/test_protocol.py`,
  `examples/tests/test_protocol_estimate_count.py` — the latter asserts
  the 10×5=50 estimate count), and is the intended source of the
  significance-tested comparisons, but **the full 50-estimate result
  tables have not yet been generated/checked in** — no
  `*cv*`/`*protocol*` result artifacts exist under `examples/results/` as
  of this checklist. Running `run_protocol` end-to-end over all
  datasets/methods is deferred; the protocol code and its passing unit
  tests are released now so the deferred run is a mechanical invocation
  of `run_protocol` per dataset/method, not undocumented follow-up work.
- [x] **A clear definition of the specific measure or statistics used to
  report results.** `experiment_utils/metrics.py::compute_all_metrics`
  (accuracy, AUC, precision, recall, F1, ECE); significance testing in
  `experiment_utils/significance.py` (paired tests over shared folds, used
  once the repeated-CV run above is executed).
- [x] **A description of results with central tendency (e.g. mean) and
  variation (e.g. error bars).** `cv_aggregate.py` / the `*_results.csv`
  files report per-seed metrics plus mean ± std over the 5 fixed seeds;
  LaTeX tables with CIs in `latex_tables.py`. The wider 50-estimate
  mean/CI tables depend on the deferred repeated-CV run noted above.
- [x] **The average runtime for each result, or estimated energy cost.**
  Empirical inference latency (not full training time) is measured in
  `examples/measure_latency.py` and recorded per-dataset in
  `examples/results/inference_latency.csv`. Per-seed training wall-clock
  is not separately logged/aggregated; small datasets (e.g. Heart Disease,
  ~300 rows) train in well under a minute per seed on CPU, while
  Adult Income (~30k rows) is the heaviest of the 9 datasets. No GPU-hours
  or energy-cost estimate is reported — training was run on commodity
  CPU/GPU hardware without energy instrumentation.
- [x] **A description of the computing infrastructure used.** CPU/GPU
  backend is Keras 3 with `KERAS_BACKEND=torch` (set in `kdm_runner.py` and
  `examples/tests/conftest.py`); no distributed/multi-GPU infrastructure is
  required to reproduce the reported numbers. Package versions are pinned
  in `requirements.txt` / `pyproject.toml` at the repo root.

## Randomness and determinism

- [x] **All sources of randomness are seeded.** Per run:
  `np.random.seed(seed)`, `keras.utils.set_random_seed(seed)`
  (`kdm_runner.run_kdm_single_seed`); the train/test split
  (`train_test_split(..., random_state=seed)`); and component
  initialization's `KMeans(n_clusters=<node n_comp>, random_state=seed,
  n_init=10)` used for every graph node (continuous, discrete, intermediate,
  target) in `kdm_runner.initialize_components`. `n_init=10` and
  `random_state=seed` are the load-bearing init parameters and are restated
  verbatim (as `KMEANS_INIT`) in `examples/make_repro_package.py`.
- [x] **Bitwise determinism across hardware/backend versions is explicitly
  NOT claimed** (honest scope statement, not a gap). Floating-point
  nondeterminism from GPU kernels / BLAS threading can still produce small
  run-to-run differences even with fixed seeds; the fixed-seed protocol
  controls the *split*, *initialization*, and *shuffling* sources of
  randomness, not low-level kernel nondeterminism.

## Reproduction

See the generated `REPRODUCIBILITY.md` (produced by
`examples/make_repro_package.py`) for the exact reproduction commands, the
full tuning-grid tables, and the file manifest of code + seed splits +
per-split predictions shipped with a given release.
