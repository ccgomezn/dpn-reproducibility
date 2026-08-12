> **v2.0.0 (tensor-product model).** All paper results use `merge_mode='tensor'` (the genuine tensor-product measure at the merge). Set `export DPN_MERGE_MODE=tensor` before running any driver. Tensor results and per-fold predictions are under `results_tensor/`.

# Reproducibility — Deep Particle Networks (DPN / KDM)

This document is generated from `examples/experiment_utils/configs.py`; the code, seed splits, and per-split predictions in this bundle are the single source of truth for every reported number.

## Seeds

Fixed seed set (retained as a labeled subset for continuity with prior tables): `[42, 43, 44, 45, 46]` — i.e. 42–46. Each seed fixes the train/test split, the KMeans/PCA component initialization, and Keras weight initialization + shuffling.

## Preprocessing — leak-free (corrected finding)

An earlier version of `data_loaders.py` fit `StandardScaler`, the one-hot vocabularies, and the `LabelEncoder`s on the **full dataset** before the train/test split, so preprocessing statistics saw the test fold. This has been corrected: the standardizer, one-hot vocabularies, and KMeans centroids are now **fit on the train fold only** and applied to the held-out test fold. The numeric effect of this fix is quantified by `examples/run_leakage_audit.py` (see the audit report below / in the bundle).

## Component initialization (KMeans / PCA)

DPN component initialization runs on the **train fold only** (`kdm_runner.initialize_components`). KMeans is the load-bearing step (see the paper's initialization section):

- `KMeans(n_clusters=<node n_comp>, random_state=seed, n_init=10)` — applied to every node (continuous, discrete, intermediate, and target).
- PCA seeds `c_y` (and `c_x` for intermediate nodes); RBF `sigma` is initialized from the mean pairwise distance (`init_sigma=True, sigma_mult=0.2`).

## DPN selection metric

Best epoch is selected by early stopping on `val_sparse_categorical_accuracy` (`restore_best_weights=True`), with cosine LR decay after warmup and `ReduceLROnPlateau` on `val_loss` (`kdm_runner.train_kdm`).

## DPN per-dataset tuning grid (`DATASET_CONFIGS`)

Values below are pulled verbatim from `configs.py::DATASET_CONFIGS`.

| dataset | architecture | batch_size | dim_y_cont | dim_y_disc | early_stopping_patience | epochs | initial_lr | l1_act | l1_act_target | l1_x | l1_x_target | l1_y | l1_y_target | n_comp_cont | n_comp_disc | n_comp_target | warmup_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| heart_disease | dual_branch | 32 | 14 | 14 | 25 | 500 | 0.003 | 0.0001 | 0.0002 | 5e-06 | 5e-06 | 2e-06 | 1e-05 | 25 | 25 | 35 | 0.1 |
| german_credit | dual_branch | 32 | 12 | 16 | 25 | 500 | 0.003 | 0.0001 | 0.0002 | 5e-06 | 5e-06 | 2e-06 | 1e-05 | 30 | 35 | 40 | 0.1 |
| pima_diabetes | single_branch | 32 | 20 |  | 30 | 500 | 0.003 | 0.0001 | 0.0002 | 5e-06 | 5e-06 | 2e-06 | 1e-05 | 40 |  | 35 | 0.1 |
| adult_income | dual_branch | 128 | 10 | 18 | 15 | 300 | 0.001 | 0.0002 | 0.0002 | 1e-05 | 1e-05 | 5e-06 | 1e-05 | 50 | 60 | 70 | 0.05 |
| australian_credit | dual_branch | 32 | 12 | 14 | 25 | 500 | 0.003 | 0.0001 | 0.0002 | 5e-06 | 5e-06 | 2e-06 | 1e-05 | 25 | 30 | 35 | 0.1 |
| crx | dual_branch | 32 | 12 | 14 | 25 | 500 | 0.003 | 0.0001 | 0.0002 | 5e-06 | 5e-06 | 2e-06 | 1e-05 | 25 | 30 | 35 | 0.1 |
| auto_mpg | dual_branch | 32 | 12 | 3 | 25 | 500 | 0.003 | 0.0001 | 0.0002 | 5e-06 | 5e-06 | 2e-06 | 1e-05 | 25 | 10 | 35 | 0.1 |
| wine_quality | single_branch | 128 | 20 |  | 15 | 300 | 0.001 | 0.0002 | 0.0002 | 1e-05 | 1e-05 | 5e-06 | 1e-05 | 50 |  | 60 | 0.05 |
| dermatology | dual_branch | 32 | 6 | 16 | 25 | 500 | 0.003 | 0.0001 | 0.0002 | 5e-06 | 5e-06 | 2e-06 | 1e-05 | 20 | 40 | 45 | 0.1 |

## Baseline hyperparameters (fixed, NOT tuned in the repeated-CV runs)

**Important:** in the repeated-CV experiments (`run_repeated_cv.py`) the discriminative baselines (MLP, GradientBoosting, RandomForest, XGBoost, LightGBM) run with **fixed hyperparameters**, identical on every fold and every dataset — the adapter calls `create_baseline_models(seed, use_tuning=False)`, which returns each estimator with fixed defaults and **no** parameter grid. There is **no per-fold (or any) GridSearchCV** in the repeated-CV path; only `random_state=seed` varies. The fixed configs are: MLP `hidden_layer_sizes=(128,64), max_iter=500, early_stopping=True`; GradientBoosting `n_estimators=200, max_depth=5, learning_rate=0.1`; RandomForest `n_estimators=200, max_depth=10`; XGBoost `n_estimators=200, max_depth=5, learning_rate=0.1`; LightGBM `n_estimators=200, max_depth=5, learning_rate=0.1`.

The `BASELINE_GRIDS` below (`configs.py::BASELINE_GRIDS`) are used **only** by the separate, older `run_baselines.py` script (`use_tuning=True` → GridSearchCV); they were **not** used to produce the repeated-CV / significance numbers in this package, and are shown here for completeness only. (JSON note: Python tuples such as `(64, 32)` render as arrays `[64, 32]`; authoritative definitions live in `configs.py`.)

```json
{
  "MLP": {
    "hidden_layer_sizes": [
      [
        64,
        32
      ],
      [
        128,
        64
      ]
    ],
    "alpha": [
      0.0001,
      0.001
    ],
    "learning_rate_init": [
      0.001,
      0.003
    ]
  },
  "GradientBoosting": {
    "n_estimators": [
      100,
      300
    ],
    "max_depth": [
      3,
      5
    ],
    "learning_rate": [
      0.05,
      0.1
    ],
    "subsample": [
      0.8,
      1.0
    ]
  },
  "RandomForest": {
    "n_estimators": [
      200,
      500
    ],
    "max_depth": [
      10,
      null
    ],
    "min_samples_split": [
      2,
      5
    ]
  },
  "XGBoost": {
    "n_estimators": [
      100,
      300
    ],
    "max_depth": [
      3,
      5
    ],
    "learning_rate": [
      0.05,
      0.1
    ],
    "subsample": [
      0.8,
      1.0
    ]
  },
  "LightGBM": {
    "n_estimators": [
      100,
      300
    ],
    "max_depth": [
      3,
      5
    ],
    "learning_rate": [
      0.05,
      0.1
    ],
    "num_leaves": [
      31,
      63
    ]
  }
}
```

Probabilistic baseline configurations (`configs.py::PROBABILISTIC_CONFIGS`):

```json
{
  "KDM_Flat": {
    "n_comp": 40,
    "epochs": 300,
    "batch_size": 32,
    "initial_lr": 0.003,
    "early_stopping_patience": 25,
    "warmup_ratio": 0.1,
    "l1_act": 0.0001,
    "l1_y": 2e-06,
    "l1_x": 5e-06
  },
  "MSPN": {
    "min_instances_slice": 20
  },
  "SPBN": {
    "max_structure_time": 300
  },
  "EiNet": {
    "depth": 3,
    "num_sums": 10,
    "num_leaves": 10,
    "num_repetitions": 5,
    "lr": 0.001,
    "epochs": 100,
    "batch_size": 64
  },
  "PFC": {
    "num_input_distributions": 10,
    "num_sums": 10,
    "num_repetitions": 5,
    "lr": 0.001,
    "epochs": 100,
    "batch_size": 128
  }
}
```
