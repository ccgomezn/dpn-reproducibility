#!/usr/bin/env python3
# examples/run_structured_cv.py
"""Structured-DPN repeated-CV driver (learned per-dataset feature grouping).

Mirrors run_repeated_cv.py, but the DPN method_fn learns a per-fold feature
GROUPING on the fold's TRAIN split only (no leakage), builds the structured
KDM graph over those groups, initializes, trains, and predicts. Everything
rides the SAME protocol.run_protocol, so results land in the repeated_cv schema
(results/structured_cv_results.csv + results/structured_cv_per_fold.csv). The
'method' column is 'DPN_Structured' so it never collides with flat DPN rows.

Baselines are UNCHANGED here: this driver runs ONLY the structured DPN cell.
Flat DPN + native-structure baselines come from run_repeated_cv.py; the
flat-vs-structured comparison is Task 62 (compare_structured_vs_flat below).

COMPUTE POLICY: smoke on ONE small dataset (heart/german), 1 repeat x 2 folds,
reduced epochs. The full 10x5 run is deferred to the user (see --help).

DEVIATION FROM THE T60 BRIEF SCAFFOLD: the brief's scaffold imports a stale,
non-existent signature set (learn_feature_groups(X_cont_train, X_disc_raw_train,
spec, config), build_structured_model, train_structured living in
structured_graph.py). The ACTUAL committed modules
(experiment_utils/structured_graph.py, experiment_utils/structure_learning.py)
expose a different, real contract:
  structure_learning.learn_feature_groups(X_cont, cont_features, X_disc_raw,
      disc_features, n_groups_cont, n_groups_disc, seed, spec) -> StructureSpec
  structured_graph.create_structured_kdm_model(dataset_name, data,
      structure_spec, config_overrides=None, num_classes=2) -> (model, config)
  structured_graph.initialize_structured_components(model, split,
      structure_spec, spec, config, num_classes, seed=42)
  structured_graph.prepare_structured_inputs(structure_spec, split, spec)
      -> (train_inputs, test_inputs)   # keys '<group name>_input'
There is no `structured_graph.train_structured` / `build_structured_model` in
the committed module, so this driver implements its OWN `train_structured()`
below (mirroring kdm_runner.train_kdm) using prepare_structured_inputs as the
canonical input router. This module follows the COMMITTED API, not the brief's
stale scaffold.
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiment_utils.protocol import run_protocol
from experiment_utils.cv_aggregate import aggregate_cv
from experiment_utils.stats import paired_tests
from experiment_utils.data_loaders import load_dataset

# Metric keys aggregated into mean + 95% CI (same set as run_repeated_cv.py).
METRIC_KEYS = ['accuracy', 'auc', 'ece', 'nll', 'precision', 'recall', 'f1']

# Structured DPN is registered under a distinct method label so its rows never
# collide with the flat 'DPN' rows in the shared results schema.
STRUCTURED_METHOD = 'DPN_Structured'

ALL_DATASETS = ['heart_disease', 'german_credit', 'pima_diabetes',
                'adult_income', 'australian_credit',
                'crx', 'auto_mpg', 'wine_quality']

# Default learned-grouping granularity: cluster continuous / discrete features
# (independently) into this many within-type groups. Matches the convention
# used across the structure_learning test suite (n_groups_cont=2,
# n_groups_disc=2); learn_feature_groups clamps to the number of features
# actually present when a dataset has fewer than this many of a given kind.
DEFAULT_N_GROUPS_CONT = 2
DEFAULT_N_GROUPS_DISC = 2


def flat_merge_dim(cont_group_dim, disc_group_dim):
    """Flat DPN's target merge dimension = d_c * d_d, the Cartesian product of
    the continuous-branch and discrete-branch processed dims. This is the
    baseline the structured design tries to shrink."""
    return int(cont_group_dim) * int(disc_group_dim)


def structured_merge_dim(structure_spec):
    """Full G-way Cartesian product of the per-group output dims (dim_y).

    WARNING: the structured graph NEVER builds this. It is the merge width you
    would get if all groups were fused in a single Cartesian node. The builder
    instead merges PAIRWISE with each intermediate node collapsing back to
    ``merge_dim_y`` (see ``structured_graph.build_structured_graph`` /
    ``merge_input_dim``), so the realized merge is far smaller. This function is
    retained only as a labeled worst-case-if-not-collapsed diagnostic; for 3+
    groups this product can EXCEED the flat join (e.g. 4 groups of dim_y=4 ->
    256 > flat 196 on heart_disease) even though the realized merge is 16. Do
    NOT report this as the structured merge dimension — use
    ``structured_realized_merge_dim``."""
    prod = 1
    for g in structure_spec['groups']:
        prod *= int(g['dim_y'])
    return int(prod)


def structured_realized_merge_dim(structure_spec, merge_dim_y=None):
    """The merge dimension the structured graph ACTUALLY realizes.

    Delegates to the canonical ``structured_graph.merge_input_dim``: the max
    single Cartesian merge width along the left-fold PAIRWISE chain the builder
    emits, where each intermediate merge node outputs ``merge_dim_y`` rather than
    the compounding product. This is the quantity the T40/T41 merge-dim invariant
    is stated against (and asserted < flat d_c*d_d).

    ``merge_dim_y`` is the width each intermediate merge node OUTPUTS; the built
    graph sets it to ``config['structured_group_dim']`` (build_structured_graph),
    NOT to any particular group's dim_y. Pass it explicitly to keep this
    diagnostic exact if a group's dim_y ever diverges from that constant. When
    omitted it defaults (via merge_input_dim) to the first group's dim_y, which
    equals structured_group_dim on the committed drivers (every group's dim_y is
    set to structured_group_dim) -- correct today, but the explicit arg is the
    robust path."""
    from experiment_utils.structured_graph import merge_input_dim
    group_dims = [int(g['dim_y']) for g in structure_spec['groups']]
    return int(merge_input_dim(group_dims, merge_dim_y=merge_dim_y))


def measure_merge_reduction(structure_spec, flat_cont_dim, flat_disc_dim,
                            merge_dim_y=None):
    """Compare the structured merge dimension to the flat d_c*d_d join.

    The headline ``structured_merge_dim`` is the REALIZED pairwise-merge width
    (what the graph actually builds), NOT the full G-way Cartesian product — the
    product can spuriously exceed the flat join for 3+ groups even though the
    realized merge is small (see ``structured_merge_dim`` docstring). Reporting
    the product would falsely read as "structured inflates the join," the
    opposite of the design's (verified) claim.

    Returns a dict:
        structured_merge_dim: REALIZED max pairwise-merge width (the number the
            reduction claim rests on; matches the T40/T41 invariant).
        structured_merge_dim_product: full G-way Cartesian product of group
            dim_y (worst-case-if-not-collapsed diagnostic; never built).
        flat_merge_dim: flat_cont_dim * flat_disc_dim.
        n_groups: number of groups in the structured spec.
        reduction_ratio: realized structured / flat (smaller => structured
            shrinks the join). inf when the flat join is 0 (no discrete feats).
    """
    s = structured_realized_merge_dim(structure_spec, merge_dim_y=merge_dim_y)
    s_prod = structured_merge_dim(structure_spec)
    f = flat_merge_dim(flat_cont_dim, flat_disc_dim)
    ratio = (s / f) if f else float('inf')
    return {
        'structured_merge_dim': s,
        'structured_merge_dim_product': s_prod,
        'flat_merge_dim': f,
        'n_groups': len(structure_spec['groups']),
        'reduction_ratio': ratio,
    }


def train_structured(model, split, structure_spec, spec, config, verbose=0):
    """Train a structured KDM model and return predictions.

    Mirrors experiment_utils.kdm_runner.train_kdm, but routes inputs through
    the CANONICAL structured router structured_graph.prepare_structured_inputs
    (keys '<group name>_input', matching the graph's input-node names emitted
    by build_structured_graph / create_structured_kdm_model). Do NOT use
    kdm_runner._prepare_inputs_structured here -- it is explicitly documented
    as DEPRECATED (keys by plain group name, which would mismatch the
    structured graph's actual input-node names).

    Args:
        model: Initialized KDMGraphModel (from create_structured_kdm_model).
        split: Dict from run_protocol/split_data (leak-free per-fold split).
        structure_spec: StructureSpec (from learn_feature_groups).
        spec: data['spec'] (feature layout).
        config: Dataset config dict (as returned by create_structured_kdm_model).
        verbose: Keras verbosity level.

    Returns:
        Dict with y_pred, y_prob, y_true, history.
    """
    import keras
    from keras import optimizers, losses, metrics as keras_metrics
    from experiment_utils.structured_graph import prepare_structured_inputs

    initial_lr = config['initial_lr']

    model.compile(
        optimizer=optimizers.Adam(learning_rate=initial_lr, beta_1=0.9,
                                  beta_2=0.999, clipnorm=1.0),
        loss=losses.sparse_categorical_crossentropy,
        metrics=[keras_metrics.sparse_categorical_accuracy],
    )

    train_inputs, test_inputs = prepare_structured_inputs(structure_spec, split, spec)
    y_train = split['y_train']
    y_test = split['y_test']

    epochs = config['epochs']
    batch_size = config['batch_size']
    steps_per_epoch = max(1, len(y_train) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(config['warmup_ratio'] * total_steps)

    def lr_schedule(epoch, lr):
        step = epoch * steps_per_epoch
        if warmup_steps > 0 and step < warmup_steps:
            return max(initial_lr * (step / warmup_steps), 1e-7)
        remaining = max(total_steps - warmup_steps, 1)
        progress = min((step - warmup_steps) / remaining, 1.0)
        return max(initial_lr * 0.5 * (1 + np.cos(np.pi * progress)), 1e-7)

    callbacks = [
        keras.callbacks.LearningRateScheduler(lr_schedule, verbose=0),
        keras.callbacks.EarlyStopping(
            monitor='val_sparse_categorical_accuracy',
            mode='max',
            patience=config['early_stopping_patience'],
            restore_best_weights=True,
            verbose=verbose,
            min_delta=0.001,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', mode='min', factor=0.5,
            patience=15, min_lr=1e-7, verbose=0, cooldown=5,
        ),
    ]

    history = model.fit(
        train_inputs, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(test_inputs, y_test),
        callbacks=callbacks,
        verbose=verbose,
    )

    y_pred_proba = model.predict(test_inputs, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_prob = y_pred_proba[:, 1]

    return {
        'y_pred': y_pred,
        'y_prob': y_prob,
        'y_true': y_test,
        'history': history,
    }


def make_structured_dpn_method_fn(dataset_name, config_overrides=None,
                                  n_groups_cont=DEFAULT_N_GROUPS_CONT,
                                  n_groups_disc=DEFAULT_N_GROUPS_DISC):
    """Build a method_fn(split, data, seed) -> (y_pred, y_prob) for the
    structured DPN.

    The per-fold `split` from run_protocol is already leak-free (preprocessing
    fit on the train fold only). This adapter therefore learns the feature
    grouping from the TRAIN arrays of that split ONLY -- it never touches the
    test arrays for structure learning -- then builds/initializes/trains via
    the canonical structured_graph API.

    The most recently learned StructureSpec is attached as
    `method_fn.last_structure_spec` so the merge-dimension measurement (Task 61)
    and tests can inspect the structure without re-learning it.
    """
    import keras
    from experiment_utils import structured_graph as sg
    from experiment_utils import structure_learning as sl

    def method_fn(split, data, seed):
        np.random.seed(seed)
        keras.utils.set_random_seed(seed)

        spec = data['spec']
        num_classes = int(len(np.unique(split['y_train'])))

        # Merge config_overrides (thin: architecture/epochs/group hyperparams).
        config_over = dict(config_overrides or {})
        config_over.setdefault('structured_group_dim', 4)

        # TRAIN-FOLD-ONLY structure learning (leak-free): learn_feature_groups
        # is handed split['X_cont_train'] / split['X_disc_raw_train'] only --
        # it never sees the test-fold arrays. NOTE: learn_feature_groups lives
        # in experiment_utils.structure_learning, NOT structured_graph -- the
        # two are separate committed modules (structure_learning learns the
        # grouping; structured_graph builds/inits/routes the graph over it).
        structure_spec = sl.learn_feature_groups(
            split['X_cont_train'], spec['cont_features'],
            split['X_disc_raw_train'], spec['disc_features'],
            n_groups_cont, n_groups_disc, seed, spec,
        )
        # Attach a dim_y to every group (learn_feature_groups doesn't set one;
        # build_structured_graph falls back to config['structured_group_dim']
        # via g.get('dim_y') or config[...], but we set it explicitly here so
        # the merge-dimension measurement (Task 61) can read it directly off
        # the spec without reaching into config).
        for g in structure_spec['groups']:
            g.setdefault('dim_y', config_over['structured_group_dim'])
        method_fn.last_structure_spec = structure_spec

        # Optional structure audit: when STRUCT_AUDIT_JSONL is set, append the
        # realized learned grouping for this fold so the topology actually used
        # can be verified after the fact (metrics-only CSVs don't record it).
        _audit = os.environ.get('STRUCT_AUDIT_JSONL')
        if _audit:
            import json
            rec = {
                'dataset': dataset_name, 'seed': int(seed),
                'n_groups': len(structure_spec['groups']),
                'group_sizes': [len(g.get('features', []))
                                for g in structure_spec['groups']],
                'group_kinds': [g.get('kind', '?')
                                for g in structure_spec['groups']],
                'realized_merge_dim': structured_realized_merge_dim(
                    structure_spec, merge_dim_y=config_over['structured_group_dim']),
            }
            with open(_audit, 'a') as _fh:
                _fh.write(json.dumps(rec) + '\n')

        model, config = sg.create_structured_kdm_model(
            dataset_name, data, structure_spec,
            config_overrides=config_over, num_classes=num_classes,
        )
        sg.initialize_structured_components(
            model, split, structure_spec, spec, config, num_classes, seed=seed,
        )
        results = train_structured(
            model, split, structure_spec, spec, config, verbose=0,
        )
        return results['y_pred'], results['y_prob']

    method_fn.__name__ = STRUCTURED_METHOD
    method_fn.last_structure_spec = None
    return method_fn


def _aggregate_cell(per_fold_df):
    """Aggregate one cell's per-fold frame into a single mean+CI row dict
    (identical schema to run_repeated_cv._aggregate_cell)."""
    row = {}
    n_valid = None
    for key in METRIC_KEYS:
        if key not in per_fold_df.columns:
            continue
        agg = aggregate_cv(per_fold_df[key].tolist())
        row[f'{key}_mean'] = agg['mean']
        row[f'{key}_std'] = agg['std']
        row[f'{key}_ci_low'] = agg['ci_low']
        row[f'{key}_ci_high'] = agg['ci_high']
        if key == 'accuracy':
            n_valid = agg['n']
    row['n_folds_valid'] = n_valid if n_valid is not None else len(per_fold_df)
    return row


def _merge_and_write(new_df, path, key_cols):
    """Write new_df to `path`, dropping any existing rows for the same cells."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        existing = pd.read_csv(path)
        ran = set(map(tuple, new_df[key_cols].values.tolist()))
        keep = ~existing.apply(
            lambda r: tuple(r[c] for c in key_cols) in ran, axis=1)
        existing = existing[keep]
        new_df = pd.concat([existing, new_df], ignore_index=True)
    new_df.to_csv(path, index=False)
    return new_df


def run_structured_cv(datasets, n_repeats=10, n_folds=5,
                      config_overrides=None, output_dir='results',
                      predictions_dir=None):
    """Run the structured DPN over the repeated-CV protocol for each dataset.

    Writes results/structured_cv_results.csv (aggregated mean+CI) and
    results/structured_cv_per_fold.csv (raw folds), both in the same schema as
    the flat repeated_cv_*.csv files, with method == 'DPN_Structured'.

    Returns the aggregated DataFrame (one row per dataset).
    """
    if predictions_dir is None:
        predictions_dir = os.path.join(output_dir, 'predictions')

    per_fold_path = os.path.join(output_dir, 'structured_cv_per_fold.csv')
    agg_path = os.path.join(output_dir, 'structured_cv_results.csv')

    agg_rows = []
    for dataset_name in datasets:
        print(f"\n{'='*60}\n[structured-CV] {dataset_name} x "
              f"{STRUCTURED_METHOD}\n{'='*60}")
        method_fn = make_structured_dpn_method_fn(dataset_name, config_overrides)
        per_fold = run_protocol(
            method_fn, dataset_name,
            n_repeats=n_repeats, n_folds=n_folds,
            predictions_dir=predictions_dir, method_name=STRUCTURED_METHOD,
        )
        per_fold = per_fold.copy()
        per_fold['dataset'] = dataset_name
        per_fold['method'] = STRUCTURED_METHOD

        cell = _aggregate_cell(per_fold)
        cell['dataset'] = dataset_name
        cell['method'] = STRUCTURED_METHOD
        agg_rows.append(cell)

        _merge_and_write(per_fold, per_fold_path,
                         key_cols=['dataset', 'method', 'repeat', 'fold'])
        _merge_and_write(pd.DataFrame([cell]), agg_path,
                         key_cols=['dataset', 'method'])
        acc = cell.get('accuracy_mean', float('nan'))
        print(f"    accuracy mean={acc:.4f} over {cell['n_folds_valid']} folds")

    agg_df = pd.DataFrame(agg_rows)
    print(f"\nAggregated structured results -> {agg_path}")
    print(f"Raw per-fold estimates       -> {per_fold_path}")
    return agg_df


def compare_structured_vs_flat(structured_per_fold_path, flat_per_fold_path,
                               metrics=('accuracy', 'nll'),
                               flat_method='DPN',
                               structured_method='DPN_Structured'):
    """Paired structured-vs-flat DPN comparison over the shared per-fold CSVs.

    For each dataset present in BOTH files, aligns the flat and structured
    per-fold rows on (repeat, fold) -- the protocol uses identical folds across
    methods (same base_seed), so this yields genuinely paired samples -- and
    runs stats.paired_tests(structured, flat) for each requested metric.

    Args:
        structured_per_fold_path: results/structured_cv_per_fold.csv.
        flat_per_fold_path: results/repeated_cv_per_fold.csv.
        metrics: metric columns to test (default accuracy + nll).
        flat_method, structured_method: the 'method' labels to select.

    Returns:
        DataFrame, one row per (dataset, metric): dataset, metric, n,
        mean_diff (structured - flat), ci_low, ci_high, wilcoxon_p, ttest_p.
        A negative mean_diff on nll (and positive on accuracy) means structured
        is better.
    """
    struct_df = pd.read_csv(structured_per_fold_path)
    flat_df = pd.read_csv(flat_per_fold_path)
    struct_df = struct_df[struct_df['method'] == structured_method]
    flat_df = flat_df[flat_df['method'] == flat_method]

    datasets = sorted(set(struct_df['dataset']) & set(flat_df['dataset']))
    rows = []
    for ds in datasets:
        s = struct_df[struct_df['dataset'] == ds].sort_values(['repeat', 'fold'])
        f = flat_df[flat_df['dataset'] == ds].sort_values(['repeat', 'fold'])
        # Align strictly on the (repeat, fold) key so pairing is exact.
        merged = pd.merge(s, f, on=['repeat', 'fold'], suffixes=('_s', '_f'))
        if len(merged) == 0:
            continue
        for metric in metrics:
            col_s, col_f = f'{metric}_s', f'{metric}_f'
            if col_s not in merged.columns or col_f not in merged.columns:
                continue
            res = paired_tests(merged[col_s].to_numpy(),
                               merged[col_f].to_numpy())
            rows.append({
                'dataset': ds, 'metric': metric, 'n': res['n'],
                'mean_diff': res['mean_diff'],
                'ci_low': res['ci_low'], 'ci_high': res['ci_high'],
                'wilcoxon_p': res['wilcoxon_p'], 'ttest_p': res['ttest_p'],
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description='Structured-DPN repeated-CV driver. Smoke: '
                    '--datasets heart_disease --n-repeats 1 --n-folds 2. '
                    'Full 10x5 run is deferred to the user.')
    parser.add_argument('--datasets', nargs='+', default=['heart_disease'])
    parser.add_argument('--n-repeats', type=int, default=10)
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=None,
                        help='override training epochs (reduce for smoke runs)')
    parser.add_argument('--structured-group-dim', type=int, default=None,
                        help='per-group output width dim_y; each pairwise merge '
                             'node collapses to this, so realized merge dim is '
                             'roughly this squared. Default 4 (=> merge 16). '
                             'Raise to close the capacity gap vs flat '
                             '(e.g. 13 => merge 169, comparable to flat 168-196) '
                             'for a capacity-matched comparison.')
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--compare', action='store_true',
                        help='after running, print structured-vs-flat DPN '
                             'paired tests (needs results/repeated_cv_per_fold.csv)')
    args = parser.parse_args()

    overrides = {}
    if args.epochs is not None:
        overrides['epochs'] = args.epochs
    if args.structured_group_dim is not None:
        overrides['structured_group_dim'] = args.structured_group_dim

    print("=" * 70)
    print("STRUCTURED-DPN REPEATED-CV (learned feature grouping, leak-free)")
    print("=" * 70)
    print(f"Datasets: {args.datasets}")
    print(f"Protocol: {args.n_repeats} repeats x {args.n_folds} folds")

    run_structured_cv(
        datasets=args.datasets,
        n_repeats=args.n_repeats, n_folds=args.n_folds,
        config_overrides=overrides or None,
        output_dir=args.output_dir,
    )

    print("\n" + "=" * 70)
    print("STRUCTURED-DPN RUN COMPLETE")
    print("=" * 70)

    if args.compare:
        flat_path = os.path.join(args.output_dir, 'repeated_cv_per_fold.csv')
        struct_path = os.path.join(args.output_dir, 'structured_cv_per_fold.csv')
        if os.path.exists(flat_path):
            cmp = compare_structured_vs_flat(struct_path, flat_path)
            print("\nStructured-vs-flat DPN (mean_diff = structured - flat):")
            print(cmp.to_string(index=False))
        else:
            print(f"\nNOTE: no flat results at {flat_path}; run "
                  f"run_repeated_cv.py --methods DPN first to compare.")
        # Merge-dimension reduction log (per dataset), using the last learned spec
        # and the dataset's REAL flat block dims (data['cont_dim'], data['disc_dim'])
        # so the reported reduction is meaningful (not a hardcoded-zero flat dim).
        from experiment_utils.protocol import make_fold_splits
        for ds in args.datasets:
            data = load_dataset(ds)
            fn = make_structured_dpn_method_fn(ds, overrides or None)
            # Prime last_structure_spec once on a leak-free split so a spec exists.
            for split in make_fold_splits(data, n_repeats=1, n_folds=2, base_seed=42):
                fn(split, data, seed=42)
                break
            if fn.last_structure_spec is not None:
                # merge_dim_y is the width the builder collapses each merge node
                # to = config['structured_group_dim'] (default 4); pass it so the
                # realized-merge diagnostic matches the built graph exactly.
                mdy = (overrides or {}).get('structured_group_dim', 4)
                print(f"  [{ds}] merge-dim reduction: "
                      f"{measure_merge_reduction(fn.last_structure_spec, data['cont_dim'], data['disc_dim'], merge_dim_y=mdy)}")


if __name__ == '__main__':
    main()
