"""Config registry + majority-class-collapse detector for the E4 powered ablation.

Each architectural ablation is realized by an explicit KDMGraphModel graph
builder in run_powered_ablation.py (mirroring run_ablations.py), keyed by the
'builder' field below:

  - no_cartesian    : merge_mode='concat', target dim_x = dim_y_cont + dim_y_disc
                      (branch outputs concatenated, not tensored)
  - single_branch   : one branch over concatenated features, continuous_processed
                      dim_x = cont_dim + disc_dim
  - kernel_choice   : discrete branch built with an RBF kernel (builder='rbf_all')
  - prototype_count : full graph with every n_comp_* scaled by n_comp_scale

The collapse detector operationalizes the paper's "stability, not accuracy"
claim: a seed has *collapsed* when the trained model degenerates into predicting
the majority class (accuracy pinned at the base rate) rather than learning
structure.
"""

import numpy as np


def majority_base_rate(y_true):
    """Fraction of samples belonging to the most frequent class in ``y_true``."""
    y_true = np.asarray(y_true)
    _, counts = np.unique(y_true, return_counts=True)
    return float(counts.max() / len(y_true))


def is_collapsed(y_pred, y_true, tol=0.02):
    """True iff the model has degenerated to majority-class prediction.

    Both conditions must hold:
      1. Test accuracy is within ``tol`` of the majority base rate (it is doing
         no better than the trivial constant classifier), and
      2. The model actually emits (almost) a single class: >=95% of predictions
         are the same label.

    Requiring (2) prevents flagging a genuine balanced classifier whose accuracy
    merely happens to sit near a 50% base rate.
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    acc = float(np.mean(y_pred == y_true))
    base = majority_base_rate(y_true)
    near_base = acc <= base + tol
    _, pred_counts = np.unique(y_pred, return_counts=True)
    single_class = (pred_counts.max() / len(y_pred)) >= 0.95
    return bool(near_base and single_class)


def count_collapses(per_seed_records, tol=0.02):
    """Number of seeds/folds that collapsed to majority-class prediction.

    Args:
        per_seed_records: iterable of dicts each with 'y_pred' and 'y_true'.
        tol: accuracy tolerance passed to ``is_collapsed``.
    """
    return int(sum(
        is_collapsed(r['y_pred'], r['y_true'], tol=tol) for r in per_seed_records
    ))


# --- Ablation registry -------------------------------------------------------
# Each entry: label (for tables), builder (explicit graph builder name in
# run_powered_ablation.py), n_comp_scale (multiplier applied to every n_comp_*
# key before the graph is built). The 'full' baseline changes nothing.
ABLATION_CONFIGS = {
    'full': {
        'label': 'Full DPN',
        'builder': 'full',
        'n_comp_scale': 1.0,
    },
    'no_cartesian': {
        'label': 'No Cartesian product (concat)',
        'builder': 'no_cartesian',
        'n_comp_scale': 1.0,
    },
    'single_branch': {
        'label': 'Single branch',
        'builder': 'single_branch',
        'n_comp_scale': 1.0,
    },
    'kernel_choice': {
        'label': 'RBF on all branches',
        'builder': 'rbf_all',
        'n_comp_scale': 1.0,
    },
    'prototype_count_half': {
        'label': 'Prototypes x0.5',
        'builder': 'full',
        'n_comp_scale': 0.5,
    },
    'prototype_count_double': {
        'label': 'Prototypes x2',
        'builder': 'full',
        'n_comp_scale': 2.0,
    },
}
# Alias so the required 'prototype_count' key exists (points at the double variant).
ABLATION_CONFIGS['prototype_count'] = ABLATION_CONFIGS['prototype_count_double']
