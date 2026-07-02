"""Reverse-inference (E3) helpers: held-out feature specs, KDM reverse query,
imputation / MSPN / EiNet conditional baselines, and continuous/discrete metrics.

The KDM continuous reverse query operates on the 'continuous_processed' layer,
whose c_x lives in standardized X_cont space, so RMSE against a standardized
held-out feature is commensurable. KDM and MSPN continuous queries share the same
standardized grid (REVERSE_GRID) so CRPS/NLL are comparable across methods.

The discrete (label) target is answered via the model's normal forward pass
(model.predict), NOT via KDMGraphModel.query(target_kind='discrete'). This is
mathematically equivalent: query()'s discrete path reads
p(y|x) = sum_j r_j(x) * (yhat[j])^2 off the operating layer's responsibilities,
which is exactly what KDMLayer.call + dm2discrete already compute for the
`target` node during a forward pass over the full graph (both branches ->
cartesian product -> target). Reusing model.predict avoids reconstructing the
target node's merged dim_x-dimensional input state (the cartesian product of
the continuous_processed and discrete_processed branch outputs) by hand, and
is the "closer to forward classification" characterization the task notes make
explicit for the label case.
"""

import os
os.environ["KERAS_BACKEND"] = "torch"

import numpy as np

from .metrics import negative_log_likelihood

# Shared standardized-unit grid for all continuous conditional densities so that
# CRPS/NLL are comparable across KDM and MSPN.
REVERSE_GRID = np.linspace(-4.0, 4.0, 200)


# Held-out feature spec per dataset. 'index' is into X_cont columns for the
# continuous target; for the 'discrete' (label) target we predict the LABEL; for
# the genuine 'discrete_feature' target (Task 43, E3) we predict a held-out
# categorical FEATURE via the Cosine branch. 'disc_feature' names the discrete
# feature; its one-hot (start, width) block is resolved by disc_block_spans().
_HELD_OUT = {
    'heart_disease':     [{'name': 'chol', 'kind': 'continuous', 'index': 2},
                          {'name': 'label', 'kind': 'discrete', 'index': -1},
                          {'name': 'sex', 'kind': 'discrete_feature',
                           'disc_feature': 'sex', 'index': -1}],
    'australian_credit': [{'name': 'cont0', 'kind': 'continuous', 'index': 0},
                          {'name': 'label', 'kind': 'discrete', 'index': -1},
                          {'name': 'A1', 'kind': 'discrete_feature',
                           'disc_feature': 'A1', 'index': -1}],
    'german_credit':     [{'name': 'cont0', 'kind': 'continuous', 'index': 0},
                          {'name': 'label', 'kind': 'discrete', 'index': -1},
                          {'name': 'A1', 'kind': 'discrete_feature',
                           'disc_feature': 'A1', 'index': -1}],
    'crx':               [{'name': 'A2', 'kind': 'continuous', 'index': 0},
                          {'name': 'label', 'kind': 'discrete', 'index': -1},
                          {'name': 'A1', 'kind': 'discrete_feature',
                           'disc_feature': 'A1', 'index': -1}],
}


def held_out_features(dataset_name):
    """Return the list of held-out feature specs for a dataset."""
    if dataset_name not in _HELD_OUT:
        raise ValueError(f"No reverse-inference held-out spec for '{dataset_name}'")
    return [dict(f) for f in _HELD_OUT[dataset_name]]


def disc_block_spans(dataset_name):
    """Per-feature one-hot (start, width) block spans for a dataset's X_disc.

    The one-hot layout (preprocessing._transform_onehot) concatenates one block
    per discrete feature, in spec['disc_features'] order, each of width equal to
    that feature's train vocabulary size. split_data fixes the column layout with
    the full-data vocabulary (spec['full_disc_vocab']), so the (start, width)
    blocks are stable across folds and computable directly from the dataset spec.

    Returns:
        list of dict(name, start, width), one per discrete feature. Empty list
        for single-branch (no discrete features) datasets.
    """
    from .data_loaders import load_dataset

    data = load_dataset(dataset_name)
    spec = data['spec']
    disc_features = spec.get('disc_features', [])
    full_vocab = spec.get('full_disc_vocab', {})
    spans = []
    start = 0
    for feat in disc_features:
        width = len(full_vocab[feat])
        spans.append({'name': feat, 'start': start, 'width': width})
        start += width
    return spans


def continuous_metrics(y_true, mean, var, grid, density):
    """RMSE + Gaussian NLL + CRPS for a continuous reverse prediction.

    Args:
        y_true: (n,) ground-truth values (standardized units).
        mean, var: (n,) predictive mean/variance from the mixture.
        grid: (g,) evaluation grid shared by all rows.
        density: (n, g) predictive densities on `grid` (rows integrate ~1).
    Returns:
        dict(rmse, gauss_nll, crps).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    var = np.clip(np.asarray(var, dtype=np.float64), 1e-8, None)
    rmse = float(np.sqrt(np.mean((mean - y_true) ** 2)))
    gauss_nll = float(np.mean(0.5 * np.log(2 * np.pi * var)
                              + (y_true - mean) ** 2 / (2 * var)))
    # CRPS by numerical integration of (CDF(z) - 1{z>=y})^2 over the grid.
    grid = np.asarray(grid, dtype=np.float64)
    dx = grid[1] - grid[0]
    cdf = np.cumsum(density, axis=1) * dx
    cdf = np.clip(cdf / np.clip(cdf[:, -1:], 1e-12, None), 0.0, 1.0)
    step = (grid[None, :] >= y_true[:, None]).astype(np.float64)
    crps = float(np.mean(np.sum((cdf - step) ** 2, axis=1) * dx))
    return {'rmse': rmse, 'gauss_nll': gauss_nll, 'crps': crps}


def discrete_metrics(y_true, probs):
    """Accuracy + NLL for a discrete (label) reverse prediction."""
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    pred = np.argmax(probs, axis=1)
    accuracy = float(np.mean(pred == y_true))
    nll = negative_log_likelihood(y_true, probs[:, 1])
    return {'accuracy': accuracy, 'nll': nll}


def run_kdm_reverse(dataset_name, split, config, target, seed, model=None):
    """Fit a KDM (if not supplied) and answer the reverse query for one target.

    The continuous query operates on the 'continuous_processed' layer via
    query(layer_name='continuous_processed'), whose c_x lives in standardized
    X_cont space, so its input state is exactly split['X_cont_test'] and the
    queried coordinate matches the standardized held-out feature.

    The label query is answered via the model's ordinary forward pass
    (model.predict), which is mathematically equivalent to querying the
    `target` node's discrete output (see module docstring) and sidesteps
    hand-reconstructing that node's merged cartesian-product input state.

    Args:
        dataset_name, split, config: as from create_kdm_model/split_data.
        target: one held_out_features entry.
        seed: int.
        model: optional already-trained KDMGraphModel (reused across targets).
    Returns:
        dict of metrics for this target (continuous or discrete keys).
    """
    from .kdm_runner import (
        create_kdm_model, initialize_components, train_kdm, _prepare_inputs,
    )

    is_dual = split.get('X_disc_train') is not None

    if model is None:
        disc_dim = (split['X_disc_train'].shape[1] if is_dual else 0)
        model, config = create_kdm_model(
            dataset_name, split['X_cont_train'].shape[1], disc_dim)
        initialize_components(model, split, config, seed=seed)
        train_kdm(model, split, config, verbose=0)

    if target['kind'] == 'continuous':
        x_state = split['X_cont_test'].astype(np.float64)  # continuous_processed input space
        out = model.query(
            {'continuous_processed_input_state': x_state,
             'label': split['y_test'].astype(int)},
            target_var=target['name'], target_kind='continuous',
            target_dim=target['index'], target_grid=REVERSE_GRID,
            layer_name='continuous_processed')
        y_true = split['X_cont_test'][:, target['index']]
        m = continuous_metrics(y_true, out['mean'], out['var'],
                               out['grid'], out['density'])
        return {'rmse': m['rmse'], 'gauss_nll': m['gauss_nll'], 'crps': m['crps'],
                'accuracy': np.nan, 'nll': np.nan}
    else:
        # Label target: forward classification via the trained model's normal
        # predict path (equivalent to querying the target node's discrete
        # output; see module docstring).
        _, test_inputs = _prepare_inputs(split, is_dual)
        probs_pos = np.asarray(model.predict(test_inputs, verbose=0))[:, 1]
        probs = np.column_stack([1 - probs_pos, probs_pos])
        m = discrete_metrics(split['y_test'], probs)
        return {'rmse': np.nan, 'gauss_nll': np.nan, 'crps': np.nan,
                'accuracy': m['accuracy'], 'nll': m['nll']}


def _multiclass_nll(true_idx, probs, eps=1e-12):
    """Mean NLL for a K-way categorical: -mean(log probs[row, true_idx[row]])."""
    true_idx = np.asarray(true_idx).astype(int)
    probs = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    p_true = probs[np.arange(len(true_idx)), true_idx]
    return float(-np.mean(np.log(p_true)))


def run_kdm_reverse_discrete_feature(dataset_name, split, config, target, seed,
                                     model=None):
    """Fit a KDM (if not supplied) and answer p(x_f | x_{d\\f}) for a held-out
    discrete FEATURE via the Cosine branch (E3, Task 43).

    Resolves the held-out feature's one-hot (start, width) block from
    disc_block_spans(dataset_name), zeroes that block in X_disc_test, and calls
    KDMGraphModel.query_discrete_feature to obtain the categorical conditional of
    the held-out feature given the *other observed discrete features*
    (p(x_f | remaining discrete features)). This is NOT conditioned on the label y:
    per the Task 43 review, no principled per-component label factor is recoverable
    through the Cosine branch (the discrete branch's c_y is a PCA projection, and
    the target-layer class amplitudes do not map 1:1 to the discrete components), so
    query_discrete_feature's use_label is a documented no-op and the metric is
    reported as p(x_f | x_{d\\f}). The ground truth is the argmax of the (untouched)
    held-out one-hot block.

    Args:
        dataset_name, split, config: as from create_kdm_model/split_data.
        target: a held_out_features entry with kind 'discrete_feature' and a
            'disc_feature' name identifying the held-out discrete feature.
        seed: int.
        model: optional already-trained KDMGraphModel (reused across targets).
    Returns:
        dict with rmse/gauss_nll/crps = NaN and accuracy/nll for the categorical.
    """
    from .kdm_runner import (
        create_kdm_model, initialize_components, train_kdm,
    )

    is_dual = split.get('X_disc_train') is not None
    if not is_dual:
        raise ValueError(
            f"discrete_feature target requires a discrete branch; '{dataset_name}' "
            "has no discrete features")

    if model is None:
        disc_dim = split['X_disc_train'].shape[1]
        model, config = create_kdm_model(
            dataset_name, split['X_cont_train'].shape[1], disc_dim)
        initialize_components(model, split, config, seed=seed)
        train_kdm(model, split, config, verbose=0)

    # Resolve the held-out feature's one-hot block from the dataset spec.
    feat_name = target.get('disc_feature', target['name'])
    spans = {s['name']: s for s in disc_block_spans(dataset_name)}
    if feat_name not in spans:
        raise ValueError(
            f"'{feat_name}' is not a discrete feature of '{dataset_name}'")
    start = spans[feat_name]['start']
    width = spans[feat_name]['width']

    X_disc_test = np.asarray(split['X_disc_test'], dtype=np.float32)
    # Ground truth = argmax of the untouched held-out one-hot block. Rows whose
    # block is all-zeros (unseen category at transform time) have no valid label;
    # keep them but their argmax defaults to 0 (rare; recorded honestly in acc).
    true_block = X_disc_test[:, start:start + width]
    true_idx = np.argmax(true_block, axis=1)

    # Zero the held-out block in the observation (feature f is unobserved).
    x_obs = X_disc_test.copy()
    x_obs[:, start:start + width] = 0.0
    observed = {
        'continuous_input': split['X_cont_test'].astype(np.float32),
        'discrete_input': x_obs,
    }
    # NOTE: no use_label -> this is p(x_f | x_{d\f}), the categorical conditional on
    # the other observed discrete features. Label conditioning is not principled
    # through the Cosine branch (documented no-op on query_discrete_feature).
    out = model.query_discrete_feature(
        observed, block_start=start, block_width=width)

    probs = out['probs']
    pred = out['pred']
    accuracy = float(np.mean(pred == true_idx))
    nll = _multiclass_nll(true_idx, probs)
    return {'rmse': np.nan, 'gauss_nll': np.nan, 'crps': np.nan,
            'accuracy': accuracy, 'nll': nll}


def run_impute_reverse(split, target, kind, method):
    """Conditional mean/mode or k-NN imputation baseline.

    method: 'mean' (continuous mean / discrete mode), or 'knn' (KNNImputer).
    """
    from sklearn.impute import KNNImputer

    idx = target['index']
    if kind == 'continuous':
        Xtr = split['X_cont_train']; Xte = split['X_cont_test']
        y_true = Xte[:, idx].astype(np.float64)
        if method == 'mean':
            pred = np.full(len(Xte), float(Xtr[:, idx].mean()))
            resid = Xtr[:, idx] - Xtr[:, idx].mean()
            var = np.full(len(Xte), max(float(resid.var()), 1e-8))
        else:  # knn
            imp = KNNImputer(n_neighbors=5)
            imp.fit(Xtr)
            Xq = Xte.copy().astype(np.float64); Xq[:, idx] = np.nan
            pred = imp.transform(Xq)[:, idx]
            var = np.full(len(Xte), max(float(np.var(Xtr[:, idx])), 1e-8))
        rmse = float(np.sqrt(np.mean((pred - y_true) ** 2)))
        gauss_nll = float(np.mean(0.5 * np.log(2 * np.pi * var)
                                  + (y_true - pred) ** 2 / (2 * var)))
        # Gaussian CRPS closed form with predictive N(pred, var).
        from math import pi
        from scipy.stats import norm
        sd = np.sqrt(var)
        z = (y_true - pred) / sd
        crps = float(np.mean(sd * (z * (2 * norm.cdf(z) - 1)
                     + 2 * norm.pdf(z) - 1 / np.sqrt(pi))))
        return {'rmse': rmse, 'gauss_nll': gauss_nll, 'crps': crps,
                'accuracy': np.nan, 'nll': np.nan}
    else:  # discrete label
        ytr = split['y_train'].astype(int); yte = split['y_test'].astype(int)
        p1 = float(ytr.mean())
        probs = np.tile([1 - p1, p1], (len(yte), 1))
        pred = np.full(len(yte), int(p1 > 0.5))
        acc = float(np.mean(pred == yte))
        nll = negative_log_likelihood(yte, probs[:, 1])
        return {'rmse': np.nan, 'gauss_nll': np.nan, 'crps': np.nan,
                'accuracy': acc, 'nll': nll}


def run_mspn_reverse(split, data, target, seed):
    """MSPN conditional marginals via SPFlow: p(x_t | x_rest, y).

    Learns a joint MSPN over [cont, disc_raw, label], then for a continuous
    target evaluates the conditional density on the SHARED REVERSE_GRID by
    setting the target column to each grid point and dividing by the evidence
    marginal (target column set NaN). For the label target, softmax over the
    label column (as in run_mspn). Using REVERSE_GRID keeps CRPS comparable
    with the KDM query.
    """
    from spn.algorithms.LearningWrappers import learn_mspn
    from spn.structure.Base import Context
    from spn.structure.StatisticalTypes import MetaType
    from spn.algorithms.Inference import log_likelihood

    np.random.seed(seed)
    Xc_tr = split['X_cont_train']; Xc_te = split['X_cont_test']
    y_tr = split['y_train']; cont_dim = Xc_tr.shape[1]
    has_disc = split.get('X_disc_raw_train') is not None
    if has_disc:
        Xd_tr = split['X_disc_raw_train']; Xd_te = split['X_disc_raw_test']
        disc_dim = Xd_tr.shape[1]
        train = np.column_stack([Xc_tr, Xd_tr, y_tr])
        meta = [MetaType.REAL] * cont_dim + [MetaType.DISCRETE] * disc_dim
        test_base = np.column_stack([Xc_te, Xd_te])
    else:
        disc_dim = 0
        train = np.column_stack([Xc_tr, y_tr])
        meta = [MetaType.REAL] * cont_dim
        test_base = Xc_te
    meta.append(MetaType.DISCRETE)
    ctx = Context(meta_types=meta); ctx.add_domains(train)
    spn = learn_mspn(train, ctx, min_instances_slice=20)

    if target['kind'] == 'continuous':
        tcol = target['index']  # continuous target is column `index`
        y_true = Xc_te[:, tcol].astype(np.float64)
        grid = REVERSE_GRID  # shared standardized-unit grid
        # p(x_t=g, evidence) over the grid; then divide by the evidence marginal.
        dens = np.zeros((len(test_base), len(grid)))
        for gi, g in enumerate(grid):
            q = np.column_stack([test_base, split['y_test']]).astype(np.float64)
            q[:, tcol] = g
            dens[:, gi] = np.exp(log_likelihood(spn, q).flatten())
        # Evidence marginal: target column set NaN.
        ev = np.column_stack([test_base, split['y_test']]).astype(np.float64)
        ev[:, tcol] = np.nan
        marg = np.exp(log_likelihood(spn, ev).flatten())
        density = dens / np.clip(marg[:, None], 1e-300, None)
        dx = grid[1] - grid[0]
        density = density / np.clip((density.sum(axis=1, keepdims=True) * dx), 1e-300, None)
        mean = (density * grid[None, :]).sum(axis=1) * dx
        var = (density * (grid[None, :] - mean[:, None]) ** 2).sum(axis=1) * dx
        m = continuous_metrics(y_true, mean, np.clip(var, 1e-8, None), grid, density)
        return {'rmse': m['rmse'], 'gauss_nll': m['gauss_nll'], 'crps': m['crps'],
                'accuracy': np.nan, 'nll': np.nan}
    else:
        # Label conditional: softmax of joint log-likelihood over the label column.
        logp = []
        for c in [0, 1]:
            q = np.column_stack([test_base, np.full(len(test_base), c)]).astype(np.float64)
            logp.append(log_likelihood(spn, q).flatten())
        logp = np.column_stack(logp)
        logp -= logp.max(axis=1, keepdims=True)
        probs = np.exp(logp); probs /= probs.sum(axis=1, keepdims=True)
        m = discrete_metrics(split['y_test'], probs)
        return {'rmse': np.nan, 'gauss_nll': np.nan, 'crps': np.nan,
                'accuracy': m['accuracy'], 'nll': m['nll']}


def run_einet_reverse(split, data, target, seed):
    """EiNet conditional marginals. Returns None (N/A) when the query is infeasible.

    The discriminative Einet (as used by run_einet) models p(y|x) directly (a
    classifier head on top of the per-class density), so for the label target
    this reduces to forward classification (reuse run_einet). A continuous
    HELD-OUT-FEATURE conditional -- i.e. p(x_t | x_rest, y) with x_t marginalized
    out and re-queried over a grid -- is not exposed per-feature by the
    discriminative Einet leaf layout used here (simple_einet's Einet, as wired
    by run_einet, exposes only the joint class log-probabilities, not a
    per-feature conditional/marginal API), so we return None and the driver
    records N/A honestly for the continuous cell.
    """
    if target['kind'] != 'continuous':
        from .probabilistic_wrappers import run_einet
        try:
            y_pred, y_prob = run_einet(split, data, seed)
        except Exception:
            return None
        probs = np.column_stack([1 - y_prob, y_prob])
        m = discrete_metrics(split['y_test'], probs)
        return {'rmse': np.nan, 'gauss_nll': np.nan, 'crps': np.nan,
                'accuracy': m['accuracy'], 'nll': m['nll']}
    return None
