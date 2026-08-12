"""Unified KDM experiment runner for all datasets."""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import optimizers, losses, metrics as keras_metrics
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics import pairwise_distances
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Add parent directory to path for kdm imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from kdm.models import KDMGraphModel
from kdm.layers import RBFKernelLayer, CosineKernelLayer, KDMLayer

from .configs import DATASET_CONFIGS
from .metrics import compute_all_metrics


def create_kdm_model(dataset_name, cont_dim, disc_dim, config_overrides=None, num_classes=2):
    """Create a KDM graph model for the given dataset.

    Args:
        dataset_name: Name of the dataset.
        cont_dim: Continuous feature dimensionality.
        disc_dim: Discrete feature dimensionality (0 for single-branch).
        config_overrides: Optional dict to override config values.
        num_classes: Number of target classes K (default 2 preserves the
            original binary contract).

    Returns:
        Tuple of (model, config_used).
    """
    config = DATASET_CONFIGS[dataset_name].copy()
    if config_overrides:
        config.update(config_overrides)

    depth = config.get('depth', 1)
    if config['architecture'] == 'single_branch':
        nodes, edges = _build_single_branch(cont_dim, config, depth=depth,
                                            num_classes=num_classes)
    else:
        nodes, edges = _build_dual_branch(cont_dim, disc_dim, config, depth=depth,
                                          num_classes=num_classes)

    model = KDMGraphModel(
        encoded_size=2,
        dim_y=num_classes,
        encoder=None,
        n_comp=config.get('n_comp_target', 35),
        sigma=1.0,
        nodes=nodes,
        edges=edges,
        merge_mode=config.get('merge_mode', os.environ.get('DPN_MERGE_MODE', 'cartesian')),
    )

    return model, config


def _depth_chain(fan_in_dim, fan_in_predecessors, config, depth, num_classes=2):
    """Build the intermediate-layer chain and the final target node for depth L.

    Inserts ``depth - 1`` intermediate RBF KDM layers between the branch fan-in
    and the final 2-class target node. At depth=1 this returns just the target
    node (dim_x = fan_in_dim), making the L=1 topology byte-identical to the
    original single-layer builders.

    Args:
        fan_in_dim: dim_x of the first post-branch layer (target at L=1, or
            intermediate_1 at L>1). Dual: dim_y_cont * dim_y_disc; single: dim_y_cont.
        fan_in_predecessors: list of node names feeding the first post-branch layer.
        config: dataset config dict.
        depth: number of layers L >= 1 from the fan-in to (and including) target.

    Returns:
        (intermediate_nodes, edges, target_node) where target_node must be appended
        LAST in the model's node list (final-node contract, kdm_graph_model.py:95).
    """
    H = config.get('hidden_dim', config['dim_y_cont'])
    n_comp_hidden = config.get('n_comp_hidden', config['n_comp_target'])

    intermediate_nodes = []
    edges = []
    prev_dim = fan_in_dim
    prev_names = fan_in_predecessors

    for i in range(1, depth):
        name = f'intermediate_{i}'
        intermediate_nodes.append({
            'name': name,
            'dim_x': prev_dim, 'dim_y': H,
            'kernel': RBFKernelLayer(sigma=1.0, dim=prev_dim, trainable=True),
            'n_comp': n_comp_hidden,
            'l1_act': config['l1_act_target'], 'l1_y': config['l1_y_target'],
            'l1_x': config['l1_x_target'],
        })
        for p in prev_names:
            edges.append((p, name))
        prev_dim = H
        prev_names = [name]

    target_dim_x = prev_dim  # == fan_in_dim when depth==1, else H
    target_node = {
        'name': 'target',
        'dim_x': target_dim_x, 'dim_y': num_classes,
        'kernel': RBFKernelLayer(sigma=1.0, dim=target_dim_x, trainable=True),
        'n_comp': config['n_comp_target'],
        'l1_act': config['l1_act_target'], 'l1_y': config['l1_y_target'],
        'l1_x': config['l1_x_target'],
        'generative': config.get('generative', 0.),
    }
    for p in prev_names:
        edges.append((p, 'target'))

    return intermediate_nodes, edges, target_node


def _build_dual_branch(cont_dim, disc_dim, config, depth=1, num_classes=2):
    """Build dual-branch (continuous + discrete) graph architecture.

    depth=1 reproduces the original single-layer (Gonzalez et al.) topology exactly.
    depth>1 inserts depth-1 intermediate RBF KDM layers before the target node.
    """
    dim_y_cont = config['dim_y_cont']
    dim_y_disc = config['dim_y_disc']
    fan_in_dim = dim_y_cont * dim_y_disc

    branch_nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {'name': 'discrete_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': cont_dim, 'dim_y': dim_y_cont,
            'kernel': RBFKernelLayer(sigma=1.0, dim=cont_dim, trainable=True),
            'n_comp': config['n_comp_cont'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
            'generative': config.get('generative_branch', 0.),
        },
        {
            'name': 'discrete_processed',
            'dim_x': disc_dim, 'dim_y': dim_y_disc,
            'kernel': CosineKernelLayer(),
            'n_comp': config['n_comp_disc'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
            'generative': config.get('generative_branch', 0.),
        },
    ]
    branch_edges = [
        ('continuous_input', 'continuous_processed'),
        ('discrete_input', 'discrete_processed'),
    ]

    inter_nodes, chain_edges, target_node = _depth_chain(
        fan_in_dim, ['continuous_processed', 'discrete_processed'], config, depth,
        num_classes=num_classes)

    nodes = branch_nodes + inter_nodes + [target_node]  # target last (final-node contract)
    edges = branch_edges + chain_edges
    return nodes, edges


def _build_single_branch(cont_dim, config, depth=1, num_classes=2):
    """Build single-branch (continuous only) graph architecture.

    depth=1 reproduces the original single-layer topology exactly; depth>1 inserts
    depth-1 intermediate RBF KDM layers before the target node.
    """
    dim_y_cont = config['dim_y_cont']
    fan_in_dim = dim_y_cont

    branch_nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': cont_dim, 'dim_y': dim_y_cont,
            'kernel': RBFKernelLayer(sigma=1.0, dim=cont_dim, trainable=True),
            'n_comp': config['n_comp_cont'],
            'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
            'generative': config.get('generative_branch', 0.),
        },
    ]
    branch_edges = [('continuous_input', 'continuous_processed')]

    inter_nodes, chain_edges, target_node = _depth_chain(
        fan_in_dim, ['continuous_processed'], config, depth, num_classes=num_classes)

    nodes = branch_nodes + inter_nodes + [target_node]  # target last (final-node contract)
    edges = branch_edges + chain_edges
    return nodes, edges


def initialize_components(model, split, config, seed=42):
    """Initialize model components with data-driven parameters.

    Args:
        model: KDMGraphModel instance.
        split: Dict from split_data() with train arrays.
        config: Dataset config dict.
        seed: Random seed for KMeans and random sampling.
    """
    rng = np.random.RandomState(seed)
    X_cont_train = split['X_cont_train']
    y_train = split['y_train']
    is_dual = config['architecture'] != 'single_branch'

    # --- Initialize continuous branch ---
    n_comp_cont = model.layers_dict['continuous_processed'].n_comp
    dim_y_cont = model.layers_dict['continuous_processed'].dim_y
    n_init = min(n_comp_cont * 2, len(X_cont_train))
    idx = rng.choice(len(X_cont_train), n_init, replace=False)

    pca = PCA(n_components=min(dim_y_cont, X_cont_train.shape[1]))
    y_init = pca.fit_transform(X_cont_train[idx])
    if y_init.shape[1] < dim_y_cont:
        padding = rng.randn(n_init, dim_y_cont - y_init.shape[1]) * 0.1
        y_init = np.hstack([y_init, padding])
    y_init = y_init / (np.linalg.norm(y_init, axis=1, keepdims=True) + 1e-8)

    if n_init > n_comp_cont:
        km = KMeans(n_clusters=n_comp_cont, random_state=seed, n_init=10)
        km.fit(X_cont_train[idx])
        dists = pairwise_distances(X_cont_train[idx], km.cluster_centers_)
        closest = np.argmin(dists, axis=0)
        idx_final = idx[closest]
        y_init_final = y_init[closest]
    else:
        idx_final = idx
        y_init_final = y_init

    model.init_components(
        X_cont_train[idx_final], y_init_final,
        init_sigma=True, sigma_mult=0.2, node_name='continuous_processed'
    )

    # --- Initialize discrete branch (if dual) ---
    if is_dual:
        X_disc_train = split['X_disc_train']
        n_comp_disc = model.layers_dict['discrete_processed'].n_comp
        dim_y_disc = model.layers_dict['discrete_processed'].dim_y
        n_init_d = min(n_comp_disc * 2, len(X_disc_train))
        idx_d = rng.choice(len(X_disc_train), n_init_d, replace=False)

        pca_d = PCA(n_components=min(dim_y_disc, X_disc_train.shape[1]))
        y_init_d = pca_d.fit_transform(X_disc_train[idx_d])
        if y_init_d.shape[1] < dim_y_disc:
            padding_d = rng.randn(n_init_d, dim_y_disc - y_init_d.shape[1]) * 0.1
            y_init_d = np.hstack([y_init_d, padding_d])
        y_init_d = y_init_d / (np.linalg.norm(y_init_d, axis=1, keepdims=True) + 1e-8)

        if n_init_d > n_comp_disc:
            km_d = KMeans(n_clusters=n_comp_disc, random_state=seed, n_init=10)
            km_d.fit(X_disc_train[idx_d])
            dists_d = pairwise_distances(X_disc_train[idx_d], km_d.cluster_centers_)
            closest_d = np.argmin(dists_d, axis=0)
            idx_d_final = idx_d[closest_d]
            y_init_d_final = y_init_d[closest_d]
        else:
            idx_d_final = idx_d
            y_init_d_final = y_init_d

        model.init_components(
            X_disc_train[idx_d_final], y_init_d_final,
            init_sigma=False, node_name='discrete_processed'
        )

    # --- Initialize intermediate (depth>1) nodes generically ---
    # These nodes have no natural input feature (their true input is upstream
    # activations, unknown at init), so we seed c_x from a PCA of the continuous
    # features projected to dim_x and c_y from random unit vectors. The key is the
    # data-driven sigma (init_sigma=True), which keeps deep RBF chains trainable.
    _branch_names = {'continuous_processed', 'discrete_processed', 'target'}
    for name in nx.topological_sort(model.graph):
        layer = model.layers_dict.get(name)
        if not isinstance(layer, KDMLayer) or name in _branch_names:
            continue
        n_comp_i = layer.n_comp
        dim_x_i = layer.dim_x
        dim_y_i = layer.dim_y
        n_init_i = min(n_comp_i * 2, len(X_cont_train))
        idx_i = rng.choice(len(X_cont_train), n_init_i, replace=False)

        pca_i = PCA(n_components=min(dim_x_i, X_cont_train.shape[1]))
        cx = pca_i.fit_transform(X_cont_train[idx_i])
        if cx.shape[1] < dim_x_i:
            cx = np.hstack([cx, rng.randn(n_init_i, dim_x_i - cx.shape[1]) * 0.1])
        cx = cx / (np.linalg.norm(cx, axis=1, keepdims=True) + 1e-8)

        if n_init_i > n_comp_i:
            km_i = KMeans(n_clusters=n_comp_i, random_state=seed, n_init=10)
            km_i.fit(cx)
            dists_i = pairwise_distances(cx, km_i.cluster_centers_)
            closest_i = np.argmin(dists_i, axis=0)
            cx_final = cx[closest_i]
        else:
            cx_final = cx[:n_comp_i]

        cy = rng.randn(len(cx_final), dim_y_i)
        cy = cy / (np.linalg.norm(cy, axis=1, keepdims=True) + 1e-8)

        model.init_components(
            cx_final, cy, init_sigma=True, sigma_mult=0.2, node_name=name
        )

    # --- Initialize target node ---
    n_comp_target = model.layers_dict['target'].n_comp
    dim_target_x = model.layers_dict['target'].dim_x
    n_init_t = min(n_comp_target * 2, len(X_cont_train))
    idx_t = rng.choice(len(X_cont_train), n_init_t, replace=False)

    if is_dual:
        # Build target input approximation via outer product of branch output dims
        dim_y_c = config['dim_y_cont']
        dim_y_d = config['dim_y_disc']
        n_pca_c = min(dim_y_c, X_cont_train.shape[1])
        n_pca_d = min(dim_y_d, X_disc_train.shape[1])
        pca_c = PCA(n_components=n_pca_c)
        pca_d = PCA(n_components=n_pca_d)
        c_proj = pca_c.fit_transform(X_cont_train[idx_t])
        d_proj = pca_d.fit_transform(X_disc_train[idx_t])

        combined = np.zeros((n_init_t, dim_target_x))
        for i in range(n_init_t):
            cv = c_proj[i][:dim_y_c]
            dv = d_proj[i][:dim_y_d]
            if len(cv) < dim_y_c:
                cv = np.pad(cv, (0, dim_y_c - len(cv)), constant_values=0.01)
            if len(dv) < dim_y_d:
                dv = np.pad(dv, (0, dim_y_d - len(dv)), constant_values=0.01)
            outer = np.outer(cv, dv)
            combined[i, :dim_target_x] = outer.flatten()[:dim_target_x]
            norm = np.linalg.norm(combined[i])
            if norm > 0:
                combined[i] /= norm
    else:
        # Single-branch: use PCA projection as target input approximation
        pca_t = PCA(n_components=min(dim_target_x, X_cont_train.shape[1]))
        combined = pca_t.fit_transform(X_cont_train[idx_t])
        if combined.shape[1] < dim_target_x:
            padding_t = rng.randn(n_init_t, dim_target_x - combined.shape[1]) * 0.1
            combined = np.hstack([combined, padding_t])
        combined = combined / (np.linalg.norm(combined, axis=1, keepdims=True) + 1e-8)

    n_classes = model.layers_dict['target'].dim_y
    y_init_t = np.eye(n_classes)[y_train[idx_t]]

    if n_init_t > n_comp_target:
        km_t = KMeans(n_clusters=n_comp_target, random_state=seed, n_init=10)
        km_t.fit(combined)
        dists_t = pairwise_distances(combined, km_t.cluster_centers_)
        closest_t = np.argmin(dists_t, axis=0)
        combined_final = combined[closest_t]
        y_init_t_final = y_init_t[closest_t]
    else:
        combined_final = combined
        y_init_t_final = y_init_t

    model.init_components(
        combined_final, y_init_t_final,
        init_sigma=True, sigma_mult=0.2, node_name='target'
    )


def scale_rbf_sigmas(model, factor):
    """Multiply every RBF kernel bandwidth in the model by `factor`.

    Used by the sigma-sensitivity sweep: after `initialize_components` sets each
    RBF sigma via the median-pairwise-distance heuristic, scaling by {0.5, 2.0}
    deliberately mis-sets the bandwidth around the heuristic value.

    Args:
        model: KDMGraphModel (already had components initialized).
        factor: Multiplicative factor applied to each RBF layer's sigma.

    Returns:
        Number of RBF layers scaled.
    """
    n_scaled = 0
    for layer in model.layers_dict.values():
        kernel = getattr(layer, 'kernel', None)
        if kernel is not None and hasattr(kernel, 'sigma'):
            current = float(keras.ops.convert_to_numpy(kernel.sigma))
            kernel.sigma.assign(current * factor)
            n_scaled += 1
    return n_scaled


def set_rbf_sigma_trainable(model, trainable):
    """Toggle trainability of every RBF kernel bandwidth in the model.

    The frozen-sigma variant of the sweep (trainable=False) measures sensitivity
    to the *initial* bandwidth, isolating it from training-time adaptation.

    Note: Keras `trainable` must be set before `compile`/`fit` to take effect.

    Args:
        model: KDMGraphModel.
        trainable: Whether RBF sigmas should be trainable.

    Returns:
        Number of RBF layers toggled.
    """
    n_set = 0
    for layer in model.layers_dict.values():
        kernel = getattr(layer, 'kernel', None)
        if kernel is not None and hasattr(kernel, 'sigma'):
            kernel.sigma.trainable = trainable
            n_set += 1
    return n_set


def _prepare_inputs(split, is_dual):
    """Prepare model input dicts from split data."""
    if is_dual:
        train_inputs = {
            'continuous_input': split['X_cont_train'].astype(np.float32),
            'discrete_input': split['X_disc_train'].astype(np.float32),
        }
        test_inputs = {
            'continuous_input': split['X_cont_test'].astype(np.float32),
            'discrete_input': split['X_disc_test'].astype(np.float32),
        }
    else:
        train_inputs = {
            'continuous_input': split['X_cont_train'].astype(np.float32),
        }
        test_inputs = {
            'continuous_input': split['X_cont_test'].astype(np.float32),
        }
    return train_inputs, test_inputs


def _prepare_inputs_structured(split, structure_spec):
    """Prepare per-group model input dicts for a structured (grouped) DPN graph.

    .. deprecated::
        The canonical structured router is
        ``experiment_utils.structured_graph.prepare_structured_inputs``, which
        keys inputs by ``"<group name>_input"`` to match the input-node names
        emitted by ``build_structured_graph`` / ``create_structured_kdm_model``.
        This function keys by the plain group ``name`` and is retained only as an
        independently-tested cross-check that the two column derivations agree
        (T20 slices via the precomputed ``cont_cols``/``disc_cols`` that
        ``learn_feature_groups`` attaches; the canonical router recomputes the
        same columns from ``features`` + ``spec``). It produces the same slices;
        drivers (T60+) MUST use the canonical router so keys line up with the
        graph. Do not wire this into the structured CV path.

    Unlike ``_prepare_inputs`` (which hardcodes the two whole-block keys
    'continuous_input'/'discrete_input'), this routes each feature GROUP to its
    own input array keyed by the group's node name. Continuous groups slice the
    columns of X_cont (1:1 with spec['cont_features']); discrete groups slice the
    one-hot columns of X_disc (the contiguous per-feature blocks, already
    resolved to flat integer column indices in ``group['disc_cols']`` by the
    structure-learning column-range helper). Only *_train / *_test arrays from
    ``split`` are read, so this is leak-free by construction.

    Args:
        split: dict from split_data() with X_cont_train/test and (for datasets
            with discrete features) X_disc_train/test.
        structure_spec: dict with key 'groups', a list of
            {'name': str, 'kind': 'continuous'|'discrete',
             'cont_cols': list[int]  (when kind=='continuous'),
             'disc_cols': list[int]  (when kind=='discrete')}.

    Returns:
        (train_inputs, test_inputs): dicts keyed by group node name; each value
        is a float32 np.ndarray of the group's feature-subset columns.
    """
    train_inputs = {}
    test_inputs = {}
    for group in structure_spec['groups']:
        name = group['name']
        kind = group['kind']
        if kind == 'continuous':
            cols = list(group['cont_cols'])
            X_tr = split['X_cont_train']
            X_te = split['X_cont_test']
        elif kind == 'discrete':
            cols = list(group['disc_cols'])
            X_tr = split['X_disc_train']
            X_te = split['X_disc_test']
        else:
            raise ValueError(
                f"group '{name}' has unsupported kind {kind!r}; "
                "expected 'continuous' or 'discrete'"
            )
        # Column-subset select (advance-indexing preserves the given order,
        # so a discrete group's concatenated blocks match disc_cols exactly).
        train_inputs[name] = np.asarray(X_tr)[:, cols].astype(np.float32)
        test_inputs[name] = np.asarray(X_te)[:, cols].astype(np.float32)
    return train_inputs, test_inputs


def train_kdm(model, split, config, verbose=0):
    """Train a KDM model and return predictions.

    Args:
        model: Initialized KDMGraphModel.
        split: Dict from split_data().
        config: Dataset config dict.
        verbose: Keras verbosity level.

    Returns:
        Dict with y_pred, y_prob, y_true, history.
    """
    is_dual = config['architecture'] != 'single_branch'
    initial_lr = config['initial_lr']

    model.compile(
        optimizer=optimizers.Adam(learning_rate=initial_lr, beta_1=0.9, beta_2=0.999, clipnorm=1.0),
        loss=losses.sparse_categorical_crossentropy,
        metrics=[keras_metrics.sparse_categorical_accuracy]
    )

    train_inputs, test_inputs = _prepare_inputs(split, is_dual)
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

    # Evaluate
    y_pred_proba = model.predict(test_inputs, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_prob = y_pred_proba[:, 1]

    return {
        'y_pred': y_pred,
        'y_prob': y_prob,
        'y_true': y_test,
        'history': history,
    }


def run_kdm_single_seed(dataset_name, seed, data, config_overrides=None, verbose=0):
    """Run full KDM pipeline for one seed.

    Args:
        dataset_name: Name of the dataset.
        seed: Random seed.
        data: Dict from load_dataset().
        config_overrides: Optional config overrides.
        verbose: Keras verbosity.

    Returns:
        Dict with metrics, predictions, and seed info.
    """
    from .data_loaders import split_data

    # Set seeds for reproducibility
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

    split = split_data(data, seed)
    model, config = create_kdm_model(
        dataset_name, data['cont_dim'], data['disc_dim'], config_overrides
    )

    # Initialize components
    initialize_components(model, split, config, seed=seed)

    # Train and evaluate
    results = train_kdm(model, split, config, verbose=verbose)

    # Compute metrics
    metrics_dict = compute_all_metrics(results['y_true'], results['y_pred'], results['y_prob'])
    metrics_dict['seed'] = seed

    return {
        'metrics': metrics_dict,
        'y_true': results['y_true'],
        'y_pred': results['y_pred'],
        'y_prob': results['y_prob'],
    }


def run_kdm_multi_seed(dataset_name, seeds, data, config_overrides=None,
                       verbose=0, save_predictions=None):
    """Run KDM on multiple seeds and aggregate results.

    Args:
        dataset_name: Name of the dataset.
        seeds: List of random seeds.
        data: Dict from load_dataset().
        config_overrides: Optional config overrides.
        verbose: Keras verbosity.
        save_predictions: If set, directory to save .npz predictions.

    Returns:
        Tuple of (per_seed_results DataFrame, summary dict).
    """
    all_metrics = []
    all_predictions = {}

    for i, seed in enumerate(seeds):
        print(f"\n  [{i+1}/{len(seeds)}] Seed={seed}")
        result = run_kdm_single_seed(
            dataset_name, seed, data, config_overrides, verbose
        )

        all_metrics.append(result['metrics'])
        all_predictions[seed] = {
            'y_true': result['y_true'],
            'y_pred': result['y_pred'],
            'y_prob': result['y_prob'],
        }

        acc = result['metrics']['accuracy'] * 100
        auc = result['metrics']['auc']
        ece = result['metrics']['ece']
        print(f"    Accuracy: {acc:.2f}%, AUC: {auc:.4f}, ECE: {ece:.4f}")

        # Save predictions if requested
        if save_predictions:
            os.makedirs(save_predictions, exist_ok=True)
            np.savez(
                os.path.join(save_predictions, f'kdm_{dataset_name}_seed{seed}.npz'),
                y_true=result['y_true'],
                y_pred=result['y_pred'],
                y_prob=result['y_prob'],
            )

    # Create results DataFrame
    df = pd.DataFrame(all_metrics)

    # Summary (use ddof=0 to avoid NaN with single seed)
    summary = {}
    for col in ['accuracy', 'auc', 'precision', 'recall', 'f1', 'ece']:
        if col in df.columns:
            summary[f'{col}_mean'] = df[col].mean()
            summary[f'{col}_std'] = df[col].std(ddof=0)

    print(f"\n  Summary for {dataset_name} (KDM):")
    print(f"    Accuracy: {summary['accuracy_mean']*100:.2f} +/- {summary['accuracy_std']*100:.2f}%")
    print(f"    AUC:      {summary['auc_mean']:.4f} +/- {summary['auc_std']:.4f}")
    print(f"    ECE:      {summary['ece_mean']:.4f} +/- {summary['ece_std']:.4f}")

    return df, summary, all_predictions
