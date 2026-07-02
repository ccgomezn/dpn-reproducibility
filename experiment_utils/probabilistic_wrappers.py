"""Wrappers for probabilistic baseline methods.

Each wrapper: run_X(split, data, seed) -> (y_pred, y_prob)
where y_pred is binary labels and y_prob is P(Y=1|X).
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np

# Add parent dirs for KDM imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from .configs import PROBABILISTIC_CONFIGS


# ============================================================
# KDM Flat — Single KDM layer, no graph structure
# ============================================================

def run_kdm_flat(split, data, seed):
    """Run KDM Flat: a single KDMLayer on concatenated features."""
    os.environ["KERAS_BACKEND"] = "torch"
    import keras
    from keras import optimizers, losses
    from kdm.models import KDMGraphModel
    from kdm.layers import RBFKernelLayer
    from sklearn.cluster import KMeans
    from sklearn.metrics import pairwise_distances

    keras.utils.set_random_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)

    cfg = PROBABILISTIC_CONFIGS['KDM_Flat']

    X_train = split['X_combined_train'].astype(np.float32)
    X_test = split['X_combined_test'].astype(np.float32)
    y_train = split['y_train']

    total_dim = X_train.shape[1]
    n_comp = cfg['n_comp']

    # Build minimal graph: 1 input -> 1 output
    nodes = [
        {'name': 'flat_input', 'type': 'input'},
        {
            'name': 'target',
            'dim_x': total_dim,
            'dim_y': 2,
            'kernel': RBFKernelLayer(sigma=1.0, dim=total_dim, trainable=True),
            'n_comp': n_comp,
            'l1_act': cfg['l1_act'],
            'l1_y': cfg['l1_y'],
            'l1_x': cfg['l1_x'],
        },
    ]
    edges = [('flat_input', 'target')]

    model = KDMGraphModel(
        encoded_size=2, dim_y=2, encoder=None,
        n_comp=n_comp, sigma=1.0, nodes=nodes, edges=edges,
    )

    # Initialize components via KMeans
    n_init = min(n_comp * 2, len(X_train))
    idx = rng.choice(len(X_train), n_init, replace=False)
    X_init = X_train[idx]
    y_init = np.eye(2)[y_train[idx]]

    if n_init > n_comp:
        km = KMeans(n_clusters=n_comp, random_state=seed, n_init=10)
        km.fit(X_init)
        dists = pairwise_distances(X_init, km.cluster_centers_)
        closest = np.argmin(dists, axis=0)
        X_final = X_init[closest]
        y_final = y_init[closest]
    else:
        X_final = X_init
        y_final = y_init

    model.init_components(X_final, y_final, init_sigma=True, sigma_mult=0.2, node_name='target')

    # Training setup
    epochs = cfg['epochs']
    batch_size = cfg['batch_size']
    lr = cfg['initial_lr']
    warmup_ratio = cfg['warmup_ratio']
    patience = cfg['early_stopping_patience']

    total_steps = (len(X_train) // batch_size) * epochs
    warmup_steps = int(total_steps * warmup_ratio)

    lr_schedule = optimizers.schedules.CosineDecay(
        initial_learning_rate=lr, decay_steps=total_steps - warmup_steps,
        alpha=1e-6, warmup_target=lr, warmup_steps=warmup_steps,
    )
    optimizer = optimizers.Adam(learning_rate=lr_schedule)
    model.compile(
        optimizer=optimizer,
        loss=losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy'],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy', patience=patience,
            restore_best_weights=True, mode='max',
        ),
    ]

    train_inputs = {'flat_input': X_train}
    test_inputs = {'flat_input': X_test}

    model.fit(
        train_inputs, y_train,
        validation_split=0.15,
        epochs=epochs, batch_size=batch_size,
        callbacks=callbacks, verbose=0,
    )

    y_pred_proba = model.predict(test_inputs, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_prob = y_pred_proba[:, 1]
    return y_pred, y_prob


# ============================================================
# MSPN via SPFlow — Mixed Sum-Product Networks
# ============================================================

def run_mspn(split, data, seed):
    """Run MSPN via SPFlow: probabilistic circuit for mixed data."""
    from spn.algorithms.LearningWrappers import learn_mspn, learn_classifier
    from spn.structure.Base import Context
    from spn.structure.StatisticalTypes import MetaType
    from spn.algorithms.Inference import log_likelihood

    np.random.seed(seed)
    cfg = PROBABILISTIC_CONFIGS['MSPN']

    X_cont_train = split['X_cont_train']
    X_cont_test = split['X_cont_test']
    y_train = split['y_train']

    has_discrete = split.get('X_disc_raw_train') is not None
    cont_dim = X_cont_train.shape[1]

    if has_discrete:
        X_disc_raw_train = split['X_disc_raw_train']
        X_disc_raw_test = split['X_disc_raw_test']
        disc_dim = X_disc_raw_train.shape[1]

        train_data = np.column_stack([X_cont_train, X_disc_raw_train, y_train])
        meta_types = [MetaType.REAL] * cont_dim + [MetaType.DISCRETE] * disc_dim
    else:
        disc_dim = 0
        train_data = np.column_stack([X_cont_train, y_train])
        meta_types = [MetaType.REAL] * cont_dim

    # Label column is last
    meta_types.append(MetaType.DISCRETE)
    label_idx = cont_dim + disc_dim

    ds_context = Context(meta_types=meta_types)
    ds_context.add_domains(train_data)

    # Learn classifier SPN
    spn = learn_classifier(
        train_data, ds_context, learn_mspn,
        label_idx=label_idx,
        min_instances_slice=cfg['min_instances_slice'],
    )

    # Inference: P(Y=c|X) via log-likelihoods
    if has_discrete:
        X_test_base = np.column_stack([X_cont_test, X_disc_raw_test])
    else:
        X_test_base = X_cont_test

    log_probs = []
    for cls in [0, 1]:
        test_with_label = np.column_stack([X_test_base, np.full(len(X_test_base), cls)])
        ll = log_likelihood(spn, test_with_label)
        log_probs.append(ll.flatten())

    log_probs = np.column_stack(log_probs)
    # Softmax for P(Y|X)
    log_probs -= log_probs.max(axis=1, keepdims=True)
    probs = np.exp(log_probs)
    probs /= probs.sum(axis=1, keepdims=True)

    y_prob = probs[:, 1]
    y_pred = (y_prob > 0.5).astype(int)
    return y_pred, y_prob


# ============================================================
# BN_Disc via pgmpy — Bayesian Network with discretization
# ============================================================

def run_bn_disc(split, data, seed):
    """Run Bayesian Network with discretized features via pgmpy.

    Continuous features are discretized into 5 equal-frequency bins.
    This serves as a classical BN baseline, highlighting what KDM avoids
    by not requiring discretization.
    """
    import pandas as pd
    try:
        from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
    except ImportError:
        from pgmpy.models import BayesianNetwork
    from pgmpy.estimators import HillClimbSearch, BIC, MaximumLikelihoodEstimator
    from sklearn.preprocessing import KBinsDiscretizer

    np.random.seed(seed)

    X_cont_train = split['X_cont_train']
    X_cont_test = split['X_cont_test']
    y_train = split['y_train']
    cont_dim = X_cont_train.shape[1]

    has_discrete = split.get('X_disc_raw_train') is not None

    # Discretize continuous features into 5 bins (equal-frequency)
    discretizer = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
    X_cont_train_disc = discretizer.fit_transform(X_cont_train).astype(int)
    X_cont_test_disc = discretizer.transform(X_cont_test).astype(int)

    cont_cols = [f'c{i}' for i in range(cont_dim)]
    if has_discrete:
        disc_raw_train = split['X_disc_raw_train'].astype(int)
        disc_raw_test = split['X_disc_raw_test'].astype(int)
        disc_dim = disc_raw_train.shape[1]
        disc_cols = [f'd{i}' for i in range(disc_dim)]
        train_arr = np.column_stack([X_cont_train_disc, disc_raw_train, y_train])
        test_arr = np.column_stack([X_cont_test_disc, disc_raw_test])
    else:
        disc_cols = []
        train_arr = np.column_stack([X_cont_train_disc, y_train])
        test_arr = X_cont_test_disc

    target_col = 'target'
    feature_cols = cont_cols + disc_cols
    all_cols = feature_cols + [target_col]

    train_df = pd.DataFrame(train_arr, columns=all_cols).astype(int)
    test_df = pd.DataFrame(test_arr, columns=feature_cols).astype(int)

    # Learn BN structure via hill climbing with BIC score
    try:
        hc = HillClimbSearch(train_df)
        best_model = hc.estimate(scoring_method=BIC(train_df), max_indegree=3)
        bn = BayesianNetwork(best_model.edges())
    except Exception:
        # Fallback: Naive Bayes structure
        edges = [(target_col, col) for col in feature_cols]
        bn = BayesianNetwork(edges)

    # Ensure target node exists in the model
    bn.add_node(target_col)
    for col in feature_cols:
        bn.add_node(col)

    # Fit parameters
    bn.fit(train_df, estimator=MaximumLikelihoodEstimator)

    # Inference via variable elimination
    from pgmpy.inference import VariableElimination
    inference = VariableElimination(bn)

    y_probs = []
    for i in range(len(test_df)):
        evidence = {col: int(test_df.iloc[i][col]) for col in feature_cols
                    if col in bn.nodes()}
        # Remove evidence for nodes not in BN
        evidence = {k: v for k, v in evidence.items() if k in bn.nodes()}
        try:
            result = inference.query(variables=[target_col], evidence=evidence)
            p1 = result.values[1] if len(result.values) > 1 else 0.5
        except Exception:
            p1 = 0.5  # fallback
        y_probs.append(p1)

    y_prob = np.array(y_probs)
    y_pred = (y_prob > 0.5).astype(int)
    return y_pred, y_prob


# ============================================================
# EiNet via simple-einet — Einsum Networks
# ============================================================

def run_einet(split, data, seed):
    """Run EiNet: discriminative Einsum Network (probabilistic circuit)."""
    import torch
    from simple_einet.einet import Einet, EinetConfig
    from simple_einet.layers.distributions.normal import Normal

    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = PROBABILISTIC_CONFIGS['EiNet']

    X_train = split['X_combined_train'].astype(np.float32)
    X_test = split['X_combined_test'].astype(np.float32)
    y_train = split['y_train']

    n_features = X_train.shape[1]

    config = EinetConfig(
        num_features=n_features,
        num_channels=1,
        depth=cfg['depth'],
        num_sums=cfg['num_sums'],
        num_leaves=cfg['num_leaves'],
        num_repetitions=cfg['num_repetitions'],
        num_classes=2,
        leaf_type=Normal,
        dropout=0.0,
    )

    model = Einet(config)

    X_train_t = torch.tensor(X_train)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test)

    dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=cfg['batch_size'], shuffle=True
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg['epochs'], eta_min=1e-6
    )

    model.train()
    best_loss = float('inf')
    patience_counter = 0
    best_state = None

    for epoch in range(cfg['epochs']):
        epoch_loss = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            log_probs = model(batch_x)
            loss = torch.nn.functional.cross_entropy(log_probs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        avg_loss = epoch_loss / len(loader)
        if avg_loss < best_loss - 1e-4:
            best_loss = avg_loss
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= 15:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        log_probs = model(X_test_t)
        probs = torch.softmax(log_probs, dim=1).numpy()

    y_prob = probs[:, 1]
    y_pred = (y_prob > 0.5).astype(int)
    return y_pred, y_prob


# ============================================================
# CC via Julia — Characteristic Circuits (NeurIPS 2023)
# ============================================================

# Mapping from our dataset names to CC HDF5 dataset names
CC_DATASET_MAP = {
    'german_credit': 'german',
    'adult_income': 'adult',
    'australian_credit': 'australian',
    'pima_diabetes': 'diabetes',
}

def run_cc(split, data, seed):
    """Run Characteristic Circuits via Julia subprocess.

    Saves our train/test data to CSV, calls Julia CC classifier, reads predictions.
    Uses the SAME train/test splits as all other methods.
    Requires Julia 1.8.x with CC dependencies installed.

    Configurable per-run via function attributes (set by the calling driver,
    mirroring the existing ``run_cc._current_dataset`` pattern):
      - ``run_cc._minclustersize`` (int, default 50): structure-learning cluster size.
      - ``run_cc._leaftype`` (str, default 'Normal'): 'Normal' or 'AlphaStable'
        continuous-leaf distribution.
      - ``run_cc._use_rdc`` (bool, default False): use RDC-based structure learning
        instead of the default G-test splitting.
      - ``run_cc._rdc_threshold`` (float, default 0.3): RDC dependency threshold.

    When the Julia classifier emits joint log-likelihood columns (CC-A^RDC dual
    metrics), they are stashed on ``run_cc._last_ll`` as a dict for the driver to read.
    """
    import subprocess
    import tempfile
    import pandas as pd

    examples_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Build train/test DataFrames with raw features (not one-hot)
    cont_dim = split['X_cont_train'].shape[1]
    cont_cols = [f'cont_{i}' for i in range(cont_dim)]

    has_discrete = split.get('X_disc_raw_train') is not None
    if has_discrete:
        disc_dim = split['X_disc_raw_train'].shape[1]
        disc_cols = [f'disc_{i}' for i in range(disc_dim)]
        train_features = np.column_stack([split['X_cont_train'], split['X_disc_raw_train']])
        test_features = np.column_stack([split['X_cont_test'], split['X_disc_raw_test']])
    else:
        disc_cols = []
        train_features = split['X_cont_train']
        test_features = split['X_cont_test']

    feature_cols = cont_cols + disc_cols

    train_df = pd.DataFrame(train_features, columns=feature_cols)
    train_df['target'] = split['y_train']
    test_df = pd.DataFrame(test_features, columns=feature_cols)
    test_df['target'] = split['y_test']

    # Save to temp CSV files
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f_train:
        train_path = f_train.name
        train_df.to_csv(train_path, index=False)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f_test:
        test_path = f_test.name
        test_df.to_csv(test_path, index=False)

    output_path = os.path.join(
        examples_dir, 'results', 'predictions',
        f'cc_{getattr(run_cc, "_current_dataset", "unknown")}_seed{seed}.csv'
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    julia_script = os.path.join(examples_dir, 'run_cc_classifier.jl')
    cc_repo = os.path.join(examples_dir, 'cc_repo')

    minclustersize = getattr(run_cc, '_minclustersize', 50)
    leaftype = getattr(run_cc, '_leaftype', 'Normal')
    use_rdc = getattr(run_cc, '_use_rdc', False)
    rdc_threshold = getattr(run_cc, '_rdc_threshold', 0.3)

    cmd = [
        'julia', '+1.8.5', f'--project={cc_repo}',
        julia_script,
        '--train', train_path,
        '--test', test_path,
        '--output', output_path,
        '--seed', str(seed),
        '--minclustersize', str(minclustersize),
        '--leaftype', str(leaftype),
        '--use-rdc', str(bool(use_rdc)).lower(),
        '--threshold', str(rdc_threshold),
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=1800, cwd=examples_dir,
        )
    finally:
        os.unlink(train_path)
        os.unlink(test_path)

    if result.returncode != 0:
        raise RuntimeError(f"Julia CC failed:\n{result.stdout[-300:]}\n{result.stderr[-300:]}")

    df = pd.read_csv(output_path)
    y_pred = df['y_pred'].values
    y_prob = df['y_prob'].values

    # Stash joint log-likelihood columns (present for CC-A^RDC dual-metric runs)
    ll_cols = ['ll_0', 'll_1', 'log_joint_0', 'log_joint_1']
    if all(c in df.columns for c in ll_cols):
        run_cc._last_ll = {c: df[c].values for c in ll_cols}
    else:
        run_cc._last_ll = None

    return y_pred, y_prob


# ============================================================
# PFC — Probabilistic Flow Circuits (Sidheekh et al., UAI 2023)
# Per-class density estimation + Bayes-rule classification, mirroring run_cc.
# Vendored from github.com/sahilsid/probabilistic-flow-circuits under examples/pfc_repo.
# Best-effort integration: the upstream repo pins torch 1.12; on newer torch the
# EinsumNetwork internals may break. If so, this wrapper raises and the runner
# records the method as FAILED (documented in experiments.md).
# ============================================================

def _pfc_repo_dir():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pfc_repo')


def _build_pfc(num_vars, cfg, seed):
    """Construct a LinearSplineEinsumFlow density model over `num_vars` features."""
    import torch
    from components.spn import Graph
    from models import LinearSplineEinsumFlow

    torch.manual_seed(seed)
    device = torch.device('cpu')

    # Random binary-tree PC structure (RAT-SPN style), one column per feature.
    depth = cfg.get('depth', max(1, int(np.log2(max(num_vars, 2)))))
    graph = Graph.random_binary_trees(
        num_var=num_vars, depth=depth, num_repetitions=cfg.get('num_repetitions', 5))

    class _Cfg:
        pass
    c = _Cfg()
    c.num_vars = num_vars
    c.num_dims = 1
    c.num_input_distributions = cfg.get('num_input_distributions', 10)
    c.num_sums = cfg.get('num_sums', 10)
    c.num_classes = 1
    c.use_em = 0
    c.batch_size = cfg.get('batch_size', 128)
    c.graph = graph
    c.device = device
    c.leaf_config = {'device': device}

    model = LinearSplineEinsumFlow(c).to(device)
    return model


def _train_pfc(model, X, cfg, seed):
    """Fit a PFC density model by maximizing log-likelihood (Adam)."""
    import torch
    torch.manual_seed(seed)
    Xt = torch.tensor(np.asarray(X), dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get('lr', 1e-3))
    epochs = cfg.get('epochs', 100)
    bs = cfg.get('batch_size', 128)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            batch = Xt[perm[i:i + bs]]
            if len(batch) < 2:
                continue
            ll = model(batch).mean()
            loss = -ll
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def _pfc_loglik(model, X):
    """Per-sample log-likelihood log p(x) under a trained PFC model."""
    import torch
    model.eval()
    Xt = torch.tensor(np.asarray(X), dtype=torch.float32)
    with torch.no_grad():
        ll = model(Xt).squeeze(-1)
    return ll.cpu().numpy()


def run_pfc(split, data, seed):
    """Run PFC as a per-class Bayes classifier.

    Fits one PFC density model per class on the combined (continuous + raw
    discrete) features, then classifies via Bayes' rule, identical in spirit to
    run_cc. Returns (y_pred, y_prob=P(Y=1|X)).
    """
    repo = _pfc_repo_dir()
    if not os.path.isdir(repo):
        raise RuntimeError(
            f"PFC repo not found at {repo}. Clone "
            "github.com/sahilsid/probabilistic-flow-circuits into examples/pfc_repo.")
    if repo not in sys.path:
        sys.path.insert(0, repo)

    cfg = PROBABILISTIC_CONFIGS.get('PFC', {})

    # Combined features (continuous + raw discrete), matching the CC feature set.
    if split.get('X_disc_raw_train') is not None:
        X_train = np.column_stack([split['X_cont_train'], split['X_disc_raw_train']])
        X_test = np.column_stack([split['X_cont_test'], split['X_disc_raw_test']])
    else:
        X_train = split['X_cont_train']
        X_test = split['X_cont_test']
    X_train = np.asarray(X_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_train = np.asarray(split['y_train'])
    num_vars = X_train.shape[1]

    idx0, idx1 = np.where(y_train == 0)[0], np.where(y_train == 1)[0]
    prior0 = len(idx0) / len(y_train)
    prior1 = len(idx1) / len(y_train)

    m0 = _train_pfc(_build_pfc(num_vars, cfg, seed), X_train[idx0], cfg, seed)
    m1 = _train_pfc(_build_pfc(num_vars, cfg, seed), X_train[idx1], cfg, seed)

    ll0 = _pfc_loglik(m0, X_test)
    ll1 = _pfc_loglik(m1, X_test)
    ll0 = np.where(np.isfinite(ll0), ll0, -1e10)
    ll1 = np.where(np.isfinite(ll1), ll1, -1e10)

    log_joint0 = ll0 + np.log(prior0 + 1e-12)
    log_joint1 = ll1 + np.log(prior1 + 1e-12)
    log_max = np.maximum(log_joint0, log_joint1)
    denom = log_max + np.log(np.exp(log_joint0 - log_max) + np.exp(log_joint1 - log_max))
    y_prob = np.clip(np.exp(log_joint1 - denom), 0.0, 1.0)
    y_pred = (y_prob > 0.5).astype(int)

    return y_pred, y_prob
