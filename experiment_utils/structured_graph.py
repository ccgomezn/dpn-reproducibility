"""Structured (learned-topology) DPN graph builder + group-aware input router.

Instead of the flat {all continuous}(x){all discrete}->label topology, each
feature GROUP becomes its own KDM input+processed node (RBF for continuous
groups, Cosine for discrete groups), and the processed group nodes are merged
PAIRWISE toward the target to keep the Cartesian merge dimension small.

Slicing contract (data_loaders.split_data):
  * A continuous group over a subset of spec['cont_features'] maps to the
    matching 1:1 columns of X_cont (feature order).
  * A discrete group over a subset of spec['disc_features'] maps to the
    contiguous one-hot COLUMN RANGES in X_disc, where feature f occupies
    [start, start+len(full_disc_vocab[f])) with starts = cumulative widths in
    spec['disc_features'] order.
"""

import os
os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np


def disc_column_ranges(spec):
    """Map each discrete feature -> its [start, end) one-hot column range in
    X_disc, from cumulative full_disc_vocab widths in spec['disc_features']
    order."""
    ranges = {}
    start = 0
    for f in spec['disc_features']:
        width = len(spec['full_disc_vocab'][f])
        ranges[f] = (start, start + width)
        start += width
    return ranges


def _cont_column_index(spec):
    """Map each continuous feature -> its column index in X_cont (1:1 order)."""
    return {f: i for i, f in enumerate(spec['cont_features'])}


def group_feature_slice(group, split, spec, fold):
    """Extract the (n, group_dim_x) array for one group from a split fold.

    Args:
        group: dict with 'features' and 'kind' in {'continuous','discrete'}.
        split: split_data() output.
        spec: data['spec'].
        fold: 'train' or 'test'.

    Returns:
        np.float32 array of the group's feature columns.
    """
    kind = group['kind']
    if kind == 'continuous':
        cont_idx = _cont_column_index(spec)
        cols = [cont_idx[f] for f in group['features']]
        block = split[f'X_cont_{fold}'][:, cols]
    elif kind == 'discrete':
        ranges = disc_column_ranges(spec)
        col_list = []
        for f in group['features']:
            s, e = ranges[f]
            col_list.extend(range(s, e))
        block = split[f'X_disc_{fold}'][:, col_list]
    else:
        raise ValueError(
            f"group '{group['name']}' has unsupported kind {kind!r} "
            "(expected 'continuous' or 'discrete')")
    return np.asarray(block, dtype=np.float32)


def group_dim_x(group, spec):
    """Number of input columns a group node consumes (RBF: #cont features;
    Cosine: sum of one-hot widths)."""
    if group['kind'] == 'continuous':
        return len(group['features'])
    if group['kind'] == 'discrete':
        ranges = disc_column_ranges(spec)
        return int(sum(ranges[f][1] - ranges[f][0] for f in group['features']))
    raise ValueError(f"unsupported kind {group['kind']!r}")


def prepare_structured_inputs(structure_spec, split, spec):
    """Build per-group input dicts keyed by '<group name>_input'.

    Returns:
        (train_inputs, test_inputs): dicts group_input_name -> np.float32 array.
    """
    train_inputs, test_inputs = {}, {}
    for group in structure_spec['groups']:
        key = f"{group['name']}_input"
        train_inputs[key] = group_feature_slice(group, split, spec, 'train')
        test_inputs[key] = group_feature_slice(group, split, spec, 'test')
    return train_inputs, test_inputs


from kdm.layers import RBFKernelLayer, CosineKernelLayer


def merge_input_dim(group_dims, merge_dim_y=None):
    """Largest single Cartesian merge width along a LEFT-FOLD pairwise chain.

    The structured graph merges groups pairwise, but each intermediate merge
    node OUTPUTS ``merge_dim_y`` (not the running product): its own dim_x is a
    Cartesian of its two parents, yet its dim_y (what it feeds downstream) is
    collapsed back to ``merge_dim_y``. So the true per-merge input widths are:

        merge_1 = d0 * d1
        merge_2 = merge_dim_y * d2
        merge_3 = merge_dim_y * d3
        ...
        target  = merge_dim_y * d_last

    and the cap we care about is the MAX of those, NOT the compounding product.
    This is what keeps the join from re-inflating to the flat d_c*d_d blow-up;
    for [4,4,4] with merge_dim_y=4 it is max(16, 16) = 16, well under 64.

    ``merge_dim_y`` defaults to ``group_dims[0]`` (the structured_group_dim the
    builder uses for its merge nodes) when not given.
    """
    dims = [int(d) for d in group_dims]
    if len(dims) <= 1:
        return dims[0] if dims else 0
    m = int(merge_dim_y) if merge_dim_y is not None else dims[0]
    widths = [dims[0] * dims[1]]           # first merge fuses two raw groups
    for d in dims[2:]:                     # each later merge fuses collapsed x group
        widths.append(m * d)
    return max(widths)


def _proc_node(group, config, spec):
    """One processed KDM node for a group (RBF cont / Cosine disc)."""
    dim_x = group_dim_x(group, spec)
    dim_y = int(group.get('dim_y') or config['structured_group_dim'])
    if group['kind'] == 'continuous':
        kernel = RBFKernelLayer(sigma=1.0, dim=dim_x, trainable=True)
    elif group['kind'] == 'discrete':
        kernel = CosineKernelLayer()
    else:
        raise ValueError(f"unsupported kind {group['kind']!r}")
    return {
        'name': f"{group['name']}_proc",
        'dim_x': dim_x, 'dim_y': dim_y,
        'kernel': kernel,
        'n_comp': config.get('n_comp_group', config['n_comp_target']),
        'l1_act': config['l1_act'], 'l1_y': config['l1_y'], 'l1_x': config['l1_x'],
        'generative': config.get('generative_branch', 0.),
    }


def build_structured_graph(structure_spec, config, num_classes, spec):
    """Build a structured DPN graph: per-group input+processed nodes, then a
    LEFT-FOLD pairwise merge chain of the processed nodes into the target.

    Merge policy (design section 3 / 6.3): to keep the Cartesian merge small we
    merge the processed group nodes PAIRWISE rather than one-shot. With processed
    nodes p_0..p_{G-1}, the running-intermediate chain is:
        merge_1 = p_0 x p_1
        merge_2 = merge_1 x p_2
        ...
        target  = merge_{G-2} x p_{G-1}   (target is the LAST fold)
    Each merge node OUTPUTS merge_dim_y (= structured_group_dim), so the running
    input never compounds into the full product. There are G-2 named 'merge_i'
    intermediates and the target fuses the last intermediate with the last
    processed node. For G==2 both processed nodes feed target directly (no
    intermediate); for G==1 the single processed node feeds target directly.

    Returns:
        (nodes, edges) with 'target' appended LAST (final-node contract).
    """
    groups = structure_spec['groups']
    nodes = []
    edges = []

    # Input + processed node per group.
    proc_names = []
    for g in groups:
        nodes.append({'name': f"{g['name']}_input", 'type': 'input'})
        proc = _proc_node(g, config, spec)
        nodes.append(proc)
        edges.append((f"{g['name']}_input", proc['name']))
        proc_names.append(proc['name'])

    group_dims = [int(g.get('dim_y') or config['structured_group_dim'])
                  for g in groups]

    H = config.get('n_comp_merge', config['n_comp_target'])

    def _merge_node(name, dim_x, dim_y):
        return {
            'name': name, 'dim_x': dim_x, 'dim_y': dim_y,
            'kernel': RBFKernelLayer(sigma=1.0, dim=dim_x, trainable=True),
            'n_comp': H,
            'l1_act': config['l1_act_target'], 'l1_y': config['l1_y_target'],
            'l1_x': config['l1_x_target'],
            'generative': config.get('generative', 0.),
        }

    merge_dim_y = int(config['structured_group_dim'])

    if len(proc_names) == 1:
        # Single group -> straight to target.
        target_dim_x = group_dims[0]
        merge_parents = [proc_names[0]]
    elif len(proc_names) == 2:
        # Two groups -> both feed target directly (target IS the merge).
        target_dim_x = group_dims[0] * group_dims[1]
        merge_parents = [proc_names[0], proc_names[1]]
    else:
        # >2 groups: left-fold pairwise into merge_i, target fuses last pair.
        running_name = proc_names[0]
        running_dim = group_dims[0]
        merge_i = 0
        # Fold in all but the LAST processed node into merge intermediates.
        for k in range(1, len(proc_names) - 1):
            merge_i += 1
            merged_dim = running_dim * group_dims[k]
            name = f'merge_{merge_i}'
            nodes.append(_merge_node(name, merged_dim, merge_dim_y))
            edges.append((running_name, name))
            edges.append((proc_names[k], name))
            running_name = name
            running_dim = merge_dim_y  # merge node OUTPUTS merge_dim_y
        # Target fuses the running intermediate with the last processed node.
        last = len(proc_names) - 1
        target_dim_x = running_dim * group_dims[last]
        merge_parents = [running_name, proc_names[last]]

    target_node = {
        'name': 'target',
        'dim_x': target_dim_x, 'dim_y': num_classes,
        'kernel': RBFKernelLayer(sigma=1.0, dim=target_dim_x, trainable=True),
        'n_comp': config['n_comp_target'],
        'l1_act': config['l1_act_target'], 'l1_y': config['l1_y_target'],
        'l1_x': config['l1_x_target'],
        'generative': config.get('generative', 0.),
    }
    for p in merge_parents:
        edges.append((p, 'target'))
    nodes.append(target_node)  # target LAST (final-node contract)
    return nodes, edges


import keras as _keras
import numpy as _np2
import networkx as _nx
from sklearn.decomposition import PCA as _PCA
from sklearn.cluster import KMeans as _KMeans
from sklearn.metrics import pairwise_distances as _pairwise_distances

from kdm.models import KDMGraphModel
from kdm.layers import KDMLayer as _KDMLayer

from .configs import DATASET_CONFIGS


def create_structured_kdm_model(dataset_name, data, structure_spec,
                                config_overrides=None, num_classes=2):
    """Build a structured KDM graph model (mirrors kdm_runner.create_kdm_model).

    Uses build_structured_graph over data['spec'] so group nodes get the right
    dim_x from the feature-slice layout. structured_group_dim defaults to 4 if
    absent from config.

    Returns:
        (model, config_used).
    """
    config = DATASET_CONFIGS[dataset_name].copy()
    if config_overrides:
        config.update(config_overrides)
    config.setdefault('structured_group_dim', 4)

    nodes, edges = build_structured_graph(
        structure_spec, config, num_classes=num_classes, spec=data['spec'])

    model = KDMGraphModel(
        encoded_size=2,
        dim_y=num_classes,
        encoder=None,
        n_comp=config.get('n_comp_target', 35),
        sigma=1.0,
        nodes=nodes,
        edges=edges,
    )
    return model, config


def _init_group_node(model, node_name, X_group, seed, rng):
    """Data-driven init for one group processed node from its feature slice:
    c_x = KMeans-selected sample rows, c_y = unit-norm PCA of those rows padded
    to dim_y. Uses train-fold group columns only."""
    layer = model.layers_dict[node_name]
    n_comp = layer.n_comp
    dim_y = layer.dim_y
    n_init = min(n_comp * 2, len(X_group))
    idx = rng.choice(len(X_group), n_init, replace=False)

    pca = _PCA(n_components=min(dim_y, X_group.shape[1]))
    y_init = pca.fit_transform(X_group[idx])
    if y_init.shape[1] < dim_y:
        y_init = _np2.hstack(
            [y_init, rng.randn(n_init, dim_y - y_init.shape[1]) * 0.1])
    # Degenerate-sample guard: a low-cardinality / heavily-skewed discrete
    # group (e.g. German Credit's A10, ~91% one category) can have its random
    # `idx` draw collapse to a single category, making every selected row
    # identical. PCA on a zero-variance sample returns all-zero components for
    # every row, and normalizing 0/(0+eps) silently keeps them at exactly zero
    # instead of unit length -- a degenerate c_y that destabilizes training
    # downstream (confirmed: causes NaN loss within 1-2 SGD steps on the
    # German published-structure smoke, task 82). Replace any (near-)zero-norm
    # row with a random unit vector before normalizing, the same fallback
    # already used to pad PCA components short of dim_y above.
    row_norms = _np2.linalg.norm(y_init, axis=1)
    degenerate = row_norms < 1e-8
    if _np2.any(degenerate):
        y_init[degenerate] = rng.randn(int(degenerate.sum()), dim_y)
    y_init = y_init / (_np2.linalg.norm(y_init, axis=1, keepdims=True) + 1e-8)

    if n_init > n_comp:
        km = _KMeans(n_clusters=n_comp, random_state=seed, n_init=10)
        km.fit(X_group[idx])
        dists = _pairwise_distances(X_group[idx], km.cluster_centers_)
        closest = _np2.argmin(dists, axis=0)
        cx_final = X_group[idx][closest]
        cy_final = y_init[closest]
    else:
        cx_final = X_group[idx]
        cy_final = y_init

    is_rbf = hasattr(layer.kernel, 'sigma')
    model.init_components(
        cx_final.astype(_np2.float32), cy_final.astype(_np2.float32),
        init_sigma=is_rbf, sigma_mult=0.2, node_name=node_name)


def _parent_cy(model, name):
    """Return (parents, cys) for a merge/target node -- its parents' initialized
    c_y arrays in the SAME order the forward pass consumes them.

    The forward pass (KDMGraphModel.call / cache_forward) builds a node's input
    as ``cartesian_product([out(p) for p in graph.predecessors(name)])``. So the
    parent order that defines the node's true input space is exactly
    ``list(model.graph.predecessors(name))``. Each parent's initialized c_y rows
    (shape [n_parent, dim_y_parent]) are the component representatives that feed
    downstream, so they span the parent's output activation space.
    """
    parents = list(model.graph.predecessors(name))
    cys = [_np2.asarray(_keras.ops.convert_to_numpy(model.layers_dict[p].c_y),
                        dtype=_np2.float64)
           for p in parents]
    return parents, cys


def _outer_product_seeds(cys, n_target, dim_x, rng):
    """Build candidate c_x rows as flattened Cartesian outer products of the
    parents' c_y rows, matching utils.cartesian_product's index layout.

    For two parents with c_y arrays c1 (n1, d1) and c2 (n2, d2), the true input
    space element for the component pair (i, j) is
    ``outer(c1[i], c2[j]).reshape(d1*d2)`` -- the flat feature at index
    ``i_axis*d2 + j_axis`` equals ``c1[i, i_axis] * c2[j, j_axis]`` (exactly the
    reshape done by cartesian_product with the FIRST parent as the outer axis).
    Chains of >2 parents fold the same way. The result has EXACTLY dim_x columns
    -- no padding, no noise -- so raising structured_group_dim scales the seed's
    real dimensionality instead of drowning it in noise.

    Samples up to ``n_target`` random parent-row combinations (all of them when
    the full grid is smaller) and returns an (m, dim_x) array.
    """
    counts = [c.shape[0] for c in cys]
    total = 1
    for n in counts:
        total *= n
    m = min(n_target, total)
    if total <= n_target:
        flat_idx = _np2.arange(total)
    else:
        flat_idx = rng.choice(total, size=m, replace=False)
    seeds = _np2.empty((len(flat_idx), dim_x), dtype=_np2.float64)
    for row, fi in enumerate(flat_idx):
        # Decode fi into per-parent row indices (first parent = most significant
        # axis, matching cartesian_product's left-fold reshape order).
        idxs = []
        rem = int(fi)
        for n in reversed(counts):
            idxs.append(rem % n)
            rem //= n
        idxs = list(reversed(idxs))
        vec = cys[0][idxs[0]]
        for p in range(1, len(cys)):
            vec = _np2.outer(vec, cys[p][idxs[p]]).reshape(-1)
        seeds[row] = vec
    assert seeds.shape[1] == dim_x, (seeds.shape[1], dim_x)
    return seeds


def initialize_structured_components(model, split, structure_spec, spec,
                                     config, num_classes, seed=42):
    """Initialize a structured KDM model's components (mirrors kdm_runner
    initialize_components but per-group + generic merge/target).

    Steps:
      1. Each '<g>_proc' node: init from that group's train-fold feature slice.
      2. Any 'merge_i' intermediate: c_x seeded from the flattened OUTER PRODUCT
         of its parents' initialized c_y rows (its true input space IS the
         Cartesian of its parents' output activations), so the seed's real
         dimensionality scales with structured_group_dim -- no noise padding.
         c_y stays random unit vectors (its output is learned); sigma is
         data-driven from the outer-product seeds.
      3. 'target': c_x from the same outer-product-of-parents' c_y construction;
         c_y = eye(K)[y] class amplitudes (UNCHANGED).

    Nodes are processed in topological_sort order so every parent's c_y is
    already initialized before its child's seed is built.
    """
    rng = _np2.random.RandomState(seed)
    y_train = split['y_train']

    # 1. Group processed nodes.
    for g in structure_spec['groups']:
        X_group = group_feature_slice(g, split, spec, 'train')
        _init_group_node(model, f"{g['name']}_proc", X_group, seed, rng)

    proc_names = {f"{g['name']}_proc" for g in structure_spec['groups']}

    # 2. Merge intermediates: c_x = outer product of parents' initialized c_y.
    for name in _nx.topological_sort(model.graph):
        layer = model.layers_dict.get(name)
        if not isinstance(layer, _KDMLayer):
            continue
        if name in proc_names or name == 'target':
            continue
        n_comp_i = layer.n_comp
        dim_x_i = layer.dim_x
        dim_y_i = layer.dim_y

        _, cys = _parent_cy(model, name)
        cx = _outer_product_seeds(cys, n_comp_i * 2, dim_x_i, rng)
        cx = cx / (_np2.linalg.norm(cx, axis=1, keepdims=True) + 1e-8)
        if len(cx) > n_comp_i:
            km_i = _KMeans(n_clusters=n_comp_i, random_state=seed, n_init=10)
            km_i.fit(cx)
            dists_i = _pairwise_distances(cx, km_i.cluster_centers_)
            cx_final = cx[_np2.argmin(dists_i, axis=0)]
        else:
            cx_final = cx[:n_comp_i]
        cy = rng.randn(len(cx_final), dim_y_i)
        cy = cy / (_np2.linalg.norm(cy, axis=1, keepdims=True) + 1e-8)
        model.init_components(
            cx_final.astype(_np2.float32), cy.astype(_np2.float32),
            init_sigma=True, sigma_mult=0.2, node_name=name)

    # 3. Target node: c_x = outer product of its parents' c_y rows (its true
    #    input space, exactly dim_x wide -- no concat/PCA/pad); class amplitudes
    #    from eye(K)[y]. Candidate rows are outer-product combinations (not data
    #    rows), so each is paired with a label sampled from y_train's empirical
    #    distribution, keeping c_y = eye(K)[y] one-hot amplitudes.
    target = model.layers_dict['target']
    n_comp_t = target.n_comp
    dim_x_t = target.dim_x

    _, cys_t = _parent_cy(model, 'target')
    combined = _outer_product_seeds(cys_t, n_comp_t * 2, dim_x_t, rng)
    combined = combined / (_np2.linalg.norm(combined, axis=1, keepdims=True) + 1e-8)
    if len(combined) > n_comp_t:
        km_t = _KMeans(n_clusters=n_comp_t, random_state=seed, n_init=10)
        km_t.fit(combined)
        dists_t = _pairwise_distances(combined, km_t.cluster_centers_)
        combined_final = combined[_np2.argmin(dists_t, axis=0)]
    else:
        combined_final = combined[:n_comp_t]
    y_pick = y_train[rng.choice(len(y_train), len(combined_final), replace=True)]
    y_final = _np2.eye(num_classes)[y_pick]
    model.init_components(
        combined_final.astype(_np2.float32), y_final.astype(_np2.float32),
        init_sigma=True, sigma_mult=0.2, node_name='target')


# --- Task 80: German Credit published causal structure -----------------------
# Source: Zonneveldt, Korb & Nicholson (2010), "Bayesian Network Classifiers for
# the German Credit dataset" (Technical Report 2010/1, Clayton School of IT,
# Monash University). Hand-crafted CAUSAL DAG: 20 evidence attributes feed 6
# named intermediate nodes -> LoanRepaid.
#
# HONESTY / PROVENANCE NOTES:
#   * This is the PUBLISHED hand-crafted causal structure, not a learned one.
#   * It is a technical report (NOT peer-reviewed), and the authors report their
#     own hand-crafted net "performed very poorly" on classification. We include
#     it as a STRUCTURAL comparison point (does a real domain DAG beat a learned
#     grouping?), NOT because we expect it to win.
#   * The paper names 6 intermediate nodes but does not give a clean A1..A20 ->
#     node table for every attribute. The mapping below is our BEST-EFFORT
#     reading of the paper's stated subsets. Attributes whose node assignment we
#     are UNSURE of are flagged inline with "# UNSURE:". They are assigned to the
#     most defensible node so the partition still covers all 20 features exactly
#     once; treat these as a documented judgement call, not ground truth.
#
# German attribute legend (Statlog):
#   A1 status of checking acct (disc)      A2 duration months (cont)
#   A3 credit history (disc)               A4 purpose (disc)
#   A5 credit amount (cont)                A6 savings acct/bonds (disc)
#   A7 present employment since (disc)     A8 installment rate %% income (cont)
#   A9 personal status & sex (disc)        A10 other debtors/guarantors (disc)
#   A11 present residence since (cont)     A12 property (disc)
#   A13 age years (cont)                   A14 other installment plans (disc)
#   A15 housing (disc)                     A16 num existing credits (cont)
#   A17 job (disc)                         A18 num people liable (cont)
#   A19 telephone (disc)                   A20 foreign worker (disc)
#
# Six published intermediate nodes and our attribute assignment:
#   EmploymentQuality          <- A7 (employment since), A17 (job),
#                                 A8 (installment rate, cont; ties income capacity)
#   FinancialStability         <- A1 (checking status), A6 (savings),
#                                 A2 (duration, cont), A5 (credit amount, cont)
#   CreditQuality              <- A3 (credit history), A4 (purpose),
#                                 A14 (other installment plans),
#                                 A16 (num existing credits, cont)
#   Assets                     <- A12 (property), A15 (housing),
#                                 A11 (residence since, cont)   # UNSURE: residence
#                                 # tenure read as an asset/stability proxy
#   IndividualCreditWorthiness <- A10 (other debtors/guarantors)  # UNSURE: could
#                                 # sit under CreditQuality; kept separate per the
#                                 # paper's distinct worthiness node
#   Personal                   <- A9 (personal status & sex), A13 (age, cont),
#                                 A18 (people liable, cont), A19 (telephone),
#                                 A20 (foreign worker)

_GERMAN_CONT = {'A2', 'A5', 'A8', 'A11', 'A13', 'A16', 'A18'}
_GERMAN_DISC = {'A1', 'A3', 'A4', 'A6', 'A7', 'A9', 'A10',
                'A12', 'A14', 'A15', 'A17', 'A19', 'A20'}

# The 6 published causal nodes, each as the full (mixed) attribute subset.
_GERMAN_PUBLISHED_NODES = {
    'EmploymentQuality':          ['A7', 'A17', 'A8'],
    'FinancialStability':         ['A1', 'A6', 'A2', 'A5'],
    'CreditQuality':              ['A3', 'A4', 'A14', 'A16'],
    'Assets':                     ['A12', 'A15', 'A11'],
    'IndividualCreditWorthiness': ['A10'],
    'Personal':                   ['A9', 'A13', 'A18', 'A19', 'A20'],
}


def german_published_structure(default_dim_y=4):
    """Return the fixed StructureSpec for the German published causal grouping.

    Each of the 6 published mixed nodes is within-type-split into a continuous
    sub-node (RBF) and a discrete sub-node (Cosine) so every graph node keeps a
    single kernel. The spec carries ONLY 'groups'; the downstream
    build_structured_graph performs a PAIRWISE hierarchical merge over these
    groups, so the join never re-inflates to a one-shot Cartesian over all ~11
    group nodes (design section 3 / decision 3). ``default_dim_y`` is kept small
    for the same reason.

    Args:
        default_dim_y: per-group output dim (kept small to control the merge).

    Returns:
        StructureSpec dict: {'groups': [...], 'provenance': 'german_published'}.
    """
    groups = []
    for node_name, feats in _GERMAN_PUBLISHED_NODES.items():
        cont_feats = [f for f in feats if f in _GERMAN_CONT]
        disc_feats = [f for f in feats if f in _GERMAN_DISC]
        if cont_feats:
            groups.append({'name': f'{node_name}_cont', 'features': cont_feats,
                           'kind': 'continuous', 'dim_y': default_dim_y})
        if disc_feats:
            groups.append({'name': f'{node_name}_disc', 'features': disc_feats,
                           'kind': 'discrete', 'dim_y': default_dim_y})
    return {'groups': groups, 'provenance': 'german_published'}
