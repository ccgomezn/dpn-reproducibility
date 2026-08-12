"""Train-fold-only feature-grouping (structure learning) for structured DPN.

Groups are learned WITHIN type (continuous features clustered separately from
discrete features) so every group node keeps a single kernel (RBF / Cosine).
Everything here is deterministic given ``seed`` and sees train-fold data only.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def disc_group_col_ranges(group_features: List[str], spec: dict) -> Dict[str, Tuple[int, int]]:
    """Map discrete feature names -> their (start, width) one-hot column block.

    The one-hot layout of ``X_disc`` is fixed by ``spec['full_disc_vocab']``:
    feature ``f`` occupies a contiguous block of width ``len(full_disc_vocab[f])``,
    and blocks are laid out in ``spec['disc_features']`` order (cumulative widths).
    A group over a subset of discrete features must therefore report ABSOLUTE
    offsets into ``X_disc`` (cumulative over all preceding disc_features), not
    offsets relative to the subset.

    Returns an ordered dict keyed in ``spec['disc_features']`` order (only the
    requested features), each value ``(start, width)``.
    """
    disc_features = list(spec['disc_features'])
    vocab = spec['full_disc_vocab']
    wanted = set(group_features)
    unknown = wanted - set(disc_features)
    if unknown:
        raise KeyError(f"features not in spec['disc_features']: {sorted(unknown)}")

    ranges: Dict[str, Tuple[int, int]] = {}
    start = 0
    for f in disc_features:
        width = len(vocab[f])
        if f in wanted:
            ranges[f] = (start, width)
        start += width
    return ranges


def cont_dependency_matrix(X_cont: np.ndarray) -> np.ndarray:
    """|Spearman rho| dependency matrix for continuous columns.

    Shape (d, d), symmetric, diagonal 1.0, entries in [0, 1]. Any pair whose
    correlation is undefined (e.g. a constant column) is coerced to 0.0.
    """
    X = np.asarray(X_cont, dtype=float)
    n, d = X.shape
    # Spearman = Pearson on column ranks. Rank each column independently.
    ranks = np.apply_along_axis(_rankdata_average, 0, X)
    M = np.eye(d, dtype=float)
    for i in range(d):
        for j in range(i + 1, d):
            r = _abs_pearson(ranks[:, i], ranks[:, j])
            M[i, j] = M[j, i] = r
    return M


def _rankdata_average(a: np.ndarray) -> np.ndarray:
    """Average-rank transform (ties share the mean of their rank positions)."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind='mergesort')
    ranks = np.empty(len(a), dtype=float)
    sorted_a = a[order]
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # 1-based average rank
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def _abs_pearson(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    yc = y - y.mean()
    denom = np.sqrt((xc * xc).sum() * (yc * yc).sum())
    if denom == 0.0:
        return 0.0
    r = float((xc * yc).sum() / denom)
    if not np.isfinite(r):
        return 0.0
    return abs(r)


def disc_dependency_matrix(X_disc_raw: np.ndarray) -> np.ndarray:
    """Bias-corrected Cramér's V dependency matrix for discrete columns.

    ``X_disc_raw`` is (n, d) integer codes, one column per discrete feature.
    Shape (d, d), symmetric, diagonal 1.0, entries in [0, 1].
    """
    X = np.asarray(X_disc_raw)
    n, d = X.shape
    M = np.eye(d, dtype=float)
    for i in range(d):
        for j in range(i + 1, d):
            v = _cramers_v(X[:, i], X[:, j])
            M[i, j] = M[j, i] = v
    return M


def _cramers_v(a: np.ndarray, b: np.ndarray) -> float:
    """Bias-corrected Cramér's V between two integer-coded categoricals.

    Uses the Bergsma-Wicher (2013) bias correction.
    """
    a_vals, a_idx = np.unique(a, return_inverse=True)
    b_vals, b_idx = np.unique(b, return_inverse=True)
    r, k = len(a_vals), len(b_vals)
    if r < 2 or k < 2:
        return 0.0
    ct = np.zeros((r, k), dtype=float)
    np.add.at(ct, (a_idx, b_idx), 1.0)
    n = ct.sum()
    row = ct.sum(axis=1, keepdims=True)
    col = ct.sum(axis=0, keepdims=True)
    expected = row @ col / n
    with np.errstate(divide='ignore', invalid='ignore'):
        chi2 = np.nansum(np.where(expected > 0, (ct - expected) ** 2 / expected, 0.0))
    phi2 = chi2 / n
    # Bergsma-Wicher (2013) bias correction.
    phi2_corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    k_corr = k - (k - 1) ** 2 / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    if denom <= 0:
        return 0.0
    v = np.sqrt(phi2_corr / denom)
    if not np.isfinite(v):
        return 0.0
    return float(min(1.0, v))


def _agglomerative_labels(dep: np.ndarray, n_groups: int) -> List[int]:
    """Average-linkage agglomerative clustering on distance = 1 - dep.

    Returns a label per item (0..n_groups-1). Deterministic: ties broken by
    smallest (i, j) cluster-id pair. dep is a symmetric similarity in [0,1].
    """
    d = dep.shape[0]
    if n_groups >= d:
        return list(range(d))
    if n_groups <= 1:
        return [0] * d
    dist = 1.0 - dep
    # active clusters: id -> list of member indices
    clusters: Dict[int, List[int]] = {i: [i] for i in range(d)}

    def cluster_distance(a: List[int], b: List[int]) -> float:
        total = 0.0
        for ia in a:
            for ib in b:
                total += dist[ia, ib]
        return total / (len(a) * len(b))

    while len(clusters) > n_groups:
        ids = sorted(clusters.keys())
        best = None
        best_pair = None
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                ci, cj = ids[x], ids[y]
                dval = cluster_distance(clusters[ci], clusters[cj])
                if best is None or dval < best - 1e-12:
                    best = dval
                    best_pair = (ci, cj)
        ci, cj = best_pair
        clusters[ci] = clusters[ci] + clusters[cj]
        del clusters[cj]

    labels = [0] * d
    for new_label, cid in enumerate(sorted(clusters.keys())):
        for member in clusters[cid]:
            labels[member] = new_label
    return labels


def _groups_from_labels(features: List[str], labels: List[int]) -> List[List[str]]:
    """Group feature names by cluster label, ordered by first-appearance of label."""
    seen: List[int] = []
    for lab in labels:
        if lab not in seen:
            seen.append(lab)
    out: List[List[str]] = []
    for lab in seen:
        members = [features[i] for i in range(len(features)) if labels[i] == lab]
        out.append(members)
    return out


def learn_feature_groups(X_cont, cont_features, X_disc_raw, disc_features,
                         n_groups_cont, n_groups_disc, seed, spec) -> dict:
    """Learn within-type feature groups (train-fold data only) -> StructureSpec.

    Continuous features are clustered on |Spearman| and discrete features on
    Cramer's V, independently. Deterministic given ``seed`` (the clustering
    itself is deterministic; ``seed`` is accepted for signature/leakage
    discipline and to seed any future stochastic linkage). Returns::

        {'groups': [
            {'name', 'features', 'kind', 'col_range'}, ...
        ]}

    continuous col_range = sorted list of X_cont column indices;
    discrete   col_range = {feature: (start, width)} into X_disc.

    Each group also carries the flat integer columns the input router (T20)
    slices with: continuous groups get ``cont_cols`` (== col_range), discrete
    groups get ``disc_cols`` (the one-hot blocks flattened in ``features`` order,
    matching the router's concatenation order). So a StructureSpec from this
    function feeds ``_prepare_inputs_structured`` directly, no adapter.
    """
    np.random.seed(seed)  # discipline: keep any downstream randomness reproducible
    cont_features = list(cont_features)
    disc_features = list(disc_features)
    groups: List[dict] = []

    # --- continuous ---
    if cont_features:
        Xc = np.asarray(X_cont, dtype=float)
        dep_c = cont_dependency_matrix(Xc)
        labels_c = _agglomerative_labels(dep_c, n_groups_cont)
        for gi, members in enumerate(_groups_from_labels(cont_features, labels_c)):
            col_idx = sorted(cont_features.index(f) for f in members)
            groups.append({
                'name': f'cont_g{gi}',
                'features': members,
                'kind': 'continuous',
                'col_range': col_idx,
                # flat integer columns into X_cont for the input router (T20).
                'cont_cols': col_idx,
            })

    # --- discrete ---
    if disc_features:
        Xd = np.asarray(X_disc_raw)
        dep_d = disc_dependency_matrix(Xd)
        labels_d = _agglomerative_labels(dep_d, n_groups_disc)
        for gi, members in enumerate(_groups_from_labels(disc_features, labels_d)):
            col_range = disc_group_col_ranges(members, spec)
            # Flatten the {feature: (start, width)} blocks into contiguous integer
            # columns in the group's `features` order, so they match the one-hot
            # concatenation order the input router (T20) slices with. Load-bearing:
            # the router reads `disc_cols` directly.
            disc_cols: List[int] = []
            for f in members:
                start, width = col_range[f]
                disc_cols.extend(range(start, start + width))
            groups.append({
                'name': f'disc_g{gi}',
                'features': members,
                'kind': 'discrete',
                'col_range': col_range,
                'disc_cols': disc_cols,
            })

    return {'groups': groups}
