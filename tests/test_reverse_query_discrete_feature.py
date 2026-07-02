"""Discrete-feature reverse query through the Cosine branch (E3, Task 43).

Linchpin: on a synthetic two-feature discrete joint with a KNOWN, hand-computed
conditional, the query recovers it; and the construction is designed so that two
common misimplementations (un-squared cosine, un-masked observation) produce a
DIFFERENT answer (argmax flips), so the test provably discriminates. Plus a
forward-cache accessor contract test and edge-case (zero-norm / bad-width) tests.

The correct math (matching KDMLayer.call and query_discrete_feature):
  responsibilities  r_j ∝ w_j · cos(obs_masked, proto_j)^2   (SQUARED cosine)
  held-out readout  p(x_f=m) ∝ Σ_j r_j · [proto_hat_j[start+m]]_+
where the observation's held-out one-hot block is MASKED (zeroed) before use, and
both observation and prototypes are L2-normalized (the Cosine kernel normalizes
both of its arguments internally).
"""

import os
os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pytest

from kdm.models import KDMGraphModel
from kdm.layers import RBFKernelLayer, CosineKernelLayer


# --- Discriminating synthetic construction --------------------------------
# Feature A (OBSERVED) = one-hot block [0, 3), width 3.
# Feature B (HELD OUT) = one-hot block [3, 5), width 2.  disc_dim = 5.
#
# Prototypes (unnormalized [A0,A1,A2, B0,B1]):
#   2x [4,0,0, 0,1]  -> A strongly at index0, B = 1   (HIGH cos to obs, few comps)
#   3x [1,1,1, 1,0]  -> A spread over all three, B = 0 (MODERATE cos, more comps)
# Observation: A = [1,0,0] (index0), with a held-out B block = [4,0] (=> B0) that
# WOULD LEAK toward B0 if the mask were dropped.
#
# Why this bites:
#   * NOT block-aligned: the observed A pattern does not deterministically fix B;
#     the two B outcomes compete, and SQUARING the cosine reshapes the mixture
#     (it concentrates on the 2 high-similarity B1 comps). Under the CORRECT
#     squared cosine the answer is B1; under an UN-SQUARED (linear) cosine the 3
#     moderate B0 comps out-sum them and the answer flips to B0.
#   * Held-out block NON-ZERO before masking: the raw observation's B block ([4,0])
#     points at B0. If the mask is dropped (un-masked misimplementation) that leaks
#     into the similarity and the answer flips to B0.
_PROTOS = np.array([
    [4, 0, 0, 0, 1],
    [4, 0, 0, 0, 1],
    [1, 1, 1, 1, 0],
    [1, 1, 1, 1, 0],
    [1, 1, 1, 1, 0],
], dtype=np.float32)
_N_COMP = _PROTOS.shape[0]
_A_START, _A_WIDTH = 0, 3
_B_START, _B_WIDTH = 3, 2
# Raw observation: A = index0; held-out B block deliberately non-zero (=> B0).
_RAW_OBS = np.array([[1.0, 0.0, 0.0, 4.0, 0.0]], dtype=np.float32)


def _dual_branch_toy(protos=_PROTOS, n_comp=_N_COMP, disc_dim=5):
    """Minimal dual-branch graph: cont + disc -> target, with fixed discrete
    prototypes (default: the discriminating construction above)."""
    cont_dim, dim_yc, dim_yd = 2, 3, 3
    fan_in = dim_yc * dim_yd
    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {'name': 'discrete_input', 'type': 'input'},
        {'name': 'continuous_processed', 'dim_x': cont_dim, 'dim_y': dim_yc,
         'kernel': RBFKernelLayer(sigma=0.7, dim=cont_dim, trainable=True), 'n_comp': n_comp},
        {'name': 'discrete_processed', 'dim_x': disc_dim, 'dim_y': dim_yd,
         'kernel': CosineKernelLayer(), 'n_comp': n_comp},
        {'name': 'target', 'dim_x': fan_in, 'dim_y': 2,
         'kernel': RBFKernelLayer(sigma=0.7, dim=fan_in, trainable=True), 'n_comp': n_comp},
    ]
    edges = [('continuous_input', 'continuous_processed'),
             ('discrete_input', 'discrete_processed'),
             ('continuous_processed', 'target'),
             ('discrete_processed', 'target')]
    model = KDMGraphModel(encoded_size=cont_dim, dim_y=2, encoder=None,
                          n_comp=n_comp, sigma=0.7, nodes=nodes, edges=edges)
    rng = np.random.RandomState(0)
    cy_d = np.eye(dim_yd)[np.arange(n_comp) % dim_yd].astype(np.float32)
    model.init_components(protos.astype(np.float32), cy_d,
                          init_sigma=False, node_name='discrete_processed')
    model.init_components(rng.randn(n_comp, cont_dim).astype(np.float32),
                          np.eye(dim_yc)[np.arange(n_comp) % dim_yc].astype(np.float32),
                          init_sigma=False, node_name='continuous_processed')
    model.init_components(rng.randn(n_comp, fan_in).astype(np.float32),
                          np.eye(2)[np.arange(n_comp) % 2].astype(np.float32),
                          init_sigma=False, node_name='target')
    return model


def _closed_form_conditional(protos, raw_obs, b_start, b_width,
                             square=True, mask=True):
    """Hand-computed cosine-mixture conditional, INDEPENDENT of the model code.

    Equal mixture weights. Optionally toggles the two load-bearing steps so we can
    show the CORRECT (square=True, mask=True) answer differs from the two
    misimplementations. Returns probs of shape (bs, b_width) summing to 1.
    """
    eps = 1e-6
    n = protos.shape[0]
    w = np.ones(n) / n
    pn = protos / (np.linalg.norm(protos, axis=1, keepdims=True) + eps)
    obs = raw_obs.astype(np.float64).copy()
    if mask:
        obs[:, b_start:b_start + b_width] = 0.0
    on = obs / (np.linalg.norm(obs, axis=1, keepdims=True) + eps)
    sim = on @ pn.T
    resp = w[None, :] * (sim ** 2 if square else np.abs(sim))
    resp = resp / (resp.sum(axis=1, keepdims=True) + eps)
    blk = np.clip(pn[:, b_start:b_start + b_width], 0.0, None)
    p = resp @ blk
    return p / (p.sum(axis=1, keepdims=True) + eps)


def test_cache_forward_returns_all_nodes():
    model = _dual_branch_toy()
    inputs = {'continuous_input': np.zeros((2, 2), dtype=np.float32),
              'discrete_input': np.array([[1, 0, 0, 1, 0],
                                          [0, 1, 0, 0, 1]], dtype=np.float32)}
    cache = model.cache_forward(inputs)
    assert {'continuous_processed', 'discrete_processed', 'target'} <= set(cache)
    assert cache['target'].shape[0] == 2
    # cache_forward exposes the target label posterior p(y|x_obs): shape (bs, 2),
    # rows sum to 1 (it is a valid categorical).
    assert cache['target'].shape[1] == 2
    assert np.allclose(cache['target'].sum(axis=1), 1.0, atol=1e-5)


def test_discrete_feature_query_matches_hand_computed_conditional():
    """The query must reproduce the hand-computed cosine-mixture conditional
    (squared cosine, masked held-out block), to tight tolerance."""
    model = _dual_branch_toy()
    observed = {'continuous_input': np.zeros((1, 2), dtype=np.float32),
                'discrete_input': _RAW_OBS.copy()}
    out = model.query_discrete_feature(observed, block_start=_B_START,
                                       block_width=_B_WIDTH)
    expected = _closed_form_conditional(_PROTOS, _RAW_OBS, _B_START, _B_WIDTH,
                                        square=True, mask=True)
    assert out['probs'].shape == (1, _B_WIDTH)
    assert np.allclose(out['probs'].sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(out['probs'], expected, atol=1e-5)
    # Correct (squared+masked) answer concentrates on B1 (index 1).
    assert out['pred'][0] == 1


def test_query_discriminates_against_unsquared_cosine():
    """Would-fail-under-misimplementation: an UN-SQUARED (linear) cosine gives a
    DIFFERENT answer than the correct squared one (here the argmax even FLIPS from
    B1 to B0). We assert the query matches the squared closed form and differs from
    the linear one by a clear margin."""
    model = _dual_branch_toy()
    observed = {'continuous_input': np.zeros((1, 2), dtype=np.float32),
                'discrete_input': _RAW_OBS.copy()}
    out = model.query_discrete_feature(observed, _B_START, _B_WIDTH)['probs']

    correct = _closed_form_conditional(_PROTOS, _RAW_OBS, _B_START, _B_WIDTH,
                                       square=True, mask=True)
    linear = _closed_form_conditional(_PROTOS, _RAW_OBS, _B_START, _B_WIDTH,
                                      square=False, mask=True)
    # The query implements the SQUARED cosine.
    assert np.allclose(out, correct, atol=1e-5)
    # ... and the linear misimplementation is materially different.
    margin = float(np.abs(correct - linear).max())
    assert margin > 0.1, f"un-squared margin too small to discriminate: {margin}"
    # The discrimination is strong enough to flip the argmax (B1 vs B0).
    assert correct.argmax(1)[0] != linear.argmax(1)[0]


def test_query_discriminates_against_unmasked_observation():
    """Would-fail-under-misimplementation: NOT masking the held-out block leaks the
    (non-zero) held-out one-hot into the similarity and gives a DIFFERENT answer
    (argmax flips from B1 to B0). The masking step is therefore load-bearing."""
    model = _dual_branch_toy()
    observed = {'continuous_input': np.zeros((1, 2), dtype=np.float32),
                'discrete_input': _RAW_OBS.copy()}
    out = model.query_discrete_feature(observed, _B_START, _B_WIDTH)['probs']

    correct = _closed_form_conditional(_PROTOS, _RAW_OBS, _B_START, _B_WIDTH,
                                       square=True, mask=True)
    unmasked = _closed_form_conditional(_PROTOS, _RAW_OBS, _B_START, _B_WIDTH,
                                        square=True, mask=False)
    assert np.allclose(out, correct, atol=1e-5)
    margin = float(np.abs(correct - unmasked).max())
    assert margin > 0.1, f"un-masked margin too small to discriminate: {margin}"
    assert correct.argmax(1)[0] != unmasked.argmax(1)[0]
    # Sanity: the raw (unmasked) query input DID carry non-zero mass in the block,
    # so masking is genuinely doing work.
    assert _RAW_OBS[0, _B_START:_B_START + _B_WIDTH].sum() > 0


def test_use_label_is_documented_no_op():
    """use_label is a documented NO-OP (FIX 1): the discrete branch's c_y is a PCA
    projection, not class amplitudes, and the target-layer class amplitudes do not
    map 1:1 to these components. Passing use_label must NOT change the result and
    must record _last_label_conditioned == False."""
    model = _dual_branch_toy()
    observed = {'continuous_input': np.zeros((1, 2), dtype=np.float32),
                'discrete_input': _RAW_OBS.copy()}
    out_none = model.query_discrete_feature(observed, _B_START, _B_WIDTH)
    assert model._last_label_conditioned is False
    out_lab = model.query_discrete_feature(observed, _B_START, _B_WIDTH,
                                           use_label=np.array([1]))
    assert model._last_label_conditioned is False
    # Documented no-op: identical output with or without use_label.
    assert np.allclose(out_none['probs'], out_lab['probs'], atol=1e-9)
    assert np.allclose(out_lab['probs'].sum(axis=1), 1.0, atol=1e-5)


def test_zero_norm_observation_falls_back_to_uniform():
    """FIX 3 edge case: a row whose masked observation is all-zeros (zero norm)
    has no evidence -> the query returns a UNIFORM categorical over the block so
    the row still sums to 1 (instead of an all-zero, sum-0 row)."""
    model = _dual_branch_toy()
    # Row 0: only the held-out block is non-zero -> after masking it is all-zeros.
    # Row 1: a normal observation for contrast.
    x_disc = np.array([[0.0, 0.0, 0.0, 1.0, 0.0],   # everything zero once masked
                       [1.0, 0.0, 0.0, 0.0, 0.0]],  # normal
                      dtype=np.float32)
    observed = {'continuous_input': np.zeros((2, 2), dtype=np.float32),
                'discrete_input': x_disc}
    out = model.query_discrete_feature(observed, _B_START, _B_WIDTH)
    # Every row sums to 1 (the contract).
    assert np.allclose(out['probs'].sum(axis=1), 1.0, atol=1e-5)
    # The zero-evidence row is uniform over the width-2 block.
    assert np.allclose(out['probs'][0], np.full(_B_WIDTH, 1.0 / _B_WIDTH), atol=1e-5)
    # The normal row is NOT forced uniform.
    assert not np.allclose(out['probs'][1], np.full(_B_WIDTH, 1.0 / _B_WIDTH), atol=1e-3)


def test_zero_width_block_raises():
    """FIX 3 edge case: block_width == 0 (and negative/None) raises a clear
    ValueError rather than crashing with an opaque argmax/division error."""
    model = _dual_branch_toy()
    observed = {'continuous_input': np.zeros((1, 2), dtype=np.float32),
                'discrete_input': _RAW_OBS.copy()}
    with pytest.raises(ValueError):
        model.query_discrete_feature(observed, block_start=_B_START, block_width=0)
    with pytest.raises(ValueError):
        model.query_discrete_feature(observed, block_start=_B_START, block_width=-1)


def test_disc_block_spans_layout():
    """disc_block_spans must reproduce the contiguous one-hot block layout that
    preprocessing._transform_onehot builds from the (stable full-data) vocab."""
    from experiment_utils.data_loaders import load_dataset
    from experiment_utils.reverse_inference import disc_block_spans
    try:
        load_dataset('heart_disease')
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"heart_disease unavailable: {e}")
    spans = disc_block_spans('heart_disease')
    names = [s['name'] for s in spans]
    assert names[0] == 'sex'
    # Blocks are contiguous and non-overlapping: each start == prev start+width.
    exp_start = 0
    for s in spans:
        assert s['start'] == exp_start
        assert s['width'] >= 1
        exp_start += s['width']


@pytest.mark.slow
def test_run_kdm_reverse_discrete_feature_end_to_end():
    """End-to-end: train a real KDM on heart_disease and answer the held-out
    discrete-FEATURE reverse query p(x_f | x_{d\\f}); accuracy/NLL must be
    finite (slow)."""
    from experiment_utils.reverse_inference import (
        run_kdm_reverse_discrete_feature, held_out_features,
    )
    from experiment_utils.kdm_runner import (
        create_kdm_model, initialize_components, train_kdm,
    )
    from experiment_utils.data_loaders import load_dataset, split_data
    try:
        data = load_dataset('heart_disease')
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"heart_disease unavailable: {e}")
    split = split_data(data, seed=42)
    disc_dim = split['X_disc_train'].shape[1]
    model, config = create_kdm_model('heart_disease', data['cont_dim'], disc_dim)
    initialize_components(model, split, config, seed=42)
    train_kdm(model, split, config, verbose=0)
    target = [t for t in held_out_features('heart_disease')
              if t['kind'] == 'discrete_feature'][0]
    out = run_kdm_reverse_discrete_feature(
        'heart_disease', split, config, target, 42, model=model)
    assert np.isnan(out['rmse'])   # RMSE columns are NaN for discrete rows
    assert np.isfinite(out['accuracy'])
    assert np.isfinite(out['nll'])
    assert 0.0 <= out['accuracy'] <= 1.0
