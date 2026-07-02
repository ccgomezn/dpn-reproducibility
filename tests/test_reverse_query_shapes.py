"""Shape/contract tests for KDMGraphModel.query reverse inference (E3, Task 40)."""

import os
os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pytest

from kdm.models import KDMGraphModel
from kdm.layers import RBFKernelLayer


def _tiny_single_branch_model(dim_x=3, n_comp=5, dim_y=2):
    """A minimal single-branch graph: one input -> continuous_processed -> target.

    We query the 'continuous_processed' layer, whose c_x lives in feature space.
    """
    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': dim_x, 'dim_y': dim_y,
            'kernel': RBFKernelLayer(sigma=0.7, dim=dim_x, trainable=True),
            'n_comp': n_comp,
        },
        {
            'name': 'target',
            'dim_x': dim_y, 'dim_y': dim_y,
            'kernel': RBFKernelLayer(sigma=0.7, dim=dim_y, trainable=True),
            'n_comp': n_comp,
        },
    ]
    edges = [('continuous_input', 'continuous_processed'),
             ('continuous_processed', 'target')]
    model = KDMGraphModel(
        encoded_size=dim_x, dim_y=dim_y, encoder=None,
        n_comp=n_comp, sigma=0.7, nodes=nodes, edges=edges,
    )
    # Deterministic component init for the continuous_processed layer.
    rng = np.random.RandomState(0)
    c_x = rng.randn(n_comp, dim_x).astype(np.float32)
    c_y = np.eye(dim_y)[np.arange(n_comp) % dim_y].astype(np.float32)
    model.init_components(c_x, c_y, init_sigma=False,
                          node_name='continuous_processed')
    # Init the target layer too (dim_x == dim_y here) so the graph is complete.
    c_xt = rng.randn(n_comp, dim_y).astype(np.float32)
    model.init_components(c_xt, c_y, init_sigma=False, node_name='target')
    return model


def test_query_continuous_returns_density_and_moments():
    model = _tiny_single_branch_model()
    bs = 4
    # Observe continuous_processed input coords {0, 2}; hold out coord 1.
    x_obs = np.zeros((bs, 3), dtype=np.float32)
    x_obs[:, 0] = np.linspace(-1, 1, bs)
    x_obs[:, 2] = 0.3
    observed = {'continuous_processed_input_state': x_obs}

    out = model.query(observed, target_var='coord_1',
                      target_kind='continuous', target_dim=1, n_grid=64)

    assert set(out) >= {'mean', 'var', 'grid', 'density'}
    assert out['mean'].shape == (bs,)
    assert out['var'].shape == (bs,)
    assert out['grid'].shape == (64,)
    assert out['density'].shape == (bs, 64)
    assert np.all(out['var'] > 0)
    # Each row is a proper density over the grid (integrates to ~1).
    dx = out['grid'][1] - out['grid'][0]
    mass = out['density'].sum(axis=1) * dx
    assert np.allclose(mass, 1.0, atol=1e-2)


def test_query_responsibilities_match_forward_component_weights():
    """Regression guard: the reverse query's per-component responsibilities must
    match the FORWARD KDMLayer.call component weighting on the SAME input.

    KDMLayer.call weights component j by comp_w[j] * square(k_j), where
    k_j = exp(-||x - c_x[j]||^2 / (2 sigma^2)) is the RBF kernel. Squaring the
    kernel HALVES the variance, so a component's Gaussian has variance
    sigma^2 / 2 (effective std sigma_eff = sigma / sqrt(2)) -- exactly what
    KDMDenEstModel.get_distrib encodes (scale = sigma / sqrt(2)). The query's
    _rbf_conditional must use that same sigma_eff, otherwise the responsibilities
    (and the predicted conditional mean) are computed against the wrong variance.

    Before the sigma_eff fix this assertion FAILS (the query used variance
    sigma^2, i.e. exp(-dist^2/(2 sigma^2)) instead of the squared kernel
    exp(-dist^2/sigma^2)); after the fix it PASSES.
    """
    import keras

    model = _tiny_single_branch_model()
    layer = model.layers_dict['continuous_processed']
    dim_x = 3
    sigma = float(keras.ops.convert_to_numpy(layer.kernel.sigma))
    sigma = max(sigma, float(layer.kernel.min_sigma))

    c_x = keras.ops.convert_to_numpy(layer.c_x).astype(np.float64)   # (n_comp, dim_x)
    c_w = keras.ops.convert_to_numpy(layer.c_w).astype(np.float64)   # (n_comp,)
    eps = keras.config.epsilon()

    # One observed input vector (all coordinates observed).
    x = np.array([[0.5, -0.3, 0.2]], dtype=np.float64)

    # (i) FORWARD component weights exactly as KDMLayer.call computes them:
    #     comp_w = (|c_w| + eps) / sum ; out = comp_w * square(exp(-dist2/(2 sigma^2)))
    #     then normalized over components.
    comp_w = np.abs(c_w) + eps
    comp_w = comp_w / comp_w.sum()
    dist2 = np.sum((x[:, None, :] - c_x[None, :, :]) ** 2, axis=-1)  # (1, n_comp)
    kernel = np.exp(-dist2 / (2.0 * sigma ** 2))                     # (1, n_comp)
    forward = comp_w[None, :] * np.square(kernel)                    # (1, n_comp)
    forward = forward / forward.sum(axis=1, keepdims=True)

    # (ii) The query's responsibilities with ALL coordinates observed.
    obs_mask = np.ones(dim_x, dtype=bool)
    base = model._rbf_conditional(layer, x, obs_mask, target_dim=0, n_grid=2)
    resp = base['responsibilities']                                  # (1, n_comp)

    assert resp.shape == forward.shape
    # After the fix these agree to ~1e-5 (they disagree before the fix).
    assert np.allclose(resp, forward, atol=1e-5), (
        f"responsibilities {resp} != forward weights {forward}")
    # Responsibilities remain a proper distribution.
    assert np.allclose(resp.sum(axis=1), 1.0, atol=1e-6)


def test_query_discrete_returns_normalized_categorical():
    model = _tiny_single_branch_model()
    bs = 3
    x_obs = np.zeros((bs, 3), dtype=np.float32)
    observed = {'continuous_processed_input_state': x_obs}
    out = model.query(observed, target_var='label',
                      target_kind='discrete', n_grid=0)
    assert out['probs'].shape == (bs, 2)
    assert np.allclose(out['probs'].sum(axis=1), 1.0, atol=1e-5)
    assert out['pred'].shape == (bs,)
    assert set(np.unique(out['pred'])).issubset({0, 1})
