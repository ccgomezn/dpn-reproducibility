"""LINCHPIN: KDMGraphModel.query must recover a known closed-form Gaussian
conditional before any real-data reverse-inference run (E3, Task 41).

VARIANCE-CONVENTION CORRECTION (vs the Task-41 brief scaffold)
--------------------------------------------------------------
The brief's ``_closed_form_conditional`` built the ground-truth mixture with
component variance ``sigma^2`` (plain ``sigma``). That predates the Task-40
review, which established that a KDM RBF layer actually represents variance
``sigma^2 / 2`` -- i.e. effective std ``sigma_eff = sigma / sqrt(2)`` -- because
``KDMLayer.call`` weights each component by ``keras.ops.square(k)`` where
``k = exp(-||.||^2 / (2 sigma^2))``. Squaring halves the effective variance, so
the density-bearing Gaussian is ``N(x; c_x[j], sigma_eff^2 I)``. This matches
the framework's reference ``KDMDenEstModel.get_distrib`` (``scale = sigma /
sqrt(2)``) and the ``_rbf_conditional`` used by the (now-correct) query.

Therefore the ground truth below is built with ``sigma_eff = sigma / sqrt(2)``,
NOT plain ``sigma``. Building it with plain ``sigma`` would validate against the
WRONG distribution and falsely fail the correct query (or, if the query were
also mis-set, falsely pass). Because both the ground truth and the query now use
the same ``sigma_eff``, a CORRECT query passes and an INCORRECT one (e.g.
reverting ``_rbf_conditional`` to variance ``sigma^2``) FAILS -- that is the
point of this linchpin.
"""

import os
os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pytest

from kdm.models import KDMGraphModel
from kdm.layers import RBFKernelLayer


def _model_with_prototypes(c_x, c_w, sigma, dim_y=2):
    """Build a single-branch KDM whose continuous_processed layer IS the mixture."""
    n_comp, dim_x = c_x.shape
    nodes = [
        {'name': 'continuous_input', 'type': 'input'},
        {
            'name': 'continuous_processed',
            'dim_x': dim_x, 'dim_y': dim_y,
            'kernel': RBFKernelLayer(sigma=sigma, dim=dim_x, trainable=False),
            'n_comp': n_comp,
        },
        {
            'name': 'target',
            'dim_x': dim_y, 'dim_y': dim_y,
            'kernel': RBFKernelLayer(sigma=sigma, dim=dim_y, trainable=False),
            'n_comp': n_comp,
        },
    ]
    edges = [('continuous_input', 'continuous_processed'),
             ('continuous_processed', 'target')]
    model = KDMGraphModel(
        encoded_size=dim_x, dim_y=dim_y, encoder=None,
        n_comp=n_comp, sigma=sigma, nodes=nodes, edges=edges,
    )
    # Uniform label amplitudes so the label factor is constant (pure density check).
    c_y = np.full((n_comp, dim_y), np.sqrt(1.0 / dim_y), dtype=np.float32)
    model.init_components(c_x.astype(np.float32), c_y, init_sigma=False,
                          node_name='continuous_processed')
    # Complete the graph with a target layer (not queried here).
    model.init_components(np.zeros((n_comp, dim_y), np.float32), c_y,
                          init_sigma=False, node_name='target')
    # Overwrite c_w with the requested mixture weights and pin sigma.
    model.layers_dict['continuous_processed'].c_w.assign(c_w.astype(np.float32))
    model.layers_dict['continuous_processed'].kernel.sigma.assign(np.float32(sigma))
    return model


def _closed_form_conditional(c_x, w, sigma, x0_batch, grid):
    """Exact p(x1 | x0) for p(x) = sum_j w_j N(x; c_x[j], sigma_eff^2 I), 2-D.

    sigma_eff = sigma / sqrt(2) is the variance convention a KDM RBF layer
    actually encodes (squared kernel halves the variance); see module docstring.
    """
    sigma_eff = sigma / np.sqrt(2.0)
    w = w / w.sum()
    # responsibilities from coord 0
    d0 = x0_batch[:, None] - c_x[None, :, 0]                # (bs, n_comp)
    log_r = np.log(w)[None, :] - d0 ** 2 / (2 * sigma_eff ** 2)
    log_r -= log_r.max(axis=1, keepdims=True)
    r = np.exp(log_r); r /= r.sum(axis=1, keepdims=True)    # (bs, n_comp)
    mu1 = c_x[:, 1]
    mean = r @ mu1
    var = r @ (mu1 ** 2 + sigma_eff ** 2) - mean ** 2
    gd = grid[None, None, :] - mu1[None, :, None]
    comp = np.exp(-gd ** 2 / (2 * sigma_eff ** 2)) / (sigma_eff * np.sqrt(2 * np.pi))
    density = np.einsum('bj,ejg->bg', r, comp)
    return mean, var, density


def test_single_gaussian_conditional_exact():
    sigma = 0.5
    sigma_eff = sigma / np.sqrt(2.0)               # KDM squared-kernel convention
    c_x = np.array([[1.3, -0.7]], dtype=np.float64)   # one component
    c_w = np.array([1.0], dtype=np.float64)
    model = _model_with_prototypes(c_x, c_w, sigma)

    bs = 5
    x0 = np.linspace(-2, 2, bs)
    x_state = np.zeros((bs, 2), dtype=np.float32)
    x_state[:, 0] = x0
    grid = np.linspace(-4, 4, 400)

    out = model.query({'continuous_processed_input_state': x_state},
                      target_var='coord_1', target_grid=grid,
                      target_kind='continuous', target_dim=1,
                      layer_name='continuous_processed')

    # Single Gaussian: conditional is N(c_x[0,1], sigma_eff^2) for every row.
    assert np.allclose(out['mean'], c_x[0, 1], atol=1e-3)
    assert np.allclose(out['var'], sigma_eff ** 2, atol=1e-3)


def test_two_component_conditional_matches_closed_form():
    sigma = 0.4
    c_x = np.array([[-1.0, 2.0], [1.5, -1.0]], dtype=np.float64)
    c_w = np.array([0.6, 0.4], dtype=np.float64)
    model = _model_with_prototypes(c_x, c_w, sigma)

    bs = 7
    x0 = np.linspace(-2.5, 2.5, bs)
    x_state = np.zeros((bs, 2), dtype=np.float32)
    x_state[:, 0] = x0
    grid = np.linspace(-5, 5, 600)

    out = model.query({'continuous_processed_input_state': x_state},
                      target_var='coord_1', target_grid=grid,
                      target_kind='continuous', target_dim=1,
                      layer_name='continuous_processed')

    exp_mean, exp_var, exp_density = _closed_form_conditional(
        c_x, c_w, sigma, x0, grid)

    assert np.allclose(out['mean'], exp_mean, atol=1e-3)
    assert np.allclose(out['var'], exp_var, atol=1e-3)
    # Densities agree pointwise (both are the same mixture by construction).
    assert np.max(np.abs(out['density'] - exp_density)) < 1e-3
    # And the queried density integrates to ~1.
    dx = grid[1] - grid[0]
    assert np.allclose(out['density'].sum(axis=1) * dx, 1.0, atol=1e-2)
