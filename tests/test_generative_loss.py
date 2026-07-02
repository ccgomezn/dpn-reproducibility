"""E3b: the generative loss term appears in model.losses when generative>0,
and a tiny end-to-end fit runs. Uses small synthetic arrays, not a full dataset."""

import os
import sys

os.environ["KERAS_BACKEND"] = "torch"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import numpy as np
import keras
import pytest

from experiment_utils.kdm_runner import (
    create_kdm_model, initialize_components, train_kdm,
)


def _tiny_pima_split(seed=42, n=40):
    """A tiny synthetic single-branch split shaped like pima_diabetes (8 cont, 0 disc).

    Returns the dict layout split_data() produces, restricted to the keys
    initialize_components / train_kdm read for a single-branch model.
    """
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 8).astype(np.float32)
    # Linearly separable-ish binary target so training is stable.
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    n_tr = n // 2
    return {
        'X_cont_train': X[:n_tr], 'X_cont_test': X[n_tr:],
        'X_disc_train': None, 'X_disc_test': None,
        'X_disc_raw_train': None, 'X_disc_raw_test': None,
        'X_combined_train': X[:n_tr], 'X_combined_test': X[n_tr:],
        'y_train': y[:n_tr], 'y_test': y[n_tr:],
    }


# Fast config: 2 epochs, small comp counts so init + fit finish in seconds.
_FAST = {
    'epochs': 2, 'batch_size': 8, 'n_comp_cont': 8, 'n_comp_target': 8,
    'dim_y_cont': 6,
}


def test_generative_zero_has_no_generative_loss_diff():
    """Baseline: with generative=0 the target layer's generative coefficient is 0."""
    np.random.seed(0)
    keras.utils.set_random_seed(0)
    split = _tiny_pima_split()
    model, config = create_kdm_model(
        'pima_diabetes', cont_dim=8, disc_dim=0,
        config_overrides={**_FAST, 'generative': 0.0},
    )
    initialize_components(model, split, config, seed=42)
    # Build the graph by a forward call so layer losses populate.
    _ = model({'continuous_input': split['X_cont_train']})
    assert model.layers_dict['target'].generative == 0.0


def test_generative_positive_adds_loss_term():
    """With generative>0 a forward pass leaves model.losses non-empty and the
    generative contribution measurably increases the aggregate loss vs the
    generative=0 model built with identical init (same seeds), by a margin
    well above np.isclose tolerance."""
    np.random.seed(0)
    keras.utils.set_random_seed(0)
    split = _tiny_pima_split()

    model_g, config_g = create_kdm_model(
        'pima_diabetes', cont_dim=8, disc_dim=0,
        config_overrides={**_FAST, 'generative': 1.0},
    )
    initialize_components(model_g, split, config_g, seed=42)
    _ = model_g({'continuous_input': split['X_cont_train']})

    # model.losses aggregates every add_loss call made during the forward pass
    # (l1 terms + the generative term). It must be non-empty and finite.
    assert len(model_g.losses) > 0
    total = float(keras.ops.convert_to_numpy(
        keras.ops.sum([keras.ops.sum(l) for l in model_g.losses])))
    assert np.isfinite(total)

    # The generative term is -generative * mean(log p(x)); with generative=1.0
    # the summed losses differ from the generative=0.0 model on identical init.
    np.random.seed(0)
    keras.utils.set_random_seed(0)
    model_0, config_0 = create_kdm_model(
        'pima_diabetes', cont_dim=8, disc_dim=0,
        config_overrides={**_FAST, 'generative': 0.0},
    )
    initialize_components(model_0, split, config_0, seed=42)
    _ = model_0({'continuous_input': split['X_cont_train']})
    total_0 = float(keras.ops.convert_to_numpy(
        keras.ops.sum([keras.ops.sum(l) for l in model_0.losses])))

    # Two guards: identical init makes the l1 terms equal, so the only source of
    # difference is the generative term. Require a hard magnitude floor (not just
    # !isclose) so the assertion cannot pass on numerical noise.
    delta = abs(total - total_0)
    assert delta > 1e-3, (
        f"generative=1.0 must change the aggregated model loss vs generative=0.0 "
        f"by a clear margin; got delta={delta}")


@pytest.mark.slow
def test_generative_end_to_end_fit_runs():
    """A tiny fit with generative>0 completes and returns finite predictions."""
    np.random.seed(0)
    keras.utils.set_random_seed(0)
    split = _tiny_pima_split()
    model, config = create_kdm_model(
        'pima_diabetes', cont_dim=8, disc_dim=0,
        config_overrides={**_FAST, 'generative': 0.1},
    )
    # Single-branch config needs these keys train_kdm reads; _FAST + base config
    # already provide epochs/batch_size; ensure early stopping/warmup exist.
    config.setdefault('early_stopping_patience', 1)
    config.setdefault('warmup_ratio', 0.1)
    config.setdefault('initial_lr', 3e-3)
    initialize_components(model, split, config, seed=42)
    out = train_kdm(model, split, config, verbose=0)
    assert out['y_pred'].shape == split['y_test'].shape
    assert np.all(np.isfinite(out['y_prob']))
