"""Tests for the E3b `generative` (lambda) config knob wired through create_kdm_model."""

import os
import sys

os.environ["KERAS_BACKEND"] = "torch"

# examples/ is the import root (mirrors sys.path.insert in the drivers).
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from experiment_utils.kdm_runner import create_kdm_model


def _target_layer(model):
    return model.layers_dict['target']


def _branch_layers(model):
    return [model.layers_dict[n]
            for n in ('continuous_processed', 'discrete_processed')
            if n in model.layers_dict]


def test_default_generative_is_zero_dual():
    # Heart is dual-branch (cont_dim=5, disc_dim=27 are irrelevant to the knob).
    model, config = create_kdm_model('heart_disease', cont_dim=5, disc_dim=27)
    assert config.get('generative', 0.) == 0.
    assert _target_layer(model).generative == 0.
    for layer in _branch_layers(model):
        assert layer.generative == 0.


def test_generative_sets_target_only():
    model, config = create_kdm_model(
        'heart_disease', cont_dim=5, disc_dim=27,
        config_overrides={'generative': 1.0},
    )
    assert _target_layer(model).generative == 1.0
    # Branch layers stay at 0. because generative_branch was not set.
    for layer in _branch_layers(model):
        assert layer.generative == 0.


def test_generative_branch_sets_branches():
    model, config = create_kdm_model(
        'heart_disease', cont_dim=5, disc_dim=27,
        config_overrides={'generative': 0.1, 'generative_branch': 0.1},
    )
    assert _target_layer(model).generative == 0.1
    for layer in _branch_layers(model):
        assert layer.generative == 0.1


def test_generative_knob_single_branch():
    # PIMA is single-branch: only continuous_processed + target exist.
    model, config = create_kdm_model(
        'pima_diabetes', cont_dim=8, disc_dim=0,
        config_overrides={'generative': 0.5},
    )
    assert _target_layer(model).generative == 0.5
    assert model.layers_dict['continuous_processed'].generative == 0.
    assert 'discrete_processed' not in model.layers_dict
