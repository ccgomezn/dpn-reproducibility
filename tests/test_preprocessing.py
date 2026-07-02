"""Leakage-free preprocessing primitives: fit on train, apply to any fold."""

import numpy as np
import pandas as pd
import pytest

from experiment_utils.preprocessing import fit_preprocessor, transform


def _toy():
    # 2 continuous, 1 categorical ('c' with values in {'x','y','z'})
    train = pd.DataFrame({
        'a': [0.0, 2.0, 4.0, 6.0],      # mean 3, std 2.236...
        'b': [10.0, 10.0, 20.0, 20.0],  # mean 15
        'c': ['x', 'y', 'x', 'z'],      # 3 categories seen in train
    })
    spec = {'cont_features': ['a', 'b'], 'disc_features': ['c']}
    return train, spec


def test_scaler_fit_on_train_only():
    train, spec = _toy()
    fitted = fit_preprocessor(train, spec)
    out = transform(train, fitted)
    # StandardScaler on train => each column mean ~0, std ~1 (population std).
    assert np.allclose(out['X_cont'].mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(out['X_cont'].std(axis=0), 1.0, atol=1e-6)


def test_transform_uses_train_stats_not_own():
    train, spec = _toy()
    fitted = fit_preprocessor(train, spec)
    # A test row with feature 'a'=3 (== train mean) must map to exactly 0.0,
    # proving transform reuses the TRAIN mean and does not re-fit on itself.
    test = pd.DataFrame({'a': [3.0], 'b': [15.0], 'c': ['x']})
    out = transform(test, fitted)
    assert out['X_cont'].shape == (1, 2)
    assert np.allclose(out['X_cont'][0], [0.0, 0.0], atol=1e-6)


def test_onehot_vocab_from_train_and_unseen_is_zeros():
    train, spec = _toy()
    fitted = fit_preprocessor(train, spec)
    # Train vocab for 'c' is ['x','y','z'] (sorted) => width 3.
    assert fitted['disc_vocab']['c'] == ['x', 'y', 'z']
    # An UNSEEN category 'q' at test time must produce an all-zero one-hot block
    # (no crash, no leakage of test categories into the vocab).
    test = pd.DataFrame({'a': [0.0], 'b': [10.0], 'c': ['q']})
    out = transform(test, fitted)
    assert out['X_disc'].shape == (1, 3)
    assert np.allclose(out['X_disc'][0], [0.0, 0.0, 0.0])


def test_disc_raw_uses_train_label_encoder_and_unseen_sentinel():
    train, spec = _toy()
    fitted = fit_preprocessor(train, spec)
    # Seen categories map to their train LabelEncoder code (dense 0..K-1).
    seen = transform(pd.DataFrame({'a': [0.0], 'b': [10.0], 'c': ['x']}), fitted)
    assert seen['X_disc_raw'][0, 0] == fitted['label_encoders']['c'].transform(['x'])[0]
    # An UNSEEN category maps to the distinct -1 sentinel (never conflated with
    # the seen category that encodes to index 0).
    unseen = transform(pd.DataFrame({'a': [0.0], 'b': [10.0], 'c': ['q']}), fitted)
    assert unseen['X_disc_raw'][0, 0] == -1


def test_combined_and_disc_raw_shapes():
    train, spec = _toy()
    fitted = fit_preprocessor(train, spec)
    out = transform(train, fitted)
    # X_combined = [X_cont | X_disc] => 2 cont + 3 one-hot = 5 columns.
    assert out['X_combined'].shape == (4, 5)
    # X_disc_raw is integer label-encoded, one column per discrete feature.
    assert out['X_disc_raw'].shape == (4, 1)
    assert out['X_disc_raw'].dtype.kind in ('i', 'u')


def test_no_discrete_features_returns_none_blocks():
    train = pd.DataFrame({'a': [0.0, 2.0, 4.0], 'b': [1.0, 2.0, 3.0]})
    spec = {'cont_features': ['a', 'b'], 'disc_features': []}
    fitted = fit_preprocessor(train, spec)
    out = transform(train, fitted)
    assert out['X_disc'] is None
    assert out['X_disc_raw'] is None
    assert out['X_combined'].shape == (3, 2)  # == X_cont
