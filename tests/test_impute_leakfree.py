"""Train-only median imputation is leakage-free (Task 4b).

Guards that zero-as-missing imputation uses the TRAIN-fold median, not the
pooled median, and that a deliberately-leaky pooled impute would differ.
"""

import os
os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pandas as pd

from experiment_utils.preprocessing import fit_preprocessor, transform


def _spec(cont, impute):
    return {'cont_features': cont, 'disc_features': [],
            'full_disc_vocab': {}, 'impute_zero_as_missing': impute}


def test_impute_median_is_train_only():
    # Train column has non-missing values {2,4,6,8} -> median 5; test has a 0
    # (missing) that must be filled with the TRAIN median, not any test value.
    train = pd.DataFrame({'g': [2.0, 4.0, 6.0, 8.0]})
    test = pd.DataFrame({'g': [0.0, 10.0]})
    spec = _spec(['g'], ['g'])
    fitted = fit_preprocessor(train, spec)
    assert 'impute_medians' in fitted
    assert fitted['impute_medians']['g'] == 5.0  # median of {2,4,6,8}, zeros excluded

    # The imputed (pre-scaling) value for the test 0 must equal the train median
    # after inverse-scaling. Easier: fit an identity check via the scaler mean.
    out = transform(test, fitted)
    # Recover the pre-scaling value: X_cont is standardized with train stats.
    scaler = fitted['scaler']
    recovered = out['X_cont'][:, 0] * scaler.scale_[0] + scaler.mean_[0]
    assert np.isclose(recovered[0], 5.0)   # the 0 -> train median 5.0
    assert np.isclose(recovered[1], 10.0)  # the 10.0 passes through unchanged


def test_pooled_impute_would_differ():
    # Prove the guard discriminates: pooled median != train-only median here.
    train = pd.DataFrame({'g': [2.0, 4.0, 6.0, 8.0]})           # train median 5
    pooled = pd.DataFrame({'g': [2.0, 4.0, 6.0, 8.0, 100.0, 100.0]})  # pooled median 7
    train_fit = fit_preprocessor(train, _spec(['g'], ['g']))
    pooled_fit = fit_preprocessor(pooled, _spec(['g'], ['g']))
    assert train_fit['impute_medians']['g'] != pooled_fit['impute_medians']['g']


def test_no_impute_key_is_noop():
    # Loaders without impute_zero_as_missing behave exactly as before.
    train = pd.DataFrame({'g': [0.0, 4.0, 6.0, 8.0]})
    spec = {'cont_features': ['g'], 'disc_features': [], 'full_disc_vocab': {}}
    fitted = fit_preprocessor(train, spec)
    assert fitted['impute_medians'] == {}
    out = transform(train, fitted)
    # The 0.0 is NOT treated as missing -> it participates in scaling as a real 0.
    recovered = out['X_cont'][:, 0] * fitted['scaler'].scale_[0] + fitted['scaler'].mean_[0]
    assert np.isclose(recovered[0], 0.0)


def test_pima_loader_defers_imputation():
    # load_pima_diabetes must not pre-impute; it declares impute_zero_as_missing.
    from experiment_utils.data_loaders import load_dataset
    import pytest
    try:
        data = load_dataset('pima_diabetes')
    except Exception as e:
        pytest.skip(f"pima data unavailable offline: {e}")
    assert set(data['spec'].get('impute_zero_as_missing', [])) == {
        'glucose', 'blood_pressure', 'skin_thickness', 'insulin', 'bmi'}
    # Raw frame still contains zeros (imputation deferred to per-fold transform).
    assert (data['X_raw']['glucose'].values == 0).any() or \
           (data['X_raw']['insulin'].values == 0).any()
