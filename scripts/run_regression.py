#!/usr/bin/env python3
"""E5 regression KDM driver (Auto-MPG continuous) via KDMRegressModel.

Uses the RBF OUTPUT-kernel path in kdm.models.KDMRegressModel: a small Dense
encoder -> pure2dm -> KDMLayer -> einsum readout (scalar). The model is a point
predictor; Gaussian NLL / CRPS use a homoscedastic sigma = train-residual std.

All standardization (features + target) is fit on the TRAIN fold only (leak-free).
Calls load_auto_mpg_regression() directly (NOT load_dataset, which bincounts the
float target).

Usage:
    python run_regression.py
    python run_regression.py --seeds 42 43 44 45 46
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import optimizers, losses
from keras import metrics as keras_metrics
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)

from kdm.models import KDMRegressModel
from experiment_utils.data_loaders import load_auto_mpg_regression
from experiment_utils.configs import SEEDS
from experiment_utils.metrics import compute_regression_metrics, format_mean_std
from experiment_utils.preprocessing import fit_preprocessor, transform


def build_regression_encoder(input_dim, encoded_size):
    """Small Dense encoder mapping raw features -> encoded_size latent space."""
    return keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(encoded_size, activation=None),
    ])


def _features(data):
    """Concatenate continuous + one-hot discrete features (raw, UNSCALED).

    Supports both loader contracts:
      - the pre-split X_cont/X_disc arrays (synthetic test dicts), and
      - the RAW+spec contract (X_raw/spec) returned by
        load_auto_mpg_regression() and the other Task-89-style loaders.

    For the RAW+spec contract, continuous columns are taken as-is (no
    scaler is fit here) and the discrete columns are one-hot encoded
    against the full-data vocabulary (a fixed set of category labels, not
    a fitted statistic, so this introduces no train/test leakage -- see
    data_loaders._full_disc_vocab). All standardization of the returned
    matrix happens later in run_regression_single_seed, fit on the TRAIN
    fold only, so no full-dataset statistic leaks into the features here.
    """
    if 'X_raw' in data and 'spec' in data:
        spec = data['spec']
        X_raw = data['X_raw']
        cont_features = list(spec.get('cont_features', []))
        X_cont = (X_raw[cont_features].astype(np.float32).values
                  if cont_features else None)
        disc_features = list(spec.get('disc_features', []))
        if disc_features:
            # Fit only extracts the (leakage-free) one-hot vocabulary;
            # the continuous scaler it also fits is discarded/unused.
            fitted = fit_preprocessor(X_raw, spec)
            X_disc = transform(X_raw, fitted)['X_disc']
        else:
            X_disc = None
        if X_cont is not None and X_disc is not None:
            return np.hstack([X_cont, X_disc]).astype(np.float32)
        return (X_cont if X_cont is not None else X_disc).astype(np.float32)
    if data['X_disc'] is not None:
        return np.hstack([data['X_cont'], data['X_disc']]).astype(np.float32)
    return data['X_cont'].astype(np.float32)


def run_regression_single_seed(data, seed, encoded_size=8, n_comp=50,
                               epochs=200, verbose=0):
    """Train KDMRegressModel for one seed on a continuous-target dataset.

    Returns:
        dict(metrics, y_true, y_pred, sigma) with metrics in ORIGINAL target units.
    """
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

    X = _features(data)
    y = np.asarray(data['y'], dtype=float)

    # Non-stratified split (continuous target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed)

    # Fit scalers on TRAIN fold only (leak-free)
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
    X_train_s = x_scaler.transform(X_train).astype(np.float32)
    X_test_s = x_scaler.transform(X_test).astype(np.float32)
    y_train_s = y_scaler.transform(y_train.reshape(-1, 1)).astype(np.float32)

    input_dim = X_train_s.shape[1]
    n_comp = min(n_comp, len(X_train_s))
    encoder = build_regression_encoder(input_dim, encoded_size)
    model = KDMRegressModel(
        encoded_size=encoded_size, dim_y=1, encoder=encoder,
        n_comp=n_comp, sigma=0.1, w_train=True)

    model.compile(
        optimizer=optimizers.Adam(learning_rate=3e-3),
        loss=losses.mean_squared_error,
        metrics=[keras_metrics.mean_squared_error])

    # Build weights BEFORE init_components (ordering is load-bearing)
    model.predict(X_train_s[:2], verbose=0)
    idx = np.random.RandomState(seed).choice(len(X_train_s), n_comp, replace=False)
    model.init_components(X_train_s[idx], y_train_s[idx], init_sigma=True)

    model.fit(X_train_s, y_train_s, epochs=epochs, batch_size=32, verbose=verbose)

    # Predict in standardized space, invert to original units
    pred_train_s = np.asarray(model.predict(X_train_s, verbose=0)).reshape(-1, 1)
    pred_test_s = np.asarray(model.predict(X_test_s, verbose=0)).reshape(-1, 1)
    y_pred = y_scaler.inverse_transform(pred_test_s).ravel()
    y_pred_train = y_scaler.inverse_transform(pred_train_s).ravel()

    # Homoscedastic predictive sigma = train-residual std (original units)
    sigma = float(np.std(y_train - y_pred_train))
    sigma = max(sigma, 1e-6)

    metrics_dict = compute_regression_metrics(y_test, y_pred, sigma)
    return {'metrics': metrics_dict, 'y_true': y_test,
            'y_pred': y_pred, 'sigma': sigma}


def run_regression_multi_seed(data, seeds, encoded_size=8, n_comp=50,
                              epochs=200, verbose=0):
    """Run regression over seeds; return (df, summary)."""
    rows = []
    for i, seed in enumerate(seeds):
        print(f"\n  [{i+1}/{len(seeds)}] Seed={seed}")
        r = run_regression_single_seed(
            data, seed, encoded_size, n_comp, epochs, verbose)
        row = dict(r['metrics'])
        row['seed'] = seed
        rows.append(row)
        m = r['metrics']
        print(f"    RMSE: {m['rmse']:.4f}, Gaussian NLL: {m['gaussian_nll']:.4f}, "
              f"CRPS: {m['crps']:.4f}")
    df = pd.DataFrame(rows)
    summary = {}
    for col in ['rmse', 'gaussian_nll', 'crps']:
        summary[f'{col}_mean'] = df[col].mean()
        summary[f'{col}_std'] = df[col].std(ddof=0)
    print("\n  Summary (KDM regression):")
    print(f"    RMSE:  {summary['rmse_mean']:.4f} +/- {summary['rmse_std']:.4f}")
    print(f"    NLL:   {summary['gaussian_nll_mean']:.4f} "
          f"+/- {summary['gaussian_nll_std']:.4f}")
    print(f"    CRPS:  {summary['crps_mean']:.4f} +/- {summary['crps_std']:.4f}")
    return df, summary


def main():
    parser = argparse.ArgumentParser(description='Run E5 regression KDM experiment')
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--encoded-size', type=int, default=8)
    parser.add_argument('--n-comp', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--verbose', type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print("=" * 70)
    print("E5 REGRESSION KDM: auto_mpg_regression")
    print("=" * 70)

    # Call the loader directly: load_dataset() bincounts the float target.
    data = load_auto_mpg_regression()
    df, summary = run_regression_multi_seed(
        data, args.seeds, args.encoded_size, args.n_comp, args.epochs, args.verbose)
    df['dataset'] = 'auto_mpg_regression'
    df['method'] = 'KDM'
    out = os.path.join(args.output_dir, 'regression_results.csv')
    df.to_csv(out, index=False)
    print(f"\nResults saved to {out}")

    rmse = format_mean_std(df['rmse'].values, as_percentage=False, precision=3)
    nll = format_mean_std(df['gaussian_nll'].values, as_percentage=False, precision=3)
    crps = format_mean_std(df['crps'].values, as_percentage=False, precision=3)
    print("\n% LaTeX row (RMSE | Gaussian NLL | CRPS):")
    print(f"\\textbf{{KDM (Ours)}} & {rmse} & {nll} & {crps} \\\\")


if __name__ == "__main__":
    main()
