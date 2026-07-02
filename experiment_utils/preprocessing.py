"""Leakage-free preprocessing: fit statistics on the TRAIN fold only.

Extracts the StandardScaler / one-hot-vocab / LabelEncoder logic that used to
live (and fit on the full dataset) inside each load_*() in data_loaders.py into
a fit-once / transform-many pair. `fit_preprocessor` is called on the train
fold; `transform` is applied to train and test folds using only train-derived
statistics, so the test fold never influences preprocessing.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder


def fit_preprocessor(train_raw, spec):
    """Fit all preprocessing on the TRAIN fold only.

    Args:
        train_raw: pandas.DataFrame of raw features. Columns must include every
            name in spec['cont_features'] and spec['disc_features'].
        spec: dict with 'cont_features' (list[str]), 'disc_features'
            (list[str]), and optionally 'full_disc_vocab'
            ({feat: full-dataset sorted category list}). When provided,
            'full_disc_vocab' fixes the one-hot column layout / label-encoder
            code space to the full-dataset categories (not just those seen in
            this fold) so column identity stays stable across folds. This
            carries only category *labels*, not distributional statistics, so
            it introduces no train/test leakage.

    Returns:
        Fitted-preprocessor dict with keys: scaler (StandardScaler or None),
        disc_vocab ({feat: vocab list used for this feature's column layout}),
        label_encoders ({feat: fitted LabelEncoder}), cont_features,
        disc_features, impute_medians ({feat: train-fold median for
        zero-as-missing imputation}, empty when spec['impute_zero_as_missing']
        is absent/empty).
    """
    cont_features = list(spec.get('cont_features', []))
    disc_features = list(spec.get('disc_features', []))

    impute_cols = [c for c in spec.get('impute_zero_as_missing', [])
                   if c in cont_features]
    impute_medians = {}
    for col in impute_cols:
        vals = train_raw[col].astype(float).values
        nonmiss = vals[(vals != 0) & ~np.isnan(vals)]
        impute_medians[col] = float(np.median(nonmiss))

    scaler = None
    if cont_features:
        cont_vals = train_raw[cont_features].astype(float).copy()
        for col, med in impute_medians.items():
            cont_vals[col] = cont_vals[col].replace(0, np.nan).fillna(med)
        scaler = StandardScaler()
        scaler.fit(cont_vals.values)

    full_vocab = spec.get('full_disc_vocab', {})
    disc_vocab = {}
    label_encoders = {}
    for feat in disc_features:
        col = train_raw[feat].astype(str).values
        # Use the full-data vocabulary (stable column layout across folds) if
        # provided; otherwise fall back to the train-only sorted vocab.
        vocab = list(full_vocab.get(feat, sorted(set(col))))
        disc_vocab[feat] = vocab
        le = LabelEncoder()
        le.fit(vocab)  # fit on the full vocab so codes are stable across folds
        label_encoders[feat] = le

    return {
        'scaler': scaler,
        'disc_vocab': disc_vocab,
        'label_encoders': label_encoders,
        'cont_features': cont_features,
        'disc_features': disc_features,
        'impute_medians': impute_medians,
    }


def _transform_disc_raw(raw, fitted):
    """Integer-encode each discrete feature using the train LabelEncoder.

    Seen categories map to their dense train code (0..K-1). Unseen categories
    map to a distinct -1 sentinel, so they are never conflated with the seen
    category that legitimately encodes to index 0.
    """
    disc_features = fitted['disc_features']
    cols = []
    for feat in disc_features:
        le = fitted['label_encoders'][feat]
        known = set(le.classes_.tolist())
        vals = raw[feat].astype(str).values
        # Encode known values; substitute a placeholder for unknowns so
        # le.transform never raises, then overwrite unknowns with -1.
        placeholder = le.classes_[0]
        safe = np.array([v if v in known else placeholder for v in vals])
        enc = le.transform(safe).astype(int)
        enc = np.where(np.isin(vals, list(known)), enc, -1)
        cols.append(enc)
    return np.column_stack(cols).astype(int)


def _transform_onehot(raw, fitted):
    """One-hot encode each discrete feature against the TRAIN vocabulary.

    Block width per feature == number of train categories. Unseen categories
    produce an all-zeros block (no leakage, no crash).
    """
    blocks = []
    for feat in fitted['disc_features']:
        vocab = fitted['disc_vocab'][feat]
        idx = {v: i for i, v in enumerate(vocab)}
        vals = raw[feat].astype(str).values
        oh = np.zeros((len(vals), len(vocab)), dtype=float)
        for i, v in enumerate(vals):
            if v in idx:
                oh[i, idx[v]] = 1.0
        blocks.append(oh)
    return np.hstack(blocks)


def transform(raw, fitted):
    """Apply a fitted preprocessor to any fold (train or test).

    Args:
        raw: pandas.DataFrame with the same feature columns seen at fit time.
        fitted: dict returned by fit_preprocessor. If fitted['impute_medians']
            is non-empty, those columns have their 0/NaN values replaced with
            the stored TRAIN-fold median before scaling (zero-as-missing
            imputation applied per-fold, never using test-fold statistics).

    Returns:
        dict with X_cont (np.ndarray|None), X_disc (np.ndarray|None),
        X_disc_raw (np.ndarray|None), X_combined (np.ndarray).
    """
    cont_features = fitted['cont_features']
    disc_features = fitted['disc_features']

    if cont_features:
        cont_vals = raw[cont_features].astype(float).copy()
        impute_medians = fitted.get('impute_medians', {})
        for col, med in impute_medians.items():
            cont_vals[col] = cont_vals[col].replace(0, np.nan).fillna(med)
        X_cont = fitted['scaler'].transform(
            cont_vals.values
        ).astype(np.float32)
    else:
        X_cont = None

    if disc_features:
        X_disc = _transform_onehot(raw, fitted).astype(np.float32)
        X_disc_raw = _transform_disc_raw(raw, fitted)
    else:
        X_disc = None
        X_disc_raw = None

    if X_cont is not None and X_disc is not None:
        X_combined = np.hstack([X_cont, X_disc]).astype(np.float32)
    elif X_cont is not None:
        X_combined = X_cont.copy()
    else:
        X_combined = X_disc.copy()

    return {
        'X_cont': X_cont,
        'X_disc': X_disc,
        'X_disc_raw': X_disc_raw,
        'X_combined': X_combined,
    }
