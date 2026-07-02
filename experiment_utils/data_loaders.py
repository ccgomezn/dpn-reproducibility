"""Shared data loading and preprocessing for all datasets.

Loaders return RAW features (a pandas.DataFrame) plus a preprocessing *spec*
(which columns are continuous vs categorical, plus the stable full-data
categorical vocabulary). All scaling / one-hot / label encoding STATISTICS are
fit on the TRAIN fold only, inside split_data(), via
preprocessing.fit_preprocessor + transform. This removes the train/test
leakage that existed when StandardScaler/one-hot/LabelEncoder were fit on the
full dataset before splitting. The full-data categorical vocabulary is used
only to fix the one-hot column layout (no distributional leakage).
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .preprocessing import fit_preprocessor, transform


def _full_disc_vocab(df, disc_features):
    """Full-dataset per-feature sorted vocabulary (stable column layout).

    Used to fix the one-hot column identity across folds so that column k
    always means the same category. Carries only the *set of category
    labels*, no distributional statistics, so it introduces no train/test
    leakage.
    """
    return {f: sorted(set(df[f].astype(str))) for f in disc_features}


def _full_onehot_width(full_vocab):
    """Full-dataset one-hot width (sum of per-feature category counts)."""
    return int(sum(len(v) for v in full_vocab.values()))


def _pack(df_raw, y, cont_features, disc_features, impute_zero_as_missing=None):
    """Build the standard load_dataset() return dict (raw + spec).

    Args:
        impute_zero_as_missing: optional list of continuous feature names
            whose 0 values are zero-coded missing data. When given, no
            imputation happens here — it's deferred to fit_preprocessor/
            transform so the imputation median is computed on the TRAIN
            fold only (see preprocessing.py). Absent/empty is a no-op and
            leaves all other loaders unaffected.
    """
    df_raw = df_raw.reset_index(drop=True)
    full_vocab = _full_disc_vocab(df_raw, disc_features) if disc_features else {}
    disc_dim = _full_onehot_width(full_vocab) if disc_features else 0
    spec = {'cont_features': list(cont_features),
            'disc_features': list(disc_features),
            'full_disc_vocab': full_vocab}
    if impute_zero_as_missing:
        spec['impute_zero_as_missing'] = list(impute_zero_as_missing)
    return {
        'X_raw': df_raw,
        'spec': spec,
        'y': np.asarray(y),
        'cont_dim': len(cont_features),
        'disc_dim': disc_dim,
        'cont_features': list(cont_features),
        'disc_features': list(disc_features),
    }


def load_heart_disease():
    """Load and preprocess the UCI Heart Disease (Cleveland) dataset.

    Returns:
        Dict with X_cont, X_disc, X_combined, y, and metadata.
    """
    try:
        df = pd.read_csv('processed.cleveland.data', header=None)
    except FileNotFoundError:
        url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'
        df = pd.read_csv(url, header=None)

    column_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
    df.columns = column_names

    # Handle missing values
    df = df.replace('?', np.nan)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna()

    # Binary target
    df['target'] = (df['target'] > 0).astype(int)

    continuous_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    discrete_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

    y = (df['target'].values)  # already binarized above
    X_raw = df[continuous_features + discrete_features].copy()
    return _pack(X_raw, y, continuous_features, discrete_features)


def load_german_credit():
    """Load and preprocess the German Credit (Statlog) dataset.

    Returns:
        Dict with X_cont, X_disc, X_combined, y, and metadata.
    """
    try:
        df = pd.read_csv('german.data', sep=' ', header=None)
    except FileNotFoundError:
        url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data'
        df = pd.read_csv(url, sep=' ', header=None)

    column_names = [f'A{i}' for i in range(1, 21)] + ['target']
    df.columns = column_names

    # Target: 1=good, 2=bad -> 0/1
    df['target'] = (df['target'] == 2).astype(int)

    continuous_features = ['A2', 'A5', 'A8', 'A11', 'A13', 'A16', 'A18']
    discrete_features = ['A1', 'A3', 'A4', 'A6', 'A7', 'A9', 'A10',
                         'A12', 'A14', 'A15', 'A17', 'A19', 'A20']

    y = df['target'].values
    X_raw = df[continuous_features + discrete_features].copy()
    return _pack(X_raw, y, continuous_features, discrete_features)


def load_pima_diabetes():
    """Load and preprocess the PIMA Indian Diabetes dataset.

    Returns:
        Dict with X_cont, X_disc=None, X_combined, y, and metadata.
    """
    try:
        df = pd.read_csv('pima-indians-diabetes.csv', header=None)
    except FileNotFoundError:
        url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv'
        df = pd.read_csv(url, header=None)
        df.to_csv('pima-indians-diabetes.csv', header=False, index=False)

    column_names = ['pregnancies', 'glucose', 'blood_pressure', 'skin_thickness',
                    'insulin', 'bmi', 'diabetes_pedigree', 'age', 'target']
    df.columns = column_names

    continuous_features = ['pregnancies', 'glucose', 'blood_pressure', 'skin_thickness',
                           'insulin', 'bmi', 'diabetes_pedigree', 'age']

    # Zero-coded missing values (glucose, blood_pressure, skin_thickness,
    # insulin, bmi) are NOT imputed here. Imputing with a pooled (full
    # dataset) median before splitting leaks test-fold information into
    # train-fold preprocessing. Instead we defer imputation to
    # fit_preprocessor/transform (see preprocessing.py), which computes the
    # median from the TRAIN fold only, per split. The raw zeros are passed
    # through untouched.
    missing_as_zero = ['glucose', 'blood_pressure', 'skin_thickness', 'insulin', 'bmi']

    y = df['target'].values
    X_raw = df[continuous_features].copy()
    return _pack(X_raw, y, continuous_features, [],
                 impute_zero_as_missing=missing_as_zero)


def load_adult_income():
    """Load and preprocess the Adult Income (Census) dataset.

    Returns:
        Dict with X_cont, X_disc, X_combined, y, and metadata.
    """
    column_names = ['age', 'workclass', 'fnlwgt', 'education', 'education_num',
                    'marital_status', 'occupation', 'relationship', 'race',
                    'sex', 'capital_gain', 'capital_loss', 'hours_per_week',
                    'native_country', 'income']

    try:
        df = pd.read_csv('adult.data', names=column_names, skipinitialspace=True)
    except FileNotFoundError:
        url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data'
        df = pd.read_csv(url, names=column_names, skipinitialspace=True)

    # Handle missing values
    df = df.replace('?', np.nan)
    df = df.dropna()

    # Target
    df['target'] = (df['income'] == '>50K').astype(int)

    continuous_features = ['age', 'fnlwgt', 'education_num',
                           'capital_gain', 'capital_loss', 'hours_per_week']
    discrete_features = ['workclass', 'education', 'marital_status',
                         'occupation', 'relationship', 'race',
                         'sex', 'native_country']

    y = df['target'].values
    X_raw = df[continuous_features + discrete_features].copy()
    return _pack(X_raw, y, continuous_features, discrete_features)


def load_australian_credit():
    """Load and preprocess the UCI Australian Credit Approval dataset.

    Returns:
        Dict with X_cont, X_disc, X_combined, y, and metadata.
    """
    try:
        df = pd.read_csv('australian.dat', sep=' ', header=None)
    except FileNotFoundError:
        url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/australian/australian.dat'
        df = pd.read_csv(url, sep=' ', header=None)
        df.to_csv('australian.dat', sep=' ', header=False, index=False)

    # 14 features (0-13) + 1 target (14)
    # Continuous: cols 1,2,6,9,12,13
    # Discrete: cols 0,3,4,5,7,8,10,11
    continuous_idx = [1, 2, 6, 9, 12, 13]
    discrete_idx = [0, 3, 4, 5, 7, 8, 10, 11]

    X = df.iloc[:, :14].copy()
    y = df.iloc[:, 14].values.astype(int)

    continuous_features = [f'A{i+1}' for i in continuous_idx]
    discrete_features = [f'A{i+1}' for i in discrete_idx]

    X_raw = pd.DataFrame(index=X.index)
    for i in continuous_idx:
        X_raw[f'A{i+1}'] = X.iloc[:, i].astype(float).values
    for i in discrete_idx:
        X_raw[f'A{i+1}'] = X.iloc[:, i].astype(int).astype(str).values
    X_raw = X_raw[continuous_features + discrete_features]
    return _pack(X_raw, y, continuous_features, discrete_features)


def load_crx():
    """Load the UCI Credit Approval (CRX) dataset.

    690 instances, 6 continuous + 9 categorical features, naturally binary target
    (+/-). Overlaps both the MSPN and CC benchmark supersets. Rows with missing
    values ('?') are dropped.

    Returns:
        Dict with X_cont, X_disc, X_disc_raw, X_combined, y, and metadata.
    """
    cols = [f'A{i}' for i in range(1, 16)] + ['target']
    try:
        df = pd.read_csv('crx.data', header=None, names=cols)
    except FileNotFoundError:
        url = ('https://archive.ics.uci.edu/ml/machine-learning-databases/'
               'credit-screening/crx.data')
        df = pd.read_csv(url, header=None, names=cols)
        df.to_csv('crx.data', header=False, index=False)

    df = df.replace('?', np.nan).dropna().reset_index(drop=True)

    # Per UCI docs: A2,A3,A8,A11,A14,A15 continuous; rest categorical.
    cont_names = ['A2', 'A3', 'A8', 'A11', 'A14', 'A15']
    disc_names = ['A1', 'A4', 'A5', 'A6', 'A7', 'A9', 'A10', 'A12', 'A13']

    y = (df['target'].values == '+').astype(int)
    X_raw = df[cont_names + disc_names].copy()
    return _pack(X_raw, y, cont_names, disc_names)


def load_auto_mpg():
    """Load the UCI Auto MPG dataset, binarized for classification.

    398 instances, 6 continuous + 1 categorical ('origin'). MPG is a regression
    target; we binarize at the median (high-mpg = MPG > median). Rows with missing
    horsepower ('?') are dropped. Documented threshold for reproducibility.

    Returns:
        Dict with X_cont, X_disc, X_disc_raw, X_combined, y, and metadata.
    """
    names = ['mpg', 'cylinders', 'displacement', 'horsepower', 'weight',
             'acceleration', 'model_year', 'origin', 'car_name']
    try:
        df = pd.read_csv('auto-mpg.data', sep=r'\s+', names=names)
    except FileNotFoundError:
        url = ('https://archive.ics.uci.edu/ml/machine-learning-databases/'
               'auto-mpg/auto-mpg.data')
        df = pd.read_csv(url, sep=r'\s+', names=names)
        df.to_csv('auto-mpg.data', sep=' ', header=False, index=False)

    df = df.drop(columns=['car_name'])
    df['horsepower'] = pd.to_numeric(df['horsepower'], errors='coerce')
    df = df.dropna().reset_index(drop=True)

    median_mpg = float(df['mpg'].median())
    y = (df['mpg'].values > median_mpg).astype(int)

    # 'origin' (3 levels) is categorical; 'cylinders' is low-cardinality but we
    # keep it continuous to mirror how the CC/MSPN supersets treat it. Continuous:
    cont_names = ['cylinders', 'displacement', 'horsepower', 'weight',
                  'acceleration', 'model_year']
    disc_names = ['origin']

    X_raw = df[cont_names + disc_names].copy()
    X_raw['origin'] = X_raw['origin'].astype(int).astype(str)
    return _pack(X_raw, y, cont_names, disc_names)


def load_auto_mpg_regression():
    """Load the UCI Auto MPG dataset with the CONTINUOUS MPG target (regression).

    Same 398-instance, 6 continuous + 1 categorical ('origin') feature set as
    load_auto_mpg(), but y is the raw MPG value (float), not the
    median-binarized classification label. Continuous features are returned
    RAW (leak-free RAW+spec contract, see _pack()); a regression driver
    standardizes them on the train fold only. Rows with missing horsepower
    ('?') are dropped.

    Note: load_dataset()'s np.bincount class-balance print and split_data()'s
    stratify=y both assume a classification target and will raise on this
    loader's continuous float y. Call load_auto_mpg_regression() directly and
    perform a non-stratified train/test split for regression use.

    Returns:
        Dict with X_raw, spec, y (float, continuous MPG), y_dim=1, and
        metadata (the standard RAW+spec loader contract; see _pack()).
    """
    names = ['mpg', 'cylinders', 'displacement', 'horsepower', 'weight',
             'acceleration', 'model_year', 'origin', 'car_name']
    try:
        df = pd.read_csv('auto-mpg.data', sep=r'\s+', names=names)
    except FileNotFoundError:
        url = ('https://archive.ics.uci.edu/ml/machine-learning-databases/'
               'auto-mpg/auto-mpg.data')
        df = pd.read_csv(url, sep=r'\s+', names=names)
        df.to_csv('auto-mpg.data', sep=' ', header=False, index=False)

    df = df.drop(columns=['car_name'])
    df['horsepower'] = pd.to_numeric(df['horsepower'], errors='coerce')
    df = df.dropna().reset_index(drop=True)

    y = df['mpg'].astype(float).values  # continuous target, raw units

    cont_names = ['cylinders', 'displacement', 'horsepower', 'weight',
                  'acceleration', 'model_year']
    disc_names = ['origin']

    X_raw = df[cont_names + disc_names].copy()
    X_raw['origin'] = X_raw['origin'].astype(int).astype(str)
    packed = _pack(X_raw, y, cont_names, disc_names)
    packed['y_dim'] = 1
    return packed


def load_wine_quality():
    """Load the UCI Wine Quality dataset (red + white), binarized.

    ~6497 instances, 11 continuous features, no discrete features (single-branch).
    Quality is an ordinal score; we binarize good = quality >= 7. Documented
    threshold for reproducibility.

    Returns:
        Dict with X_cont, X_disc=None, X_disc_raw=None, X_combined, y, metadata.
    """
    base = ('https://archive.ics.uci.edu/ml/machine-learning-databases/'
            'wine-quality/')
    frames = []
    for color, fname in [('red', 'winequality-red.csv'),
                         ('white', 'winequality-white.csv')]:
        try:
            d = pd.read_csv(fname, sep=';')
        except FileNotFoundError:
            d = pd.read_csv(base + fname, sep=';')
            d.to_csv(fname, sep=';', index=False)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    cont_names = [c for c in df.columns if c != 'quality']
    y = (df['quality'].values >= 7).astype(int)
    X_raw = df[cont_names].copy()
    return _pack(X_raw, y, cont_names, [])


def load_dermatology():
    """Load the UCI Dermatology dataset (6-class, mixed-type).

    366 instances, 34 attributes + class. Attributes 0-32 are clinical /
    histopathological scores in {0,1,2,3} (categorical/ordinal). Attribute 33
    is Age (continuous; missing coded '?'). Class (col 34) is 1..6 -> mapped
    to 0..5. Rows with missing Age are dropped.

    Continuous features (Age) are returned RAW; the fold-wise StandardScaler
    in split_data() standardizes them on the train fold only (leak-free, per
    the Task 3 refactor). The 33 ordinal attributes are discrete features,
    one-hot encoded per fold against the full-data vocabulary (a fixed set of
    category labels, not a fitted statistic, so this introduces no leakage).

    Returns:
        Dict with X_raw, spec, y, and metadata (the standard RAW+spec loader
        contract; see _pack()).
    """
    cols = [f'a{i}' for i in range(34)] + ['target']
    try:
        df = pd.read_csv('dermatology.data', header=None, names=cols)
    except FileNotFoundError:
        url = ('https://archive.ics.uci.edu/ml/machine-learning-databases/'
               'dermatology/dermatology.data')
        df = pd.read_csv(url, header=None, names=cols)
        df.to_csv('dermatology.data', header=False, index=False)

    # Age (a33) has missing values coded '?'
    df = df.replace('?', np.nan)
    df['a33'] = pd.to_numeric(df['a33'], errors='coerce')
    df = df.dropna().reset_index(drop=True)

    # Class labels 1..6 -> 0..5
    y = (df['target'].astype(int).values - 1).astype(int)

    cont_names = ['a33']                       # Age
    disc_names = [f'a{i}' for i in range(33)]  # clinical/histopathological scores

    X_raw = df[cont_names + disc_names].copy()
    X_raw[cont_names[0]] = X_raw[cont_names[0]].astype(float)
    for c in disc_names:
        X_raw[c] = X_raw[c].astype(int).astype(str)
    return _pack(X_raw, y, cont_names, disc_names)


# Dispatcher
_LOADERS = {
    'heart_disease': load_heart_disease,
    'german_credit': load_german_credit,
    'pima_diabetes': load_pima_diabetes,
    'adult_income': load_adult_income,
    'australian_credit': load_australian_credit,
    'crx': load_crx,
    'auto_mpg': load_auto_mpg,
    'wine_quality': load_wine_quality,
    'dermatology': load_dermatology,
    'auto_mpg_regression': load_auto_mpg_regression,
}


def load_dataset(name):
    """Load a dataset by name.

    Args:
        name: One of 'heart_disease', 'german_credit', 'pima_diabetes', 'adult_income'.

    Returns:
        Dict with X_cont, X_disc, X_combined, y, and metadata.
    """
    if name not in _LOADERS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(_LOADERS.keys())}")
    print(f"Loading {name} dataset...")
    data = _LOADERS[name]()
    print(f"  Samples: {len(data['y'])}, Cont dim: {data['cont_dim']}, "
          f"Disc dim: {data['disc_dim']}, "
          f"Class balance: {np.bincount(data['y'])}")
    return data


def split_data(data, seed, test_size=0.2):
    """Split into train/test with leakage-free per-fold preprocessing.

    Splits the RAW features (data['X_raw']) with a stratified train/test split,
    then fits the preprocessor (StandardScaler / LabelEncoder) on the TRAIN
    fold only and applies it to both folds. The one-hot column layout is fixed
    by the full-data vocabulary in data['spec']['full_disc_vocab'] so every
    fold has width == disc_dim with stable per-column category identity.

    Regression datasets (a continuous float target) cannot be stratified —
    sklearn's stratify=y bincounts the target and raises when every value is
    (near-)unique. Task 89's loaders signal this explicitly via a 'y_dim' key
    in the data dict (see load_auto_mpg_regression()); when present, the
    split falls back to a plain (non-stratified) train_test_split. The
    classification path (no 'y_dim' key) is unchanged: stratify=y always.

    Args:
        data: Dict from load_dataset() with 'X_raw', 'spec', 'y', 'disc_dim'.
            Regression loaders additionally carry 'y_dim' (Task 89), which
            selects the non-stratified split path.
        seed: Random seed for the split.
        test_size: Fraction for the test set.

    Returns:
        Dict with X_cont_train/test, X_disc_train/test, X_disc_raw_train/test,
        X_combined_train/test, y_train, y_test (unchanged contract). y is
        passed through untouched (not scaled) for both paths.
    """
    X_raw = data['X_raw']
    y = np.asarray(data['y'])
    spec = data['spec']
    is_regression = 'y_dim' in data

    idx = np.arange(len(y))
    if is_regression:
        idx_train, idx_test = train_test_split(
            idx, test_size=test_size, random_state=seed
        )
    else:
        idx_train, idx_test = train_test_split(
            idx, test_size=test_size, random_state=seed, stratify=y
        )
    train_raw = X_raw.iloc[idx_train]
    test_raw = X_raw.iloc[idx_test]
    y_train = y[idx_train]
    y_test = y[idx_test]

    fitted = fit_preprocessor(train_raw, spec)
    tr = transform(train_raw, fitted)
    te = transform(test_raw, fitted)

    return {
        'X_cont_train': tr['X_cont'],
        'X_cont_test': te['X_cont'],
        'X_disc_train': tr['X_disc'],
        'X_disc_test': te['X_disc'],
        'X_disc_raw_train': tr['X_disc_raw'],
        'X_disc_raw_test': te['X_disc_raw'],
        'X_combined_train': tr['X_combined'],
        'X_combined_test': te['X_combined'],
        'y_train': y_train,
        'y_test': y_test,
    }
