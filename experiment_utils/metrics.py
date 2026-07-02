"""Centralized metrics computation including ECE and calibration."""

import numpy as np
from scipy.stats import norm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.calibration import calibration_curve


def compute_all_metrics(y_true, y_pred, y_prob):
    """Compute all classification metrics.

    Args:
        y_true: Ground truth labels (0/1).
        y_pred: Predicted labels (0/1).
        y_prob: Predicted probability of positive class.

    Returns:
        Dict with accuracy, auc, precision, recall, f1, ece, nll.
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }

    try:
        metrics['auc'] = roc_auc_score(y_true, y_prob)
    except ValueError:
        metrics['auc'] = float('nan')

    metrics['ece'] = expected_calibration_error(y_true, y_prob)
    metrics['nll'] = negative_log_likelihood(y_true, y_prob)

    return metrics


def negative_log_likelihood(y_true, y_prob, eps=1e-12):
    """Mean classification negative log-likelihood for binary targets.

    NLL = -mean( log p(y_true) ), where p(y_true) is the predicted probability
    assigned to the true class. This is "our metric" for the CC-A^RDC comparison
    (vs. the joint log-likelihood reported by Yu et al.).

    Args:
        y_true: Ground truth labels (0/1).
        y_prob: Predicted probability of the positive class.
        eps: Clamp to avoid log(0).

    Returns:
        Mean NLL (lower is better).
    """
    y_true = np.asarray(y_true)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), eps, 1.0 - eps)
    p_true = np.where(y_true == 1, y_prob, 1.0 - y_prob)
    return float(-np.mean(np.log(p_true)))


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Compute Expected Calibration Error.

    Args:
        y_true: Ground truth labels (0/1).
        y_prob: Predicted probability of positive class.
        n_bins: Number of bins for calibration.

    Returns:
        ECE value (lower is better).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        mask = (y_prob > bin_boundaries[i]) & (y_prob <= bin_boundaries[i + 1])
        if i == 0:
            mask = (y_prob >= bin_boundaries[i]) & (y_prob <= bin_boundaries[i + 1])

        bin_count = mask.sum()
        if bin_count == 0:
            continue

        bin_accuracy = y_true[mask].mean()
        bin_confidence = y_prob[mask].mean()
        ece += bin_count * np.abs(bin_accuracy - bin_confidence)

    ece /= len(y_true)
    return ece


def compute_reliability_data(y_true, y_prob, n_bins=10):
    """Compute data for reliability (calibration) diagrams.

    Args:
        y_true: Ground truth labels (0/1).
        y_prob: Predicted probability of positive class.
        n_bins: Number of bins.

    Returns:
        Tuple of (fraction_of_positives, mean_predicted_value, bin_counts).
    """
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy='uniform'
    )
    bin_counts = np.histogram(y_prob, bins=n_bins, range=(0, 1))[0]

    return fraction_of_positives, mean_predicted_value, bin_counts


def format_mean_std(values, as_percentage=True, precision=2):
    """Format a list of values as mean +/- std.

    Args:
        values: List of metric values across seeds.
        as_percentage: If True, multiply by 100.
        precision: Number of decimal places.

    Returns:
        Formatted string like "85.38 +/- 1.23".
    """
    arr = np.array(values)
    mean = arr.mean()
    std = arr.std()

    if as_percentage:
        mean *= 100
        std *= 100

    return f"{mean:.{precision}f} $\\pm$ {std:.{precision}f}"


def multiclass_negative_log_likelihood(y_true, y_prob, eps=1e-12):
    """Mean multi-class negative log-likelihood.

    NLL = -mean( log p(y_true) ), where p(y_true) is the predicted probability
    assigned to the true class. Generalizes negative_log_likelihood() to K>2.

    Args:
        y_true: (N,) int labels in {0..K-1}.
        y_prob: (N, K) predicted class-probability matrix.
        eps: Clamp to avoid log(0).

    Returns:
        Mean NLL (lower is better).
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), eps, 1.0)
    p_true = y_prob[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(p_true)))


def compute_multiclass_metrics(y_true, y_pred, y_prob):
    """Compute multi-class classification metrics (K-way).

    Args:
        y_true: (N,) int labels in {0..K-1}.
        y_pred: (N,) predicted int labels (argmax of y_prob).
        y_prob: (N, K) predicted class-probability matrix.

    Returns:
        Dict with accuracy, f1_macro, nll, n_classes.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'nll': multiclass_negative_log_likelihood(y_true, y_prob),
        'n_classes': int(y_prob.shape[1]),
    }


def regression_rmse(y_true, y_pred):
    """Root mean squared error.

    Args:
        y_true: (N,) ground-truth continuous targets.
        y_pred: (N,) predicted means.

    Returns:
        RMSE (lower is better; 0.0 for a perfect prediction).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def gaussian_nll(y_true, y_pred_mean, sigma, eps=1e-12):
    """Mean Gaussian negative log-likelihood of y_true under N(y_pred_mean, sigma^2).

    Args:
        y_true: (N,) observations.
        y_pred_mean: (N,) predictive means.
        sigma: scalar or (N,) predictive std(s).
        eps: floor on sigma to avoid log(0)/division-by-zero.

    Returns:
        Mean NLL (lower is better).
    """
    y_true = np.asarray(y_true, dtype=float)
    mu = np.asarray(y_pred_mean, dtype=float)
    sigma = np.maximum(np.asarray(sigma, dtype=float), eps)
    nll = 0.5 * np.log(2 * np.pi * sigma ** 2) + (y_true - mu) ** 2 / (2 * sigma ** 2)
    return float(np.mean(nll))


def gaussian_crps(y_true, y_pred_mean, sigma, eps=1e-12):
    """Mean closed-form CRPS for a Gaussian predictive distribution N(mu, sigma^2).

    CRPS(N(mu,sigma^2), y) = sigma * ( z*(2*Phi(z) - 1) + 2*phi(z) - 1/sqrt(pi) ),
    with z = (y - mu) / sigma. (Gneiting & Raftery, 2007.)

    Args:
        y_true: (N,) observations.
        y_pred_mean: (N,) predictive means.
        sigma: scalar or (N,) predictive std(s).
        eps: floor on sigma to avoid division-by-zero.

    Returns:
        Mean CRPS (lower is better).
    """
    y_true = np.asarray(y_true, dtype=float)
    mu = np.asarray(y_pred_mean, dtype=float)
    sigma = np.maximum(np.asarray(sigma, dtype=float), eps)
    z = (y_true - mu) / sigma
    crps = sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def compute_regression_metrics(y_true, y_pred_mean, sigma):
    """Bundle regression metrics: RMSE, Gaussian NLL, Gaussian CRPS.

    Args:
        y_true: (N,) observations.
        y_pred_mean: (N,) predictive means.
        sigma: scalar or (N,) predictive std(s) (e.g. residual std on train).

    Returns:
        Dict with rmse, gaussian_nll, crps.
    """
    return {
        'rmse': regression_rmse(y_true, y_pred_mean),
        'gaussian_nll': gaussian_nll(y_true, y_pred_mean, sigma),
        'crps': gaussian_crps(y_true, y_pred_mean, sigma),
    }
