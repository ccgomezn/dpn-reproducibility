#!/usr/bin/env python3
"""Post-hoc joint-sparsity measurement for DPN under the GENUINE TENSOR-PRODUCT merge.

Tensor counterpart of run_joint_sparsity.py. Under merge_mode='tensor' the target
layer does NOT consume a single point p=vec(ab^T); it marginalizes over the D
tensor-product atoms (i,j), each at the one-hot location e_{(i,j)} in R^D with
weight w_ij = a_i b_j:

    w~_m = sum_ij  w_ij * beta_{(ij),m}

Sparsification is therefore *truncating the measure*: keep the top-k atoms by
weight, renormalize, and marginalize over those only. The error bound is
||pi - pi~||_1 <= 2*delta with delta the discarded mass (distribution-free).

Efficiency: for a one-hot atom, ||e_{(i,j)} - u_m||^2 = 1 + ||u_m||^2 - 2*u_m[(i,j)],
so the kernel is a pure gather of the prototype's (i,j) coordinate -- no need to
materialize D one-hot vectors.

Writes: results_tensor/joint_sparsity_stats.csv, results_tensor/joint_sparsity_sweep.csv
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("DPN_MERGE_MODE", "tensor")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import keras

from experiment_utils.data_loaders import load_dataset, split_data
from experiment_utils.kdm_runner import create_kdm_model, initialize_components, train_kdm, _prepare_inputs
from experiment_utils.metrics import negative_log_likelihood

DUAL_BRANCH = ['heart_disease', 'german_credit', 'australian_credit', 'crx',
               'auto_mpg', 'dermatology']
SEED = 42


def atom_weights(a, b):
    """w[:, i*d_d + j] = a[:, i] * b[:, j] -- the tensor-product atom weights (row-major)."""
    return (a[:, :, None] * b[:, None, :]).reshape(a.shape[0], -1)


def target_forward_tensor(w, c_x, c_y, c_w, sigma, min_sigma=1e-3):
    """Marginalize the target layer over the D one-hot atoms, weighted by w (N, D).

    Mirrors KDMLayer.call exactly (square kernel, eps floor, per-atom normalization
    over components) and then dm2discrete, but uses the one-hot gather identity so
    no (N, D, D) tensor is built. w rows need not sum to 1 (renormalized here).
    """
    eps = float(keras.config.epsilon())
    sig = max(float(sigma), min_sigma)
    # kernel value per (atom d, component m): exp(-(1 + ||u_m||^2 - 2 u_m[d]) / (2 sig^2))
    un = (c_x ** 2).sum(1)[None, :]                      # (1, M)
    dist2 = np.clip(1.0 + un - 2.0 * c_x.T, 0.0, np.inf)  # (D, M)  via u_m[d] = c_x.T[d, m]
    K = np.exp(-dist2 / (2.0 * sig ** 2))                 # (D, M)
    cw = np.abs(c_w) + eps
    cw = cw / cw.sum()
    out_w = cw[None, :] * (K ** 2)                        # (D, M)   square, matches kdm_layer
    out_w = np.maximum(out_w, eps)
    out_w = out_w / out_w.sum(1, keepdims=True)           # per-atom softmax over components
    # marginalize over atoms with (renormalized) weights
    wn = w / (w.sum(1, keepdims=True) + 1e-12)            # (N, D)
    w_tilde = wn @ out_w                                  # (N, M)
    yhat = c_y / (np.linalg.norm(c_y, axis=1, keepdims=True) + 1e-12)
    probs = w_tilde @ (yhat ** 2)
    return np.clip(probs, 0.0, 1.0)


def topk_truncate(w, k):
    """Keep the top-k atoms per row by weight (renormalization happens in the forward)."""
    N, D = w.shape
    if k >= D:
        return w
    out = np.zeros_like(w)
    idx = np.argpartition(w, D - k, axis=1)[:, D - k:]
    rows = np.arange(N)[:, None]
    out[rows, idx] = w[rows, idx]
    return out


def mass_k(w, levels=(0.90, 0.95, 0.99)):
    p = w / (w.sum(1, keepdims=True) + 1e-12)
    ps = np.sort(p, axis=1)[:, ::-1]
    cum = np.cumsum(ps, axis=1)
    return {L: float(((cum < L).sum(1) + 1).mean()) for L in levels}


def run_dataset(name):
    data = load_dataset(name)
    split = split_data(data, SEED)
    n_classes = int(np.max(data['y'])) + 1
    model, config = create_kdm_model(name, data['cont_dim'], data['disc_dim'],
                                     num_classes=n_classes)
    model.merge_mode = 'tensor'
    initialize_components(model, split, config, seed=SEED)
    train_kdm(model, split, config, verbose=0)

    is_dual = config['architecture'] != 'single_branch'
    _, test_inputs = _prepare_inputs(split, is_dual)
    y_test = split['y_test']

    cache = model.cache_forward(test_inputs)
    a = cache['continuous_processed']
    b = cache['discrete_processed']
    w = atom_weights(a, b)
    N, D = w.shape

    tgt = model.layers_dict['target']
    c_x = keras.ops.convert_to_numpy(tgt.c_x)
    c_y = keras.ops.convert_to_numpy(tgt.c_y)
    c_w = keras.ops.convert_to_numpy(tgt.c_w)
    sigma = float(keras.ops.convert_to_numpy(tgt.kernel.sigma))

    # GATE: numpy tensor-forward must match the real model on the untruncated measure
    ref = model.predict(test_inputs, verbose=0)
    mine = target_forward_tensor(w, c_x, c_y, c_w, sigma)
    gate = float(np.max(np.abs(ref - mine)))
    gate_ok = gate < 1e-3

    mk = mass_k(w)
    pn = w / (w.sum(1, keepdims=True) + 1e-12)
    ess = float((1.0 / (pn ** 2).sum(1)).mean())
    stats = dict(dataset=name, D=D, n_comp_target=c_x.shape[0],
                 k90=mk[0.90], k95=mk[0.95], k99=mk[0.99],
                 k95_frac=mk[0.95] / D, k99_frac=mk[0.99] / D,
                 ess=ess, ess_frac=ess / D,
                 gate_max_abs_err=gate, gate_ok=gate_ok)

    y_ref = mine.argmax(1)
    acc_full = float((y_ref == y_test).mean())
    K = c_y.shape[1]
    sweep = []
    for k in sorted({1, 2, 4, 8, 16, 32, 64, D}):
        if k > D:
            continue
        wt = topk_truncate(w, k)
        pr = target_forward_tensor(wt, c_x, c_y, c_w, sigma)
        yp = pr.argmax(1)
        acc = float((yp == y_test).mean())
        nll = negative_log_likelihood(y_test, pr[:, 1]) if K == 2 else float(
            -np.mean(np.log(np.clip(pr[np.arange(len(y_test)), y_test], 1e-12, 1))))
        # discarded mass delta and the theoretical l1 bound 2*delta
        retained = float((wt.sum(1) / (w.sum(1) + 1e-12)).mean())
        delta = 1.0 - retained
        l1 = float(np.abs(pr - mine).sum(1).mean())
        sweep.append(dict(dataset=name, D=D, k=k, k_frac=k / D,
                          accuracy=acc, acc_delta_pp=(acc - acc_full) * 100,
                          nll=nll, fidelity=float((yp == y_ref).mean()),
                          mass_retained=retained, delta=delta,
                          l1_measured=l1, l1_bound_2delta=2 * delta))
    return stats, sweep, acc_full


def main():
    all_stats, all_sweep = [], []
    for ds in DUAL_BRANCH:
        print(f"\n{'='*60}\n{ds}\n{'='*60}")
        try:
            stats, sweep, acc_full = run_dataset(ds)
        except Exception as e:
            print(f"  SKIP {ds}: {type(e).__name__}: {e}")
            continue
        print(f"  D={stats['D']} gate_ok={stats['gate_ok']} (max|err|={stats['gate_max_abs_err']:.2e})")
        print(f"  ESS={stats['ess']:.1f} ({stats['ess_frac']*100:.0f}% of D)  k95={stats['k95']:.1f}"
              f" ({stats['k95_frac']*100:.0f}%)  full acc={acc_full*100:.1f}%")
        for r in sweep:
            print(f"    k={r['k']:4d} ({r['k_frac']*100:5.1f}%): acc {r['accuracy']*100:5.1f}% "
                  f"(D{r['acc_delta_pp']:+.2f}pp) mass {r['mass_retained']*100:5.1f}% "
                  f"l1={r['l1_measured']:.4f} bound={r['l1_bound_2delta']:.3f}")
        all_stats.append(stats); all_sweep.extend(sweep)
    os.makedirs('results_tensor', exist_ok=True)
    pd.DataFrame(all_stats).to_csv('results_tensor/joint_sparsity_stats.csv', index=False)
    pd.DataFrame(all_sweep).to_csv('results_tensor/joint_sparsity_sweep.csv', index=False)
    print("\nSaved results_tensor/joint_sparsity_{stats,sweep}.csv")


if __name__ == '__main__':
    main()
