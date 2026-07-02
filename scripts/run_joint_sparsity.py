#!/usr/bin/env python3
"""Post-hoc joint-sparsity measurement for DPN dual-branch models (complexity/scalability study).

For each dual-branch dataset:
  1. Train the model once (seed 42), grab branch outputs a, b via cache_forward.
  2. Reconstruct the rank-1 joint p[i,j] = a_i * b_j (row-major, matching cartesian_product).
  3. GATE: a numpy re-implementation of the target forward must match model.predict on the
     UNPRUNED joint (so any later accuracy change is attributable to pruning, not to the re-impl).
  4. Measurement 1 — sparsity: k/D needed for 90/95/99% joint mass, effective support (ESS=1/sum p^2).
  5. Measurement 2 — accuracy/NLL vs pruning: top-k grid, recompute predictions on the pruned joint,
     report the safe operating point (largest pruning with <=0.5pp acc loss).

Post-hoc only (no retraining beyond the single seed-42 fit). Writes:
  results/joint_sparsity_stats.csv, results/joint_sparsity_sweep.csv
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
os.environ["KERAS_BACKEND"] = "torch"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)

import numpy as np
import pandas as pd
import keras

from experiment_utils.data_loaders import load_dataset, split_data
from experiment_utils.kdm_runner import create_kdm_model, initialize_components, train_kdm, _prepare_inputs
from experiment_utils.metrics import negative_log_likelihood

DUAL_BRANCH = ['heart_disease', 'german_credit', 'adult_income',
               'australian_credit', 'crx', 'auto_mpg', 'dermatology']
SEED = 42


def reconstruct_joint(a, b):
    """Rank-1 joint p[:, i*d_d + j] = a[:, i] * b[:, j], row-major (matches cartesian_product)."""
    # a: (N, d_c), b: (N, d_d) -> (N, d_c, d_d) -> (N, d_c*d_d)
    return (a[:, :, None] * b[:, None, :]).reshape(a.shape[0], -1)


def target_forward_numpy(joint, c_x, c_y, c_w, sigma, min_sigma=1e-3):
    """Re-implement the target KDMLayer forward + dm2discrete in numpy, from a (possibly pruned)
    joint feature matrix. Mirrors KDMLayer.call: RBF -> square -> comp_w weight -> max(.,eps) ->
    normalize over components -> einsum(in_w, .) -> dm2discrete. in_w=1 (pure state).

    NOTE: eps must equal keras.config.epsilon() (1e-7), used both for `abs(c_w)+eps`
    (kdm_layer:101) and the `maximum(out_w, eps)` clamp (kdm_layer:113). The clamp is
    load-bearing: kernel values are tiny (~1e-2), so out_w ~1e-5..1e-11 and a large fraction
    of components hit the 1e-7 floor — using the wrong eps breaks the match (verified).
    """
    eps = float(keras.config.epsilon())          # 1e-7, matches the layer exactly
    sig = max(float(sigma), min_sigma)
    # RBF K(joint, c_x): (N, n_comp)
    jn = (joint ** 2).sum(1)[:, None]            # (N,1)
    cn = (c_x ** 2).sum(1)[None, :]              # (1,n_comp)
    dist2 = np.clip(jn + cn - 2.0 * joint @ c_x.T, 0.0, np.inf)
    K = np.exp(-dist2 / (2.0 * sig ** 2))        # (N, n_comp)  -- matches rbf_kernel_layer
    w = np.abs(c_w) + eps
    comp_w = w / w.sum()
    out_w = comp_w[None, :] * (K ** 2)           # square(out_vw), matches kdm_layer:107
    out_w = np.maximum(out_w, eps)               # clamp with keras epsilon (1e-7), matches kdm_layer:113
    out_w = out_w / out_w.sum(1, keepdims=True)  # normalize over components (axis=2 in code, in_w=1)
    # dm2discrete: probs = sum_j w_j * yhat_j^2 ; yhat = L2-normalized c_y rows
    yhat = c_y / (np.linalg.norm(c_y, axis=1, keepdims=True) + 1e-12)
    probs = out_w @ (yhat ** 2)                  # (N, K)
    probs = np.clip(probs, 0.0, 1.0)
    return probs


def topk_prune(joint, k):
    """Keep the top-k coordinates per row (by weight), zero the rest. k>=D -> unchanged."""
    N, D = joint.shape
    if k >= D:
        return joint
    out = np.zeros_like(joint)
    idx = np.argpartition(joint, D - k, axis=1)[:, D - k:]   # top-k indices per row
    rows = np.arange(N)[:, None]
    out[rows, idx] = joint[rows, idx]
    return out


def mass_k(joint, levels=(0.90, 0.95, 0.99)):
    """Per-row: min #coords (sorted desc) to reach each mass level; return mean over rows."""
    p = joint / (joint.sum(1, keepdims=True) + 1e-12)
    ps = np.sort(p, axis=1)[:, ::-1]
    cum = np.cumsum(ps, axis=1)
    out = {}
    for L in levels:
        # first index where cumulative >= L, +1 for count
        krow = (cum < L).sum(1) + 1
        out[L] = float(krow.mean())
    return out


def run_dataset(name):
    data = load_dataset(name)
    split = split_data(data, SEED)
    # Derive K from the data so multi-class datasets (e.g. dermatology, K=6) get a K-wide
    # target c_y — create_kdm_model defaults to binary (num_classes=2) otherwise.
    n_classes = int(np.max(data['y'])) + 1
    model, config = create_kdm_model(name, data['cont_dim'], data['disc_dim'],
                                     num_classes=n_classes)
    initialize_components(model, split, config, seed=SEED)
    train_kdm(model, split, config, verbose=0)

    is_dual = config['architecture'] != 'single_branch'
    _, test_inputs = _prepare_inputs(split, is_dual)
    y_test = split['y_test']

    # branch outputs via cache_forward
    cache = model.cache_forward(test_inputs)
    a = cache['continuous_processed']          # (N, d_c)
    b = cache['discrete_processed']            # (N, d_d)
    joint = reconstruct_joint(a, b)            # (N, D)
    N, D = joint.shape

    tgt = model.layers_dict['target']
    c_x = keras.ops.convert_to_numpy(tgt.c_x)
    c_y = keras.ops.convert_to_numpy(tgt.c_y)
    c_w = keras.ops.convert_to_numpy(tgt.c_w)
    sigma = float(keras.ops.convert_to_numpy(tgt.kernel.sigma))

    # ---- GATE 2: numpy target-forward must match model.predict on the UNPRUNED joint ----
    ref = model.predict(test_inputs, verbose=0)               # (N,K) from the real graph
    mine = target_forward_numpy(joint, c_x, c_y, c_w, sigma)
    gate = float(np.max(np.abs(ref - mine)))
    gate_ok = gate < 1e-3

    # ---- Measurement 1: sparsity ----
    mk = mass_k(joint)
    p_norm = joint / (joint.sum(1, keepdims=True) + 1e-12)
    ess = float((1.0 / (p_norm ** 2).sum(1)).mean())          # effective support, mean over rows

    stats = dict(dataset=name, D=D, n_comp_target=c_x.shape[0],
                 k90=mk[0.90], k95=mk[0.95], k99=mk[0.99],
                 k95_frac=mk[0.95] / D, k99_frac=mk[0.99] / D,
                 ess=ess, ess_frac=ess / D,
                 gate_max_abs_err=gate, gate_ok=gate_ok)

    # ---- Measurement 2: accuracy/NLL vs top-k pruning ----
    y_ref = mine.argmax(1)                                    # our unpruned argmax (== ref by gate)
    acc_full = float((y_ref == y_test).mean())
    K = c_y.shape[1]
    ks = sorted({1, 2, 4, 8, 16, 32, 64, D})
    sweep = []
    for k in ks:
        if k > D:
            continue
        pj = topk_prune(joint, k)
        pr = target_forward_numpy(pj, c_x, c_y, c_w, sigma)
        yp = pr.argmax(1)
        acc = float((yp == y_test).mean())
        yprob = pr[:, 1] if K == 2 else pr[np.arange(len(y_test)), y_test]
        nll = negative_log_likelihood(y_test, pr[:, 1]) if K == 2 else float(
            -np.mean(np.log(np.clip(pr[np.arange(len(y_test)), y_test], 1e-12, 1))))
        fidelity = float((yp == y_ref).mean())
        retained = float((pj.sum(1) / (joint.sum(1) + 1e-12)).mean())
        sweep.append(dict(dataset=name, D=D, k=k, k_frac=k / D,
                          accuracy=acc, acc_delta_pp=(acc - acc_full) * 100,
                          nll=nll, fidelity=fidelity, mass_retained=retained))
    return stats, sweep, acc_full


def main():
    all_stats, all_sweep = [], []
    for ds in DUAL_BRANCH:
        print(f"\n{'='*60}\n{ds}\n{'='*60}")
        try:
            stats, sweep, acc_full = run_dataset(ds)
        except Exception as e:
            print(f"  SKIP {ds}: {e}")
            continue
        print(f"  D={stats['D']}  gate_ok={stats['gate_ok']} (max|err|={stats['gate_max_abs_err']:.2e})")
        print(f"  k@95%={stats['k95']:.1f}/{stats['D']} ({stats['k95_frac']*100:.1f}%)  "
              f"k@99%={stats['k99']:.1f} ({stats['k99_frac']*100:.1f}%)  ESS={stats['ess']:.1f}")
        print(f"  full acc={acc_full*100:.1f}%")
        for row in sweep:
            print(f"    k={row['k']:4d} ({row['k_frac']*100:5.1f}% of D): acc {row['accuracy']*100:5.1f}% "
                  f"(Δ{row['acc_delta_pp']:+.2f}pp)  fidelity {row['fidelity']*100:5.1f}%  mass {row['mass_retained']*100:5.1f}%")
        all_stats.append(stats)
        all_sweep.extend(sweep)
    os.makedirs('results', exist_ok=True)
    pd.DataFrame(all_stats).to_csv('results/joint_sparsity_stats.csv', index=False)
    pd.DataFrame(all_sweep).to_csv('results/joint_sparsity_sweep.csv', index=False)
    print("\nSaved results/joint_sparsity_stats.csv + results/joint_sparsity_sweep.csv")


if __name__ == '__main__':
    main()
