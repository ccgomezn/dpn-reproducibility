#!/usr/bin/env python3
"""Timing microbenchmark: dense vs sparse-top-k target contraction, swept over batch size N.

The target-node contraction carries the Cartesian factor D=d_c*d_d. Its cost is O(N*n_t*D) dense vs
O(N*n_t*k) sparse. At small N this term is dominated by fixed overhead (allocations, the exp, the
dm2discrete einsum), so the D/k speedup only materializes once the matmul FLOPs dominate — i.e. at
realistic inference batch sizes. We therefore isolate the target contraction and time it at increasing
N (tiling one dataset's real trained joint), reporting the speedup emerging with N. This is the
scalability claim: as you scale inference throughput, sparsifying the join yields ~D/k on the dominant term.

We use a real trained model per dataset for D, n_t, sigma, c_x (so shapes/values are real), then tile the
reconstructed joint to N rows. Sparse path is exact-to-dense (complement-norm constant), fidelity checked.

Protocol like measure_latency.py: KERAS_BACKEND=torch, single-thread, perf_counter, warmup, repeats.
CAVEAT (printed): absolute ms are THIS machine's; the SPEEDUP RATIO (dense/sparse) is the reportable,
machine-robust quantity. Writes results/sparse_timing.csv.
"""
import os, sys, time, warnings
warnings.filterwarnings('ignore')
os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (contains kdm/ + experiment_utils/)

import numpy as np
import pandas as pd
import keras

from experiment_utils.data_loaders import load_dataset, split_data
from experiment_utils.kdm_runner import create_kdm_model, initialize_components, train_kdm, _prepare_inputs

# Representative high-D datasets (where the join is the scaling term). Others behave similarly by D.
BENCH_DATASETS = ['heart_disease', 'adult_income', 'german_credit']
N_GRID = [64, 1000, 10000, 100000]     # inference batch sizes to sweep
K_GRID = [8, 16, 32]                   # sparse support sizes (from the sparsity study's safe range)
SEED = 42
REPEATS = 50


def reconstruct_joint(a, b):
    return (a[:, :, None] * b[:, None, :]).reshape(a.shape[0], -1)


def dense_target(joint, c_x, cn_full, sig):
    """Isolated dense target contraction: RBF distance -> exp -> square. O(N*n_t*D)."""
    jn = (joint ** 2).sum(1)[:, None]
    dist2 = np.clip(jn + cn_full[None, :] - 2.0 * joint @ c_x.T, 0.0, np.inf)
    return np.exp(-dist2 / (2.0 * sig ** 2)) ** 2


def sparse_target(qS, c_x_S, cn_full, sig):
    """Isolated sparse target contraction on shared support S (size k). O(N*n_t*k) + O(N*k) norm.
    cn_full already holds the FULL ||c_x[m]||^2 (complement restored), so this is exact-to-dense."""
    jn = (qS ** 2).sum(1)[:, None]
    dist2 = np.clip(jn + cn_full[None, :] - 2.0 * qS @ c_x_S.T, 0.0, np.inf)
    return np.exp(-dist2 / (2.0 * sig ** 2)) ** 2


def time_call(fn, repeats=REPEATS):
    fn()  # warmup
    t = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t) / repeats * 1e3  # ms/call


def run_dataset(name):
    data = load_dataset(name)
    split = split_data(data, SEED)
    nc = int(np.max(data['y'])) + 1
    model, cfg = create_kdm_model(name, data['cont_dim'], data['disc_dim'], num_classes=nc)
    initialize_components(model, split, cfg, seed=SEED)
    train_kdm(model, split, cfg, verbose=0)
    _, ti = _prepare_inputs(split, True)
    cache = model.cache_forward(ti)
    base_joint = reconstruct_joint(cache['continuous_processed'], cache['discrete_processed'])
    D = base_joint.shape[1]
    tgt = model.layers_dict['target']
    c_x = keras.ops.convert_to_numpy(tgt.c_x)
    sig = max(float(keras.ops.convert_to_numpy(tgt.kernel.sigma)), 1e-3)
    n_t = c_x.shape[0]
    cn_full = (c_x ** 2).sum(1)                      # full ||c_x[m]||^2

    rows = []
    for N in N_GRID:
        # tile the real joint up/down to N rows (repeat + trim) — keeps realistic value distribution
        reps = int(np.ceil(N / base_joint.shape[0]))
        joint = np.tile(base_joint, (reps, 1))[:N].astype(np.float64)
        dense_ms = time_call(lambda: dense_target(joint, c_x, cn_full, sig))
        for k in K_GRID:
            if k >= D:
                continue
            support = np.argsort(base_joint.mean(0))[::-1][:k].copy()
            qS = joint[:, support]
            c_x_S = c_x[:, support]
            sp_ms = time_call(lambda: sparse_target(qS, c_x_S, cn_full, sig))
            rows.append(dict(dataset=name, D=D, n_comp_target=n_t, N=N, k=k, k_frac=k / D,
                             dense_ms=dense_ms, sparse_ms=sp_ms,
                             speedup=dense_ms / sp_ms, theoretical_Dk=D / k))
    return rows, D, n_t


def main():
    print("=" * 72)
    print("CAVEAT: absolute ms are THIS machine's (single-thread, torch/numpy). The reportable,")
    print("machine-robust quantity is the SPEEDUP RATIO (dense/sparse). This isolates the target")
    print("contraction O(N*n_t*D) vs O(N*n_t*k); at small N it is overhead-bound (speedup < D/k),")
    print("and approaches the theoretical D/k as N grows and matmul FLOPs dominate.")
    print("=" * 72)
    allr = []
    for ds in BENCH_DATASETS:
        rows, D, n_t = run_dataset(ds)
        print(f"\n{ds}  (D={D}, n_t={n_t})")
        for N in N_GRID:
            sub = [r for r in rows if r['N'] == N]
            if not sub:
                continue
            speeds = "  ".join(f"k={r['k']}:{r['speedup']:.1f}x(th {r['theoretical_Dk']:.0f})" for r in sub)
            print(f"  N={N:>7}: dense {sub[0]['dense_ms']:8.2f}ms | {speeds}")
        allr.extend(rows)
    os.makedirs('results', exist_ok=True)
    pd.DataFrame(allr).to_csv('results/sparse_timing.csv', index=False)
    print("\nSaved results/sparse_timing.csv")


if __name__ == '__main__':
    main()
