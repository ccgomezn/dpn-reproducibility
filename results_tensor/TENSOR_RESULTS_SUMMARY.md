# Tensor-model results summary (all verified from results_tensor/)

## Primary 10x5 (DPN, tensor) — accuracy | NLL
| dataset | acc% | NLL | vs cartesian acc |
|---|---|---|---|
| heart_disease | 84.91 | 0.434 | -0.14 |
| german_credit | 74.93 | 0.543 | -0.83 |
| pima_diabetes | 75.17 | 0.575 | 0.00 |
| australian_credit | 87.39 | 0.381 | -0.19 |
| crx | 87.78 | 0.373 | -0.17 |
| auto_mpg | 92.86 | 0.283 | +0.36 |
mean delta -0.16pp; no conclusion changes.

## Ablation (tensor, median acc%) — MERGED (results_tensor/powered_ablation_results.MERGED.csv)
| dataset | full | no_cart | single | kernel_choice | proto_half | proto_double |
|---|---|---|---|---|---|---|
| heart | 84.7 | 84.0 | 79.7 | 85.7 | 84.0 | 86.6 |
| german | 75.5 | 75.2 | 72.5 | 75.0 | 74.5 | 75.8 |
| australian | 88.0 | 87.0 | 84.8 | 87.0 | 87.0 | 87.7 |
| pima | (single-branch only) 75.2 |
CLAIMS HOLD: dual-branch decisive (-3.0 to -5.1pp single); merge>concat (+0.2 to +1.1pp).

## Multiclass (Dermatology, tensor): 93.9 +/- 5.0%, macroF1 0.889, NLL 0.360
  ** BIG CHANGE: cartesian paper had 65.8% "capability only"; tensor is COMPETITIVE (~baselines ~95%). **

## Regression (Auto MPG, tensor): RMSE 3.18 +/- 0.22, GaussNLL 5.59, CRPS 1.81 (~unchanged from cartesian)

## Reverse (tensor, mean 4ds x 5seed):
  held-out cont feature: KDM RMSE 1.100 (kNN 0.916, Mean 1.008, MSPN 0.994) -> KDM still weak, claim holds
  label query acc: KDM 85.0 > EiNet 80.1 > MSPN 73.6 > imputers 58.5 -> KDM strongest, claim holds
  discrete-feature query: GUARDED (needs manual tensor re-derivation) -- NOT run

## Structure comparison: INCOMPLETE -- only heart_disease ran (structured 84.1 vs flat 84.9). Other 6 datasets did NOT complete.

## Sparsity accuracy-vs-k: NOT re-run (needs manual tensor-measure rework). Section prose already rewritten w/ 2delta bound.

## Paired significance (tensor DPN, from significance_results_TENSOR.csv)
Probabilistic accuracy tally: **27 wins, 2 ties, 1 loss** over 30 cells (5 baselines x 6 datasets).
  per baseline: BN 5W/1T | CC 6W | EiNet 4W/1T/1L | KDM_Flat 6W | MSPN 6W
  the 1 loss = PIMA vs EiNet (same as cartesian); the ties = German vs EiNet.
CAVEAT: **PFC missing** from tensor sig run (its per-fold npz weren't in the merged dir),
so this is 30 cells not the paper's 36. To match the paper exactly, re-add PFC folds and rerun,
OR rescope the claim to the 5 baselines shown. NEEDS USER/FABIO DECISION.
DISCRIMINATIVE + NLL tallies also in the CSV (table='discriminative'/'nll') — not summarized here.

## HANDOFF — what still needs a human decision / manual work (NOT done autonomously):
1. Significance claim rescoping: PFC missing (30 vs 36 cells). Re-add PFC or rescope.
2. Structure comparison: only heart ran in tensor; other 6 datasets incomplete.
3. Multiclass jumped 65.8% -> 93.9% (big positive) — needs a rewrite from "capability only" to "competitive", author's call on framing.
4. Sparsity accuracy-vs-k: not re-run (needs tensor-measure rework of run_joint_sparsity.py).
5. Reverse discrete-feature query: guarded (needs tensor re-derivation).
6. Many derived numbers in prose (deltas vs EiNet, KDM-Flat gains, abstract tallies) still reference cartesian — updated ONLY the two main tables so far.

## Files:
- examples/results_tensor/repeated_cv_results.csv         (primary tensor)
- examples/results_tensor/powered_ablation_results.MERGED.csv (ablation tensor, complete)
- examples/results_tensor/significance_results_TENSOR.csv  (paired tests, tensor, PFC missing)
- examples/results_tensor/{multiclass,regression,reverse_inference,structured_cv}_results.csv
- Original cartesian results in examples/results/ RESTORED and intact.
