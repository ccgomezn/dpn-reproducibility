# JMLR Extra Experimentation — Results Summary

**Generated:** 2026-07-02. **Protocol:** repeated stratified 10×5-fold CV = 50 estimates per cell
(except where noted), leakage-free per-fold preprocessing, fixed seeds 42–46 as a labeled subset.
**Scope run:** the 7 "fast" datasets. **Deferred (not run):** Adult Income (~30k rows) and
Wine Quality (~6.5k) — heavier, staged for a later run.

> **Status of these numbers:** all figures below are pulled directly from the result CSVs in
> `examples/results/`. Nothing has been sent anywhere — this is a local compile for review.
> Honesty notes are included where a result is weak or a claim is only partially supported.

---

## E1 + E2 — Headline: repeated-CV accuracy + paired significance (MUST-HAVE)

DPN vs the probabilistic-model baselines, mean accuracy % over 50 folds, and whether the paired
difference is significant (min(Wilcoxon, paired-t) p<0.05). **This is the strongest result of the set.**

| Dataset | DPN | EiNet (strongest baseline) | DPN vs EiNet | DPN vs MSPN / CC / PFC / KDM-flat |
|---|---|---|---|---|
| heart_disease | **85.1** [83.9, 86.2] | 80.0 | **+5.0pp, sig** | all sig better (+8 to +18pp) |
| australian_credit | **87.6** [86.8, 88.3] | 84.7 | **+2.8pp, sig** | all sig better (+5 to +30pp) |
| crx | **87.9** [87.2, 88.7] | 85.6 | **+2.3pp, sig** | all sig better (+7 to +31pp) |
| german_credit | **75.8** [75.0, 76.6] | 74.0 | **+1.8pp, sig** | all sig better (+4 to +16pp) |
| auto_mpg | **92.5** [91.5, 93.5] | 90.1 | **+2.4pp, sig** | all sig better |
| pima_diabetes | 75.2 [74.3, 76.0] | **77.0** | **−1.8pp, sig (DPN loses)** | sig better vs MSPN/CC/PFC/KDM-flat; tie vs BN_Disc |

**Honest headline:** DPN is the **significantly best probabilistic classifier on 5 of 6 datasets**,
with **one significant loss to EiNet on PIMA**. The tight 50-fold CIs make these gaps real (not
seed noise) — this is stronger than the earlier "competitive / statistically tied" framing and is
now statistically backed. State the PIMA loss honestly.

- Full per-cell tables: `results/repeated_cv_results.csv`; LaTeX in `paper/cv_results_*.tex`.
- Significance: `results/significance_results.csv`; nearly all discriminative/probabilistic/NLL
  cells are significant at p<0.05.
- **Compile caveat:** E1's baseline auto-discovery also globbed the E4 `ablation_*` prediction
  prefixes (shared predictions dir) and two harness sentinels (`method_fn`, `_majority_method_fn`),
  producing extra comparison rows in `significance_results.csv`. The 6 real baselines are
  KDM_Flat, MSPN, EiNet, CC, PFC, BN_Disc — filter to those for the paper table.

---

## E3 — Reverse / any-direction inference (MUST-HAVE, the differentiator)

Hold out one feature at test time, predict it from the rest. 4 datasets × 5 seeds (n=20).
Lower is better for RMSE / Gaussian-NLL / CRPS.

**Continuous held-out feature — DPN underperforms every baseline (all 4 datasets):**

| Method | RMSE | Gaussian NLL | CRPS |
|---|---|---|---|
| kNN imputer | **0.916** | **1.349** | **0.511** |
| MSPN | 0.994 | 1.592 | 0.546 |
| Mean/Mode | 1.008 | 1.435 | 0.559 |
| **DPN** | 1.103 | 2.049 | 0.648 |
| EiNet | N/A (no per-feature conditional) | | |

**Discrete / label query — DPN wins:** accuracy 84.4% ± 5.6% vs EiNet 80.1%, MSPN 73.6%,
imputers 58.5%.

**Honest finding:** DPN propagates **strongly toward the label** (its training objective) but its
**discriminatively-trained reverse density over features is weak** — beaten by trivial imputation.
This is the "propagate in any direction is asserted, and here is the honest limitation" result;
it directly motivates E3b. Data: `results/reverse_inference_results.csv`.

**Scope note (honest):** the discrete-feature reverse query is `p(x_feature | other features)`,
NOT additionally conditioned on the label — principled label conditioning is not recoverable
through the Cosine branch (documented in the code + Pineau checklist).

---

## E3b — Jointly-trained DPN (λ sweep) — the proposed fix for E3 (CONDITIONAL, triggered)

Adding a generative term `λ·(−log p(x,y))`. 4 datasets × 5 seeds × λ∈{0, 0.1, 1} (n=60).

| λ | Forward accuracy | Reverse-feature RMSE ↓ | Reverse-feature NLL ↓ |
|---|---|---|---|
| 0.0 | **84.75%** | 1.095 | 2.039 |
| 0.1 | 82.64% | 1.080 | 1.896 |
| 1.0 | 76.39% | 1.073 | 1.758 |

**Honest finding — partial fix, not a rescue:** the generative term moves reverse metrics in the
**right direction** (NLL improves ~14% monotonically; confirms the mechanism), but (a) the magnitude
is small — DPN never reaches the kNN baseline (0.916 RMSE); (b) it improves **calibration (NLL)** more
than **point accuracy (RMSE)**; (c) it **costs forward accuracy** (−8.4pp at λ=1). **λ=0.1 is the
sweet spot** (small forward cost, most of the NLL gain). Report as a directional validation + honest
tradeoff — do NOT claim it recovers reverse quality. Data: `results/joint_training_results.csv`.

---

## E4 — Powered multi-dataset ablation (STRONGLY-EXPECTED)

Median accuracy % over the CV folds; 'full' is the reference DPN. 4 primary datasets (PIMA is
single-branch, so only `single_branch` applies — dual-branch ablations correctly auto-skipped).

| Dataset | full | no-cartesian | single-branch | kernel-choice | proto ×2 | proto ×0.5 |
|---|---|---|---|---|---|---|
| heart_disease | 85.7 | 84.7 | 79.8 | 84.7 | 85.0 | 85.0 |
| german_credit | 75.8 | 75.0 | 72.5 | 74.2 | 76.5 | 74.8 |
| australian_credit | 88.0 | 86.6 | 84.8 | 87.0 | 87.3 | 87.3 |
| pima_diabetes | — | — | 75.6 | — | — | — |

**Cartesian-product effect (full − no-cartesian):** +1.0pp (heart), +0.8pp (german), +1.4pp
(australian) — **small but consistently positive.**

**Honest finding:** this supports the **rewritten "stability / modest-gain" framing**, NOT a
"Cartesian product is critical for accuracy" claim. The largest ablation drop is **single-branch**
(−3 to −6pp) — the dual-branch *structure* matters more than the Cartesian *merge* specifically.
Collapse-fold counts are low across configs (no config catastrophically destabilizes). Data:
`results/powered_ablation_results.csv`; LaTeX `paper/ablation_table.tex`.

---

## E5 — Multi-class + regression (STRONGLY-EXPECTED)

**Multi-class (Dermatology, K=6, 5 seeds):** accuracy **65.83% ± 14.90%**, macro-F1 0.477,
NLL 0.923. **Honest finding: capability demonstrated, but weak and unstable** — standard baselines
reach ~95% on Dermatology, and the ±15% seed variance signals instability (small test folds; config
not tuned for K=6). Report as "the framework generalizes to K>2" with an explicit caveat; do NOT
present 66% as competitive. Data: `results/multiclass_results.csv`.

**Regression (Auto-MPG continuous, RBF output kernel, 5 seeds):** RMSE **3.18 ± 0.19** mpg,
Gaussian NLL 5.59, CRPS 1.81. **Solid** — a reasonable regression result on a target ranging ~9–47
mpg, demonstrating the RBF-output-kernel path works end-to-end. Data: `results/regression_results.csv`.

---

## Overall honest read for the submission

- **Strong, statistically-backed wins:** E1/E2 (best probabilistic classifier on 5/6, tight CIs) and
  E5 regression. These carry the empirical case.
- **Honest, publishable limitations:** E3 (reverse-feature weakness under discriminative training),
  E3b (partial fix + accuracy tradeoff), E5 multiclass (capability shown, not competitive), E4
  (Cartesian effect real but small — stability story, not a big accuracy claim). One significant
  loss (PIMA vs EiNet) stated plainly.
- **Deferred:** Adult Income + Wine Quality full runs (compute); the E1 significance CSV needs the
  ablation/sentinel rows filtered to the 6 real baselines for the paper table.

**Artifacts (all local, nothing sent):** result CSVs in `examples/results/`, LaTeX tables in
`examples/paper/`, reproducibility bundle via `make_repro_package.py`, filled Pineau checklist in
`docs/PINEAU_CHECKLIST.md`.
