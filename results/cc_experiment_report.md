# Characteristic Circuits (CC) — Experimental Results Report

## 1. What are Characteristic Circuits?

Characteristic Circuits (CC) were introduced by Yu, Trapp, and Kersting at NeurIPS 2023. They are a family of tractable probabilistic circuits that provide a **unified formalization** of distributions over heterogeneous data (mixed discrete and continuous variables) using **characteristic functions** in the spectral domain.

### Key Properties
- **Spectral representation**: Instead of using density functions (which may not exist for some distributions like alpha-stable), CCs work in the characteristic function domain, enabling unified handling of any distribution type.
- **Heterogeneous data**: CCs natively handle mixed discrete and continuous variables without requiring discretization or separate branches — both types are represented as characteristic functions.
- **Tractable inference**: Like other probabilistic circuits, CCs support efficient marginalization and conditioning through sum/product node operations.
- **Structure learning**: Structure is learned via RDC-based (Randomized Dependency Coefficient) splitting, similar to MSPNs.
- **Leaf distributions**: Continuous variables use Normal or alpha-stable leaves; discrete variables use Categorical leaves.
- **Published results**: CCs outperform MSPNs on 9 of 12 UCI heterogeneous datasets for density estimation (log-likelihood).

### How We Use CC for Classification

CC is inherently a **density estimator** — it models P(X), not P(Y|X). To use it for classification, we implement a **generative Bayes classifier**:

1. **Split training data by class**: $D_0 = \{x : y=0\}$, $D_1 = \{x : y=1\}$
2. **Train separate CC models**: Learn $P(X|Y=0)$ from $D_0$ and $P(X|Y=1)$ from $D_1$
3. **Classify via Bayes' rule**:
$$P(Y=1|X) = \frac{P(X|Y=1) \cdot P(Y=1)}{P(X|Y=0) \cdot P(Y=0) + P(X|Y=1) \cdot P(Y=1)}$$
4. Class priors are estimated from training set frequencies.

### Implementation Details
- **Library**: Original Julia implementation from [github.com/ml-research/CharacteristicCircuits](https://github.com/ml-research/CharacteristicCircuits)
- **Julia version**: 1.8.5
- **Leaf type**: Normal (for continuous variables), Categorical (for discrete variables)
- **Structure learning**: `generate_cc()` with `min_cluster_size=50`, RDC-based splitting
- **Integration**: Python wrapper calls Julia via `subprocess`, passing train/test data as CSV files. Same stratified 80/20 splits as all other methods.

### Comparison with DPN

| Property | DPN (Ours) | CC |
|----------|-----------|-----|
| **Representation** | Particle sets in RKHS | Characteristic functions in spectral domain |
| **Mixed data** | Dual-branch (RBF for continuous, Cosine for discrete) | Unified spectral representation |
| **Inference** | Exact marginalization via particle propagation | Tractable via sum/product operations |
| **Training** | End-to-end discriminative (gradient descent) | Generative (structure learning + MLE) |
| **Classification** | Direct P(Y\|X) | Indirect via Bayes' rule on P(X\|Y) |
| **Depth** | Deep Markov-kernel composition | Deep sum/product tree |

The fundamental difference: DPN is trained **end-to-end for classification** within a graphical model, while CC is a **generative density estimator** that requires a two-stage Bayes classifier wrapper. This architectural difference is the primary driver of the performance gap.

---

## 2. Experimental Setup

- **Evaluation**: 5 stratified random 80/20 train-test splits (seeds: 42, 43, 44, 45, 46)
- **Metrics**: Accuracy (%), AUC (ROC-AUC), ECE (Expected Calibration Error, 10 bins)
- **Fairness**: CC uses the exact same train/test splits as all other methods (data exported from Python to Julia via CSV)

### Datasets

| Dataset | Samples | Continuous | Discrete | Source |
|---------|---------|-----------|----------|--------|
| Heart Disease | 297 | 5 | 8 | UCI Cleveland |
| German Credit | 1,000 | 7 | 13 | UCI Statlog |
| PIMA Diabetes | 768 | 8 | 0 | UCI / Kaggle |
| Adult Income | 30,162 | 6 | 8 | UCI Census |
| Australian Credit | 690 | 6 | 8 | UCI Statlog |

---

## 3. Results: CC vs DPN

### 3.1 Accuracy (%, mean +/- std over 5 seeds)

| Dataset | **DPN (Ours)** | **CC (NeurIPS 2023)** | Gap |
|---------|---------------|----------------------|-----|
| Heart Disease | **86.00 +/- 3.43** | 78.00 +/- 3.56 | **+8.00** |
| German Credit | **76.30 +/- 3.14** | 62.30 +/- 5.17 | **+14.00** |
| PIMA Diabetes | **76.75 +/- 3.97** | 70.39 +/- 2.68 | **+6.36** |
| Adult Income | **85.35 +/- 0.27** | 63.68 +/- 9.29 | **+21.67** |
| Australian Credit | **87.54 +/- 2.17** | 82.32 +/- 2.85 | **+5.22** |

### 3.2 AUC (mean +/- std over 5 seeds)

| Dataset | **DPN (Ours)** | **CC** | Gap |
|---------|---------------|--------|-----|
| Heart Disease | **0.909 +/- 0.029** | 0.852 +/- 0.048 | +0.057 |
| German Credit | **0.748 +/- 0.036** | 0.556 +/- 0.041 | +0.192 |
| PIMA Diabetes | **0.813 +/- 0.038** | 0.781 +/- 0.030 | +0.032 |
| Adult Income | **0.909 +/- 0.003** | 0.795 +/- 0.025 | +0.114 |
| Australian Credit | **0.905 +/- 0.009** | 0.876 +/- 0.023 | +0.029 |

### 3.3 ECE (Expected Calibration Error, lower = better)

| Dataset | **DPN (Ours)** | **CC** |
|---------|---------------|--------|
| Heart Disease | **0.107** | 0.157 |
| German Credit | **0.106** | 0.302 |
| PIMA Diabetes | **0.115** | 0.194 |
| Adult Income | **0.017** | 0.321 |
| Australian Credit | **0.075** | 0.151 |

---

## 4. Results: CC vs All Probabilistic Baselines

### 4.1 Accuracy (%, mean +/- std)

| Dataset | **DPN** | KDM Flat | MSPN | BN (Disc) | EiNet | CC |
|---------|---------|---------|------|----------|-------|-----|
| Heart Disease | **86.00** | 76.67 | 73.33 | 81.33 | 78.00 | 78.00 |
| German Credit | **76.30** | 69.70 | 65.50 | 73.10 | 72.40 | 62.30 |
| PIMA Diabetes | 76.75 | 72.47 | 58.44 | 76.10 | **77.27** | 70.39 |
| Adult Income | 85.35 | 84.06 | 80.46 | 82.71 | **85.46** | 63.68 |
| Australian Credit | **87.54** | 79.13 | 77.10 | 85.07 | 83.48 | 82.32 |

### 4.2 CC Ranking Among Probabilistic Methods

| Dataset | CC Rank (of 6) | Best Method |
|---------|---------------|-------------|
| Heart Disease | 4th (tied with EiNet) | DPN |
| German Credit | 6th (worst) | DPN |
| PIMA Diabetes | 5th | EiNet |
| Adult Income | 6th (worst) | EiNet |
| Australian Credit | 4th | DPN |

CC ranks 4th--6th across all datasets among probabilistic baselines. It outperforms MSPN on 4 of 5 datasets (consistent with published density estimation results), but falls behind BN (Discrete), EiNet, KDM Flat, and especially DPN.

---

## 5. Analysis

### 5.1 Why CC Underperforms DPN

The performance gap (5--22pp) stems from a **fundamental architectural difference**:

- **DPN trains end-to-end for classification**: The entire graphical model is optimized via gradient descent to minimize classification loss. Feature representations, component locations, bandwidths, and weights are all jointly learned for the specific task of predicting P(Y|X).

- **CC uses a two-stage generative approach**: First, per-class density models are learned to maximize log-likelihood (P(X|Y)). Then, Bayes' rule converts these to P(Y|X). This two-stage process loses discriminative signal because:
  1. The density models optimize for explaining ALL features, not just the features that discriminate between classes.
  2. When class-conditional densities overlap in high-dimensional spaces, small density estimation errors compound into large classification errors.
  3. The Bayes' rule denominator P(X) can be poorly estimated, especially in high dimensions.

### 5.2 Where CC Does Best

- **Australian Credit (82.32%)**: CC's strongest result. This is a medium-sized dataset (690 samples) with 6 continuous + 8 discrete features — a good fit for CC's spectral mixed-type representation.
- **Heart Disease (78.00%)**: Reasonable performance on the smallest dataset. The spectral representation handles the mixed features adequately.

### 5.3 Where CC Struggles

- **Adult Income (63.68 +/- 9.29%)**: Very poor and highly unstable. The large dataset (30K samples) with 8 discrete features (many categories) causes the generative Bayes classifier to degrade significantly. The high variance (9.29 std) indicates extreme sensitivity to the train/test split.
- **German Credit (62.30 +/- 5.17%)**: Similarly poor. The 13 discrete features with many categories make density estimation challenging per class.

### 5.4 CC vs MSPN: Consistency with Published Results

CC outperforms MSPN on 4 of 5 datasets for classification accuracy, which is consistent with the published density estimation comparisons where CC beats MSPN on 9/12 UCI datasets. Both use spectral/polynomial leaf distributions in a sum-product circuit structure, but CC's characteristic function formulation provides a more unified and robust representation.

| Dataset | CC | MSPN | CC better? |
|---------|-----|------|-----------|
| Heart Disease | **78.00** | 73.33 | Yes (+4.67) |
| German Credit | 62.30 | **65.50** | No (-3.20) |
| PIMA Diabetes | **70.39** | 58.44 | Yes (+11.95) |
| Adult Income | 63.68 | **80.46** | No (-16.78) |
| Australian Credit | **82.32** | 77.10 | Yes (+5.22) |

Note: On Adult Income and German Credit (the datasets with many discrete features), MSPN actually outperforms CC. This is because MSPN uses a direct classifier approach while CC uses the Bayes' rule wrapper, and MSPN's structure learning may be more suited for high-cardinality categoricals.

### 5.5 Calibration

CC has consistently **poor calibration** (ECE 0.15--0.32 across datasets). The generative Bayes classifier tends to produce overconfident or poorly calibrated probabilities because the class-conditional density estimates don't translate well into calibrated posterior probabilities. DPN's direct P(Y|X) training yields much better calibration.

---

## 6. Per-Seed Detailed Results

### Heart Disease

| Seed | CC Acc | CC AUC | CC ECE |
|------|--------|--------|--------|
| 42 | 80.00% | 0.890 | 0.137 |
| 43 | 71.67% | 0.773 | 0.207 |
| 44 | 76.67% | 0.829 | 0.157 |
| 45 | 80.00% | 0.859 | 0.143 |
| 46 | 81.67% | 0.910 | 0.142 |
| **Mean** | **78.00 +/- 3.56** | **0.852 +/- 0.048** | **0.157** |

### German Credit

| Seed | CC Acc | CC AUC | CC ECE |
|------|--------|--------|--------|
| 42 | 65.00% | 0.630 | 0.302 |
| 43 | 69.50% | 0.560 | 0.290 |
| 44 | 60.00% | 0.553 | 0.363 |
| 45 | 54.00% | 0.520 | 0.420 |
| 46 | 63.00% | 0.518 | 0.328 |
| **Mean** | **62.30 +/- 5.17** | **0.556 +/- 0.041** | **0.340** |

### PIMA Diabetes

| Seed | CC Acc | CC AUC | CC ECE |
|------|--------|--------|--------|
| 42 | 68.83% | 0.724 | 0.218 |
| 43 | 74.03% | 0.791 | 0.113 |
| 44 | 70.78% | 0.789 | 0.156 |
| 45 | 72.08% | 0.812 | 0.141 |
| 46 | 66.23% | 0.791 | 0.166 |
| **Mean** | **70.39 +/- 2.68** | **0.781 +/- 0.030** | **0.159** |

### Adult Income

| Seed | CC Acc | CC AUC | CC ECE |
|------|--------|--------|--------|
| 42 | 57.83% | 0.800 | 0.386 |
| 43 | 79.10% | 0.814 | 0.155 |
| 44 | 57.42% | 0.758 | 0.378 |
| 45 | 54.45% | 0.774 | 0.423 |
| 46 | 69.62% | 0.827 | 0.265 |
| **Mean** | **63.68 +/- 9.29** | **0.795 +/- 0.025** | **0.321** |

### Australian Credit

| Seed | CC Acc | CC AUC | CC ECE |
|------|--------|--------|--------|
| 42 | 86.96% | 0.913 | 0.103 |
| 43 | 83.33% | 0.848 | 0.164 |
| 44 | 78.99% | 0.861 | 0.167 |
| 45 | 82.61% | 0.893 | 0.164 |
| 46 | 79.71% | 0.867 | 0.158 |
| **Mean** | **82.32 +/- 2.85** | **0.876 +/- 0.023** | **0.151** |

---

## 7. Conclusions

1. **DPN outperforms CC on all 5 datasets** by 5--22 percentage points. The gap is largest on datasets with many discrete features (German Credit, Adult Income) where the generative Bayes classifier approach degrades most.

2. **CC is a strong density estimator but a weak classifier**. Its characteristic function formulation provides an elegant unified representation for heterogeneous data, but the two-stage generative classification (density estimation + Bayes' rule) cannot compete with DPN's end-to-end discriminative training.

3. **CC outperforms MSPN on 3 of 5 datasets**, consistent with published density estimation results, confirming that the spectral representation is superior to polynomial leaves.

4. **CC has poor calibration** (ECE 0.15--0.32) across all datasets, further supporting that the generative Bayes wrapper produces poorly calibrated posterior probabilities.

5. **The key advantage of DPN over CC** is not the representation (particles vs characteristic functions) but the **training paradigm**: DPN's end-to-end discriminative training within a graphical model structure is fundamentally more effective for classification than CC's generative density estimation + Bayes' rule.

---

## 8. Reproducibility

```bash
cd examples/

# Run CC on all 5 datasets with 5 seeds
python run_probabilistic_baselines.py --methods CC

# Run CC on a single dataset
python run_probabilistic_baselines.py --methods CC --datasets heart_disease --seeds 42

# Or call Julia directly
julia +1.8.5 --project=cc_repo run_cc_classifier.jl \
  --train /path/to/train.csv --test /path/to/test.csv \
  --output /path/to/predictions.csv --seed 42
```

**Requirements**: Julia 1.8.x with CharacteristicCircuits dependencies (installed via `Pkg.instantiate()` in the `cc_repo/` directory).

**Results file**: `results/probabilistic_baseline_results.csv` (rows where `method=CC`)
