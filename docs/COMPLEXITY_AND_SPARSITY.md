# Computational Complexity and Sparse-Matrix Optimization of Deep Particle Networks

*A rebuttal-oriented technical note for reviewers who asked about scalability.*

**Stance.** The model has a fully characterized inference/training complexity, and the one place it blows up — the Cartesian join at the target node — is exactly the place a sparse-matrix / thresholded-join reformulation can attack. We state the exact costs, the exact scaling wall, precisely what sparsity does and does not buy, a concrete measurement plan to turn the theory into numbers, and a candid separation of what we can defend today versus what still needs measurement.

Every complexity claim below is read directly off the source: `KDMLayer.call` (`kdm/layers/kdm_layer.py:95–124`), `RBFKernelLayer.call` (`kdm/layers/rbf_kernel_layer.py:19–38`), `CosineKernelLayer.call` (`kdm/layers/cosine_kernel_layer.py:11–22`), `KDMGraphModel.call` (`kdm/models/kdm_graph_model.py:66–97`), and the tensor plumbing in `kdm/utils.py` (`pure2dm:43`, `dm2discrete:58`, `cartesian_product:73`). Per-dataset dimensions are from `examples/experiment_utils/configs.py` (with `fan_in_dim = dim_y_cont * dim_y_disc`, `kdm_runner.py:134`).

---

## 1. Setup and notation

A Deep Particle Network (DPN) / KDM graph is walked in topological order by `KDMGraphModel.call` (`kdm_graph_model.py:74–92`). Each non-input node runs exactly one `KDMLayer.call` on an input density matrix and emits a new one. The dual-branch graph used on the tabular datasets has three learnable nodes — a continuous branch, a discrete branch, and a target that merges them.

**Symbols.**

| symbol | meaning |
|---|---|
| $N$ | number of samples processed (batch axis `b`; total inference over a test set of size $M$ is this summed to $M$) |
| $\text{cont\_dim}$ | continuous input feature dimension (`dim_x` of `continuous_processed`) |
| $\text{disc\_dim}$ | discrete (one-hot) input feature dimension (`dim_x` of `discrete_processed`) |
| $n_c, n_d, n_t$ | component counts `n_comp_cont`, `n_comp_disc`, `n_comp_target` |
| $d_c, d_d$ | branch output-state dims `dim_y_cont`, `dim_y_disc` |
| $D$ | Cartesian dim at the target $= d_c \cdot d_d$ (= target `dim_x` = `fan_in_dim`) |
| $K$ | number of classes (`dim_y` of target, e.g. 2) |
| $n_{\text{in}}$ | number of components in the input KDM to a node (`inputs.shape[1]`) |
| $k$ | surviving joint-support size after thresholding ($k \le D$) |

**The one primitive.** Every node's cost is dominated by a single operation, the kernel Gram matrix
`out_vw = self.kernel(in_v, c_x)` (`kdm_layer.py:106`), which contracts `in_v` $(N, n_{\text{in}}, \text{dim}_x)$ against the prototype bank `c_x` $(n_{\text{comp}}, \text{dim}_x)$ to yield $(N, n_{\text{in}}, n_{\text{comp}})$.

- **RBF** (`rbf_kernel_layer.py:29–37`): `dist2 = A_norm + B_norm − 2·(A_reshaped @ Bᵀ)`; the matmul is $(N\,n_{\text{in}}, \text{dim}_x) \times (\text{dim}_x, n_{\text{comp}})$.
- **Cosine** (`cosine_kernel_layer.py:19–21`): L2-normalize both operands, then `einsum('...nd,md->...nm')` — the same contraction.

Both realize the same $(N\,n_{\text{in}}) \times \text{dim}_x \times n_{\text{comp}}$ contraction, so **regardless of kernel, one node costs $\Theta(N\, n_{\text{in}}\, n_{\text{comp}}\, \text{dim}_x)$**, and this matmul dominates whenever $\text{dim}_x \gtrsim 1$ (always). The `exp`/`norm`/`normalize`/`clip`/`concat` operations are $\Theta(N\,n_{\text{in}}\,\text{dim}_x)$ or $\Theta(N\,n_{\text{in}}\,n_{\text{comp}})$ — strictly sub-dominant.

**Modeling assumptions for the big-O.** We count real multiply–adds in the dense kernel matmul and the einsums, treating elementwise/broadcast ops as $O(1)$ per element. We assume a naive dense GEMM cost $O(nmk)$ — no BLAS blocking or sub-cubic tricks, none of which the code triggers. We report the dominant term per node with sub-dominant terms noted. All costs in Sections 2–3 are **dense (no pruning)** — exactly what the current code executes. `generative` is confirmed off on the inference path: the extra einsum/`log_weight()` block (`kdm_layer.py:108–112`, `rbf_kernel_layer.py:40`) is gated on `generative != 0` and contributes nothing at inference.

---

## 2. Exact complexity of DPN inference and training

### 2.1 The three nodes

Instantiating $n_{\text{in}}$ per node from the graph wiring: `continuous_processed` and `discrete_processed` each consume a single parent (`pure2dm` gives $n_{\text{in}}=1$). The `target` node has two parents, hits the `len(input_nodes) > 1` branch (`kdm_graph_model.py:79`), runs `cartesian_product([a,b])` then `pure2dm` — again $n_{\text{in}}=1$, but now over feature dimension $D$. **Every node has $n_{\text{in}}=1$**, so that factor collapses and the dominant per-node time is $\Theta(N \cdot n_{\text{comp}} \cdot \text{dim}_x)$.

### 2.2 Per-node table (dense)

| Node | $n_{\text{in}}$ | $\text{dim}_x$ | $n_{\text{comp}}$ | Kernel | **Dominant time** | Dominant activation space |
|---|---|---|---|---|---|---|
| `continuous_processed` | 1 | $\text{cont\_dim}$ | $n_c$ | RBF | $O(N\, n_c\, \text{cont\_dim})$ | $O(N\, n_c + n_c\,\text{cont\_dim})$ |
| `discrete_processed` | 1 | $\text{disc\_dim}$ | $n_d$ | Cosine | $O(N\, n_d\, \text{disc\_dim})$ | $O(N\, n_d + n_d\,\text{disc\_dim})$ |
| merge (`cartesian_product`+`pure2dm`) | — | — | — | — | $O(N\,D),\ D=d_c d_d$ | $O(N\,D)$ |
| **`target`** | 1 | $D=d_c d_d$ | $n_t$ | RBF | $\boxed{O(N\, n_t\, D)=O(N\, n_t\, d_c d_d)}$ | $O(N\, n_t + n_t\,D)$ |
| `dm2discrete` (target readout) | — | — | — | — | $O(N\, n_t\, K)$ | $O(N\, n_t)$ |

**Where $D$ enters, exactly.** $D$ is the **kernel feature dimension `dim_x` of the target `KDMLayer`** — the last axis of both `in_v` $(N,1,D)$ and the target `c_x` $(n_t, D)$, and the contracted axis of the RBF matmul (`rbf_kernel_layer.py:32`). $D$ does **not** appear as a separate multiplicative factor against $N$ and $n_t$; it lives *inside* the single term $N\cdot n_t\cdot D$. The merge glue (`cartesian_product` $O(N\,D)$, `pure2dm` $O(N\,D)$, `dm2discrete` $O(N\,n_t\,K)$) is all dominated by the target matmul.

### 2.3 Whole forward pass — time

Summing the dominant node terms gives the **safe general bound**:
$$
T_{\text{fwd}} = O\!\Big(\underbrace{N\, n_c\, \text{cont\_dim}}_{\text{cont branch}} + \underbrace{N\, n_d\, \text{disc\_dim}}_{\text{disc branch}} + \underbrace{N\, n_t\, d_c d_d}_{\text{target}}\Big).
$$

The target term dominates whenever $n_t\, d_c d_d \gtrsim n_c\,\text{cont\_dim} + n_d\,\text{disc\_dim}$, which holds for every high-$D$ dual-branch dataset because (i) $D=d_c d_d$ is the *product* of two dims each comparable to an input dim, and (ii) $n_t$ is the largest component count. This yields the target-dominated specialization:
$$
\boxed{\,T_{\text{fwd}} = O\!\big(N\, n_t\, d_c\, d_d\big) \quad\text{(target-dominated regime: heart, german, adult, australian, crx, dermatology)}\,}
$$

Per-dataset target-term magnitudes (exact, $n_t \cdot D$ multiply-adds per sample): heart $35\cdot196=6860$; german $40\cdot192=7680$; adult $70\cdot180=12600$; australian/crx $35\cdot168=5880$; dermatology $45\cdot96=4320$; **auto\_mpg $35\cdot36=1260$**. For auto\_mpg the target term is close to the branch terms, so we do **not** claim strict target dominance there — the safe statement is the general three-term bound.

### 2.4 Whole forward pass — space

The naive reduction that drops everything but the parameter bank is **wrong**: it omits the transient merged/pure-state tensor `in_v` of shape $(N, 1, D)$ produced by `cartesian_product`+`pure2dm`, which is $O(N\,D)=O(N\,d_c d_d)$. At inference this is the **single largest activation term**. For heart ($N\approx6000$, $D=196$, $n_t=35$): $N\cdot D = 1{,}176{,}000$, versus the target Gram term $N\cdot n_t = 210{,}000$ and the parameter bank $n_t\cdot D = 6{,}860$ — the $N\,D$ transient is $5.6\times$ the $N\,n_t$ term and $171\times$ the $n_t\,D$ term. Since $D \gg n_t$ (170–200 vs 35–70) and $N > n_t$ at any realistic batch, $N\,D$ dominates both. The correct peak forward activation space is therefore:
$$
\boxed{\,S_{\text{fwd}} = O\!\big(N\,n_t + N\,D + n_t\,D\big) = O\!\big((N+n_t)\,d_c\,d_d\big) \quad\text{(target-dominated regime)}\,}
$$
Equivalently, keep the general form $O\!\big(N(n_c+n_d+n_t) + N\,D + n_c\,\text{cont\_dim} + n_d\,\text{disc\_dim} + n_t\,D\big)$ and **do not drop the $N\,D$ term**. Note $D$ still appears only *linearly* in memory (never as $N\,n_t\,D$ the way it does in time), but for large-batch inference it is multiplied by the full $N$, so $D$ drives peak memory at the $N\,D$ rate — not merely the $n_t\,D$ parameter-bank rate.

### 2.5 Single-branch case (pima, wine) — no Cartesian

For pima and wine the graph is single-parent throughout: the `len(input_nodes) > 1` branch is never taken, **`cartesian_product` is never called**, and there is no outer-product blow-up. The target's `dim_x` is the branch output dim directly ($d=20$), not a product:
$$
T_{\text{fwd}}^{\text{single}} = O\!\big(N\, n_{\text{proc}}\, \text{feat\_dim} + N\, n_t\, d\big) = O(N\, n_t\, d),\qquad d=20.
$$
Contrast the target feature dim: **single-branch $d\approx20$ vs dual-branch $D=d_c d_d\approx170\text{–}200$** — a $\sim10\times$ inflation of the dominant matmul, purely from replacing a *sum* of branch dims with their *product*. Had the dual-branch target concatenated instead (`merge_mode='concat'`), its feature dim would be $d_c+d_d\approx28$, same order as single-branch. The blow-up is entirely a consequence of `cartesian_product` being the default (`merge_mode='cartesian'`).

### 2.6 Training vs inference

Training runs the **same forward graph** plus a backward pass. Backprop through each dense matmul/einsum is two matmuls of the same shapes → **same asymptotic cost**, so per-step training time is a small constant ($\approx2\text{–}3\times$) of forward time. End-to-end:
$$
T_{\text{train}} = O\!\big(\text{epochs}\cdot\lceil N_{\text{train}}/B\rceil \cdot (\text{per-batch fwd})\big) = O\!\big(\text{epochs}\cdot N_{\text{train}}\cdot n_t\, d_c d_d\big),
$$
with mini-batch $B$ (the $B$ inside a step and the $N_{\text{train}}/B$ steps cancel to $N_{\text{train}}$ per epoch). **Same asymptotics as inference, scaled by (epochs × steps) and a small backprop constant.** All trainable parameters ($c_x, c_y, c_w$ per `KDMLayer`, plus each RBF `sigma`, trainable per `rbf_kernel_layer.py:12–15`) participate in the backward pass without changing the order.

Inference is a single forward pass with no gradient tensors, so its activation space can be released node-by-node (only the current node's Gram matrix and its consumers' inputs need to live). Training must retain forward activations for backprop, raising peak memory by roughly the *sum* over nodes of the $O(N\,n_{\text{comp}})$ Gram matrices rather than their max.

### 2.7 The $N$ axis — linear, inductive, no $N \times N$ wall

$N$ never enters any layer as a matrix dimension; it only accumulates through the batch axis. There is no cross-sample interaction anywhere in `call`, the kernels, or `dm2discrete`, so inference is **embarrassingly parallel and exactly linear**, $\Theta(N \cdot C_{\text{model}})$. Critically, the second kernel operand is always the *fixed prototype set* `c_x` $(n_{\text{comp}}, d)$, never the other samples — so there is **no $O(N^2)$ kernel matrix**. DPN is inductive; the classic transductive-kernel memory wall does not apply. Peak activation memory per batch is $\Theta(b \cdot (n_{\text{comp}} + D + n_{\text{comp}}\,\text{dim}_y))$, independent of the total $N$ once batched.

---

## 3. The scaling wall: the Cartesian join $D = d_c \cdot d_d$

The single scaling wall is that the target-node kernel contracts over $D = d_c \cdot d_d$, the *product* of the two branch output dims, rather than their sum. Concretely, `cartesian_product` (`utils.py:79–81`) computes
$$
p_{(i,j)} = a_i\, b_j, \qquad \text{index } = i\cdot d_d + j \ \text{(row-major flatten)},
$$
the flattened **outer product** of the two branch distributions $a\in\mathbb{R}^{d_c}$, $b\in\mathbb{R}^{d_d}$. This $D$-vector becomes the target kernel's query `in_v`, and the target matmul pays $O(N\,n_t\,D)$.

Two facts fix the semantics of $a$ and $b$ exactly: each branch output is `dm2discrete(...)` (`utils.py:58–71`), which L2-normalizes each component vector $v$ over its last axis, renormalizes the component weights $w$ to sum to 1, and returns $\text{probs} = \text{einsum}('...j,...ji\to...i', w, v^2)$. Because squaring any L2-normalized vector yields entries in $[0,1]$ that sum to exactly 1, and $\sum_j w_j = 1$, we have
$$
\sum_i a_i = \sum_j w_j \underbrace{\big(\textstyle\sum_i \hat v_{ji}^2\big)}_{=\,1} = 1 \quad\text{exactly and unconditionally.}
$$
The final `clip(0,1)` is a no-op. **$a$ and $b$ are genuine probability vectors** — no non-negative-orthant or renormalization assumption is required (this corrects an earlier over-cautious hedge; squaring an L2-normalized vector always yields a probability vector, regardless of sign). The joint $p = \text{vec}(a b^\top)$ is thus a probability vector on $D$ coordinates, and $\|p\|_1 = \|a\|_1\|b\|_1 = 1$.

Per the config dims, $D\approx170\text{–}200$ while $d_c\approx10\text{–}20$, $d_d\approx14\text{–}18$, so $d_c+d_d \ll D$. **That gap is the entire lever** for the sparsification in Section 4.

---

## 4. Sparse-matrix optimization of the target join

### 4.1 The join is exactly rank-1 — but that alone does not shrink the matmul

$p = \text{vec}(a b^\top)$ is rank-1 by construction: the whole $D$-vector is determined by $d_c + d_d$ numbers. Two immediate consequences:

- **Transport/storage** of the join is $O(d_c + d_d)$ factored, versus $O(D)$ dense.
- **$\|p\|^2$ is free:** $\|p\|^2 = \big(\sum_i a_i^2\big)\big(\sum_j b_j^2\big)$, $O(d_c+d_d)$ — and this is exactly the `A_norm` term the RBF needs (`rbf_kernel_layer.py:29`).

A linear functional of $p$ collapses onto the factors *iff the prototype also factorizes*: if $c_x[m] = \text{vec}(u_m v_m^\top)$ then $\langle p, c_x[m]\rangle = (a^\top u_m)(b^\top v_m)$, $O(d_c+d_d)$. **But the trained target prototypes are free, dense, unfactored parameters** `c_x` of shape $(n_t, D)$ (`kdm_layer.py:76–81`, `random_normal` init, no rank-1 constraint). So for a general $c_x[m]$ the cross term $\langle p, c_x[m]\rangle$ does **not** factorize, and the dense contraction $p\,c_x^\top$ at $O(N\,n_t\,D)$ is genuinely required.

**Conclusion.** Rank-1 structure buys the storage/transport of the join and makes $\|p\|^2$ free, but it does **not** by itself reduce the dominant target matmul. The matmul reduction must come from **thresholding $p$ to a sparse support** — a different mechanism, stated separately below to avoid conflation.

### 4.2 Thresholding prunes the feature dimension $D$, not the prototype set $n_t$

This is the single most important precision point for a reviewer. In `out_vw = kernel(in_v, c_x)`:

- $n_t$ indexes **prototypes** (rows of `c_x`); the RBF compares **every** prototype to the input. Thresholding does **not** touch $n_t$.
- $D$ indexes the **coordinates of the joint feature vector** (columns contracted in $p\,c_x^\top$). Thresholding $p$ zeros/drops columns of that contraction.

So sparsity shrinks the contracted feature dimension $D \to k$ in $O(N\,n_t\,d)$; it leaves $N$ (batch) and $n_t$ (prototypes) alone. **One-line summary: it prunes the $d$ in $O(N\,n_t\,d)$, taking $d: D \to k$.**

### 4.3 Two thresholding rules

Let $p_{(i,j)} = a_i b_j$ and let $S$ be the surviving support.

- **Product / top-$k$ rule** $S_\tau = \{(i,j): a_i b_j > \tau\}$ — keeps the top joint-mass coordinates (equivalently top-$k$ on $p$).
- **Factored (rectangular) rule** $S_{\tau_a,\tau_b} = \{i: a_i > \tau_a\} \times \{j: b_j > \tau_b\}$ — thresholds each factor once ($O(d_c+d_d)$) and takes the Cartesian product of survivors, never materializing dense $p$. This keeps $(i,j)$ iff both marginals are individually large — a sufficient, not necessary, condition for $a_i b_j$ large.

These two sets are in general **incomparable** (neither contains the other) unless the thresholds are coupled; they are reconciled only through their separately-stated dropped masses. The clean error bound (Section 4.6) is stated for the product/top-$k$ rule ($\delta$ = mass below threshold). The rectangular rule's dropped mass factorizes as $\delta_{\text{rect}} = 1 - M_a M_b$ (Section 4.6).

### 4.4 Surviving support: the concentration multiplies

Under the rectangular rule, with per-branch surviving counts $s_c = |\{i: a_i > \tau_a\}|$ and $s_d = |\{j: b_j > \tau_b\}|$:
$$
k = |S_{\tau_a,\tau_b}| = s_c \cdot s_d \quad\text{exactly}, \qquad k = s_c s_d \ \ll\ D = d_c d_d.
$$
The multiplicative structure is the whole point: concentration in *each* branch multiplies into strong concentration in the join. If each branch places 90% of its mass on $s_c=3$, $s_d=4$ coordinates, then $k\approx12$ vs $D\approx170\text{–}200$ — better than $10\times$ reduction. A useful **concentration proxy** (heuristic, not a hard bound) is the participation ratio / inverse Rényi-2 support $s \approx 1/\sum_i a_i^2$; then the joint effective support is the *product* of the branch effective supports, $k \approx (1/\sum a_i^2)(1/\sum b_j^2)$. Under the product/top-$k$ rule $k$ is at most $s_c s_d$ and typically smaller.

### 4.5 Cost under sparsity

| Quantity | Dense | Sparse (support $k$) |
|---|---|---|
| Form / store the join | $O(D)$ (or $O(d_c+d_d)$ factored) | $O(d_c+d_d)$ to threshold factors, $O(k)$ to list survivors |
| $\|p\|^2$ for RBF | $O(D)$ | free: $(\sum a^2)(\sum b^2)$, $O(d_c+d_d)$ |
| **Target kernel matmul $p\,c_x^\top$** | $O(N\, n_t\, D)$ | $\boxed{O(N\, n_t\, k)}$ |
| `dm2discrete` at target | $O(N\, n_t\, K)$ | unchanged (acts on $n_t, K$) |

The dominant term is the matmul; the speedup factor on it is $D/k \approx (d_c d_d)/(s_c s_d)$.

**Correctness caveat for the RBF (must be stated).** The distance is $\|p - c_x[m]\|^2 = \|p\|^2 + \|c_x[m]\|^2 - 2\langle p, c_x[m]\rangle$. To exploit sparsity, all three terms must be restricted to the surviving set $S$ *consistently*. Note that "zeroing dropped coordinates" and "dropping dimensions entirely" are **not identical** for the RBF: zeroing keeps those dims in $\|c_x[m]\|^2$ (with query value 0) while dropping removes them. An exact-to-dense sparse kernel keeps the $O(k)$ matmul **and** adds back the precomputable complement constant $\sum_{c\notin S} c_x[m]_c^2$ per prototype (a one-time $O(n_t\,D)$ precompute). This gives $O(N\,n_t\,k)$ per-sample matmul with numerics matching the dense model exactly.

### 4.6 Approximation-error statement — stated honestly with its assumptions

Let $\tilde p$ be $p$ restricted to $S$ (dropped coordinates set to 0), and $\delta := \sum_{(i,j)\notin S} a_i b_j$ the **dropped joint mass**, so $\|p - \tilde p\|_1 = \delta$; keeping mass $\ge 1-\varepsilon$ means $\delta \le \varepsilon$.

**Exact pieces.** Because $p$ is a probability vector, under the rectangular rule the dropped mass factorizes:
$$
\delta_{\text{rect}} = 1 - \big(\textstyle\sum_{i: a_i>\tau_a} a_i\big)\big(\sum_{j: b_j>\tau_b} b_j\big) = 1 - M_a M_b \le (1-M_a) + (1-M_b),
$$
so **the joint dropped mass is at most the sum of the two per-branch dropped masses** (keep $1-\varepsilon/2$ of each branch → keep $\ge 1-\varepsilon$ of the join). This is the quantity the rectangular-rule bound uses; the product/top-$k$ rule uses $\delta$ = mass below threshold directly.

**The non-expansion.** `dm2discrete` returns class-probs $= \hat Y \hat w$, a **convex combination** ($\sum_m \hat w_m = 1$; each $\hat y_m^2$ a probability vector) with $\hat Y$ column-stochastic. This is an $\ell_1$ non-expansion (sup ratio $\le 1$, verified), so
$$
\|\text{class-probs}(p) - \text{class-probs}(\tilde p)\|_1 \le \|\hat w(p) - \hat w(\tilde p)\|_1.
$$
It suffices to bound how far the **responsibilities** $\hat w \in \Delta^{n_t-1}$ move.

**The responsibility perturbation.** For the RBF, $\hat w_m$ is a softmax over logits $-\|p - c_x[m]\|^2/\sigma^2$ — note the temperature is $1/\sigma^2$, **not** $1/2\sigma^2$, because the `square(out_vw)` step (`kdm_layer.py:107`) halves the effective variance. Softmax is $\tfrac12$-Lipschitz $\ell_1 \to \ell_1$ in its logits (tight, verified). The logit perturbation $\Delta_m = \|p-c_x[m]\|^2 - \|\tilde p - c_x[m]\|^2_S$ is a sum over the dropped coordinates and is **dominated by the linear cross term** $2\sum_{(i,j)\notin S} p_{(i,j)}\,c_x[m]_{(i,j)}$, which is linear in $\delta$; the quadratic $\sum_{\notin S} p^2$ term is higher-order and negligible (empirically $\sim10^{-5}$ vs the cross term's $\sim10^{-2}$ at 99% mass kept). Hence:

> **Theorem (informal, honest form).** If the sparsified join keeps at least $1-\varepsilon$ of the joint mass ($\delta \le \varepsilon$), the predicted class distribution changes by at most $O(\varepsilon/\sigma^2)$ in total-variation / $\ell_1$ distance:
> $$\|\hat w(p) - \hat w(\tilde p)\|_1 \le \frac{C}{\sigma^2}\,\delta, \qquad \|\text{class-probs}(p) - \text{class-probs}(\tilde p)\|_1 \le \frac{C}{\sigma^2}\,\delta.$$

**Assumptions and what is / is not rigorous.**
- *Rigorous:* the non-expansion $\hat Y \hat w$; the factorization $\delta_{\text{rect}} \le (1-M_a)+(1-M_b)$; the $\tfrac12$-Lipschitz softmax; $\sum a_i = 1$ exactly (Section 3).
- *Linear in $\delta$:* the bound is linear in the $\ell_1$ dropped mass $\delta$ — we do **not** need an $\ell_2$ dropped-mass form; the $\ell_2$ term is higher-order and negligible.
- *The one genuine non-universality:* the constant $C$ is a **finite, prototype-scale-dependent** constant — $C = O(\text{max prototype coordinate magnitude on } \bar S)$ given the trained weights. It is not a universal constant, so we present the theorem as a controlled-sensitivity statement (error vanishes linearly in $\delta$, at a rate that degrades as $1/\sigma^2$), not as a distribution-free guarantee. The $1/\sigma^2$ sensitivity is real and is the honest knob: small $\sigma$ → sharp kernel → more fragile to pruning.

---

## 5. What sparsity does and does NOT fix

**What it fixes.** The Cartesian blow-up is *prunable*. Thresholding the join attacks the exact term that scales with $D$, dropping the target matmul from $O(N\,n_t\,D)$ to $O(N\,n_t\,k)$ with $k \approx s_c s_d \ll D$, and the informal error analysis says the class posterior moves only $O(\delta/\sigma^2)$. On the high-$D$ datasets (heart, german, adult, dermatology) the target node is where most FLOPs live, so this is the highest-leverage single win. It is a static, per-sample-input-driven gate computable *before* the matmul (the joint's mass concentration is a property of the input to the node), which is exactly why it is structurally sound where a naive post-matmul weight threshold would not be.

**What it does NOT fix.**

1. **It prunes the feature dim, not the dense prototype kernel.** The RBF still compares *all* $n_t$ prototypes; sparsity does not touch $n_t$. It also does nothing for the **branch** nodes (their `dim_x` is small and dense). A separate, complementary optimization — **prototype pruning** — attacks $n_t$: `comp_w = normalize(|c_w| + eps)` is applied *after* the kernel matmul (`kdm_layer.py:107` follows `:106`), so a small `comp_w[j]` makes prototype $j$ *numerically inert* but **saves no matmul FLOPs** unless the low-weight columns of `c_x/c_y/c_w` are physically removed. Prototype pruning cuts the $n_t$ factor; sparse-join cuts the $D$ factor; they are complementary and multiplicative, but each leaves the other factor untouched. Whether trained `comp_w` is actually peaked enough to prune is **an unmeasured empirical claim** (init is uniform, `Constant(1/n_comp)`); the *mechanism* is exact from code, the *magnitude* is not.

2. **The RandomForest / XGBoost latency gap — and whether sparse-join closes it.** From the measured data (`examples/results/inference_latency.csv`), KDM runs at 0.49–2.24 ms/sample and XGBoost at 0.002–0.02 ms/sample: a **~100–400× per-sample gap** (e.g. german 1.86 vs 0.0051 ms ≈ 366×; adult 0.734 vs 0.00226 ms ≈ 325×). This is **not an $N$ problem** — both are $\Theta(N)$ — it is a per-sample-*constant* problem. A tree ensemble does $O(\#\text{trees}\cdot\text{depth})$ branch-predicted, cache-resident scalar comparisons and touches only the path it traverses; KDM does dense floating-point matmuls totalling $\sum n_{\text{comp}}\,\text{dim}_x$ MACs per sample and always touches the full prototype set. **Sparse-join narrows but does not close the gap.** A perfect $O(k)$ target matmul removes the $D/k$ factor from *one* node, but the branch RBF/Cosine matmuls ($O(N\,n_c\,\text{cont\_dim})$, $O(N\,n_d\,\text{disc\_dim})$) and the two `dm2discrete` einsums remain as a floor, and the workload stays a dense-GEMM workload rather than integer comparisons. Realistically, sparse-join (optionally with prototype pruning, multiplying the wins) moves KDM from ~100–400× slower toward perhaps ~1–2 orders of magnitude slower on high-$D$ datasets — while retaining the probabilistic / reverse-query capabilities trees lack. It does **not** make KDM tree-competitive on raw latency, and it does not touch the $N$ axis (nor need it — linear-$N$ with $O(\text{batch}\cdot n_{\text{comp}})$ memory is a strength). *(The latency CSV carries no batch-size/repeat metadata, so the 100–400× figures are order-of-magnitude, and we do not claim a clean monotone $D\to$latency law from 8 points; batching/warmup clearly move the constant too — e.g. adult at large $N$ is fastest per-sample despite large $D$.)*

---

## 6. Concrete measurement plan (turning the theory into numbers)

The plan is entirely **post-hoc on the forward pass** — no new training beyond the existing single seed-42 train-per-fold. It reuses `create_kdm_model`, `initialize_components`, `train_kdm`, `_prepare_inputs` (`kdm_runner.py`) and `_time_predict` (`measure_latency.py:49–57`), exactly as `measure_latency.py:60–71`. It applies to the **7 dual-branch datasets**; pima and wine are reported as controls ("N/A — single branch, no Cartesian merge"). Cached `predictions/DPN_*.npz` store only `y_true/y_prob/y_pred`, so a live model is required, but only forward passes are needed.

**Instrumentation (minimal core edits).** `cache_forward` (`kdm_graph_model.py:116–151`) already returns per-node `dm2discrete` outputs; grab the branch outputs $a=$`continuous_processed`, $b=$`discrete_processed` and reconstruct the joint **exactly**, matching `cartesian_product`'s row-major flatten:
`p_joint = (a[:,:,None] * b[:,None,:]).reshape(N, d_c*d_d)`.

**Gate 1 (index-map correctness).** Temporarily stash `inputs[:,:,1:]` inside the target `KDMLayer.call`, run one batch, assert `max|in_v.squeeze(1) − p_joint| < 1e-5`. If it fails, the row-major index map is wrong and everything downstream is invalid. Remove the hook after.

**Gate 2 (numpy target-forward faithfulness).** Re-implement the target forward in numpy from `c_x, c_y, c_w, sigma` (RBF → `square` → `comp_w` → `max(·,eps)` → normalize over components → `dm2discrete`), and assert `max|target_forward(p_joint) − model.predict(test_inputs)| < 1e-4` on the unpruned joint. This lets us attribute all accuracy loss to pruning, not to a re-implementation artifact.

**Measurement 1 — joint sparsity (is the rank-1 structure actually sparse?).** Per dataset over all test rows: renormalize each joint row (log the pre-normalization row-sum as a sanity column — expected to be $\approx1$ per Section 3), then report the **top-$k$ mass-retention curve** $C[k]$ (mean + 5/50/95 percentiles), $k$ needed for 90/95/99% mass (and $k/D$), the histogram of $\log_{10} p_{(i,j)}$ (fraction of coords below $10^{-3}, 10^{-4}, 10^{-6}$), and the **effective support** $\text{ESS} = 1/\sum p^2$ (and ESS/$D$). Rank-1 sanity: show joint $k@95\% \approx k_a@95\% \cdot k_b@95\%$ (the product of per-branch top-$k$), proving the sparsity is structural. Deliverables: Fig. S1 (retention curve vs $k/D$), Table S1 (ESS, $k@95/99\%$), Table S1b (rank-1 sanity). Expected spread: auto\_mpg ($D=36$, $d_d=3$) has little room to be sparse; dermatology/adult/german ($D\approx96\text{–}192$) are where the story lives — report all, no cherry-picking.

**Measurement 2 — accuracy/NLL vs pruning.** Two operators: **(A) threshold** $\tau$ over a log grid $\{0\} \cup \{10^{-6}\dots10^{-2}\}$; **(B) global top-$k$**, $k\in\{1,2,4,8,16,32,64,D\}$ (always include $k=D$ control). Prune the joint, recompute `target_forward`, and report vs the unpruned model: accuracy delta, NLL delta, **fidelity** (fraction of unchanged argmax), mean survivors $\bar k$ and $\bar k/D$, and total retained mass. Use `split['y_test']` labels. Cross-check the renorm-vs-not question empirically (the RBF `A_norm` changes with the query norm). Deliverables: Fig. S2a/b (Δacc, ΔNLL vs $\tau$), Fig. S2c (Δacc vs $k/D$ with the $k@95/99\%$ marks overlaid to test whether the theory predicts the elbow), Table S2 (the **safe operating point**: largest $\tau$ / smallest $k$ with $|\Delta\text{acc}|\le0.5\%$ and $\Delta\text{NLL}\le0.01$).

**Measurement 3 — timing microbenchmark (does $O(k)$ actually run faster?).** Time only the **target-forward** (isolating the $D$ term), plus full-model `model.predict` for context. Dense baseline $O(N\,n_t\,D)$ vs sparse variants: **(S1)** gather the $k$ surviving feature columns on a **shared batch support** (union of per-row top-$k$, or top-$k$ of the mean joint — stated explicitly to keep a single dense GEMM), computing the exact-sparse distance with the precomputed complement-norm constant (Section 4.5); **(S2)** masked-dense as a numerics anchor (S1 vs S2 argmax agreement must be 100%). Protocol matches `measure_latency.py`: `KERAS_BACKEND=torch`, single-thread, `perf_counter`, warmup, `repeats=100`, same machine so the dense number reproduces `inference_latency.csv` (heart 2.24, adult 0.73 ms/sample) as a validation row. Sweep $k\in\{1,\dots,128,D\}$. Deliverables: Fig. S3 (target-forward ms/µs-per-sample vs $k$, with dense-$D$ and safe-$k$ marked), Table S3 (dense ms, ms at safe-$k$, **speedup factor** $\approx D/k$ on the matmul term, full-model ms, and "target-forward as % of full predict" — flag datasets where branch cost dominates). Bounding sentence: speedup $\approx D/k$ on the matmul term only; the $A_{\text{norm}}$, `dm2discrete`, and branch terms are floors that cap end-to-end speedup.

**Determinism / output.** Seed 42 throughout; write raw numbers to `examples/results/joint_sparsity_{stats,sweep,timing}.csv` (repo CSV-in-results convention).

**Precise complexity claims the plan validates:** target matmul dense $O(N\,n_t\,D)$; exact-sparse on shared support of size $k$ is $O(N\,n_t\,k)$ + one-time $O(n_t\,D)$ complement-norm precompute + $O(N\,k)$ for $A_{\text{norm},S}$; branch kernels $O(N\,n_c\,\text{cont\_dim})$ and $O(N\,n_d\,\text{disc\_dim})$ unchanged; target `dm2discrete` $O(N\,n_t\,K)$ unaffected by $D$.

---

## 7. Claims we can defend vs claims we cannot yet

**Defensible to reviewers today (verified against source):**

1. **Exact dense complexity.** Per node $\Theta(N\,n_{\text{in}}\,n_{\text{comp}}\,\text{dim}_x)$; target $O(N\,n_t\,d_c d_d)$; whole-forward general bound $O(N(n_c\,\text{cont\_dim} + n_d\,\text{disc\_dim} + n_t\,d_c d_d))$, target-dominated specialization $O(N\,n_t\,d_c d_d)$ (with the honest auto\_mpg carve-out). Training = same asymptotics $\times$ (epochs $\times$ steps) $\times$ small backprop constant.
2. **Peak forward space** $O((N+n_t)\,d_c d_d)$ — including the $O(N\,D)$ transient (do not drop it).
3. **Linear, inductive $N$-scaling** with no $O(N^2)$ kernel matrix; memory $O(\text{batch}\cdot n_{\text{comp}})$, $N$-independent once batched.
4. **The wall is the Cartesian join** $D = d_c d_d$ (product, not sum): a $\sim10\times$ matmul inflation over concat/single-branch, entirely due to `cartesian_product`.
5. **The merge is exactly rank-1** ($p_{(i,j)} = a_i b_j$), and $a, b$ are exact probability vectors ($\sum a = 1$ unconditionally). The join transports in $O(d_c+d_d)$ and $\|p\|^2$ is free — but the trained `c_x` is dense/unfactored, so rank-1 alone does **not** shrink the dominant matmul.
6. **Thresholding shrinks the feature dim $D\to k$** (not $n_t$, not $N$), dropping the target matmul to $O(N\,n_t\,k)$, with $k\approx s_c s_d \ll D$ because per-branch concentration multiplies; an exact-to-dense sparse RBF is achievable via the precomputed complement-norm constant.
7. **Controlled error:** keeping joint mass $\ge 1-\varepsilon$ moves the class posterior by $\le O(\varepsilon/\sigma^2)$ in $\ell_1$/TV — rigorous non-expansion + $\tfrac12$-Lipschitz softmax, linear in $\delta$, with a finite prototype-scale constant $C$ and honest $1/\sigma^2$ sensitivity.
8. **Sparsity narrows but does not close the 100–400× tree gap** (per-sample-constant, not $N$).

**Not yet defensible — requires the Section 6 measurements:**

1. **The actual sparsity magnitude** of the joint on real test data (the specific $k/D$ at 95/99% mass) — theory predicts strong concentration, but the number must be measured (Measurement 1).
2. **The realized accuracy/NLL cost** of any given pruning level, and the empirical safe operating point (Measurement 2) — the error theorem gives a *rate*, not a dataset-specific number, and its constant $C$ is not pinned.
3. **The realized wall-clock speedup** — theory gives $D/k$ on the matmul term, but the $A_{\text{norm}}$/`dm2discrete`/branch floors and GEMM constants must be measured to state an end-to-end factor (Measurement 3), including whether the target layer even dominates for small-$N$ datasets.
4. **Whether prototype pruning is available** — the *mechanism* (small `comp_w` ⇒ inert prototype) is exact, but whether trained `comp_w` is peaked enough to prune, and the resulting $n_t/n_t'$, is unmeasured; no pruning is implemented in the current code.
5. **A distribution-free error guarantee** — the current bound is a controlled-sensitivity statement with a prototype-scale constant, not a universal bound; we do not claim otherwise.