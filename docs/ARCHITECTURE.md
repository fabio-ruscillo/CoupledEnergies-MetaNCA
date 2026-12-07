# Architecture Guide

This document explains how **Coupled Energy MetaLearnNCA (CE-MetaNCA)** solves few-shot grid transformations by separating **rule elaboration** (Meta-NCA) from **energy construction** (Active-NCA) and **energy minimization** (Hopfield-NCA + Focused Gibbs).

## 1. Closed-Loop Rule Elaboration (`src/ce_metanca/nca.py`)

Rather than encoding a support pair $(X_s, Y_s)$ in a single open-loop pass, `CEMetaNCA.adapt_rule` maintains an abstract `6x6` cellular rule lattice $R \in \mathbb{R}^{B \times (C_r + C_m) \times G \times G}$ initialized to zero ($C_r = 24$ exported rule registers $S_{\text{rule}}$ and $C_m = 16$ internal optimizer channels):

1. **Support Energy Probe:** Using the current rule registers $S_{\text{rule}}^{(k-1)}$, `ActiveGridNCA` + `HybridEnergyHeads` evaluate provisional energy potentials $(U_s, L_s, P_s, Q_s)$ on each support input $X_{s,b}$.
2. **Analytical Energy Residuals ($O(1)$, no solver unroll):** Exact conditional fields are computed directly at both the support target $Y_{s,b}$ and the initial copy $X_{s,b}$:
   $$e^{\text{PL}}_{b,i} = \operatorname{one\_hot}(Y_{s,b,i}) - \operatorname{softmax}\big(-D_i(Y_{s,b})\big), \qquad e^{\text{init}}_{b,i} = \operatorname{one\_hot}(Y_{s,b,i}) - \operatorname{softmax}\big(-D_i(X_{s,b})\big).$$
3. **Order-Invariant, Error-Gated Support Pooling (`SupportResidualEncoder`):** A `3x3` stem encodes $[X_s, Y_s, Y_s - X_s, e_{\text{PL}}, e_{\text{init}}, y, x, \text{border}]$ (optionally coupled with a shared per-color `3x3` cellular stream when `color_channels > 0` for $S_{10}$ palette symmetry), runs `support_steps` pure-local `3x3` NCA iterations with the packed sensory input clamped at each step, and applies `LayerNorm` to queries and keys before each of the $G^2$ rule cells queries these spatial tokens via multi-head content addressing. Per-support stimuli are weighted by the normalized residual norm $\eta_b^{(k)} \in [0, 1]$ and averaged across shots:
   $$A^{(k)} = \frac{1}{s}\sum_{b=1}^{s} \eta_b^{(k)}\, \Delta A_b^{(k)}.$$
   When all support residuals vanish, $\eta_b^{(k)} = 0$ and memory writes shut off automatically.
4. **Circular Cellular Refinement (`MetaRuleNCA`):** Concatenating $[R^{(k-1)}, A^{(k)}]$, five fixed pure-`3x3` filters (`Identity`, `Sobel x`, `Sobel y`, EngramNCA isotropic 9-point `Laplacian`, and `Diagonal Saddle`) with circular padding feed a contractive soft-RMS normalized `1x1` residual MLP for $N_{\text{meta}}$ steps.

## 2. Query Active-NCA (`src/ce_metanca/nca.py`)

Once adaptation finishes, $S_{\text{rule}}^{(K)}$ is frozen. For each unseen query $X_q$:

- Sensory channels `[one_hot(X_q), y_norm, x_norm, border_mask]` stay clamped at every step.
- Over $T_{\text{lat}}$ shared-weight steps (optionally coupled with a shared-across-colors `3x3` cellular stream $Z_{y,x,c} \in \mathbb{R}^{C_{\text{col}}}$ pooled via same-cell `[mean_c, max_c]` when `color_channels > 0`), each pixel:
  1. Reads $S_{\text{rule}}^{(K)}$ via multi-head cross-attention (`RuleCrossReader`) whose value and output projections carry **no bias**, guaranteeing exact zero message when $S_{\text{rule}} = 0$;
  2. Applies 5 pure-local `3x3` fixed filters with zero padding (`Identity`, `Sobel x`, `Sobel y`, EngramNCA 9-point `Laplacian` with diagonal weight half of cardinal neighbors, and `Diagonal Saddle`; optional `Laplacian d=2` when `use_dilated_laplacian=True`);
  3. Applies contractive soft-RMS normalization and bias-free multiplicative FiLM gating (`(1 + tanh(gamma)) * hidden + tanh(beta)`) derived from `msg` inside the `1x1` two-layer `tanh`-bounded residual MLP update, adding `msg` directly into the residual step so rule conditioning modulates local dynamics from step `0` while keeping exact identity dynamics when memory is empty (`msg = 0 => gamma = beta = 0`).
- Setting `firing_rate = 1.0` runs strictly synchronous deterministic cellular steps; when `firing_rate < 1.0`, training uses a `Bernoulli(firing_rate)` mask and evaluation scales deterministically by `firing_rate`.

## 3. FP32 Hybrid Classical Energy (`src/ce_metanca/energy.py`)

From the final pixel representations $H \in \mathbb{R}^{B \times N \times 32}$, `HybridEnergyHeads` runs with `autocast` disabled in **float32** (or `float64` when `.double()` is requested) to preserve small margin differences across three complementary terms:

$$E(Z \mid X_q, S_{\text{rule}}) = \sum_{i=1}^{N} U_i(Z_i) + \sum_{(i,j)\in\mathcal{E}_4} L_{ij}(Z_i, Z_j) + \frac{1}{2}\sum_{i \neq j} \big[P_i(Z_i)\!\cdot\! Q_j(Z_j) + Q_i(Z_i)\!\cdot\! P_j(Z_j)\big].$$

- **Copy-Well + Equivariant Per-Color Unary $U_i$:** $U_i(c) = \tilde{U}_i(c) + \phi_{\text{col}}(Z_{i,c}, H_i) - \alpha_i\,\mathbb{I}[c = X_{q,i}]$ separates *where to keep input colors* from *what new color to pick*, scoring unseen query colors symmetrically when `color_channels > 0`.
- **Color-Equivariant Potts + Input-Edge + Low-Rank 4/8-Neighbor Couplings $L_{ij} \in \mathbb{R}^{10 \times 10}$:** Stored along directed right and down edges (plus down-right `↘` and down-left `↙` diagonal edges when `use_diagonal_edges=True`), transposed for reverse edges, and parameterized as $-w_{\text{potts}} I - w_{\text{copy}}(x_i \otimes x_j) + \sum_{k=1}^{r_e} u_k v_k^\top$ (`edge_rank = r_e`), enriched with shared per-color edge projections when `color_channels > 0`.
- **Intensively Scaled Global Low-Rank Factors $P_i, Q_i \in \mathbb{R}^{10 \times r}$ ($r=8$):** Normalized by $1/\sqrt{N \cdot r}$ so global fields stay $O(1)$ per site while capturing long-range color consistency, alignments, and global rules in $O(N \cdot C \cdot r)$ time.

## 4. Two-Phase Energy Minimization (`src/ce_metanca/solver.py`)

At inference and validation, `solve_batch` (and single-query wrapper `solve_query`) minimizes $E(Z)$ starting from $X_q$ without gradients across batched queries in parallel:

1. **Phase A — Synchronous Hopfield-NCA Relaxation:** Soft color beliefs $p_i = \operatorname{softmax}(\beta v_i)$ evolve for `relax_steps` parallel steps ($v \leftarrow (1-\eta)v - \eta D(p)/s_q$), enabling coordinated multi-pixel transitions across energy barriers.
2. **Phase B — Parallel Focused Gibbs + 1-Sweep Greedy Polish:** $C$ chains start from diverse candidates ($X_q$, relaxed grid $Z_{\text{rel}}$, and unary argmin). Updates prioritize sites with negative local stability margin $m_i = \min_{a \neq Z_i} D_i(a) - D_i(Z_i) < 0$, refresh fields via vectorized $O(1)$ 4-neighbor updates plus rank-$2r$ matrix products, stop early when $\min_i m_i \ge \delta \cdot s_q$, and conclude with a deterministic zero-temperature greedy sweep.
