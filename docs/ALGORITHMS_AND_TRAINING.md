# Algorithms, Parameters, Diagnostics, and Reproducibility

## 1. Training Objective (`src/ce_metanca/energy.py`)

CE-MetaNCA trains **without backpropagating through the iterative solver**:

- **Funnel Pseudolikelihood (`funnel_pseudolikelihood_loss`):** Evaluates exact conditional fields $D$ both at the clean target $Y_q$ and at a stochastic discrete bridge state $\tilde{S} = m \odot X_q + (1-m) \odot Y_q$ ($\rho \sim \mathcal{U}[\text{bridge\_min\_rate}, \text{bridge\_max\_rate}]$). This removes energy barriers along trajectories from $X_q$ to $Y_q$.
- **Fixed Margin Cross-Entropy (`fixed_margin_cross_entropy`):** Excludes the true label $t$ from the `logsumexp` denominator and computes $\operatorname{softplus}(-m)$ where $m = z_t - \operatorname{LSE}_{c \neq t}(z_c)$. This eliminates floating-point *Softmax Collapse* and AdamW *Slingshot* spikes even with `label_smoothing = 0.0`.
- **Multi-Query & Progressive Supervision (`CEMetaNCA.episode_loss`):** Adapts $S_{\text{rule}}$ once over $K' \sim \mathcal{U}\{K, K_{\max}\}$ rounds (*temporal jittering*), evaluates $m$ disjoint same-rule queries at both round $1$ (`0.25`) and final round $K'$ (`0.75`), and adds a support consistency term (`support_loss_weight`).

## 2. Zero-Overhead Live Diagnostics and Timings (`src/ce_metanca/diagnostics.py`)

To collect rich scientific telemetry without slowing down GPU training:

- **Zero host-device syncs inside the minibatch loop:** `episode_loss` returns detached 0-D scalar tensors on `device` (`loss`, `clean_pl`, `bridge_pl`, `energy_reg`, `support_pl`, `eta_first`, `eta_final`, `rule_rms`), which `EpochAccumulator` sums in-place on the GPU and copies to the CPU **once per epoch** in a single vector transfer.
- **Boundary-only wall-clock timers (`timed_section`):** Synchronizes CUDA only at coarse epoch and evaluation phase boundaries, recording `train_sec`, `steps_per_sec`, `episodes_per_sec`, `elapsed_sec`, `peak_mem_mb`, `eval_sec`, `adapt_ms_per_episode`, and `solve_ms_per_query`.
- **Causal & solver telemetry (`evaluate_split`):** Logs paired `adapted_exact_grid`, `empty_exact_grid`, `wrong_rule_exact_grid`, `causal_gain_vs_empty`, `causal_gain_vs_wrong`, edit-localization metrics (`adapted_changed_accuracy`, `adapted_unchanged_accuracy`, `adapted_edit_precision`, `adapted_edit_recall`), and solver effort (`solver_mean_attempts`, `solver_early_stop_rate`).
- **Decoupled batch analysis & plotting (`analysis.py`, `plotting.py`):** `ce-metanca analyze` aggregates one or multiple seed directories into JSON/CSV reports (`mean` and `std`), while `ce-metanca plot` renders precomputed series without mixing preprocessing into matplotlib code.

## 3. Exposed Configuration Parameters and Defaults (`src/ce_metanca/config.py`)

### `ModelConfig`
| Parameter | Default | Description |
|---|---:|---|
| `num_colors` | `10` | Discrete grid vocabulary size ($\ge 2$) |
| `rule_grid_size` | `6` | Spatial width/height $G$ of the abstract Meta-NCA lattice |
| `rule_channels` | `24` | Exported rule program channels $S_{\text{rule}}$ |
| `meta_hidden_channels` | `16` | Private internal Meta-NCA channels |
| `meta_steps` | `4` | Circular NCA steps per adaptation round |
| `meta_mlp_hidden` | `128` | Hidden width of the Meta-NCA `1x1` MLP |
| `active_channels` | `32` | Query Active-NCA latent state channels (must be even) |
| `active_steps` | `8` | Recurrent steps of Active-NCA per input |
| `active_mlp_hidden` | `64` | Hidden width of the Active-NCA `1x1` MLP |
| `energy_rank` | `8` | Rank $r$ of global symmetric factors $P_i, Q_i$ |
| `local_edge_hidden` | `64` | Hidden width of 4-neighbor edge MLPs |
| `copy_bias_init` | `1.0` | Initial bias favoring input color preservation |
| `firing_rate` | `0.5` | Cell update probability in training / scale in eval |
| `adaptation_rounds` | `3` | Nominal closed-loop support rounds $K$ |
| `jitter_max_rounds` | `4` | Upper bound $K_{\max}$ for training temporal jittering |

### `SolverConfig`
| Parameter | Default | Description |
|---|---:|---|
| `relax_steps` | `10` | Hopfield-NCA continuous relaxation iterations |
| `relax_beta` | `2.0` | Inverse temperature $\beta$ during continuous relaxation |
| `relax_eta` | `0.5` | Euler step size $\eta \in (0, 1]$ in relaxation |
| `gibbs_chains` | `4` | Number of parallel discrete search chains |
| `gibbs_moves` | `128` | Move budget per chain |
| `gibbs_block` | `16` | Block length between exact energy/margin checks |
| `temperature` | `0.25` | Relative sampling temperature $t_0$ |
| `margin_threshold` | `0.5` | Relative local margin $\delta$ for early stopping (`None` disables) |
| `min_attempts` | `16` | Minimum attempts before margin stopping applies |
| `greedy_sweeps` | `1` | Final deterministic zero-temperature sweeps |

### `TrainConfig`
| Parameter | Default | Description |
|---|---:|---|
| `support_shots` | `1` | Solved support pairs $s$ per episode |
| `queries_per_episode` | `4` | Disjoint query pairs $m$ per episode |
| `batch_size` | `32` | Parallel episodes per optimizer step |
| `epochs` | `200` | Training meta-epochs |
| `lr` / `min_lr` | `2e-3` / `1e-4` | Peak and final cosine AdamW learning rates |
| `warmup_steps` | `500` | Linear warmup duration in optimizer updates |
| `weight_decay` | `5e-4` | AdamW weight decay |
| `grad_clip` | `1.0` | Global L2 gradient norm clipping threshold |
| `bridge_weight` | `0.35` | Weight $\lambda_{\text{bridge}}$ on input-target bridge PL |
| `bridge_min_rate` / `bridge_max_rate` | `0.25` / `1.0` | Uniform sampling range for bridge corruption rate |
| `energy_reg` | `1e-4` | L2 regularization weight on energy potentials |
| `support_loss_weight` | `0.1` | Support consistency loss weight |
| `eval_every` | `10` | Validation cadence in epochs |
| `seed` | `1` | Master seed controlling sampling, NCA masks, and initialization |

## 4. Assumptions and Limitations

- **Aligned output shapes:** Predictions share the spatial shape $(H, W)$ of `query_inputs` (support and query shapes may differ from one another).
- **Pairwise capacity:** Local 4-neighbor tables $L_{ij}$ have full rank (`10x10`), while long-range pairwise interactions have rank at most `2 * energy_rank` (`16` at default).
- **Single-query solver:** `solve_query` optimizes one query at a time across parallel Gibbs chains; batched multi-query decoding is left as a future acceleration step.
