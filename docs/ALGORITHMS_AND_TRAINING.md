# Algorithms, Parameters, Diagnostics, and Reproducibility

## 1. Training Objective (`src/ce_metanca/energy.py`)

CE-MetaNCA trains **without backpropagating through the discrete Gibbs solver**, combining local pseudolikelihood with a lightweight differentiable continuous trajectory surrogate:

- **Funnel Pseudolikelihood + Hopfield Trajectory Loss (`funnel_pseudolikelihood_loss`):** Evaluates exact conditional fields $D$ at the clean target $Y_q$, at a stochastic discrete bridge state $\tilde{S} = m \odot X_q + (1-m) \odot Y_q$ ($\rho \sim \mathcal{U}[\text{bridge\_min\_rate}, \text{bridge\_max\_rate}]$), and along a short differentiable `traj_steps` Hopfield-NCA rollout starting from $X_q$ ($v \leftarrow (1-\eta)v - \eta D(p)/s_q$, supervised with `fixed_margin_cross_entropy` on the final potentials). This aligns training gradients directly with the continuous basin traversed at inference.
- **Fixed Margin Cross-Entropy (`fixed_margin_cross_entropy`):** Excludes the true label $t$ from the `logsumexp` denominator and computes $\operatorname{softplus}(-m)$ where $m = z_t - \operatorname{LSE}_{c \neq t}(z_c)$, with optional `changed_pixel_weight` upweighting edited pixels ($Y_q \neq X_q$). This eliminates floating-point *Softmax Collapse* and AdamW *Slingshot* spikes even with `label_smoothing = 0.0`.
- **Multi-Query & Progressive Supervision (`CEMetaNCA.episode_loss`):** Adapts $S_{\text{rule}}$ once over $K' \sim \mathcal{U}\{K, K_{\max}\}$ rounds (*temporal jittering*), evaluates $m$ disjoint same-rule queries at both round $1$ (`0.25`) and final round $K'$ (`0.75`), and adds a support consistency term (`support_loss_weight`). Training saves dual validation checkpoints: `best.pt` (best `adapted_exact_grid`, breaking ties by lowest `val_loss`) and `best_loss.pt` (lowest `val_loss`).

## 2. Zero-Overhead Live Diagnostics and Timings (`src/ce_metanca/diagnostics.py`)

To collect rich scientific telemetry without slowing down GPU training:

- **Zero host-device syncs inside the minibatch loop:** `episode_loss` returns detached 0-D scalar tensors on `device` (`loss`, `clean_pl`, `bridge_pl`, `traj_pl`, `clean_exact`, `traj_exact`, `energy_reg`, `support_pl`, `eta_first`, `eta_final`, `rule_rms`), which `EpochAccumulator` sums in-place on the GPU and copies to the CPU **once per epoch** in a single vector transfer.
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
| `support_steps` | `0` | Pure-local `3x3` NCA spatial reasoning steps in `SupportResidualEncoder` |
| `meta_mlp_hidden` | `128` | Hidden width of the Meta-NCA `1x1` MLP |
| `active_channels` | `32` | Query Active-NCA latent state channels (must be even) |
| `color_channels` | `0` | Optional shared per-color `3x3` cellular channels ($S_{10}$ symmetry) |
| `color_update_every` | `2` | Step stride for coupled per-color `3x3` updates (`1` updates every step) |
| `active_steps` | `12` | Recurrent steps of Active-NCA per input |
| `active_mlp_hidden` | `64` | Hidden width of the Active-NCA `1x1` MLP |
| `use_dilated_laplacian` | `False` | Optional `d=2` Laplacian filter (disabled by default for pure `3x3` locality) |
| `use_diagonal_edges` | `False` | Enable 8-neighbor (`↘`, `↙`) local pairwise energy tables |
| `energy_rank` | `8` | Rank $r$ of global symmetric factors $P_i, Q_i$ |
| `edge_rank` | `4` | Rank $r_e$ of the directional low-rank 4-neighbor edge residual |
| `local_edge_hidden` | `64` | Hidden width of 4-neighbor edge MLPs |
| `copy_bias_init` | `1.0` | Initial bias favoring input color preservation |
| `firing_rate` | `0.5` | Cell update probability in training / scale in eval |
| `dropout` | `0.0` | Dropout probability inside NCA MLP hidden layers (`[0, 1)`) |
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
| `episodes_per_rule` | `None` | Optional cap on sampled episodes per rule per epoch (`None` uses full bank) |
| `permute_all_colors` | `False` | Permute all 10 colors `0..9` (including `0`) identically across an episode |
| `dihedral_augment` | `False` | Full 8-fold $D_4$ spatial augmentation (`rot90` + mirror reflection) |
| `batch_size` | `32` | Parallel episodes per optimizer step |
| `adaptive_batch_area` | `None` | Reference grid area $H \cdot W$ above which `batch_size` scales inversely |
| `epochs` | `200` | Training meta-epochs |
| `lr` / `min_lr` | `2e-3` / `1e-4` | Peak and asymptotic AdamW learning rates |
| `lr_schedule` | `"cosine"` | Learning-rate decay curve (`"cosine"` or horizon-free `"inv_sqrt"`) |
| `lr_decay_steps` | `8000` | Characteristic step scale $\tau$ for `"inv_sqrt"` decay |
| `warmup_steps` | `500` | Linear warmup duration in optimizer updates |
| `weight_decay` | `5e-4` | AdamW weight decay |
| `grad_clip` | `1.0` | Global L2 gradient norm clipping threshold |
| `bridge_weight` | `0.25` | Weight $\lambda_{\text{bridge}}$ on input-target bridge PL |
| `bridge_min_rate` / `bridge_max_rate` | `0.25` / `1.0` | Uniform sampling range for bridge corruption rate |
| `traj_weight` | `0.4` | Weight $\lambda_{\text{traj}}$ on differentiable Hopfield trajectory loss |
| `traj_steps` | `2` | Unrolled Hopfield relaxation steps in training trajectory loss |
| `traj_beta` / `traj_eta` | `2.0` / `0.5` | Inverse temperature and Euler step for training trajectory rollout |
| `changed_pixel_weight` | `1.0` | Relative loss weight on edited pixels ($Y_q \neq X_q$) |
| `hard_pixel_weight` | `0.0` | Blend weight `[0, 1]` on top-4 hardest pixels per grid for exact-grid focus |
| `contrastive_weight` | `0.0` | Scale-invariant global energy margin weight enforcing $E(Y_q) < E(Z_{\text{hard}})$ |
| `energy_reg` | `1e-4` | L2 regularization weight on energy potentials |
| `support_loss_weight` | `0.1` | Support consistency loss weight |
| `eval_every` | `10` | Validation cadence in epochs |
| `seed` | `1` | Master seed controlling sampling, NCA masks, and initialization |

## 4. Assumptions and Limitations

- **Aligned output shapes:** Predictions share the spatial shape $(H, W)$ of `query_inputs` (support and query shapes may differ from one another).
- **Pairwise capacity:** Local 4-neighbor tables $L_{ij}$ combine color-equivariant Potts and input-edge terms with a rank-`edge_rank` bilinear residual, while long-range pairwise interactions have rank at most `2 * energy_rank` (`16` at default).
- **Batched GPU decoding:** `solve_batch` decodes all queries in a batch simultaneously across parallel Gibbs chains; `solve_query` remains available as a single-query convenience wrapper.
