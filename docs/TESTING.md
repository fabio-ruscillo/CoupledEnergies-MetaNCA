# Testing Guide

## Verified Environment

All tests were executed locally on **macOS (CPU)** with:
- Python `3.11.8`
- PyTorch `2.15.0`
- NumPy `2.4.6`
- pytest `9.2.0`

## Running the Test Suite

From the repository root (`Coupled-Energy-MetaLearnNCA/`):

```bash
pytest -v
```

Expect **68 passing tests** in ~9 seconds on CPU with zero stdout noise. All tests generate small deterministic synthetic grids locally and require neither GPU hardware nor external dataset archives.

Optional coverage check:

```bash
coverage run -m pytest
coverage report -m
```

## What Each Test Module Checks and Why

- **[test_config.py](../tests/test_config.py):** Verifies user configuration contracts (`firing_rate`, `jitter_max_rounds`, even `active_channels`, `temperature`, `min_lr <= lr`, `changed_pixel_weight`, `bridge_weight + traj_weight <= 1.0`, `dropout`) and lossless JSON round-tripping so invalid configurations fail fast at the public boundary.
- **[test_geometry.py](../tests/test_geometry.py):** Checks normalized `[-1, 1]` coordinates, `1x1` singleton axis handling, border masks, background-preserving palette bijections, and joint `C4` rotations.
- **[test_perception_and_nca.py](../tests/test_perception_and_nca.py):** Verifies zero Sobel/Laplacian response on constant circular grids, EngramNCA 9-point `3x3` Laplacian + diagonal saddle detection of symmetric diagonal neighbors, deterministic expectation scaling during `eval()`, exact zero readout and FiLM invariance (including per-color streams) when rule memory is zero, zero support stimulus when residuals vanish, and end-to-end gradient flow across all NCAs.
- **[test_hybrid_energy.py](../tests/test_hybrid_energy.py):** Checks the exact identity $D_k(c \mid Z) - D_k(v \mid Z) = E(Z_{k \leftarrow c}) - E(Z_{k \leftarrow v})$ across all pixels and colors, consistency between discrete and one-hot soft belief evaluations, copy-well initialization bias, and color-equivariant Potts diagonal couplings.
- **[test_losses.py](../tests/test_losses.py):** Verifies that `fixed_margin_cross_entropy` preserves nonzero, zero-sum gradients past the FP32 precision cliff (`margin = 20.0 > 16.6`), that `funnel_pseudolikelihood_loss` reduces to clean PL when `bridge_weight = 0`, that `changed_pixel_weight` upweights edited cells, and that differentiable Hopfield trajectory unrolling backpropagates to all energy potentials.
- **[test_solver.py](../tests/test_solver.py):** Checks simple unary greedy convergence (`12` visits on a `2x3` grid), exact numerical equivalence between cached `block=5` and uncached `block=1` Focused Gibbs (`torch.testing.assert_close`), early stopping at step `0` when margins exceed threshold, monotonic Hopfield free-energy descent, energy non-increase in `solve_query`, and multi-query decoding in `solve_batch`.
- **[test_episodes.py](../tests/test_episodes.py):** Verifies dataset path validation, closed-form `count_epoch_batches` consistency, disjoint support/query sampling, `episodes_per_rule` capping, and full `0..9` episode-consistent palette bijections (`permute_all_colors`).
- **[test_diagnostics_and_analysis.py](../tests/test_diagnostics_and_analysis.py):** Checks zero-sync `EpochAccumulator` averaging, `timed_section` wall-clock timing, live terminal formatting (`format_epoch_line`), multi-seed `analyze_batch` mean/std + CSV export, and `prepare_plot_data` preprocessing decoupled from matplotlib.
- **[test_model_and_training.py](../tests/test_model_and_training.py):** Checks edit-decomposition metrics, nonzero step-0 gradient flow across Active-NCA, Meta-NCA, and `SupportResidualEncoder`, `rounds=0` empty-memory baseline, decoupled support/query grid shapes, `float64` model support, distinct-rule pairing for `wrong_rule` controls at `batch_size=1`, dual checkpoint saving (`best.pt` and `best_loss.pt`), and full timing/causal telemetry in Algorithm 1 + Algorithm 2.
- **[test_cli.py](../tests/test_cli.py):** Verifies silent CLI execution (`solve-demo`, `train`, `eval`, `analyze`) and faithful restoration of saved checkpoint `TrainConfig` shot counts.

## Floating-Point and Regression Policy

- Floating-point comparisons use `torch.testing.assert_close` or explicit tolerances rather than exact equality.
- Every stochastic test fixes an explicit `torch.Generator` seed and emits zero prints or return values.
- Visualization (`src/ce_metanca/plotting.py`) contains zero data preprocessing; all numerical series preparation lives in `src/ce_metanca/analysis.py` and is unit-tested directly.
