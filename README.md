# Coupled Energy MetaLearnNCA (CE-MetaNCA)

**Coupled Energy MetaLearnNCA** (`ce_metanca`) is a modular PyTorch library and command-line suite for episodic few-shot grid reasoning (ARC-style multiscale transformations). It unifies closed-loop cellular rule elaboration ([MetaLearnNCA](https://arxiv.org/abs/2610.08479), [Online Task Adaptation](https://arxiv.org/abs/2609.29281)), explicit pairwise classical energies ([CRAM](https://arxiv.org/html/2611.17309v1)), and numerically exact margin cross-entropy ([Barron et al., 2026](https://arxiv.org/abs/2610.31642)).

At deployment, all slow neural weights are frozen. Given solved support pairs $(X_s, Y_s)$ of an unseen rule, a `6x6` **Meta-NCA** refines a compact rule memory $S_{\text{rule}}$ over $K$ closed-loop rounds driven by analytical energy residuals—without running an iterative solver or computing parameter gradients. Given a new query grid $X_q$, an **Active-NCA** reads $S_{\text{rule}}$ once to build an explicit FP32 hybrid energy landscape $E(Z \mid X_q, S_{\text{rule}})$, and a gradient-free two-phase solver (**Hopfield-NCA + Focused Gibbs**) searches for a low-energy output grid $Z^\star$.

## Documentation Index

- **[V9 long run and ARC-AGI-1 evaluation](docs/V9.md)** — Reference configuration, data splits, paired controls, checkpoint selection and reproducible commands.

- **[Architecture Guide](docs/ARCHITECTURE.md)** — Explanation of Meta-NCA, Active-NCA, FP32 Hybrid Energies (`U, L, P, Q`), and the two-phase solver.
- **[Algorithms, Parameters, Diagnostics, and Reproducibility](docs/ALGORITHMS_AND_TRAINING.md)** — Algorithms 1–2, exposed parameters and defaults, zero-overhead live diagnostics/timings, and known limitations.
- **[Testing Guide](docs/TESTING.md)** — Verified environment, test suite structure, floating-point tolerances, and regression workflow.

## Installation and Platform Requirements

Tested on **macOS (Apple Silicon CPU)** with **Python 3.11.8**, **PyTorch 2.15.0**, **NumPy 2.4.6**, and **pytest 9.2.0**. Supported dependency bounds are declared in [pyproject.toml](pyproject.toml) (`Python >=3.10,<3.14`, `torch >=2.2,<3.0`, `numpy >=1.26,<3.0`). No custom CUDA extensions are needed; the same code runs on CPU and CUDA GPUs.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

To enable diagnostic figure rendering (`ce-metanca plot`), install `pip install -e ".[plots]"`.

## Unified Command-Line Workflow (`ce-metanca`)

Simulation, evaluation, multi-run post-hoc analysis, and plotting are cleanly separated and exposed through a single CLI entry point:

### 1. Run a dataset-free solver check

```bash
ce-metanca solve-demo
```

### 2. Run episodic meta-training with live diagnostics and timings

Dataset paths are never hardcoded. Point `--dataset` to any directory containing `splits.json` and `rules/<rule_id>/examples.npz` (`inputs`, `outputs` integer arrays):

```bash
ce-metanca train \
  --dataset /path/to/dataset_150x200 \
  --config configs/reference_150x200.json \
  --output runs/seed1 \
  --device auto
```

Each epoch prints a single compact live line (losses, residual gate contraction $\eta_1 \to \eta_K$, $\|S_{\text{rule}}\|_{\text{RMS}}$, gradient norm, throughput `ep/s`, wall time, and ETA) without stalling GPU batches, and persists `config.json`, `history.jsonl`, `run_summary.json`, `best.pt`, and `last.pt`.

### 3. Evaluate a frozen checkpoint with paired causal controls

```bash
ce-metanca eval \
  --checkpoint runs/seed1/best.pt \
  --dataset /path/to/dataset_150x200 \
  --split test \
  --seed 1 \
  --save-json runs/seed1/test_metrics.json
```

### 4. Batch-analyze one or multiple simulation runs (without rerunning training)

```bash
ce-metanca analyze \
  --runs runs/seed1 runs/seed2 runs/seed3 \
  --save-json runs/sweep_summary.json \
  --save-csv runs/sweep_table.csv
```

### 5. Plot saved diagnostic and timing curves separately

```bash
ce-metanca plot \
  --history runs/seed1/history.jsonl \
  --output runs/seed1/diagnostics.png
```

## Minimal Python Library Example

```python
import torch
from ce_metanca import CEMetaNCA, ModelConfig, SolverConfig, solve_query

model = CEMetaNCA(ModelConfig()).eval()
support_x = torch.zeros(1, 1, 10, 10, dtype=torch.long)
support_y = torch.ones(1, 1, 10, 10, dtype=torch.long)
query_x = torch.zeros(1, 10, 10, dtype=torch.long)

with torch.no_grad():
    rule_program, _ = model.adapt_rule(support_x, support_y)
    potentials = model.encode_query_energy(query_x, rule_program)
    result = solve_query(potentials.slice_item(0), query_x[0], SolverConfig(), seed=1)
print(result.grid.shape, result.energy.item())
```

## Repository Structure

```text
Coupled-Energy-MetaLearnNCA/
├── README.md
├── pyproject.toml
├── configs/                  # Reproducible JSON experiment presets
├── docs/                     # Architecture, algorithms, and testing guides
├── src/ce_metanca/
│   ├── config.py             # Validated user dataclasses and JSON I/O
│   ├── geometry.py           # Coordinates, border masks, C4 + palette transforms
│   ├── data.py               # RuleDataset loader and disjoint episodic batching
│   ├── nca.py                # Perception filters, MetaRuleNCA, ActiveGridNCA
│   ├── energy.py             # FP32 HybridEnergyHeads, exact fields, Margin-CE PL
│   ├── solver.py             # Hopfield-NCA relaxation + Focused Gibbs + Greedy
│   ├── model.py              # Coupled CEMetaNCA (adapt_rule & episode_loss)
│   ├── diagnostics.py        # Zero-sync accumulators, boundary timers, live logs
│   ├── trainer.py            # Algorithm 1 meta-training & Algorithm 2 causal eval
│   ├── analysis.py           # Decoupled single-run & multi-seed batch analysis
│   ├── plotting.py           # Pure matplotlib rendering (zero preprocessing)
│   └── cli.py                # Unified `ce-metanca` command-line interface
└── tests/                    # Focused, deterministic unit and integration tests
```
