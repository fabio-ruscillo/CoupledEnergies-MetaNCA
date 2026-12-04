"""Coupled Energy MetaLearnNCA (CE-MetaNCA) public library interface."""

from .analysis import (
    analyze_batch,
    analyze_run,
    export_batch_csv,
    load_history,
    prepare_plot_data,
    summarize_history,
)
from .config import (
    ModelConfig,
    ProjectConfig,
    SolverConfig,
    TrainConfig,
    load_config,
    save_config,
)
from .data import (
    EpisodeBatch,
    RuleDataset,
    count_epoch_batches,
    load_rule_dataset,
    sample_episodic_batches,
)
from .diagnostics import (
    EpochAccumulator,
    GridMetrics,
    compute_grid_metrics,
    format_epoch_line,
    timed_section,
)
from .energy import (
    EnergyPotentials,
    HybridEnergyHeads,
    compute_energy,
    compute_fields,
    fixed_margin_cross_entropy,
    free_energy,
    funnel_pseudolikelihood_loss,
)
from .model import AdaptationTrace, CEMetaNCA
from .solver import (
    SearchResult,
    focused_gibbs,
    greedy_sweep,
    hopfield_relaxation,
    solve_batch,
    solve_query,
)
from .trainer import evaluate_split, train_model

__all__ = [
    "AdaptationTrace",
    "CEMetaNCA",
    "EnergyPotentials",
    "EpisodeBatch",
    "EpochAccumulator",
    "GridMetrics",
    "HybridEnergyHeads",
    "ModelConfig",
    "ProjectConfig",
    "RuleDataset",
    "SearchResult",
    "SolverConfig",
    "TrainConfig",
    "analyze_batch",
    "analyze_run",
    "compute_energy",
    "compute_fields",
    "compute_grid_metrics",
    "count_epoch_batches",
    "evaluate_split",
    "export_batch_csv",
    "fixed_margin_cross_entropy",
    "focused_gibbs",
    "format_epoch_line",
    "free_energy",
    "funnel_pseudolikelihood_loss",
    "greedy_sweep",
    "hopfield_relaxation",
    "load_config",
    "load_history",
    "load_rule_dataset",
    "prepare_plot_data",
    "sample_episodic_batches",
    "save_config",
    "solve_batch",
    "solve_query",
    "summarize_history",
    "timed_section",
    "train_model",
]
