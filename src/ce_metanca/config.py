"""User-facing configuration dataclasses and JSON serialization."""

from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters exposed to the user."""

    num_colors: int = 10
    rule_grid_size: int = 6
    rule_channels: int = 24
    meta_hidden_channels: int = 16
    meta_steps: int = 6
    meta_mlp_hidden: int = 128
    support_steps: int = 6
    active_channels: int = 32
    color_channels: int = 0
    color_update_every: int = 2
    active_steps: int = 12
    active_mlp_hidden: int = 64
    use_dilated_laplacian: bool = False
    use_diagonal_edges: bool = False
    energy_rank: int = 8
    edge_rank: int = 4
    local_edge_hidden: int = 64
    copy_bias_init: float = 1.0
    firing_rate: float = 0.5
    dropout: float = 0.0
    adaptation_rounds: int = 3
    jitter_max_rounds: int = 4
    v9: bool = False

    def __post_init__(self) -> None:
        if self.v9 and self.color_channels < 1:
            raise ValueError("The v9 color readout needs color_channels >= 1.")
        positive_ints = (
            "num_colors",
            "rule_grid_size",
            "rule_channels",
            "meta_hidden_channels",
            "meta_steps",
            "meta_mlp_hidden",
            "active_channels",
            "color_update_every",
            "active_steps",
            "active_mlp_hidden",
            "energy_rank",
            "edge_rank",
            "local_edge_hidden",
            "adaptation_rounds",
        )
        for name in positive_ints:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1.")
        if self.num_colors < 2:
            raise ValueError("num_colors must be at least 2 (background + color).")
        if self.support_steps < 0 or self.color_channels < 0:
            raise ValueError("support_steps and color_channels must be nonnegative.")
        if self.active_channels % 2 != 0:
            raise ValueError("active_channels must be even for 2-head attention.")
        if self.jitter_max_rounds < self.adaptation_rounds:
            raise ValueError("jitter_max_rounds must be >= adaptation_rounds.")
        if not (0.0 < self.firing_rate <= 1.0):
            raise ValueError("firing_rate must lie in (0, 1].")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must lie in [0, 1).")
        if not isfinite(self.copy_bias_init):
            raise ValueError("copy_bias_init must be finite.")


@dataclass(frozen=True)
class SolverConfig:
    """Inference energy-minimization settings exposed to the user."""

    relax_steps: int = 10
    relax_beta: float = 2.0
    relax_eta: float = 0.5
    gibbs_chains: int = 4
    gibbs_moves: int = 128
    gibbs_block: int = 16
    temperature: float = 0.25
    margin_threshold: float | None = 0.5
    min_attempts: int = 16
    greedy_sweeps: int = 1

    def __post_init__(self) -> None:
        if self.relax_steps < 0:
            raise ValueError("relax_steps must be nonnegative.")
        if not isfinite(self.relax_beta) or self.relax_beta <= 0.0:
            raise ValueError("relax_beta must be positive and finite.")
        if not (0.0 < self.relax_eta <= 1.0):
            raise ValueError("relax_eta must lie in (0, 1].")
        if self.gibbs_chains < 1:
            raise ValueError("gibbs_chains must be at least 1.")
        if self.gibbs_moves < 0 or self.min_attempts < 0 or self.greedy_sweeps < 0:
            raise ValueError("Move budgets and sweep counts must be nonnegative.")
        if self.gibbs_block < 1:
            raise ValueError("gibbs_block must be at least 1.")
        if not isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError("temperature must be positive and finite.")
        if self.margin_threshold is not None and (
            not isfinite(self.margin_threshold) or self.margin_threshold <= 0.0
        ):
            raise ValueError("margin_threshold must be None or positive and finite.")


@dataclass(frozen=True)
class TrainConfig:
    """Episodic meta-training and validation hyperparameters."""

    support_shots: int = 1
    queries_per_episode: int = 4
    episodes_per_rule: int | None = None
    one_scale_per_rule: bool = False
    permute_all_colors: bool = False
    dihedral_augment: bool = False
    batch_size: int = 32
    adaptive_batch_area: int | None = None
    epochs: int = 200
    lr: float = 2e-3
    min_lr: float = 1e-4
    lr_schedule: str = "cosine"
    lr_decay_steps: int = 8000
    warmup_steps: int = 500
    weight_decay: float = 5e-4
    grad_clip: float = 1.0
    bridge_weight: float = 0.25
    bridge_min_rate: float = 0.25
    bridge_max_rate: float = 1.0
    traj_weight: float = 0.4
    traj_steps: int = 2
    traj_beta: float = 2.0
    traj_eta: float = 0.5
    changed_pixel_weight: float = 1.0
    hard_pixel_weight: float = 0.0
    contrastive_weight: float = 0.0
    energy_reg: float = 1e-4
    support_loss_weight: float = 0.0
    rule_contrast_weight: float = 0.0
    eval_every: int = 10
    max_val_episodes: int | None = None
    use_amp: bool = True
    compile_model: bool = False
    seed: int = 1

    def __post_init__(self) -> None:
        if self.support_shots < 1 or self.queries_per_episode < 1:
            raise ValueError("support_shots and queries_per_episode must be >= 1.")
        if self.batch_size < 1 or self.epochs < 1 or self.eval_every < 1:
            raise ValueError("batch_size, epochs, and eval_every must be >= 1.")
        if self.warmup_steps < 0 or self.seed < 0:
            raise ValueError("warmup_steps and seed must be nonnegative.")
        if self.lr <= 0.0 or self.min_lr < 0.0 or self.min_lr > self.lr:
            raise ValueError("Require 0 <= min_lr <= lr and lr > 0.")
        if self.lr_schedule not in ("cosine", "inv_sqrt"):
            raise ValueError("lr_schedule must be 'cosine' or 'inv_sqrt'.")
        if self.lr_decay_steps < 1:
            raise ValueError("lr_decay_steps must be at least 1.")
        if self.weight_decay < 0.0 or self.grad_clip <= 0.0:
            raise ValueError("weight_decay must be >= 0 and grad_clip > 0.")
        if not (0.0 <= self.bridge_weight <= 1.0):
            raise ValueError("bridge_weight must lie in [0, 1].")
        if not (0.0 <= self.traj_weight <= 1.0):
            raise ValueError("traj_weight must lie in [0, 1].")
        if self.bridge_weight + self.traj_weight > 1.0:
            raise ValueError("bridge_weight + traj_weight must not exceed 1.0.")
        if self.traj_steps < 0:
            raise ValueError("traj_steps must be nonnegative.")
        if not isfinite(self.traj_beta) or self.traj_beta <= 0.0:
            raise ValueError("traj_beta must be positive and finite.")
        if not (0.0 < self.traj_eta <= 1.0):
            raise ValueError("traj_eta must lie in (0, 1].")
        if not (0.0 <= self.bridge_min_rate <= self.bridge_max_rate <= 1.0):
            raise ValueError("Require 0 <= bridge_min_rate <= bridge_max_rate <= 1.")
        if (
            self.energy_reg < 0.0
            or self.support_loss_weight < 0.0
            or self.rule_contrast_weight < 0.0
        ):
            raise ValueError("Regularization weights must be nonnegative.")
        if not (0.0 <= self.hard_pixel_weight <= 1.0):
            raise ValueError("hard_pixel_weight must lie in [0, 1].")
        if self.contrastive_weight < 0.0:
            raise ValueError("contrastive_weight must be nonnegative.")
        if (
            self.adaptive_batch_area is not None
            and self.adaptive_batch_area < 1
        ):
            raise ValueError("adaptive_batch_area must be None or at least 1.")
        if (
            not isfinite(self.changed_pixel_weight)
            or self.changed_pixel_weight <= 0.0
        ):
            raise ValueError("changed_pixel_weight must be positive and finite.")
        if self.max_val_episodes is not None and self.max_val_episodes < 1:
            raise ValueError("max_val_episodes must be None or at least 1.")
        if self.episodes_per_rule is not None and self.episodes_per_rule < 1:
            raise ValueError("episodes_per_rule must be None or at least 1.")


@dataclass(frozen=True)
class ProjectConfig:
    """Combined experiment configuration saved alongside checkpoints."""

    model: ModelConfig = ModelConfig()
    solver: SolverConfig = SolverConfig()
    train: TrainConfig = TrainConfig()


def load_config(path: str | Path) -> ProjectConfig:
    """Read and validate a JSON configuration file supplied by the user."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return ProjectConfig(
        model=ModelConfig(**raw.get("model", {})),
        solver=SolverConfig(**raw.get("solver", {})),
        train=TrainConfig(**raw.get("train", {})),
    )


def save_config(config: ProjectConfig, path: str | Path) -> None:
    """Persist the exact resolved configuration for reproducibility."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
