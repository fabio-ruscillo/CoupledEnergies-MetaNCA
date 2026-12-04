"""Unit tests for user configuration validation and JSON round-trip."""

import pytest

from ce_metanca.config import (
    ModelConfig,
    ProjectConfig,
    SolverConfig,
    TrainConfig,
    load_config,
    save_config,
)


def test_model_config_rejects_invalid_firing_rate():
    """Verify user-supplied firing_rate outside (0, 1] raises ValueError."""
    with pytest.raises(ValueError, match="firing_rate"):
        ModelConfig(firing_rate=0.0)


def test_model_config_rejects_jitter_smaller_than_rounds():
    """Verify jitter_max_rounds cannot be smaller than adaptation_rounds."""
    with pytest.raises(ValueError, match="jitter_max_rounds"):
        ModelConfig(adaptation_rounds=3, jitter_max_rounds=2)


def test_model_config_rejects_odd_active_channels():
    """Verify active_channels must be divisible by the 2 attention heads."""
    with pytest.raises(ValueError, match="active_channels"):
        ModelConfig(active_channels=15)


def test_solver_config_rejects_nonpositive_temperature():
    """Verify Gibbs sampling temperature must be strictly positive."""
    with pytest.raises(ValueError, match="temperature"):
        SolverConfig(temperature=0.0)


def test_train_config_rejects_min_lr_above_peak_lr():
    """Verify cosine minimum learning rate cannot exceed peak learning rate."""
    with pytest.raises(ValueError, match="min_lr"):
        TrainConfig(lr=1e-3, min_lr=2e-3)


def test_train_config_rejects_nonpositive_changed_pixel_weight():
    """Verify changed_pixel_weight must be strictly positive."""
    with pytest.raises(ValueError, match="changed_pixel_weight"):
        TrainConfig(changed_pixel_weight=0.0)


def test_train_config_rejects_bridge_plus_traj_above_one():
    """Verify combined bridge and trajectory loss weights cannot exceed 1.0."""
    with pytest.raises(ValueError, match="bridge_weight \\+ traj_weight"):
        TrainConfig(bridge_weight=0.6, traj_weight=0.5)


def test_model_config_rejects_invalid_dropout():
    """Verify dropout probability must lie in [0, 1)."""
    with pytest.raises(ValueError, match="dropout"):
        ModelConfig(dropout=1.0)


def test_train_config_rejects_nonpositive_episodes_per_rule():
    """Verify episodes_per_rule rejects zero or negative values."""
    with pytest.raises(ValueError, match="episodes_per_rule"):
        TrainConfig(episodes_per_rule=0)


def test_train_config_rejects_unknown_lr_schedule():
    """Verify lr_schedule only accepts 'cosine' or 'inv_sqrt'."""
    with pytest.raises(ValueError, match="lr_schedule"):
        TrainConfig(lr_schedule="step")


def test_config_json_roundtrip(tmp_path):
    """Verify saving and loading a ProjectConfig preserves every user parameter."""
    original = ProjectConfig(
        model=ModelConfig(rule_grid_size=4, active_steps=6),
        solver=SolverConfig(relax_steps=5, gibbs_chains=2),
        train=TrainConfig(epochs=10, seed=7),
    )
    path = tmp_path / "config.json"
    save_config(original, path)
    loaded = load_config(path)
    assert loaded == original
