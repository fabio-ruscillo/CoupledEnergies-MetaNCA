"""Integration tests for CEMetaNCA, Algorithm 1 training, and Algorithm 2 eval."""

import json

import numpy as np
import pytest
import torch

from ce_metanca.analysis import load_history, summarize_history
from ce_metanca.config import ModelConfig, ProjectConfig, SolverConfig, TrainConfig
from ce_metanca.data import load_rule_dataset
from ce_metanca.diagnostics import compute_grid_metrics
from ce_metanca.model import CEMetaNCA
from ce_metanca.trainer import evaluate_split, train_model


def test_grid_metrics_decomposes_edits_and_unchanged_cells():
    """Verify edit precision, edit recall, and changed/unchanged accuracies."""
    inp = torch.tensor([[[0, 0], [1, 2]]], dtype=torch.long)
    targ = torch.tensor([[[0, 3], [1, 4]]], dtype=torch.long)
    # Edit (0,1)=3 (exact), (1,1)=5 (wrong color), and (0,0)=9 (false edit).
    pred = torch.tensor([[[9, 3], [1, 5]]], dtype=torch.long)
    gm = compute_grid_metrics(pred, targ, inp)
    assert gm.exact_grid == 0.0
    assert gm.changed_accuracy == 0.5
    assert gm.unchanged_accuracy == 0.5
    assert abs(gm.edit_precision - 2.0 / 3.0) < 1e-9
    assert gm.edit_recall == 1.0


def test_model_adaptation_and_episode_loss_backpropagate_to_both_ncas():
    """Verify episode loss yields nonzero step-0 gradients across all modules."""
    torch.manual_seed(1)
    cfg = ModelConfig(
        num_colors=4,
        rule_grid_size=3,
        rule_channels=6,
        meta_hidden_channels=4,
        meta_steps=2,
        meta_mlp_hidden=16,
        active_channels=8,
        active_steps=2,
        active_mlp_hidden=16,
        energy_rank=2,
        local_edge_hidden=8,
        adaptation_rounds=2,
        jitter_max_rounds=2,
    )
    train_cfg = TrainConfig(
        support_shots=1, queries_per_episode=2, batch_size=2, epochs=1, warmup_steps=0
    )
    model = CEMetaNCA(cfg)
    gen = torch.Generator().manual_seed(5)

    sx = torch.randint(4, (2, 1, 3, 3), generator=gen)
    sy = (sx + 1) % 4
    qx = torch.randint(4, (2, 2, 3, 3), generator=gen)
    qy = (qx + 1) % 4

    loss, stats = model.episode_loss(sx, sy, qx, qy, train_cfg=train_cfg, generator=gen)
    loss.backward()
    assert torch.isfinite(loss)
    assert stats["eta_final"].ndim == 0
    assert stats["eta_final"].item() >= 0.0
    assert model.active_nca.stem.weight.grad.abs().sum().item() > 0.0
    assert model.meta_nca.update.fc1.weight.grad.abs().sum().item() > 0.0
    assert model.support_encoder.stem.weight.grad.abs().sum().item() > 0.0


def test_end_to_end_train_eval_and_timings_logged(tmp_path):
    """Verify Algorithm 1 logs diagnostics/timings and Algorithm 2 reports controls."""
    data_dir = tmp_path / "tiny_data"
    data_dir.mkdir()
    splits = {"train": ["r1"], "validation": ["r2"], "test": ["r3"]}
    (data_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    for rid in ("r1", "r2", "r3"):
        rdir = data_dir / "rules" / rid
        rdir.mkdir(parents=True)
        inp = np.zeros((6, 3, 3), dtype=np.int64)
        inp[:, 0, 0] = np.arange(1, 7) % 4
        out = (inp + 1) % 4
        np.savez(rdir / "examples.npz", inputs=inp, outputs=out)

    cfg = ProjectConfig(
        model=ModelConfig(
            num_colors=4,
            rule_grid_size=2,
            rule_channels=4,
            meta_hidden_channels=4,
            meta_steps=1,
            meta_mlp_hidden=8,
            active_channels=8,
            active_steps=2,
            active_mlp_hidden=8,
            energy_rank=2,
            local_edge_hidden=8,
            adaptation_rounds=2,
            jitter_max_rounds=2,
        ),
        solver=SolverConfig(
            relax_steps=2, gibbs_chains=2, gibbs_moves=4, gibbs_block=2, min_attempts=2
        ),
        train=TrainConfig(
            support_shots=1,
            queries_per_episode=1,
            batch_size=2,
            epochs=2,
            warmup_steps=1,
            eval_every=1,
            seed=1,
        ),
    )

    dataset = load_rule_dataset(data_dir, num_colors=4)
    out_dir = tmp_path / "run_out"
    ckpt_path = train_model(
        dataset, cfg, out_dir, device=torch.device("cpu"), max_eval_episodes=2
    )
    assert ckpt_path.is_file()
    assert (out_dir / "best_loss.pt").is_file()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "run_summary.json").is_file()

    records = load_history(out_dir / "history.jsonl")
    assert records[0]["train_sec"] > 0.0
    assert records[0]["episodes_per_sec"] > 0.0
    assert records[0]["eval_sec"] > 0.0
    assert records[0]["solve_ms_per_query"] > 0.0
    assert records[0]["val_loss"] > 0.0
    assert "train_exact_grid" in records[0]

    summary = summarize_history(records)
    assert summary["epochs_logged"] == 2
    assert summary["total_train_sec"] > 0.0

    model = CEMetaNCA(cfg.model)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model_state"])
    val_summary = evaluate_split(
        model,
        dataset,
        "validation",
        cfg,
        device=torch.device("cpu"),
        seed=1,
        max_episodes=2,
    )
    required = {
        "episodes_evaluated",
        "adapted_exact_grid",
        "empty_exact_grid",
        "wrong_rule_exact_grid",
        "causal_gain_vs_empty",
        "adapted_changed_accuracy",
        "solver_mean_attempts",
        "adapt_ms_per_episode",
        "solve_ms_per_query",
        "eval_sec",
    }
    assert required.issubset(val_summary)


def test_adapt_rule_zero_rounds_returns_empty_memory():
    """Verify rounds=0 returns an all-zero rule memory for k=0 baseline checks."""
    cfg = ModelConfig(
        num_colors=3,
        rule_grid_size=2,
        rule_channels=4,
        meta_hidden_channels=2,
        active_channels=4,
        active_steps=1,
        meta_steps=1,
    )
    model = CEMetaNCA(cfg).eval()
    sx = torch.zeros(2, 1, 2, 2, dtype=torch.long)
    sy = torch.ones(2, 1, 2, 2, dtype=torch.long)
    program, trace = model.adapt_rule(sx, sy, rounds=0)
    assert program.shape == (2, 4, 2, 2)
    assert torch.count_nonzero(program) == 0
    assert len(trace.programs) == 0


def test_episode_loss_supports_distinct_support_and_query_shapes():
    """Verify decoupled 6x6 rule memory handles 2x2 supports with 3x4 queries."""
    cfg = ModelConfig(
        num_colors=3,
        rule_grid_size=2,
        rule_channels=4,
        meta_hidden_channels=2,
        active_channels=4,
        active_steps=1,
        meta_steps=1,
        adaptation_rounds=1,
        jitter_max_rounds=2,
    )
    tcfg = TrainConfig(support_shots=1, queries_per_episode=1, batch_size=1)
    model = CEMetaNCA(cfg)
    gen = torch.Generator().manual_seed(3)
    sx = torch.zeros(1, 1, 2, 2, dtype=torch.long)
    sy = torch.ones(1, 1, 2, 2, dtype=torch.long)
    qx = torch.zeros(1, 1, 3, 4, dtype=torch.long)
    qy = torch.ones(1, 1, 3, 4, dtype=torch.long)
    loss, _ = model.episode_loss(sx, sy, qx, qy, train_cfg=tcfg, generator=gen)
    assert torch.isfinite(loss)


def test_model_supports_float64_parameters_cleanly():
    """Verify SupportResidualEncoder casts FP32 energy residuals to model dtype."""
    cfg = ModelConfig(
        num_colors=3,
        rule_grid_size=2,
        rule_channels=4,
        meta_hidden_channels=2,
        active_channels=4,
        active_steps=1,
        meta_steps=1,
        adaptation_rounds=1,
        jitter_max_rounds=1,
    )
    model = CEMetaNCA(cfg).double().eval()
    sx = torch.zeros(1, 1, 2, 2, dtype=torch.long)
    sy = torch.ones(1, 1, 2, 2, dtype=torch.long)
    program, _ = model.adapt_rule(sx, sy)
    assert program.dtype == torch.float64


def test_wrong_rule_control_pairs_distinct_rule_when_batch_size_is_one(tmp_path):
    """Verify batch_size=1 does not self-pair an episode with its own rule memory."""
    data_dir = tmp_path / "two_val_rules"
    data_dir.mkdir()
    splits = {"train": ["r1", "r2"], "validation": ["r1", "r2"], "test": ["r1"]}
    (data_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")

    for rid, target_color in (("r1", 1), ("r2", 2)):
        rdir = data_dir / "rules" / rid
        rdir.mkdir(parents=True)
        inp = np.zeros((4, 2, 2), dtype=np.int64)
        out = np.full((4, 2, 2), target_color, dtype=np.int64)
        np.savez(rdir / "examples.npz", inputs=inp, outputs=out)

    cfg = ProjectConfig(
        model=ModelConfig(
            num_colors=3,
            rule_grid_size=2,
            rule_channels=8,
            meta_hidden_channels=4,
            meta_steps=1,
            meta_mlp_hidden=16,
            support_steps=1,
            active_channels=8,
            active_steps=1,
            active_mlp_hidden=16,
            energy_rank=2,
            local_edge_hidden=8,
            firing_rate=1.0,
            adaptation_rounds=1,
            jitter_max_rounds=1,
        ),
        solver=SolverConfig(
            relax_steps=1, gibbs_chains=1, gibbs_moves=0, greedy_sweeps=1
        ),
        train=TrainConfig(
            support_shots=1,
            queries_per_episode=1,
            batch_size=4,
            epochs=50,
            lr=1e-2,
            min_lr=1e-3,
            warmup_steps=0,
            eval_every=50,
            seed=2,
        ),
    )
    dataset = load_rule_dataset(data_dir, num_colors=3)
    ckpt = train_model(dataset, cfg, tmp_path / "out", device=torch.device("cpu"))
    model = CEMetaNCA(cfg.model)
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model_state"])

    eval_cfg = ProjectConfig(
        model=cfg.model,
        solver=cfg.solver,
        train=TrainConfig(support_shots=1, queries_per_episode=1, batch_size=1),
    )
    metrics = evaluate_split(
        model, dataset, "validation", eval_cfg, device=torch.device("cpu"), seed=3
    )
    assert metrics["adapted_exact_grid"] == 1.0
    assert metrics["wrong_rule_exact_grid"] == 0.0


def test_inv_sqrt_schedule_is_horizon_independent():
    """Verify inv_sqrt LR depends only on global step, not total_steps horizon."""
    from ce_metanca.trainer import compute_learning_rate

    lr_short = compute_learning_rate(
        1000,
        total_steps=2000,
        warmup_steps=200,
        peak_lr=1e-3,
        min_lr=1e-4,
        schedule="inv_sqrt",
        decay_steps=800,
    )
    lr_long = compute_learning_rate(
        1000,
        total_steps=50000,
        warmup_steps=200,
        peak_lr=1e-3,
        min_lr=1e-4,
        schedule="inv_sqrt",
        decay_steps=800,
    )
    assert abs(lr_short - lr_long) < 1e-12


def test_train_model_resume_continues_epochs_and_history_without_duplicates(tmp_path):
    """Verify resuming from last.pt extends history.jsonl cleanly across sessions."""
    data_dir = tmp_path / "tiny_resume"
    data_dir.mkdir()
    splits = {"train": ["r1"], "validation": ["r1"], "test": ["r1"]}
    (data_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    rdir = data_dir / "rules" / "r1"
    rdir.mkdir(parents=True)
    inp = np.zeros((4, 2, 2), dtype=np.int64)
    out = np.ones((4, 2, 2), dtype=np.int64)
    np.savez(rdir / "examples.npz", inputs=inp, outputs=out)

    base_model = ModelConfig(
        num_colors=3,
        rule_grid_size=2,
        rule_channels=4,
        meta_hidden_channels=2,
        meta_steps=1,
        meta_mlp_hidden=8,
        support_steps=1,
        active_channels=4,
        active_steps=1,
        active_mlp_hidden=8,
        energy_rank=2,
        local_edge_hidden=8,
        adaptation_rounds=1,
        jitter_max_rounds=1,
    )
    base_solver = SolverConfig(
        relax_steps=1, gibbs_chains=1, gibbs_moves=2, greedy_sweeps=0
    )
    dataset = load_rule_dataset(data_dir, num_colors=3)
    out_dir = tmp_path / "run_resume"

    cfg_part1 = ProjectConfig(
        model=base_model,
        solver=base_solver,
        train=TrainConfig(
            support_shots=1,
            queries_per_episode=1,
            batch_size=2,
            epochs=2,
            lr_schedule="inv_sqrt",
            lr_decay_steps=100,
            warmup_steps=1,
            eval_every=2,
            use_amp=False,
            seed=5,
        ),
    )
    train_model(dataset, cfg_part1, out_dir, device=torch.device("cpu"))
    last_ckpt = out_dir / "last.pt"
    assert last_ckpt.is_file()

    cfg_part2 = ProjectConfig(
        model=base_model,
        solver=base_solver,
        train=TrainConfig(
            support_shots=1,
            queries_per_episode=1,
            batch_size=2,
            epochs=4,
            lr_schedule="inv_sqrt",
            lr_decay_steps=100,
            warmup_steps=1,
            eval_every=2,
            use_amp=False,
            seed=5,
        ),
    )
    train_model(
        dataset,
        cfg_part2,
        out_dir,
        device=torch.device("cpu"),
        resume_from=last_ckpt,
    )
    lines = (out_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    logged_epochs = [json.loads(line)["epoch"] for line in lines]
    assert logged_epochs == [1, 2, 3, 4]
    saved_last = torch.load(last_ckpt, map_location="cpu", weights_only=True)
    assert saved_last["epoch"] == 4
    assert saved_last["step"] == 4


def test_adapt_rule_heterogeneous_matches_uniform_and_handles_mixed_shapes():
    """Verify per-shot heterogeneous support adaptation matches batched adaptation."""
    torch.manual_seed(13)
    cfg = ModelConfig(
        num_colors=4,
        rule_grid_size=2,
        rule_channels=4,
        meta_hidden_channels=2,
        meta_steps=2,
        meta_mlp_hidden=8,
        support_steps=2,
        active_channels=4,
        color_channels=2,
        color_update_every=1,
        active_steps=2,
        active_mlp_hidden=8,
        use_diagonal_edges=True,
        energy_rank=2,
        local_edge_hidden=8,
        firing_rate=1.0,
        adaptation_rounds=2,
        jitter_max_rounds=2,
    )
    model = CEMetaNCA(cfg).eval()
    sx = torch.tensor([[[[0, 1], [2, 3]], [[1, 0], [3, 2]]]], dtype=torch.long)
    sy = torch.tensor([[[[1, 2], [3, 0]], [[2, 1], [0, 3]]]], dtype=torch.long)

    prog_batch, _ = model.adapt_rule(sx, sy)
    prog_hetero, _ = model.adapt_rule_heterogeneous(
        [(sx[0, 0], sy[0, 0]), (sx[0, 1], sy[0, 1])]
    )
    torch.testing.assert_close(prog_batch, prog_hetero, atol=1e-5, rtol=1e-5)

    # Distinct support shapes (2x3 and 4x2) must also produce finite rule programs.
    s_mix = [
        (torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.long)),
        (torch.ones(4, 2, dtype=torch.long), torch.full((4, 2), 2, dtype=torch.long)),
    ]
    prog_mix, trace_mix = model.adapt_rule_heterogeneous(s_mix)
    assert prog_mix.shape == (1, 4, 2, 2)
    assert len(trace_mix.programs) == 2
    assert torch.isfinite(prog_mix).all()


def test_bf16_unaligned_head_dim_and_dynamic_step_compile_zero_recompiles():
    """Verify BF16 cross-attention with unaligned head_dim=5 and 0 shape recompiles."""
    from torch._dynamo.testing import CompileCounter

    torch.manual_seed(29)
    # active_channels=20 (4 heads) gives head_dim=5 (unaligned, like 80//4=20).
    cfg = ModelConfig(
        num_colors=6,
        rule_grid_size=3,
        rule_channels=12,
        meta_hidden_channels=4,
        meta_steps=1,
        meta_mlp_hidden=16,
        support_steps=1,
        active_channels=20,
        color_channels=4,
        color_update_every=1,
        active_steps=2,
        active_mlp_hidden=16,
        use_diagonal_edges=True,
        energy_rank=2,
        local_edge_hidden=12,
        firing_rate=1.0,
        adaptation_rounds=1,
        jitter_max_rounds=1,
    )
    tcfg = TrainConfig(
        support_shots=2,
        queries_per_episode=2,
        batch_size=4,
        hard_pixel_weight=0.25,
        contrastive_weight=0.15,
    )
    model = CEMetaNCA(cfg)
    cnt_coupled = CompileCounter()
    cnt_supp = CompileCounter()
    model.active_nca._step_coupled_det = torch.compile(
        model.active_nca._step_coupled_det, backend=cnt_coupled, dynamic=True
    )
    model.support_encoder._supp_main_delta = torch.compile(
        model.support_encoder._supp_main_delta, backend=cnt_supp, dynamic=True
    )

    gen = torch.Generator().manual_seed(5)
    shapes = [
        (3, 4, 6),
        (2, 6, 4),
        (4, 5, 5),
        (1, 3, 7),
        (5, 8, 4),
        (2, 7, 3),
        (3, 10, 10),
    ]
    warmed_counts: tuple[int, int] | None = None
    for idx, (b, h, w) in enumerate(shapes):
        sx = torch.randint(0, 6, (b, 2, h, w))
        sy = torch.randint(0, 6, (b, 2, h, w))
        qx = torch.randint(0, 6, (b, 2, h, w))
        qy = torch.randint(0, 6, (b, 2, h, w))
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True):
            loss, _ = model(sx, sy, qx, qy, train_cfg=tcfg, generator=gen)
        assert loss.dtype == torch.float32
        assert torch.isfinite(loss)
        loss.backward()
        assert all(
            p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
        )
        model.zero_grad(set_to_none=True)
        if idx == 2:
            warmed_counts = (cnt_coupled.frame_count, cnt_supp.frame_count)
            assert warmed_counts[0] <= 2 and warmed_counts[1] <= 2
        elif idx > 2:
            # Zero recompilations on all subsequent arbitrary HxW, areas, and B=1!
            assert (cnt_coupled.frame_count, cnt_supp.frame_count) == warmed_counts


def test_train_model_fails_fast_on_non_finite_loss(tmp_path):
    """Verify train_model raises RuntimeError immediately if loss becomes NaN."""
    splits = {"train": ["r1"], "validation": ["r1"], "test": ["r1"]}
    (tmp_path / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    rdir = tmp_path / "rules" / "r1"
    rdir.mkdir(parents=True)
    np.savez(
        rdir / "examples.npz",
        inputs=np.zeros((4, 3, 3), dtype=np.uint8),
        outputs=np.ones((4, 3, 3), dtype=np.uint8),
    )
    ds = load_rule_dataset(tmp_path, num_colors=3)
    cfg = ProjectConfig(
        model=ModelConfig(
            num_colors=3,
            rule_grid_size=2,
            rule_channels=4,
            meta_hidden_channels=2,
            meta_steps=1,
            meta_mlp_hidden=8,
            support_steps=1,
            active_channels=4,
            active_steps=1,
            active_mlp_hidden=8,
            energy_rank=2,
            local_edge_hidden=8,
            adaptation_rounds=1,
            jitter_max_rounds=1,
        ),
        solver=SolverConfig(relax_steps=1, gibbs_chains=1, gibbs_moves=2),
        train=TrainConfig(
            support_shots=1,
            queries_per_episode=1,
            batch_size=2,
            epochs=1,
            use_amp=False,
        ),
    )
    bad_ckpt = tmp_path / "nan.pt"
    bad_model = CEMetaNCA(cfg.model)
    with torch.no_grad():
        next(bad_model.parameters()).fill_(float("nan"))
    torch.save({"epoch": 0, "step": 0, "model_state": bad_model.state_dict()}, bad_ckpt)

    with pytest.raises(RuntimeError, match="Non-finite training loss"):
        train_model(
            ds,
            cfg,
            tmp_path / "out_nan",
            device=torch.device("cpu"),
            resume_from=bad_ckpt,
        )
