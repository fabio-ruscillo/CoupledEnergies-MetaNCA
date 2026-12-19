"""Behavioral checks for the multiscale v9 joint-multishot reference protocol."""

import csv
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from ce_metanca.analysis import summarize_history
from ce_metanca.arc import evaluate_arc
from ce_metanca.config import ModelConfig, ProjectConfig, SolverConfig, TrainConfig
from ce_metanca.data import RuleDataset
from ce_metanca.diagnostics import EpochAccumulator
from ce_metanca.meta_metrics import PairedGridScores
from ce_metanca.model import CEMetaNCA
from ce_metanca.multiscale import scale_batches, tiny_fit_dataset, with_v9_panels
from ce_metanca.trainer import evaluate_split, train_model


def small_config() -> ProjectConfig:
    """Build a compact CPU-friendly v9 configuration for deterministic tests."""
    return ProjectConfig(
        model=ModelConfig(
            v9=True,
            num_colors=4,
            color_channels=2,
            rule_channels=4,
            rule_grid_size=2,
            meta_hidden_channels=2,
            meta_mlp_hidden=8,
            meta_steps=1,
            active_channels=8,
            active_mlp_hidden=8,
            active_steps=1,
            support_steps=1,
            local_edge_hidden=4,
            edge_rank=1,
            energy_rank=1,
            adaptation_rounds=2,
            jitter_max_rounds=2,
            firing_rate=1.0,
        ),
        train=TrainConfig(
            batch_size=3,
            support_shots=4,
            queries_per_episode=2,
            epochs=1,
            lr_schedule="inv_sqrt",
            eval_every=1,
            episodes_per_rule=1,
            support_loss_weight=0.25,
            rule_contrast_weight=0.15,
            use_amp=False,
        ),
        solver=SolverConfig(relax_steps=1, gibbs_moves=0, greedy_sweeps=0),
    )


def banks() -> RuleDataset:
    """Create synthetic multi-shape rule banks across train, validation, and test."""
    g = torch.Generator().manual_seed(7)
    inputs, outputs = {}, {}
    splits = {}
    for split in ("train", "validation", "test"):
        names = []
        for i in range(5):
            for j, shape in enumerate(((3, 5), (4, 4))):
                name = f"{split}{i}@s{j}"
                x = torch.randint(4, (12, *shape), generator=g)
                inputs[name], outputs[name] = x, x.flip(-1)
                names.append(name)
        splits[split] = names
    return RuleDataset(splits, inputs, outputs, 4)


def test_factorized_unaries_normalize_and_score_absent_target_colors() -> None:
    """Factorized unaries must normalize, handle empty masks, and train absent hues."""
    torch.manual_seed(9)
    cfg = small_config()
    model = CEMetaNCA(cfg.model)
    x = torch.zeros(2, 3, 3, 4, dtype=torch.long)
    y = x.clone()
    # Target color 3 never appears in the all-zero query input below.
    y[:, 1:, 0, 0] = 3
    g = torch.Generator().manual_seed(2)
    qx = torch.zeros(2, 2, 4, 3, dtype=torch.long)
    qy = torch.full_like(qx, 3)

    rule, trace = model.adapt_rule(x, y)
    # Sparse 1-pixel edits must still keep high joint write strength eta.
    assert float(trace.error_gates[0].mean().item()) > 0.5
    pot = model.encode_query_energy(qx[:, 0], rule)
    torch.testing.assert_close((-pot.unary).exp().sum(-1), torch.ones(2, 12))

    loss, stats = model(
        x, y, qx, qy, train_cfg=cfg.train, rule_ids=("r0@s0", "r1@s0"), generator=g
    )
    loss.backward()
    for block in (
        model.energy_heads.copy_gate,
        model.energy_heads.unary_head,
        model.energy_heads.col_unary[-1],
        model.support_encoder.region_merge,
    ):
        assert block is not None and block.weight.grad is not None
        assert torch.isfinite(block.weight.grad).all()
        assert block.weight.grad.norm() > 0
    assert torch.isfinite(stats["edit_bce"])
    assert torch.isfinite(stats["causal_nll_gain"])


def test_joint_multishot_adaptation_is_permutation_invariant_and_unified() -> None:
    """Homogeneous, heterogeneous, and reordered multi-shot sets must match."""
    torch.manual_seed(14)
    model = CEMetaNCA(small_config().model).eval()
    g = torch.Generator().manual_seed(21)
    sx = torch.randint(4, (1, 3, 4, 5), generator=g)
    sy = sx.flip(-1)

    rule_batched, trace_b = model.adapt_rule(sx, sy)
    perm = [2, 0, 1]
    rule_permuted, _ = model.adapt_rule(sx[:, perm], sy[:, perm])
    pairs = [(sx[0, i], sy[0, i]) for i in range(3)]
    rule_hetero, trace_h = model.adapt_rule_heterogeneous(pairs)

    torch.testing.assert_close(rule_batched, rule_permuted, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(rule_batched, rule_hetero, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(trace_b.error_gates[-1], trace_h.error_gates[-1])

    # Mixed-resolution demonstrations must also adapt jointly in one unified pool.
    mixed = [
        (torch.zeros(3, 5, dtype=torch.long), torch.ones(3, 5, dtype=torch.long)),
        (torch.zeros(5, 4, dtype=torch.long), torch.ones(5, 4, dtype=torch.long)),
        (torch.zeros(4, 4, dtype=torch.long), torch.ones(4, 4, dtype=torch.long)),
    ]
    rule_mixed, _ = model.adapt_rule_heterogeneous(mixed)
    rule_mixed_rev, _ = model.adapt_rule_heterogeneous(list(reversed(mixed)))
    torch.testing.assert_close(rule_mixed, rule_mixed_rev, atol=1e-6, rtol=1e-5)


def test_cross_scale_sampler_preserves_multishot_floors_and_episode_symmetry() -> None:
    """Cross-scale sampling must keep >=3 joint shots and shared D4xS10 transforms."""
    ds = banks()
    ds = replace(
        ds,
        inputs={k: torch.zeros_like(x) for k, x in ds.inputs.items()},
        outputs={k: torch.ones_like(x) for k, x in ds.inputs.items()},
    )
    cfg = replace(small_config().train, dihedral_augment=True, permute_all_colors=True)
    batches = scale_batches(
        ds, "train", cfg, torch.Generator().manual_seed(41), training=True, repeats=50
    )
    assert any(
        b.support_inputs.shape[-2:] != b.query_inputs.shape[-2:] for b in batches
    )
    assert {b.support_inputs.shape[1] for b in batches} == {3, 4}
    for b in batches:
        assert torch.equal(b.support_inputs[:, 0, 0, 0], b.query_inputs[:, 0, 0, 0])
        assert torch.equal(b.support_targets[:, 0, 0, 0], b.query_targets[:, 0, 0, 0])
        assert torch.all(b.query_inputs != b.query_targets)


def test_paired_copy_metrics_count_wrong_color_and_identity() -> None:
    """An edit to an incorrect color gives zero gain over copying that cell."""
    scores = PairedGridScores()
    x = torch.tensor([[[[0, 0]], [[0, 0]]]])
    y = torch.tensor([[[[1, 0]], [[0, 0]]]])
    p = torch.tensor([[[[2, 2]], [[0, 0]]]])
    scores.add("adapted", ["r@s0"], x, y, p, False)
    summary = scores.summarize(2)
    assert summary["adapted_ratio_queries"] == 1
    assert summary["adapted_median_error_ratio"] == pytest.approx(2)
    assert summary["adapted_copy_gain_area"] == pytest.approx(-0.25)


def test_v9_checkpoint_resume_replays_identical_training(tmp_path) -> None:
    """Resumed optimizer updates and paired diagnostics match uninterrupted training."""
    cfg = small_config()
    ds = banks()
    device = torch.device("cpu")
    out = tmp_path / "resume"
    train_model(ds, cfg, out, device=device)
    extended = replace(cfg, train=replace(cfg.train, epochs=2))
    train_model(ds, extended, out, device=device, resume_from=out / "last.pt")
    full = tmp_path / "full"
    train_model(ds, extended, full, device=device)
    a = torch.load(out / "last.pt", weights_only=True)
    b = torch.load(full / "last.pt", weights_only=True)
    assert a["step"] == b["step"]
    for key in a["model_state"]:
        torch.testing.assert_close(a["model_state"][key], b["model_state"][key])
    last = json.loads((out / "history.jsonl").read_text().splitlines()[-1])
    assert "gain_vs_wrong_rule_ci_low" in last
    assert "direct_exact_grid" in last
    assert np.isfinite(last["train_color_nll"])
    assert np.isfinite(last["train_causal_nll_gain"])


def test_arc_scores_all_queries_simultaneously_with_direct_and_solver(tmp_path) -> None:
    """Shape-changing tasks stay in total count; same-shape queries solve jointly."""
    torch.manual_seed(3)
    cfg = small_config()
    model = CEMetaNCA(cfg.model)
    pair = {"input": [[0, 1], [1, 0]], "output": [[0, 1], [1, 0]]}
    other_shape = {"input": [[0, 1, 2], [2, 1, 0]], "output": [[0, 1, 2], [2, 1, 0]]}
    cases = (("a", [pair, other_shape]), ("b", [dict(pair, output=[[0]])]))
    for name, supports in cases:
        (tmp_path / f"{name}.json").write_text(
            json.dumps({"train": supports, "test": [pair, other_shape]}),
            encoding="utf-8",
        )
    report = evaluate_arc(model, cfg.solver, tmp_path, torch.device("cpu"), 4)
    assert report["tasks"] == 2
    assert report["same_shape_tasks"] == 1
    assert len(report["results"][0]["predictions"]) == 2
    assert len(report["results"][0]["direct_predictions"]) == 2
    assert not report["results"][1]["exact"]


def test_eta_joint_contracts_smoothly_on_sparse_large_grids() -> None:
    """Tiny background residuals on large grids must not pin eta_joint at 1.0."""
    torch.manual_seed(11)
    model = CEMetaNCA(small_config().model).eval()
    sx = torch.zeros(1, 3, 10, 10, dtype=torch.long)
    sy = sx.clone()
    sy[:, :, 0, 0] = 2
    # Near-solved residuals: 0.01 norm per cell across 99 background + 1 changed pixel.
    e_near = torch.zeros(1, 3, 10, 10, 4)
    e_near[..., 0] = 0.02
    rule_state = model.meta_nca.initial_state(1, device=sx.device, dtype=torch.float32)
    _, eta = model.support_encoder(rule_state, sx, sy, e_near, e_near)
    assert float(eta.item()) < 0.05


def test_tiny_fit_dataset_filters_short_subbanks_for_v9_shots() -> None:
    """A 12-pair sub-bank must not crash tiny-fit when a larger sub-bank exists."""
    g = torch.Generator().manual_seed(5)
    inputs = {
        "r0@s0": torch.randint(4, (12, 3, 3), generator=g),
        "r0@s1": torch.randint(4, (20, 4, 4), generator=g),
        "r1@s0": torch.randint(4, (18, 4, 4), generator=g),
    }
    outputs = {k: v.flip(-1) for k, v in inputs.items()}
    ds = RuleDataset(
        {"train": list(inputs), "validation": [], "test": [], "tiny": list(inputs)},
        inputs,
        outputs,
        4,
    )
    tiny = tiny_fit_dataset(ds, min_pairs=14)
    batches = scale_batches(
        tiny,
        "train",
        small_config().train,
        torch.Generator().manual_seed(1),
        training=True,
    )
    assert len(batches) >= 1


def test_epoch_accumulator_weights_unequal_microbatches_by_episodes() -> None:
    """Singleton cross-scale microbatches must not outweigh 32-episode batches."""
    acc = EpochAccumulator()
    acc.update({"gain": torch.tensor(0.4)}, batch_episodes=32)
    acc.update({"gain": torch.tensor(0.0)}, batch_episodes=1)
    means = acc.mean_dict()
    assert means["gain"] == pytest.approx(32.0 * 0.4 / 33.0)


def test_summary_uses_v9_checkpoint_tie_break():
    """When exact counts tie, the summary must point to the deployed checkpoint."""
    rows = [
        dict(epoch=i, train_loss=1.0, adapted_exact_grid=0.0, adapted_copy_gain_area=g)
        for i, g in enumerate((-0.04, 0.02, -0.02), 1)
    ]
    assert summarize_history(rows)["best_epoch"] == 2


def test_tiny_evaluation_uses_only_reserved_rows():
    """A tiny-fit score must use held-out rows even via the standalone eval CLI."""
    ds = banks()
    ds = replace(ds, splits={**ds.splits, "tiny": ds.splits["train"]})
    tiny = tiny_fit_dataset(ds, min_pairs=12)
    assert "tiny" in tiny.splits
    assert tiny.splits["tiny"] == tiny.splits["validation"]
    for rid in ds.splits["tiny"]:
        assert torch.equal(tiny.inputs[rid + "_validation"], ds.inputs[rid][1::2])


def test_held_compositions_keep_reverse_orders_parameters_and_scales_together(tmp_path):
    """Holding out a composition must remove all variants from optimization."""
    rows = []
    train = []
    for group in range(10):
        for variant in range(2):
            name = f"g{group}v{variant}"
            ops = [json.dumps([group, [op, variant]]) for op in ("grow", f"op{group}")]
            if variant:
                ops.reverse()
            rows.append([name, "train", "family", 2, *ops])
            train.extend([name + "@s0", name + "@s1"])
    with (tmp_path / "catalog.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["rule", "split", "family", "depth", "op1", "op2"])
        writer.writerows(rows)
    ds = RuleDataset({"train": train, "validation": [], "test": []}, {}, {}, 4)
    panels = with_v9_panels(ds, tmp_path).splits
    held = set(panels["in_family"])
    assert len(held) == 4
    assert len({name.split("v")[0] for name in held}) == 1
    assert held.isdisjoint(panels["train"])
    assert held.union(panels["train"]) == set(train)


def test_nested_curve_reuses_the_original_queries_and_solver_seeds():
    """Additional support prefixes must preserve all full-shot control scores."""
    torch.manual_seed(12)
    cfg = small_config()
    model = CEMetaNCA(cfg.model)
    args = (model, banks(), "validation", cfg)
    standard = evaluate_split(*args, device=torch.device("cpu"), seed=10)
    curve = evaluate_split(*args, device=torch.device("cpu"), seed=10, shot_curve=True)
    for condition in ("adapted", "empty", "wrong_rule", "direct"):
        key = condition + "_copy_gain_area"
        assert curve[key] == standard[key]
    for condition in ("one_shot", "three_shot"):
        assert curve[condition + "_ratio_queries"] == curve["adapted_ratio_queries"]
        assert (
            curve["gain_vs_" + condition + "_ci_low"]
            <= curve["gain_vs_" + condition + "_ci_high"]
        )


def test_edit_diagnostics_distinguish_missed_edits_and_incorrect_colors():
    """Only correctly recolored cells save errors relative to copying."""
    x = torch.zeros(1, 1, 1, 4, dtype=torch.long)
    y = torch.tensor([[[[1, 1, 1, 0]]]])
    pred = torch.tensor([[[[1, 0, 2, 1]]]])
    scores = PairedGridScores()
    scores.add("adapted", ["rule"], x, y, pred, True)
    summary = scores.summarize(7)
    assert summary["adapted_wrong_color_per_query"] == 1
    assert summary["adapted_missed_edits_per_query"] == 1
    assert summary["adapted_false_edits_per_query"] == 1
    assert summary["adapted_copy_gain_area"] == 0
    assert summary["adapted_changed_accuracy"] == pytest.approx(1 / 3)
    assert summary["adapted_edit_precision"] == pytest.approx(2 / 3)
