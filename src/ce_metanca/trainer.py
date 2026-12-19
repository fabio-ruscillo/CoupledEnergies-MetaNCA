"""Algorithm 1 meta-training and Algorithm 2 frozen causal evaluation."""

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch._dynamo as _dynamo
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .analysis import summarize_history
from .config import ProjectConfig, save_config
from .data import RuleDataset, count_epoch_batches, sample_episodic_batches
from .diagnostics import (
    EpochAccumulator,
    compute_grid_metrics,
    format_epoch_line,
    peak_memory_mb,
    timed_section,
)
from .energy import compute_energy, funnel_pseudolikelihood_loss
from .meta_metrics import PairedGridScores
from .model import CEMetaNCA
from .multiscale import scale_batches
from .solver import solve_batch


def compute_learning_rate(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
    schedule: str = "cosine",
    decay_steps: int = 8000,
) -> float:
    """Linear warmup followed by cosine or horizon-free inverse-sqrt decay."""
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    if schedule == "inv_sqrt":
        elapsed = max(0, step - warmup_steps)
        scale = 1.0 / math.sqrt(1.0 + float(elapsed) / float(max(1, decay_steps)))
        return min_lr + (peak_lr - min_lr) * scale
    if total_steps <= warmup_steps:
        return peak_lr
    progress = min(1.0, float(step - warmup_steps) / float(total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def _clean_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Strip torch.compile `_orig_mod` prefixes so checkpoints load anywhere."""
    return {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
        for k, v in model.state_dict().items()
    }


def _macro_mean(per_rule_scores: dict[str, list[float]]) -> float:
    rule_means = [sum(vals) / len(vals) for vals in per_rule_scores.values() if vals]
    return sum(rule_means) / len(rule_means) if rule_means else 0.0


def _build_wrong_rule_programs(
    model: CEMetaNCA,
    dataset: RuleDataset,
    split_name: str,
    rule_ids: tuple[str, ...],
    *,
    support_shots: int,
    device: torch.device,
    generator: torch.Generator,
    fallback_adapted: torch.Tensor,
    support_shape: torch.Size | None = None,
) -> torch.Tensor:
    """Adapt each episode on a distinct rule from the same split when available."""
    split_rules = dataset.splits[split_name]
    base_groups: dict[str, list[str]] = {}
    if support_shape is not None:
        matched = [
            r for r in split_rules if dataset.inputs[r].shape[-2:] == support_shape
        ]
        if len({r.split("@")[0] for r in matched}) >= 2:
            split_rules = matched
    for rid in split_rules:
        base_groups.setdefault(rid.split("@", 1)[0], []).append(rid)
    base_names = list(base_groups.keys())
    if len(base_names) < 2:
        if model.config.v9:
            raise ValueError("Wrong-rule evaluation needs at least two base rules.")
        # Single-rule smoke splits have no alternative rule; fall back to batch roll.
        return torch.roll(fallback_adapted, shifts=1, dims=0)

    base_to_idx = {bname: idx for idx, bname in enumerate(base_names)}
    sx_list: list[torch.Tensor] = []
    sy_list: list[torch.Tensor] = []
    for rule_id in rule_ids:
        base_self = rule_id.split("@", 1)[0]
        self_idx = base_to_idx.get(base_self, -1)
        if self_idx >= 0:
            raw_pick = int(
                torch.randint(len(base_names) - 1, (), generator=generator).item()
            )
            pick = raw_pick + 1 if raw_pick >= self_idx else raw_pick
        else:
            pick = int(torch.randint(len(base_names), (), generator=generator).item())
        candidates = base_groups[base_names[pick]]
        sub_pick = int(torch.randint(len(candidates), (), generator=generator).item())
        other_id = candidates[sub_pick]
        x_bank = dataset.inputs[other_id]
        y_bank = dataset.outputs[other_id]
        perm = torch.randperm(x_bank.shape[0], generator=generator)[:support_shots]
        sx_list.append(x_bank[perm].long())
        sy_list.append(y_bank[perm].long())

    if model.config.v9:
        by_shape = {}
        for i, sx in enumerate(sx_list):
            by_shape.setdefault(sx.shape, []).append(i)
        programs = torch.empty_like(fallback_adapted)
        for indices in by_shape.values():
            # Match the memory budget of the query's shape bucket on large supports.
            area = sx_list[indices[0]][0].numel()
            size = max(1, min(len(indices), 2400 // area))
            for start in range(0, len(indices), size):
                chunk = indices[start : start + size]
                x = torch.stack([sx_list[i] for i in chunk]).to(device)
                y = torch.stack([sy_list[i] for i in chunk]).to(device)
                programs[chunk] = model.adapt_rule(x, y)[0]
        return programs

    if len({t.shape for t in sx_list}) == 1 and len({t.shape for t in sy_list}) == 1:
        w_sx = torch.stack(sx_list, dim=0).to(device)
        w_sy = torch.stack(sy_list, dim=0).to(device)
        return model.adapt_rule(w_sx, w_sy)[0]

    programs = [
        model.adapt_rule(sx.unsqueeze(0).to(device), sy.unsqueeze(0).to(device))[0]
        for sx, sy in zip(sx_list, sy_list)
    ]
    return torch.cat(programs, dim=0)


@torch.no_grad()
def evaluate_split(
    model: CEMetaNCA,
    dataset: RuleDataset,
    split_name: str,
    config: ProjectConfig,
    *,
    device: torch.device,
    seed: int,
    max_episodes: int | None = None,
    episodes_per_rule: int | None = None,
    include_causal_controls: bool = True,
    shot_curve: bool = False,
) -> dict[str, float]:
    """Algorithm 2: frozen evaluation with causal controls, metrics, and timings."""
    if config.model.v9:
        if max_episodes is not None and max_episodes < 1:
            raise ValueError("max_episodes must be positive.")
        if episodes_per_rule is not None and episodes_per_rule < 1:
            raise ValueError("episodes_per_rule must be positive.")
        if not dataset.splits[split_name]:
            raise ValueError(f"Empty evaluation split {split_name!r}.")
    if shot_curve and not config.model.v9:
        raise ValueError("The nested support curve requires v9.")
    was_training = model.training
    model.eval()

    eff_ep_per_rule = episodes_per_rule
    if (
        eff_ep_per_rule is None
        and max_episodes is not None
        and len(dataset.splits[split_name]) >= max_episodes
    ):
        # Sample one episode per rule when rules outnumber max_episodes for coverage.
        eff_ep_per_rule = 1

    eval_gen = torch.Generator(device="cpu").manual_seed(seed)
    if config.model.v9:
        batches = scale_batches(
            dataset,
            split_name,
            config.train,
            eval_gen,
            training=False,
            limit=max_episodes,
            repeats=episodes_per_rule or 1,
        )
    else:
        batches = sample_episodic_batches(
            dataset,
            split_name,
            support_shots=config.train.support_shots,
            queries_per_episode=config.train.queries_per_episode,
            batch_size=config.train.batch_size,
            generator=eval_gen,
            augment=False,
            episodes_per_rule=eff_ep_per_rule,
            adaptive_batch_area=config.train.adaptive_batch_area,
        )

    conditions = (
        ("adapted", "empty", "wrong_rule") if include_causal_controls else ("adapted",)
    )
    nested = {}
    if shot_curve:
        for name, count in (("one_shot", 1), ("three_shot", 3)):
            if count < config.train.support_shots:
                nested[name] = count
        conditions = (*conditions, *nested)
    paired = PairedGridScores()
    lower_energy = []
    per_rule: dict[str, dict[str, list[float]]] = {cond: {} for cond in conditions}
    detail_keys = (
        "cell_accuracy",
        "changed_accuracy",
        "unchanged_accuracy",
        "edit_precision",
        "edit_recall",
    )
    adapted_details: dict[str, dict[str, list[float]]] = {k: {} for k in detail_keys}
    solver_attempts: list[float] = []
    solver_stops: list[float] = []
    loss_weights: list[int] = []
    eval_losses: list[float] = []
    eval_clean_pls: list[float] = []
    eval_bridge_pls: list[float] = []
    loss_gen = torch.Generator(device=device).manual_seed(seed + 999)

    seen_episodes = 0
    adapted_episodes_timed = 0
    adapted_queries_timed = 0
    adapt_seconds = 0.0
    solve_seconds = 0.0
    use_amp = config.train.use_amp and device.type == "cuda"
    amp_dtype = (
        torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    )

    with timed_section(device) as total_eval_time:
        for batch in batches:
            batch_size = batch.support_inputs.shape[0]
            if max_episodes is not None:
                remaining = max_episodes - seen_episodes
                if remaining <= 0:
                    break
                take = min(batch_size, remaining)
            else:
                take = batch_size

            sx = batch.support_inputs[:take].to(device)
            sy = batch.support_targets[:take].to(device)
            qx = batch.query_inputs[:take].to(device)
            qy = batch.query_targets[:take].to(device)
            rule_ids = batch.rule_ids[:take]

            with timed_section(device) as adapt_timer:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    adapted_rule, _ = model.adapt_rule(sx, sy)
            adapt_seconds += adapt_timer.seconds
            adapted_episodes_timed += take

            rule_map: dict[str, torch.Tensor] = {"adapted": adapted_rule}
            if include_causal_controls:
                rule_map["empty"] = model.empty_rule_program(
                    take, device=device, dtype=adapted_rule.dtype
                )
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    rule_map["wrong_rule"] = _build_wrong_rule_programs(
                        model,
                        dataset,
                        split_name,
                        rule_ids,
                        support_shots=config.train.support_shots,
                        device=device,
                        generator=eval_gen,
                        fallback_adapted=adapted_rule,
                        support_shape=sx.shape[-2:] if config.model.v9 else None,
                    )

            for name, count in nested.items():
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    rule_map[name] = model.adapt_rule(sx[:, :count], sy[:, :count])[0]

            _, num_queries, height, width = qx.shape
            flat_qx = qx.reshape(take * num_queries, height, width)
            flat_qy = qy.reshape(take * num_queries, height, width)

            for cond in conditions:
                rep_rule = (
                    rule_map[cond]
                    .unsqueeze(1)
                    .expand(-1, num_queries, -1, -1, -1)
                    .reshape(take * num_queries, *rule_map[cond].shape[1:])
                )
                if cond == "adapted":
                    with timed_section(device) as solve_timer:
                        with torch.amp.autocast(
                            "cuda", dtype=amp_dtype, enabled=use_amp
                        ):
                            potentials = model.encode_query_energy(flat_qx, rep_rule)
                        b_loss, b_stats = funnel_pseudolikelihood_loss(
                            potentials,
                            flat_qx,
                            flat_qy,
                            direct_supervision=config.model.v9,
                            bridge_weight=config.train.bridge_weight,
                            bridge_min_rate=config.train.bridge_min_rate,
                            bridge_max_rate=config.train.bridge_max_rate,
                            traj_weight=config.train.traj_weight,
                            traj_steps=config.train.traj_steps,
                            traj_beta=config.train.traj_beta,
                            traj_eta=config.train.traj_eta,
                            changed_pixel_weight=config.train.changed_pixel_weight,
                            hard_pixel_weight=config.train.hard_pixel_weight,
                            contrastive_weight=config.train.contrastive_weight,
                            energy_reg=config.train.energy_reg,
                            generator=loss_gen,
                        )
                        res = solve_batch(
                            potentials,
                            flat_qx,
                            config.solver,
                            seed=seed + seen_episodes * 17,
                        )
                    solve_seconds += solve_timer.seconds
                    adapted_queries_timed += take * num_queries
                    loss_weights.append(take if config.model.v9 else 1)
                    eval_losses.append(float(b_loss.item()))
                    eval_clean_pls.append(float(b_stats["clean_pl"].item()))
                    eval_bridge_pls.append(float(b_stats["bridge_pl"].item()))
                    solver_attempts.append(float(res.attempts.float().mean().item()))
                    solver_stops.append(float(res.stopped.float().mean().item()))
                else:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        potentials = model.encode_query_energy(flat_qx, rep_rule)
                    res = solve_batch(
                        potentials,
                        flat_qx,
                        config.solver,
                        seed=seed + seen_episodes * 17,
                    )

                preds = res.grid.view(take, num_queries, height, width)
                if config.model.v9:
                    cross = sx.shape[-2:] != qx.shape[-2:]
                    paired.add(cond, rule_ids, qx, qy, preds, cross)
                    if cond == "adapted":
                        direct = potentials.unary.argmin(-1).reshape_as(qy)
                        paired.add("direct", rule_ids, qx, qy, direct, cross)
                        target_energy = compute_energy(potentials, flat_qy.flatten(1))
                        lower_energy.extend(
                            (res.energy < target_energy - 1e-5).cpu().tolist()
                        )
                    continue
                for b_idx, rule_id in enumerate(rule_ids):
                    base_id = rule_id.split("@", 1)[0]
                    gm = compute_grid_metrics(preds[b_idx], qy[b_idx], qx[b_idx])
                    per_rule[cond].setdefault(base_id, []).append(gm.exact_grid)
                    if cond == "adapted":
                        for key in detail_keys:
                            val = getattr(gm, key)
                            if val is not None:
                                adapted_details[key].setdefault(base_id, []).append(val)

            seen_episodes += take

    summary: dict[str, float] = {"episodes_evaluated": float(seen_episodes)}
    if config.model.v9:
        summary.update(paired.summarize(seed, dataset.families))
    else:
        for cond in conditions:
            summary[f"{cond}_exact_grid"] = _macro_mean(per_rule[cond])
        for key in detail_keys:
            summary[f"adapted_{key}"] = _macro_mean(adapted_details[key])

    if include_causal_controls:
        summary["causal_gain_vs_empty"] = (
            summary["adapted_exact_grid"] - summary["empty_exact_grid"]
        )
        summary["causal_gain_vs_wrong"] = (
            summary["adapted_exact_grid"] - summary["wrong_rule_exact_grid"]
        )

    for name, values in (
        ("eval_loss", eval_losses),
        ("eval_clean_pl", eval_clean_pls),
        ("eval_bridge_pl", eval_bridge_pls),
    ):
        summary[name] = sum(v * w for v, w in zip(values, loss_weights)) / max(
            1, sum(loss_weights)
        )
    summary["solver_mean_attempts"] = (
        sum(solver_attempts) / len(solver_attempts) if solver_attempts else 0.0
    )
    summary["solver_early_stop_rate"] = (
        sum(solver_stops) / len(solver_stops) if solver_stops else 0.0
    )
    summary["adapt_ms_per_episode"] = (
        1000.0 * adapt_seconds / max(1, adapted_episodes_timed)
    )
    summary["solve_ms_per_query"] = (
        1000.0 * solve_seconds / max(1, adapted_queries_timed)
    )
    summary["eval_sec"] = total_eval_time.seconds
    if config.model.v9:
        summary["prediction_below_target_energy"] = sum(lower_energy) / max(
            len(lower_energy), 1
        )

    if was_training:
        model.train()
    return summary


def _init_distributed(
    device: torch.device,
) -> tuple[int, int, torch.device, bool]:
    """Initialize NCCL process group when launched under torchrun (WORLD_SIZE > 1)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return 0, 1, device, False
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        ddp_device = torch.device(f"cuda:{local_rank}")
    else:
        ddp_device = torch.device("cpu")
    return rank, world_size, ddp_device, True


def _save_last_checkpoint(
    path: Path,
    *,
    epoch: int,
    step: int,
    raw_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: ProjectConfig,
    best_exact_key: tuple[float, float],
    best_val_loss: float,
    val_exact_ema: float | None,
    elapsed_sec: float,
    sample_gen: torch.Generator,
) -> None:
    temporary = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "epoch": epoch,
            "step": step,
            "model_state": _clean_state_dict(raw_model),
            "optimizer_state": optimizer.state_dict(),
            "config": asdict(config),
            "best_exact_key": [best_exact_key[0], best_exact_key[1]],
            "best_val_loss": best_val_loss,
            "val_exact_ema": val_exact_ema,
            "elapsed_sec": elapsed_sec,
            "sample_rng_state": sample_gen.get_state(),
        },
        temporary,
    )
    temporary.replace(path)


def _update_windows(batches, world_size, rank, target):
    """Weight shape microbatches by episodes within a shared optimizer update."""
    end = len(batches) - len(batches) % world_size
    start = 0
    count = 0
    for pos in range(0, end, world_size):
        count += sum(len(b.rule_ids) for b in batches[pos : pos + world_size])
        if count < target and pos + world_size < end:
            continue
        for offset in range(start, pos + 1, world_size):
            batch = batches[offset + rank]
            yield batch, len(batch.rule_ids) * world_size / count, offset == pos
        start = pos + world_size
        count = 0


def train_model(
    dataset: RuleDataset,
    config: ProjectConfig,
    output_dir: str | Path,
    *,
    device: torch.device,
    max_eval_episodes: int | None = None,
    resume_from: str | Path | None = None,
    verbose: bool = False,
) -> Path:
    """Algorithm 1: episodic meta-training with optional resume, DDP, and timings."""
    resume_path = Path(resume_from) if resume_from is not None else None
    if resume_path is not None and not resume_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

    rank, world_size, device, is_ddp = _init_distributed(device)
    is_main = rank == 0
    out = Path(output_dir)
    if config.model.v9:
        panel_ids = {k: sorted(v) for k, v in dataset.splits.items()}
        panel_path = out / "v9_panels.json"
        if resume_path is not None:
            previous = resume_path.parent / "v9_panels.json"
            if json.loads(previous.read_text(encoding="utf-8")) != panel_ids:
                raise ValueError("The v9 resume split differs from the saved panels.")
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        if config.model.v9:
            panel_path.write_text(
                json.dumps(panel_ids, indent=2) + "\n", encoding="utf-8"
            )
        save_config(config, out / "config.json")

    torch.manual_seed(config.train.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.set_float32_matmul_precision("high")

    raw_model = CEMetaNCA(config.model).to(device)
    resume_ckpt: dict[str, Any] | None = None
    if resume_path is not None:
        resume_ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        raw_model.load_state_dict(resume_ckpt["model_state"])

    if verbose and is_main:
        dev_label = (
            f"{world_size}x {torch.cuda.get_device_name(device)}"
            if device.type == "cuda"
            else str(device)
        )
        if resume_ckpt is not None:
            print(
                f"Resuming CE-MetaNCA on {dev_label} from epoch "
                f"{int(resume_ckpt['epoch']) + 1}/{config.train.epochs}",
                flush=True,
            )
        else:
            print(f"Starting CE-MetaNCA on {dev_label}", flush=True)
    if config.train.compile_model and device.type == "cuda":
        _dynamo.config.cache_size_limit = max(96, int(_dynamo.config.cache_size_limit))
        if hasattr(_dynamo.config, "accumulated_cache_size_limit"):
            _dynamo.config.accumulated_cache_size_limit = max(
                512, int(_dynamo.config.accumulated_cache_size_limit)
            )
        # Compile recurrent steps separately to limit shape specialization.
        anca = raw_model.active_nca
        supp = raw_model.support_encoder
        mnca = raw_model.meta_nca
        c_coupled: Any = torch.compile(anca._step_coupled_det, dynamic=True)
        c_main: Any = torch.compile(anca._step_main_det, dynamic=True)
        c_supp_col: Any = torch.compile(supp._supp_color_delta, dynamic=True)
        c_supp_main: Any = torch.compile(supp._supp_main_delta, dynamic=True)
        c_meta: Any = torch.compile(mnca._meta_delta, dynamic=True)
        anca._step_coupled_det = c_coupled
        anca._step_main_det = c_main
        supp._supp_color_delta = c_supp_col
        supp._supp_main_delta = c_supp_main
        mnca._meta_delta = c_meta

    model: torch.nn.Module = (
        DistributedDataParallel(
            raw_model,
            device_ids=[device.index] if device.type == "cuda" else None,
        )
        if is_ddp
        else raw_model
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
    )
    if resume_ckpt is not None and "optimizer_state" in resume_ckpt:
        optimizer.load_state_dict(resume_ckpt["optimizer_state"])

    sample_gen = torch.Generator(device="cpu").manual_seed(config.train.seed)
    if resume_ckpt is not None and "sample_rng_state" in resume_ckpt:
        sample_gen.set_state(resume_ckpt["sample_rng_state"].cpu())
    step_offset = int(resume_ckpt["step"]) if resume_ckpt else 0
    nca_gen = torch.Generator(device=device).manual_seed(
        config.train.seed + 1000 + rank + step_offset
    )

    batches_per_epoch = count_epoch_batches(
        dataset,
        "train",
        support_shots=config.train.support_shots,
        queries_per_episode=config.train.queries_per_episode,
        batch_size=config.train.batch_size,
        episodes_per_rule=config.train.episodes_per_rule,
        adaptive_batch_area=config.train.adaptive_batch_area,
        one_scale_per_rule=config.train.one_scale_per_rule,
    )
    steps_per_epoch = max(1, batches_per_epoch // world_size)
    total_steps = max(1, steps_per_epoch * config.train.epochs)

    use_amp = config.train.use_amp and device.type == "cuda"
    amp_dtype = (
        torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    )
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history_path = out / "history.jsonl"
    all_records: list[dict[str, float | int]] = []
    best_exact_key: tuple[float, float] = (-1.0, float("-inf"))
    best_val_loss = float("inf")
    val_exact_ema: float | None = None
    start_epoch = 1
    step = 0
    prior_elapsed = 0.0

    if resume_ckpt is not None:
        saved_epoch = int(resume_ckpt["epoch"])
        start_epoch = saved_epoch + 1
        step = int(resume_ckpt["step"])
        prior_elapsed = float(resume_ckpt.get("elapsed_sec", 0.0))
        if "best_exact_key" in resume_ckpt:
            pair = resume_ckpt["best_exact_key"]
            best_exact_key = (float(pair[0]), float(pair[1]))
        best_val_loss = float(resume_ckpt.get("best_val_loss", best_val_loss))
        raw_ema = resume_ckpt.get("val_exact_ema")
        val_exact_ema = float(raw_ema) if raw_ema is not None else None
        if is_main and history_path.is_file():
            for line in history_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if int(rec["epoch"]) <= saved_epoch:
                    all_records.append(rec)
            history_path.write_text(
                "".join(json.dumps(r) + "\n" for r in all_records),
                encoding="utf-8",
            )
    elif is_main:
        history_path.write_text("", encoding="utf-8")

    run_start = time.perf_counter()

    try:
        for epoch in range(start_epoch, config.train.epochs + 1):
            model.train()
            tracker = EpochAccumulator()

            with timed_section(device) as train_timer:
                if config.model.v9:
                    nca_gen.manual_seed(config.train.seed + 65537 * epoch + rank)
                    batches = scale_batches(
                        dataset,
                        "train",
                        config.train,
                        sample_gen,
                        training=True,
                        repeats=config.train.episodes_per_rule or 1,
                    )
                else:
                    batches = sample_episodic_batches(
                        dataset,
                        "train",
                        support_shots=config.train.support_shots,
                        queries_per_episode=config.train.queries_per_episode,
                        batch_size=config.train.batch_size,
                        generator=sample_gen,
                        augment=True,
                        episodes_per_rule=config.train.episodes_per_rule,
                        permute_all_colors=config.train.permute_all_colors,
                        dihedral_augment=config.train.dihedral_augment,
                        adaptive_batch_area=config.train.adaptive_batch_area,
                        one_scale_per_rule=config.train.one_scale_per_rule,
                    )
                usable = (
                    (len(batches) // world_size) * world_size
                    if is_ddp
                    else len(batches)
                )
                my_batches = batches[rank:usable:world_size]

                windows = (
                    _update_windows(batches, world_size, rank, config.train.batch_size)
                    if config.model.v9
                    else ((b, 1.0, True) for b in my_batches)
                )
                optimizer.zero_grad(set_to_none=True)
                gradient_norms = []
                first_epoch_step = step
                for batch, weight, finish_update in windows:
                    lr = compute_learning_rate(
                        step,
                        total_steps=total_steps,
                        warmup_steps=config.train.warmup_steps,
                        peak_lr=config.train.lr,
                        min_lr=config.train.min_lr,
                        schedule=config.train.lr_schedule,
                        decay_steps=config.train.lr_decay_steps,
                    )
                    _set_lr(optimizer, lr)

                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        loss, stats = model(
                            batch.support_inputs.to(device, non_blocking=True),
                            batch.support_targets.to(device, non_blocking=True),
                            batch.query_inputs.to(device, non_blocking=True),
                            batch.query_targets.to(device, non_blocking=True),
                            train_cfg=config.train,
                            rule_ids=batch.rule_ids,
                            generator=nca_gen,
                        )
                    if not bool(torch.isfinite(loss).all()):
                        raise RuntimeError(
                            f"Non-finite training loss ({float(loss.item())}) "
                            f"at epoch {epoch}, step {step}."
                        )
                    tracker.update(
                        stats, batch_episodes=len(batch.rule_ids) * world_size
                    )
                    scaler.scale(weight * loss).backward()
                    if not finish_update:
                        continue
                    if use_scaler:
                        scaler.unscale_(optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            model.parameters(), config.train.grad_clip
                        )
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            config.train.grad_clip,
                            error_if_nonfinite=config.model.v9,
                        )
                        if bool(torch.isfinite(grad_norm).all()):
                            optimizer.step()
                        else:
                            optimizer.zero_grad(set_to_none=True)

                    gradient_norms.append(grad_norm.detach())
                    optimizer.zero_grad(set_to_none=True)
                    step += 1

            if is_main:
                means = tracker.mean_dict()
                train_sec = train_timer.seconds
                record: dict[str, float | int] = {
                    "epoch": epoch,
                    "step": step,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "train_loss": means.get("loss", 0.0),
                    "train_clean_pl": means.get("clean_pl", 0.0),
                    "train_bridge_pl": means.get("bridge_pl", 0.0),
                    "train_traj_pl": means.get("traj_pl", 0.0),
                    "train_contrast_pl": means.get("contrast_pl", 0.0),
                    "train_energy_reg": means.get("energy_reg", 0.0),
                    "train_pl_exact": means.get("pl_exact", 0.0),
                    "train_traj_exact": means.get("traj_exact", 0.0),
                    "train_support_pl": means.get("support_pl", 0.0),
                    "train_eta_first": means.get("eta_first", 0.0),
                    "train_eta_final": means.get("eta_final", 0.0),
                    "train_rule_rms": means.get("rule_rms", 0.0),
                    "train_grad_norm": float(torch.stack(gradient_norms).mean())
                    if gradient_norms
                    else 0.0,
                    "train_sec": train_sec,
                    "steps_per_sec": (step - first_epoch_step) / train_sec,
                    "episodes_per_sec": float(tracker.episodes) / train_sec,
                    "elapsed_sec": prior_elapsed + (time.perf_counter() - run_start),
                    "peak_mem_mb": peak_memory_mb(device),
                }

                if config.model.v9:
                    record["train_edit_bce"] = means["edit_bce"]
                    record["train_color_nll"] = means["color_nll"]
                    record["train_causal_nll_gain"] = means.get("causal_nll_gain", 0.0)
                    record["train_microbatches"] = len(my_batches)

                if epoch % config.train.eval_every == 0 or epoch == config.train.epochs:
                    eval_cap = (
                        max_eval_episodes
                        if max_eval_episodes is not None
                        else config.train.max_val_episodes
                    )
                    train_probe_cap = min(64, eval_cap) if eval_cap is not None else 64
                    train_probe = evaluate_split(
                        raw_model,
                        dataset,
                        "train",
                        config,
                        device=device,
                        seed=(
                            config.train.seed + 3000 + (0 if config.model.v9 else epoch)
                        ),
                        max_episodes=train_probe_cap,
                        include_causal_controls=False,
                    )
                    val_metrics = evaluate_split(
                        raw_model,
                        dataset,
                        "validation",
                        config,
                        device=device,
                        seed=config.train.seed + 5000,
                        max_episodes=eval_cap,
                        include_causal_controls=True,
                    )
                    if (
                        config.model.v9
                        and "in_family" in dataset.splits
                        and (
                            epoch % (5 * config.train.eval_every) == 0
                            or epoch == config.train.epochs
                        )
                    ):
                        panel = evaluate_split(
                            raw_model,
                            dataset,
                            "in_family",
                            config,
                            device=device,
                            seed=config.train.seed + 6000,
                            max_episodes=eval_cap,
                        )
                        record.update({f"in_family_{k}": v for k, v in panel.items()})
                    cur_val_exact = val_metrics["adapted_exact_grid"]
                    val_exact_ema = (
                        cur_val_exact
                        if val_exact_ema is None
                        else 0.7 * val_exact_ema + 0.3 * cur_val_exact
                    )
                    if config.model.v9:
                        for name in (
                            "adapted_copy_gain_area",
                            "direct_exact_grid",
                            "adapted_fraction_beating_copy",
                        ):
                            if name in train_probe:
                                record["train_probe_" + name] = train_probe[name]
                    record["train_exact_grid"] = train_probe["adapted_exact_grid"]
                    record["train_changed_accuracy"] = train_probe[
                        "adapted_changed_accuracy"
                    ]
                    record["val_loss"] = val_metrics["eval_loss"]
                    record["val_clean_pl"] = val_metrics["eval_clean_pl"]
                    record["val_bridge_pl"] = val_metrics["eval_bridge_pl"]
                    record["val_exact_ema"] = val_exact_ema
                    record.update(val_metrics)
                    record["eval_sec"] = (
                        val_metrics["eval_sec"]
                        + train_probe["eval_sec"]
                        + record.get("in_family_eval_sec", 0.0)
                    )
                    cur_elapsed = prior_elapsed + (time.perf_counter() - run_start)
                    record["elapsed_sec"] = cur_elapsed
                    ckpt_payload = {
                        "epoch": epoch,
                        "step": step,
                        "model_state": _clean_state_dict(raw_model),
                        "config": asdict(config),
                        "val_metrics": val_metrics,
                    }
                    exact_key = (
                        val_metrics["adapted_exact_grid"],
                        val_metrics["adapted_copy_gain_area"]
                        if config.model.v9
                        else -val_metrics["eval_loss"],
                    )
                    if exact_key >= best_exact_key:
                        best_exact_key = exact_key
                        torch.save(ckpt_payload, out / "best.pt")
                    if val_metrics["eval_loss"] < best_val_loss:
                        best_val_loss = val_metrics["eval_loss"]
                        torch.save(ckpt_payload, out / "best_loss.pt")
                if config.model.v9 or "val_loss" in record:
                    _save_last_checkpoint(
                        out / "last.pt",
                        epoch=epoch,
                        step=step,
                        raw_model=raw_model,
                        optimizer=optimizer,
                        config=config,
                        best_exact_key=best_exact_key,
                        best_val_loss=best_val_loss,
                        val_exact_ema=val_exact_ema,
                        elapsed_sec=float(record["elapsed_sec"]),
                        sample_gen=sample_gen,
                    )

                all_records.append(record)
                with history_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
                if verbose:
                    print(
                        format_epoch_line(record, total_epochs=config.train.epochs),
                        flush=True,
                    )

            if is_ddp:
                dist.barrier()

        if is_main:
            summary = summarize_history(all_records)
            (out / "run_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            _save_last_checkpoint(
                out / "last.pt",
                epoch=max(config.train.epochs, start_epoch - 1),
                step=step,
                raw_model=raw_model,
                optimizer=optimizer,
                config=config,
                best_exact_key=best_exact_key,
                best_val_loss=best_val_loss,
                val_exact_ema=val_exact_ema,
                elapsed_sec=prior_elapsed + (time.perf_counter() - run_start),
                sample_gen=sample_gen,
            )
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()

    return out / "best.pt" if (out / "best.pt").exists() else out / "last.pt"
