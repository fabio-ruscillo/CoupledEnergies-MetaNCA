"""Load rule banks from user-supplied paths and form disjoint episodic batches."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .geometry import sample_episode_transform


@dataclass(frozen=True)
class RuleDataset:
    """In-memory collection of rule banks partitioned by split name."""

    splits: dict[str, list[str]]
    inputs: dict[str, Tensor]
    outputs: dict[str, Tensor]
    num_colors: int


@dataclass(frozen=True)
class EpisodeBatch:
    """One minibatch of aligned episodic support and query pairs."""

    support_inputs: Tensor
    support_targets: Tensor
    query_inputs: Tensor
    query_targets: Tensor
    rule_ids: tuple[str, ...]


def load_rule_dataset(dataset_dir: str | Path, num_colors: int = 10) -> RuleDataset:
    """Load rules/<id>/examples.npz and splits.json from a user-supplied folder."""
    if num_colors < 2:
        raise ValueError("num_colors must be at least 2.")
    root = Path(dataset_dir)
    splits_path = root / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(f"Expected splits.json inside {root}.")

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    required_splits = {"train", "validation", "test"}
    if not required_splits.issubset(splits):
        raise ValueError("splits.json must define train, validation, and test splits.")

    # Keep compact uint8 banks in RAM for large corpora; cast sampled batches to int64.
    storage_dtype = np.uint8 if num_colors <= 256 else np.int64
    inputs: dict[str, Tensor] = {}
    outputs: dict[str, Tensor] = {}
    resolved_splits: dict[str, list[str]] = {k: [] for k in splits}
    rule_subkeys: dict[str, list[str]] = {}

    for split_name in ("train", "validation", "test"):
        for rule_id in splits[split_name]:
            if rule_id not in rule_subkeys:
                npz_path = root / "rules" / rule_id / "examples.npz"
                if not npz_path.is_file():
                    raise FileNotFoundError(f"Missing rule bank: {npz_path}")
                with np.load(npz_path) as bank:
                    if "inputs" in bank and "outputs" in bank:
                        inputs[rule_id] = torch.from_numpy(
                            bank["inputs"].astype(storage_dtype)
                        )
                        outputs[rule_id] = torch.from_numpy(
                            bank["outputs"].astype(storage_dtype)
                        )
                        rule_subkeys[rule_id] = [rule_id]
                    else:
                        # Multi-shape rule bank: inputs_0/outputs_0, inputs_1...
                        sub_ids: list[str] = []
                        k_idx = 0
                        while f"inputs_{k_idx}" in bank and f"outputs_{k_idx}" in bank:
                            sub_id = f"{rule_id}@s{k_idx}"
                            inputs[sub_id] = torch.from_numpy(
                                bank[f"inputs_{k_idx}"].astype(storage_dtype)
                            )
                            outputs[sub_id] = torch.from_numpy(
                                bank[f"outputs_{k_idx}"].astype(storage_dtype)
                            )
                            sub_ids.append(sub_id)
                            k_idx += 1
                        if not sub_ids:
                            raise ValueError(
                                "Expected inputs/outputs or inputs_0/outputs_0 "
                                f"in {npz_path}"
                            )
                        rule_subkeys[rule_id] = sub_ids
            resolved_splits[split_name].extend(rule_subkeys[rule_id])

    for extra_k, extra_v in splits.items():
        if extra_k not in resolved_splits:
            resolved_splits[extra_k] = list(extra_v)

    return RuleDataset(
        splits=resolved_splits,
        inputs=inputs,
        outputs=outputs,
        num_colors=num_colors,
    )


def _rule_episode_count(
    bank_len: int, episode_size: int, episodes_per_rule: int | None
) -> int:
    raw = bank_len // episode_size
    return min(raw, episodes_per_rule) if episodes_per_rule is not None else raw


def _effective_batch_size(
    batch_size: int, grid_area: int, adaptive_batch_area: int | None
) -> int:
    """Scale batch size inversely with grid area to cap VRAM on large HxW buckets."""
    if adaptive_batch_area is None or grid_area <= adaptive_batch_area:
        return batch_size
    return max(1, min(batch_size, (batch_size * adaptive_batch_area) // grid_area))


def count_epoch_batches(
    dataset: RuleDataset,
    split_name: str,
    *,
    support_shots: int,
    queries_per_episode: int,
    batch_size: int,
    episodes_per_rule: int | None = None,
    adaptive_batch_area: int | None = None,
) -> int:
    """Compute exact or shape-bucketed minibatch count per epoch."""
    if split_name not in dataset.splits:
        raise ValueError(f"Unknown split: {split_name}")
    if support_shots < 1 or queries_per_episode < 1 or batch_size < 1:
        raise ValueError("support_shots, queries_per_episode, and batch_size >= 1.")
    if episodes_per_rule is not None and episodes_per_rule < 1:
        raise ValueError("episodes_per_rule must be None or at least 1.")
    episode_size = support_shots + queries_per_episode
    by_shape: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    for rid in dataset.splits[split_name]:
        cnt = _rule_episode_count(
            dataset.inputs[rid].shape[0], episode_size, episodes_per_rule
        )
        if cnt > 0:
            key = (
                tuple(dataset.inputs[rid].shape[-2:]),
                tuple(dataset.outputs[rid].shape[-2:]),
            )
            by_shape[key] = by_shape.get(key, 0) + cnt
    total_batches = 0
    for (in_hw, out_hw), ep_cnt in by_shape.items():
        area = max(in_hw[0] * in_hw[1], out_hw[0] * out_hw[1])
        eff_bs = _effective_batch_size(batch_size, area, adaptive_batch_area)
        total_batches += math.ceil(ep_cnt / eff_bs)
    return total_batches


def _augment_square_episodes(
    x_all: Tensor,
    y_all: Tensor,
    num_colors: int,
    generator: torch.Generator,
    *,
    permute_all_colors: bool = False,
    dihedral: bool = False,
) -> tuple[Tensor, Tensor]:
    """Apply vectorized C4/D4 spatial and palette transforms to square episodes."""
    num_ep = x_all.shape[0]
    if dihedral:
        flips = torch.randint(2, (num_ep,), generator=generator).bool()
        if bool(flips.any()):
            x_all[flips] = torch.flip(x_all[flips], dims=(-1,))
            y_all[flips] = torch.flip(y_all[flips], dims=(-1,))

    turns = torch.randint(4, (num_ep,), generator=generator)
    for k in (1, 2, 3):
        mask = turns == k
        if bool(mask.any()):
            x_all[mask] = torch.rot90(x_all[mask], k, dims=(-2, -1))
            y_all[mask] = torch.rot90(y_all[mask], k, dims=(-2, -1))

    if permute_all_colors:
        scores = torch.rand(num_ep, num_colors, generator=generator)
        palettes = scores.argsort(dim=1)
    else:
        scores = torch.rand(num_ep, num_colors - 1, generator=generator)
        fg = scores.argsort(dim=1) + 1
        palettes = torch.cat((torch.zeros(num_ep, 1, dtype=torch.long), fg), dim=1)
    ep_idx = torch.arange(num_ep)[:, None, None, None]
    x_long = x_all.long()
    y_long = y_all.long()
    return palettes[ep_idx, x_long], palettes[ep_idx, y_long]


def sample_episodic_batches(
    dataset: RuleDataset,
    split_name: str,
    *,
    support_shots: int,
    queries_per_episode: int,
    batch_size: int,
    generator: torch.Generator,
    augment: bool = True,
    episodes_per_rule: int | None = None,
    permute_all_colors: bool = False,
    dihedral_augment: bool = False,
    adaptive_batch_area: int | None = None,
) -> list[EpisodeBatch]:
    """Partition one epoch over split_name into shape-aligned support+query batches."""
    if split_name not in dataset.splits:
        raise ValueError(f"Unknown split: {split_name}")
    if support_shots < 1 or queries_per_episode < 1 or batch_size < 1:
        raise ValueError("support_shots, queries_per_episode, and batch_size >= 1.")
    if episodes_per_rule is not None and episodes_per_rule < 1:
        raise ValueError("episodes_per_rule must be None or at least 1.")

    rules = dataset.splits[split_name]
    if not rules:
        return []

    episode_size = support_shots + queries_per_episode
    shapes = {
        (dataset.inputs[rid].shape[-2:], dataset.outputs[rid].shape[-2:])
        for rid in rules
    }
    first_in, first_out = next(iter(shapes))

    # Fast vectorized path when all rules share one square resolution (e.g. 10x10).
    if len(shapes) == 1 and first_in == first_out and first_in[0] == first_in[1]:
        height, width = first_in
        eff_bs = _effective_batch_size(
            batch_size, height * width, adaptive_batch_area
        )
        x_chunks: list[Tensor] = []
        y_chunks: list[Tensor] = []
        ep_rules: list[str] = []
        for rule_id in rules:
            x_bank = dataset.inputs[rule_id]
            y_bank = dataset.outputs[rule_id]
            num_ep = _rule_episode_count(
                x_bank.shape[0], episode_size, episodes_per_rule
            )
            if num_ep == 0:
                continue
            usable = num_ep * episode_size
            perm = torch.randperm(x_bank.shape[0], generator=generator)[:usable]
            x_chunks.append(x_bank[perm].view(num_ep, episode_size, height, width))
            y_chunks.append(y_bank[perm].view(num_ep, episode_size, height, width))
            ep_rules.extend([rule_id] * num_ep)

        if not x_chunks:
            return []

        order = torch.randperm(len(ep_rules), generator=generator)
        x_all = torch.cat(x_chunks, dim=0)[order].clone()
        y_all = torch.cat(y_chunks, dim=0)[order].clone()
        shuffled_rules = [ep_rules[i] for i in order.tolist()]

        if augment:
            x_all, y_all = _augment_square_episodes(
                x_all,
                y_all,
                dataset.num_colors,
                generator,
                permute_all_colors=permute_all_colors,
                dihedral=dihedral_augment,
            )
        else:
            x_all = x_all.long()
            y_all = y_all.long()

        batches: list[EpisodeBatch] = []
        for start in range(0, len(shuffled_rules), eff_bs):
            end = start + eff_bs
            batches.append(
                EpisodeBatch(
                    support_inputs=x_all[start:end, :support_shots],
                    support_targets=y_all[start:end, :support_shots],
                    query_inputs=x_all[start:end, support_shots:],
                    query_targets=y_all[start:end, support_shots:],
                    rule_ids=tuple(shuffled_rules[start:end]),
                )
            )
        return batches

    # Multi-scale & rectangular path: transform first, then bucket by post-transform
    # (H_in, W_in, H_out, W_out) so zero padding is ever needed inside NCA/energy.
    ShapeKey = tuple[int, int, int, int]
    buckets: dict[ShapeKey, list[tuple[str, Tensor, Tensor, Tensor, Tensor]]] = {}
    for rule_id in rules:
        x_bank = dataset.inputs[rule_id]
        y_bank = dataset.outputs[rule_id]
        num_ep = _rule_episode_count(
            x_bank.shape[0], episode_size, episodes_per_rule
        )
        if num_ep == 0:
            continue
        perm = torch.randperm(x_bank.shape[0], generator=generator)
        usable = num_ep * episode_size
        for start in range(0, usable, episode_size):
            idx = perm[start : start + episode_size]
            ep_x = x_bank[idx].long()
            ep_y = y_bank[idx].long()
            if augment:
                transform = sample_episode_transform(
                    dataset.num_colors,
                    generator=generator,
                    permute_all_colors=permute_all_colors,
                    dihedral=dihedral_augment,
                )
                ep_x, ep_y = transform.apply_pair(ep_x, ep_y)
            sx, qx = ep_x[:support_shots], ep_x[support_shots:]
            sy, qy = ep_y[:support_shots], ep_y[support_shots:]
            skey: ShapeKey = (
                int(sx.shape[-2]),
                int(sx.shape[-1]),
                int(sy.shape[-2]),
                int(sy.shape[-1]),
            )
            buckets.setdefault(skey, []).append((rule_id, sx, sy, qx, qy))

    if not buckets:
        return []

    all_batches: list[EpisodeBatch] = []
    for (h_in, w_in, h_out, w_out), ep_list in buckets.items():
        area = max(h_in * w_in, h_out * w_out)
        eff_bs = _effective_batch_size(batch_size, area, adaptive_batch_area)
        perm_b = torch.randperm(len(ep_list), generator=generator).tolist()
        for start in range(0, len(perm_b), eff_bs):
            chunk = [ep_list[i] for i in perm_b[start : start + eff_bs]]
            all_batches.append(
                EpisodeBatch(
                    support_inputs=torch.stack([item[1] for item in chunk], dim=0),
                    support_targets=torch.stack([item[2] for item in chunk], dim=0),
                    query_inputs=torch.stack([item[3] for item in chunk], dim=0),
                    query_targets=torch.stack([item[4] for item in chunk], dim=0),
                    rule_ids=tuple(item[0] for item in chunk),
                )
            )

    if len(all_batches) > 1:
        b_order = torch.randperm(len(all_batches), generator=generator).tolist()
        all_batches = [all_batches[i] for i in b_order]
    return all_batches
