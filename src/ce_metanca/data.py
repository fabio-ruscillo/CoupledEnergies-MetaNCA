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
    for split_name in ("train", "validation", "test"):
        for rule_id in splits[split_name]:
            if rule_id in inputs:
                continue
            npz_path = root / "rules" / rule_id / "examples.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing rule bank: {npz_path}")
            with np.load(npz_path) as bank:
                inputs[rule_id] = torch.from_numpy(bank["inputs"].astype(storage_dtype))
                outputs[rule_id] = torch.from_numpy(
                    bank["outputs"].astype(storage_dtype)
                )

    return RuleDataset(
        splits={k: list(v) for k, v in splits.items()},
        inputs=inputs,
        outputs=outputs,
        num_colors=num_colors,
    )


def _rule_episode_count(
    bank_len: int, episode_size: int, episodes_per_rule: int | None
) -> int:
    raw = bank_len // episode_size
    return min(raw, episodes_per_rule) if episodes_per_rule is not None else raw


def count_epoch_batches(
    dataset: RuleDataset,
    split_name: str,
    *,
    support_shots: int,
    queries_per_episode: int,
    batch_size: int,
    episodes_per_rule: int | None = None,
) -> int:
    """Compute exact minibatch count per epoch without allocating episode tensors."""
    if split_name not in dataset.splits:
        raise ValueError(f"Unknown split: {split_name}")
    if support_shots < 1 or queries_per_episode < 1 or batch_size < 1:
        raise ValueError("support_shots, queries_per_episode, and batch_size >= 1.")
    if episodes_per_rule is not None and episodes_per_rule < 1:
        raise ValueError("episodes_per_rule must be None or at least 1.")
    episode_size = support_shots + queries_per_episode
    total_episodes = sum(
        _rule_episode_count(
            dataset.inputs[rid].shape[0], episode_size, episodes_per_rule
        )
        for rid in dataset.splits[split_name]
    )
    return math.ceil(total_episodes / batch_size)


def _augment_uniform_episodes(
    x_all: Tensor,
    y_all: Tensor,
    num_colors: int,
    generator: torch.Generator,
    *,
    permute_all_colors: bool = False,
) -> tuple[Tensor, Tensor]:
    """Apply vectorized C4 rotations and episode-consistent palette bijections."""
    num_ep = x_all.shape[0]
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
) -> list[EpisodeBatch]:
    """Partition one epoch over split_name into disjoint support+query episodes."""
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

    # Fast vectorized path when all rules share a common grid resolution (e.g. 10x10).
    if len(shapes) == 1 and first_in == first_out:
        height, width = first_in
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
            x_all, y_all = _augment_uniform_episodes(
                x_all,
                y_all,
                dataset.num_colors,
                generator,
                permute_all_colors=permute_all_colors,
            )
        else:
            x_all = x_all.long()
            y_all = y_all.long()

        batches: list[EpisodeBatch] = []
        for start in range(0, len(shuffled_rules), batch_size):
            end = start + batch_size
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

    # Fallback path for heterogeneous rule shapes.
    episodes: list[tuple[str, Tensor, Tensor, Tensor, Tensor]] = []
    for rule_id in rules:
        x_bank = dataset.inputs[rule_id]
        y_bank = dataset.outputs[rule_id]
        perm = torch.randperm(x_bank.shape[0], generator=generator)
        num_ep = _rule_episode_count(
            x_bank.shape[0], episode_size, episodes_per_rule
        )
        usable = num_ep * episode_size
        for start in range(0, usable, episode_size):
            idx = perm[start : start + episode_size]
            sx = x_bank[idx[:support_shots]].long()
            sy = y_bank[idx[:support_shots]].long()
            qx = x_bank[idx[support_shots:]].long()
            qy = y_bank[idx[support_shots:]].long()
            if augment:
                transform = sample_episode_transform(
                    dataset.num_colors,
                    generator=generator,
                    permute_all_colors=permute_all_colors,
                )
                sx, sy = transform.apply_pair(sx, sy)
                qx, qy = transform.apply_pair(qx, qy)
            episodes.append((rule_id, sx, sy, qx, qy))

    order_list = torch.randperm(len(episodes), generator=generator).tolist()
    batches = []
    for start in range(0, len(order_list), batch_size):
        chunk = [episodes[i] for i in order_list[start : start + batch_size]]
        batches.append(
            EpisodeBatch(
                support_inputs=torch.stack([item[1] for item in chunk], dim=0),
                support_targets=torch.stack([item[2] for item in chunk], dim=0),
                query_inputs=torch.stack([item[3] for item in chunk], dim=0),
                query_targets=torch.stack([item[4] for item in chunk], dim=0),
                rule_ids=tuple(item[0] for item in chunk),
            )
        )
    return batches
