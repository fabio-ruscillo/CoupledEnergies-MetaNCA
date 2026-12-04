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
                inputs[rule_id] = torch.from_numpy(bank["inputs"].astype(np.int64))
                outputs[rule_id] = torch.from_numpy(bank["outputs"].astype(np.int64))

    return RuleDataset(
        splits={k: list(v) for k, v in splits.items()},
        inputs=inputs,
        outputs=outputs,
        num_colors=num_colors,
    )


def count_epoch_batches(
    dataset: RuleDataset,
    split_name: str,
    *,
    support_shots: int,
    queries_per_episode: int,
    batch_size: int,
) -> int:
    """Compute exact minibatch count per epoch without allocating episode tensors."""
    if split_name not in dataset.splits:
        raise ValueError(f"Unknown split: {split_name}")
    if support_shots < 1 or queries_per_episode < 1 or batch_size < 1:
        raise ValueError("support_shots, queries_per_episode, and batch_size >= 1.")
    episode_size = support_shots + queries_per_episode
    total_episodes = sum(
        dataset.inputs[rid].shape[0] // episode_size
        for rid in dataset.splits[split_name]
    )
    return math.ceil(total_episodes / batch_size)


def sample_episodic_batches(
    dataset: RuleDataset,
    split_name: str,
    *,
    support_shots: int,
    queries_per_episode: int,
    batch_size: int,
    generator: torch.Generator,
    augment: bool = True,
) -> list[EpisodeBatch]:
    """Partition one epoch over split_name into disjoint support+query episodes."""
    if split_name not in dataset.splits:
        raise ValueError(f"Unknown split: {split_name}")
    if support_shots < 1 or queries_per_episode < 1 or batch_size < 1:
        raise ValueError("support_shots, queries_per_episode, and batch_size >= 1.")

    episode_size = support_shots + queries_per_episode
    episodes: list[tuple[str, Tensor, Tensor, Tensor, Tensor]] = []

    for rule_id in dataset.splits[split_name]:
        x_bank = dataset.inputs[rule_id]
        y_bank = dataset.outputs[rule_id]
        num_pairs = x_bank.shape[0]
        perm = torch.randperm(num_pairs, generator=generator)
        usable = (num_pairs // episode_size) * episode_size

        for start in range(0, usable, episode_size):
            idx = perm[start : start + episode_size]
            sx = x_bank[idx[:support_shots]]
            sy = y_bank[idx[:support_shots]]
            qx = x_bank[idx[support_shots:]]
            qy = y_bank[idx[support_shots:]]
            if augment:
                transform = sample_episode_transform(
                    dataset.num_colors, generator=generator
                )
                sx = transform.apply(sx)
                sy = transform.apply(sy)
                qx = transform.apply(qx)
                qy = transform.apply(qy)
            episodes.append((rule_id, sx, sy, qx, qy))

    order = torch.randperm(len(episodes), generator=generator).tolist()
    batches: list[EpisodeBatch] = []
    for start in range(0, len(order), batch_size):
        chunk = [episodes[i] for i in order[start : start + batch_size]]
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
