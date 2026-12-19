"""Load rule banks from user-supplied paths and form disjoint episodic batches."""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class RuleDataset:
    """In-memory collection of rule banks partitioned by split name."""

    splits: dict[str, list[str]]
    inputs: dict[str, Tensor]
    outputs: dict[str, Tensor]
    num_colors: int
    families: dict[str, str] = field(default_factory=dict)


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


def _select_epoch_rules(
    rules: list[str],
    *,
    one_scale_per_rule: bool,
    generator: torch.Generator | None = None,
) -> list[str]:
    """Optionally draw one random scale sub-bank per base rule for an epoch."""
    if not one_scale_per_rule or not rules:
        return rules
    groups: dict[str, list[str]] = {}
    for rid in rules:
        groups.setdefault(rid.split("@", 1)[0], []).append(rid)
    group_list = list(groups.values())
    if all(len(g) == 1 for g in group_list):
        return rules
    if generator is None:
        return [g[len(g) // 2] for g in group_list]
    draws = torch.rand(len(group_list), generator=generator).tolist()
    return [g[min(len(g) - 1, int(u * len(g)))] for g, u in zip(group_list, draws)]


def count_epoch_batches(
    dataset: RuleDataset,
    split_name: str,
    *,
    support_shots: int,
    queries_per_episode: int,
    batch_size: int,
    episodes_per_rule: int | None = None,
    adaptive_batch_area: int | None = None,
    one_scale_per_rule: bool = False,
) -> int:
    """Compute exact or shape-bucketed minibatch count per epoch."""
    if split_name not in dataset.splits:
        raise ValueError(f"Unknown split: {split_name}")
    if support_shots < 1 or queries_per_episode < 1 or batch_size < 1:
        raise ValueError("support_shots, queries_per_episode, and batch_size >= 1.")
    if episodes_per_rule is not None and episodes_per_rule < 1:
        raise ValueError("episodes_per_rule must be None or at least 1.")
    episode_size = support_shots + queries_per_episode
    selected = _select_epoch_rules(
        dataset.splits[split_name],
        one_scale_per_rule=one_scale_per_rule,
        generator=None,
    )
    by_shape: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    for rid in selected:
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


def _apply_vectorized_palettes(
    x_all: Tensor,
    y_all: Tensor,
    num_colors: int,
    generator: torch.Generator,
    *,
    permute_all_colors: bool,
) -> tuple[Tensor, Tensor]:
    """Permute palette hues independently across [N, E, H, W] episode tensors."""
    num_ep = x_all.shape[0]
    if permute_all_colors:
        scores = torch.rand(num_ep, num_colors, generator=generator)
        palettes = scores.argsort(dim=1)
    else:
        scores = torch.rand(num_ep, num_colors - 1, generator=generator)
        fg = scores.argsort(dim=1) + 1
        palettes = torch.cat((torch.zeros(num_ep, 1, dtype=torch.long), fg), dim=1)
    ep_idx = torch.arange(num_ep)[:, None, None, None]
    return palettes[ep_idx, x_all.long()], palettes[ep_idx, y_all.long()]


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

    return _apply_vectorized_palettes(
        x_all, y_all, num_colors, generator, permute_all_colors=permute_all_colors
    )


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
    one_scale_per_rule: bool = False,
) -> list[EpisodeBatch]:
    """Partition one epoch over split_name into shape-aligned support+query batches."""
    if split_name not in dataset.splits:
        raise ValueError(f"Unknown split: {split_name}")
    if support_shots < 1 or queries_per_episode < 1 or batch_size < 1:
        raise ValueError("support_shots, queries_per_episode, and batch_size >= 1.")
    if episodes_per_rule is not None and episodes_per_rule < 1:
        raise ValueError("episodes_per_rule must be None or at least 1.")

    rules = _select_epoch_rules(
        dataset.splits[split_name],
        one_scale_per_rule=one_scale_per_rule,
        generator=generator,
    )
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

    # Vectorized multi-scale & rectangular path: group by base shape first, apply
    # batched C4/D4 + palette ops per shape group, then route into post-D4 buckets.
    ShapeKey = tuple[int, int, int, int]
    raw_groups: dict[ShapeKey, tuple[list[Tensor], list[Tensor], list[str]]] = {}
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
        h_in, w_in = int(x_bank.shape[-2]), int(x_bank.shape[-1])
        h_out, w_out = int(y_bank.shape[-2]), int(y_bank.shape[-1])
        skey: ShapeKey = (h_in, w_in, h_out, w_out)
        if skey not in raw_groups:
            raw_groups[skey] = ([], [], [])
        gx, gy, gr = raw_groups[skey]
        gx.append(x_bank[perm].view(num_ep, episode_size, h_in, w_in))
        gy.append(y_bank[perm].view(num_ep, episode_size, h_out, w_out))
        gr.extend([rule_id] * num_ep)

    if not raw_groups:
        return []

    post_buckets: dict[ShapeKey, tuple[list[Tensor], list[Tensor], list[str]]] = {}

    def _add_post(key: ShapeKey, xb: Tensor, yb: Tensor, rids: list[str]) -> None:
        if not rids:
            return
        if key not in post_buckets:
            post_buckets[key] = ([], [], [])
        px, py, pr = post_buckets[key]
        px.append(xb)
        py.append(yb)
        pr.extend(rids)

    for (h_in, w_in, h_out, w_out), (gx, gy, gr) in raw_groups.items():
        x_grp = torch.cat(gx, dim=0).clone()
        y_grp = torch.cat(gy, dim=0).clone()
        if not augment:
            _add_post((h_in, w_in, h_out, w_out), x_grp.long(), y_grp.long(), gr)
            continue

        if h_in == w_in and h_out == w_out:
            x_aug, y_aug = _augment_square_episodes(
                x_grp,
                y_grp,
                dataset.num_colors,
                generator,
                permute_all_colors=permute_all_colors,
                dihedral=dihedral_augment,
            )
            _add_post((h_in, w_in, h_out, w_out), x_aug, y_aug, gr)
            continue

        num_g = x_grp.shape[0]
        if dihedral_augment:
            flips = torch.randint(2, (num_g,), generator=generator).bool()
            if bool(flips.any()):
                x_grp[flips] = torch.flip(x_grp[flips], dims=(-1,))
                y_grp[flips] = torch.flip(y_grp[flips], dims=(-1,))

        x_grp, y_grp = _apply_vectorized_palettes(
            x_grp,
            y_grp,
            dataset.num_colors,
            generator,
            permute_all_colors=permute_all_colors,
        )
        turns = torch.randint(4, (num_g,), generator=generator)
        m2 = turns == 2
        if bool(m2.any()):
            x_grp[m2] = torch.rot90(x_grp[m2], 2, dims=(-2, -1))
            y_grp[m2] = torch.rot90(y_grp[m2], 2, dims=(-2, -1))

        even_mask = (turns == 0) | m2
        if bool(even_mask.any()):
            even_idx = even_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
            _add_post(
                (h_in, w_in, h_out, w_out),
                x_grp[even_mask],
                y_grp[even_mask],
                [gr[i] for i in even_idx],
            )

        for k_odd in (1, 3):
            mk = turns == k_odd
            if bool(mk.any()):
                odd_idx = mk.nonzero(as_tuple=False).squeeze(-1).tolist()
                _add_post(
                    (w_in, h_in, w_out, h_out),
                    torch.rot90(x_grp[mk], k_odd, dims=(-2, -1)),
                    torch.rot90(y_grp[mk], k_odd, dims=(-2, -1)),
                    [gr[i] for i in odd_idx],
                )

    all_batches: list[EpisodeBatch] = []
    for (h_in, w_in, h_out, w_out), (px, py, pr) in post_buckets.items():
        area = max(h_in * w_in, h_out * w_out)
        eff_bs = _effective_batch_size(batch_size, area, adaptive_batch_area)
        perm_b = torch.randperm(len(pr), generator=generator)
        x_b = torch.cat(px, dim=0)[perm_b]
        y_b = torch.cat(py, dim=0)[perm_b]
        perm_list = perm_b.tolist()
        shuf_r = [pr[i] for i in perm_list]
        for start in range(0, len(shuf_r), eff_bs):
            end = start + eff_bs
            all_batches.append(
                EpisodeBatch(
                    support_inputs=x_b[start:end, :support_shots],
                    support_targets=y_b[start:end, :support_shots],
                    query_inputs=x_b[start:end, support_shots:],
                    query_targets=y_b[start:end, support_shots:],
                    rule_ids=tuple(shuf_r[start:end]),
                )
            )

    if len(all_batches) > 1:
        b_order = torch.randperm(len(all_batches), generator=generator).tolist()
        all_batches = [all_batches[i] for i in b_order]
    return all_batches
