"""Rule-disjoint panels and paired-scale episodes for the v9 reference run."""

from collections import Counter, defaultdict
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch

from .config import TrainConfig
from .data import EpisodeBatch, RuleDataset, _effective_batch_size
from .geometry import sample_episode_transform


def _primitive(encoded: str) -> str:
    trigger, operation = json.loads(encoded)
    return "swap" if trigger == "swap" else operation[0]


def _order(key: str) -> bytes:
    return hashlib.sha256(("ce-metanca-v9-panel-1:" + key).encode()).digest()


def with_v9_panels(dataset: RuleDataset, root: Path) -> RuleDataset:
    """Hold out entire unordered operator pairs including parameter variants."""
    with (root / "catalog.csv").open(encoding="utf-8", newline="") as stream:
        catalog = list(csv.DictReader(stream))
    rows = [r for r in catalog if r["split"] == "train"]
    families = {r["rule"]: r["family"] for r in rows}
    pairs = defaultdict(list)
    for row in rows:
        if row["depth"] == "2":
            key = tuple(sorted(_primitive(row[k]) for k in ("op1", "op2")))
            pairs[key].append(row["rule"])
    if not pairs:
        raise ValueError("The v9 panel requires catalogued depth-two compositions.")
    targets = Counter(families[r] for group in pairs.values() for r in group)
    totals = {
        key: Counter(families[r] for r in pairs[key])
        for key in sorted(pairs, key=lambda pair: _order(repr(pair)))
    }
    selected = Counter()
    chosen = set()

    def cost(counts):
        # Prefer coverage in every family before minimizing deviations from 6%.
        return sum(
            (counts[f] / n - 0.06) ** 2 + int(counts[f] == 0)
            for f, n in targets.items()
        )

    # Whole primitive pairs can be large. Exchange groups as well as adding them
    # so an early coverage choice cannot permanently overfill a family.
    while True:
        best = cost(selected)
        move = None
        for remove in [None, *(k for k in totals if k in chosen)]:
            base = selected if remove is None else selected - totals[remove]
            for add in [None, *(k for k in totals if k not in chosen)]:
                candidate = base if add is None else base + totals[add]
                score = cost(candidate)
                if score < best - 1e-12:
                    move, best = (remove, add, candidate), score
        if move is None:
            break
        remove, add, selected = move
        chosen.discard(remove)
        if add is not None:
            chosen.add(add)
    held = {r for key in chosen for r in pairs[key]}
    if any(selected[f] == 0 or selected[f] >= n for f, n in targets.items()):
        raise ValueError("Cannot preserve train and panel coverage in each family.")
    splits = dataset.splits.copy()
    train = splits["train"]
    splits["train"] = [s for s in train if s.split("@")[0] not in held]
    splits["in_family"] = [s for s in train if s.split("@")[0] in held]

    tiny = set()
    for family in sorted(set(families.values())):
        candidates = [
            r for r in rows if r["family"] == family and r["rule"] not in held
        ]
        native = sorted(
            (r["rule"] for r in candidates if r["depth"] == "1"), key=_order
        )
        composed = sorted(
            (r["rule"] for r in candidates if r["depth"] == "2"), key=_order
        )
        chosen = native[:1]
        tiny.update(chosen + composed[: 4 - len(chosen)])
    splits["tiny"] = [s for s in splits["train"] if s.split("@")[0] in tiny]
    return replace(
        dataset, splits=splits, families={r["rule"]: r["family"] for r in catalog}
    )


def tiny_fit_dataset(dataset: RuleDataset, min_pairs: int = 14) -> RuleDataset:
    """Reserve alternating rows of adequately sized tiny banks for same-rule eval."""
    by_base: dict[str, list[str]] = defaultdict(list)
    for rid in dataset.splits["tiny"]:
        by_base[rid.split("@")[0]].append(rid)

    kept_rids: list[str] = []
    for sub_list in by_base.values():
        eligible = [r for r in sub_list if len(dataset.inputs[r]) >= min_pairs]
        if eligible:
            kept_rids.extend(eligible)
        else:
            raise ValueError(f"No bank has {min_pairs} rows for {sub_list[0]}.")

    xs, ys = {}, {}
    splits = {"train": [], "validation": [], "test": []}
    for rid in kept_rids:
        for split, offset in (("train", 0), ("validation", 1)):
            key = rid + "_" + split
            xs[key] = dataset.inputs[rid][offset::2]
            ys[key] = dataset.outputs[rid][offset::2]
            splits[split].append(key)
    splits["tiny"] = splits["validation"].copy()
    return RuleDataset(splits, xs, ys, dataset.num_colors, dataset.families)


def scale_batches(
    dataset: RuleDataset,
    split: str,
    config: TrainConfig,
    generator: torch.Generator,
    *,
    training: bool,
    limit: int | None = None,
    repeats: int = 1,
) -> list[EpisodeBatch]:
    """Draw disjoint examples per episode and group by both transformed shapes."""
    groups = defaultdict(list)
    for rule in dataset.splits[split]:
        groups[rule.split("@")[0]].append(rule)
    banks = list(groups.values())
    plan = torch.randperm(len(banks) * repeats, generator=generator).tolist()
    buckets = defaultdict(list)
    shots, queries = config.support_shots, config.queries_per_episode
    for index in plan[:limit]:
        candidates = banks[index % len(banks)]
        order = torch.randperm(len(candidates), generator=generator).tolist()
        s = candidates[order[0]]
        q = s
        if torch.rand((), generator=generator).item() < 0.25:
            q = next(
                (
                    candidates[i]
                    for i in order[1:]
                    if dataset.inputs[candidates[i]].shape[-2:]
                    != dataset.inputs[s].shape[-2:]
                ),
                s,
            )
        ids = torch.randperm(len(dataset.inputs[s]), generator=generator)
        si = ids[:shots]
        qi = (
            ids[shots : shots + queries]
            if s == q
            else torch.randperm(len(dataset.inputs[q]), generator=generator)[:queries]
        )
        if len(si) != shots or len(qi) != queries:
            raise ValueError(f"Too few distinct examples for episode {s}, {q}.")
        sx, sy = dataset.inputs[s][si], dataset.outputs[s][si]
        qx, qy = dataset.inputs[q][qi], dataset.outputs[q][qi]
        if training:
            transform = sample_episode_transform(
                dataset.num_colors,
                generator=generator,
                permute_all_colors=config.permute_all_colors,
                dihedral=config.dihedral_augment,
            )
            sx, sy = transform.apply_pair(sx, sy)
            qx, qy = transform.apply_pair(qx, qy)
        buckets[(sx.shape[-2:], qx.shape[-2:])].append((sx, sy, qx, qy, q))

    batches = []
    for (support_shape, query_shape), items in buckets.items():
        area = max(support_shape.numel(), query_shape.numel())
        size = _effective_batch_size(
            config.batch_size, area, config.adaptive_batch_area
        )
        for start in range(0, len(items), size):
            xs, ys, xq, yq, names = zip(*items[start : start + size])
            count = shots
            if training and shots >= 4:
                # Vary multi-shot set cardinality across {3, ..., shots} without ever
                # truncating to ambiguous 1-shot or 2-shot episodes.
                count = int(torch.randint(3, shots + 1, (), generator=generator).item())
            batches.append(
                EpisodeBatch(
                    torch.stack(xs)[:, :count].long(),
                    torch.stack(ys)[:, :count].long(),
                    torch.stack(xq).long(),
                    torch.stack(yq).long(),
                    names,
                )
            )
    order = torch.randperm(len(batches), generator=generator).tolist()
    return [batches[i] for i in order]
