"""One-attempt frozen inference and task-level scoring on labeled ARC-AGI-1."""

import json
from pathlib import Path
from typing import Any

import torch

from .config import SolverConfig
from .model import CEMetaNCA
from .solver import solve_batch


@torch.inference_mode()
def evaluate_arc(
    model: CEMetaNCA,
    solver: SolverConfig,
    directory: Path,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Internalize all task demonstrations and solve test queries in parallel."""
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise ValueError(f"No ARC task files in {directory}.")
    model.eval()
    tasks: list[dict[str, Any]] = []
    solved = 0
    direct_solved = 0
    eligible = 0
    same_shape_solved = 0
    same_shape_direct_solved = 0

    for index, path in enumerate(paths):
        task = json.loads(path.read_text(encoding="utf-8"))
        supports = [
            (
                torch.tensor(p["input"], device=device),
                torch.tensor(p["output"], device=device),
            )
            for p in task["train"]
        ]
        compatible = all(x.shape == y.shape for x, y in supports)
        num_test = len(task["test"])
        results: list[list[list[int]]] = []
        direct_results: list[list[list[int]]] = []

        if compatible and num_test > 0:
            rule, _ = model.adapt_rule_heterogeneous(supports)
            test_inputs = [
                torch.tensor(p["input"], device=device) for p in task["test"]
            ]
            # Group same-shape test queries to encode and solve them simultaneously.
            by_shape: dict[tuple[int, int], list[int]] = {}
            for q_idx, q_grid in enumerate(test_inputs):
                skey = (int(q_grid.shape[0]), int(q_grid.shape[1]))
                by_shape.setdefault(skey, []).append(q_idx)

            pred_map: dict[int, list[list[int]]] = {}
            direct_map: dict[int, list[list[int]]] = {}
            for g_offset, ((h, w), idxs) in enumerate(by_shape.items()):
                qx = torch.stack([test_inputs[i] for i in idxs], dim=0)
                rep_rule = rule.expand(len(idxs), -1, -1, -1)
                pot = model.encode_query_energy(qx, rep_rule)
                direct_grids = pot.unary.argmin(dim=-1).view(len(idxs), h, w)
                solved_grids = solve_batch(
                    pot, qx, solver, seed=seed + index * 101 + g_offset
                ).grid
                for local_i, orig_i in enumerate(idxs):
                    pred_map[orig_i] = solved_grids[local_i].tolist()
                    direct_map[orig_i] = direct_grids[local_i].tolist()

            results = [pred_map[i] for i in range(num_test)]
            direct_results = [direct_map[i] for i in range(num_test)]

        targets = [p["output"] for p in task["test"]]
        same_shape = compatible and all(
            len(p["input"]) == len(y) and len(p["input"][0]) == len(y[0])
            for p, y in zip(task["test"], targets)
        )
        exact = compatible and results == targets
        direct_exact = compatible and direct_results == targets
        tasks.append(
            {
                "task": path.stem,
                "supported_demonstrations": compatible,
                "same_shape": same_shape,
                "exact": exact,
                "direct_exact": direct_exact,
                "predictions": results,
                "direct_predictions": direct_results,
            }
        )
        eligible += int(same_shape)
        solved += int(exact)
        direct_solved += int(direct_exact)
        same_shape_solved += int(same_shape and exact)
        same_shape_direct_solved += int(same_shape and direct_exact)

    return {
        "tasks": len(tasks),
        "solved": solved,
        "direct_solved": direct_solved,
        "exact_rate": solved / len(tasks),
        "direct_exact_rate": direct_solved / len(tasks),
        "same_shape_tasks": eligible,
        "same_shape_solved": same_shape_solved,
        "same_shape_direct_solved": same_shape_direct_solved,
        "same_shape_rate": same_shape_solved / eligible if eligible else None,
        "same_shape_direct_rate": (
            same_shape_direct_solved / eligible if eligible else None
        ),
        "attempts_per_query": 1,
        "seed": seed,
        "results": tasks,
    }
