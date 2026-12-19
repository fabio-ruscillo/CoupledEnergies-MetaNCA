"""Post-hoc single-run and batch multi-run analysis decoupled from simulation."""

from collections.abc import Sequence
import csv
import json
import math
from pathlib import Path


def load_history(history_path: str | Path) -> list[dict]:
    """Read newline-delimited training and validation records."""
    path = Path(history_path)
    if not path.is_file():
        raise FileNotFoundError(f"History file not found: {path}")
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line.strip()) for line in raw_lines if line.strip()]


def summarize_history(records: list[dict]) -> dict[str, float | int | None]:
    """Extract accuracy, causal gains, error contraction, and timing statistics."""
    if not records:
        raise ValueError("Cannot summarize an empty training history.")

    val_records = [r for r in records if "adapted_exact_grid" in r]
    best = (
        max(
            val_records,
            key=lambda r: (
                r["adapted_exact_grid"],
                r.get("adapted_copy_gain_area", 0.0),
                r["epoch"] if "adapted_copy_gain_area" in r else 0,
            ),
        )
        if val_records
        else None
    )
    last = records[-1]

    train_secs = [float(r.get("train_sec", 0.0)) for r in records]
    eval_secs = [float(r.get("eval_sec", 0.0)) for r in val_records]
    ep_rates = [float(r.get("episodes_per_sec", 0.0)) for r in records]
    eta_drop = float(last.get("train_eta_first", 0.0)) - float(
        last.get("train_eta_final", 0.0)
    )

    return {
        "epochs_logged": len(records),
        "final_train_loss": float(last["train_loss"]),
        "final_train_pl_exact": float(last.get("train_pl_exact", 0.0)),
        "final_grad_norm": float(last.get("train_grad_norm", 0.0)),
        "final_rule_rms": float(last.get("train_rule_rms", 0.0)),
        "final_eta_drop": eta_drop,
        "total_train_sec": sum(train_secs),
        "mean_epoch_sec": sum(train_secs) / len(train_secs),
        "mean_episodes_per_sec": sum(ep_rates) / len(ep_rates),
        "total_eval_sec": sum(eval_secs),
        "peak_mem_mb": max(float(r.get("peak_mem_mb", 0.0)) for r in records),
        "best_epoch": int(best["epoch"]) if best else None,
        "best_val_loss": (
            float(best.get("val_loss", best.get("eval_loss")))
            if best and ("val_loss" in best or "eval_loss" in best)
            else None
        ),
        "best_train_exact_grid": (
            float(best["train_exact_grid"])
            if best and "train_exact_grid" in best
            else None
        ),
        "best_adapted_exact_grid": (
            float(best["adapted_exact_grid"]) if best else None
        ),
        "best_empty_exact_grid": (
            float(best["empty_exact_grid"])
            if best and "empty_exact_grid" in best
            else None
        ),
        "best_wrong_rule_exact_grid": (
            float(best["wrong_rule_exact_grid"])
            if best and "wrong_rule_exact_grid" in best
            else None
        ),
        "best_causal_gain_vs_empty": (
            float(best["causal_gain_vs_empty"])
            if best and "causal_gain_vs_empty" in best
            else None
        ),
        "best_changed_accuracy": (
            float(best["adapted_changed_accuracy"])
            if best and "adapted_changed_accuracy" in best
            else None
        ),
        "best_solver_mean_attempts": (
            float(best["solver_mean_attempts"])
            if best and "solver_mean_attempts" in best
            else None
        ),
        "best_solve_ms_per_query": (
            float(best["solve_ms_per_query"])
            if best and "solve_ms_per_query" in best
            else None
        ),
    }


def analyze_run(run_dir: str | Path) -> dict[str, float | int | str | None]:
    """Summarize one saved simulation directory containing history.jsonl."""
    root = Path(run_dir)
    records = load_history(root / "history.jsonl")
    summary: dict[str, float | int | str | None] = {"run_name": root.name}
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        summary["seed"] = cfg.get("train", {}).get("seed")
    summary.update(summarize_history(records))
    return summary


def _mean_and_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(variance)


def analyze_batch(run_dirs: Sequence[str | Path]) -> dict[str, object]:
    """Aggregate multiple simulation directories (e.g. multi-seed sweeps)."""
    if not run_dirs:
        raise ValueError("Supply at least one simulation run directory.")
    runs = [analyze_run(path) for path in run_dirs]
    metric_keys = (
        "best_adapted_exact_grid",
        "best_causal_gain_vs_empty",
        "final_train_loss",
        "mean_episodes_per_sec",
        "total_train_sec",
    )
    aggregates: dict[str, dict[str, float | None]] = {}
    for key in metric_keys:
        vals = [float(r[key]) for r in runs if r.get(key) is not None]
        mean, std = _mean_and_std(vals)
        aggregates[key] = {"mean": mean, "std": std}

    return {"num_runs": len(runs), "runs": runs, "aggregate": aggregates}


def export_batch_csv(batch_report: dict[str, object], csv_path: str | Path) -> None:
    """Write per-run summaries from analyze_batch to a flat CSV table."""
    runs = list(batch_report.get("runs", []))
    if not runs:
        raise ValueError("Batch report contains no runs to export.")
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(runs[0].keys())
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(runs)


def prepare_plot_data(records: list[dict]) -> dict[str, list[float]]:
    """Preprocess saved JSONL records into ready-to-plot numeric series."""
    if not records:
        raise ValueError("Cannot prepare plot series from empty history.")

    val_records = [r for r in records if "adapted_exact_grid" in r]
    return {
        "epochs": [float(r["epoch"]) for r in records],
        "train_loss": [float(r["train_loss"]) for r in records],
        "clean_pl": [float(r.get("train_clean_pl", r["train_loss"])) for r in records],
        "bridge_pl": [
            float(r.get("train_bridge_pl", r["train_loss"])) for r in records
        ],
        "eta_first": [float(r.get("train_eta_first", 0.0)) for r in records],
        "eta_final": [float(r.get("train_eta_final", 0.0)) for r in records],
        "train_sec": [float(r.get("train_sec", 0.0)) for r in records],
        "val_epochs": [float(r["epoch"]) for r in val_records],
        "val_loss": [
            float(r.get("val_loss", r.get("eval_loss", 0.0))) for r in val_records
        ],
        "train_exact_pct": [
            100.0 * float(r.get("train_exact_grid", 0.0)) for r in val_records
        ],
        "adapted_pct": [100.0 * float(r["adapted_exact_grid"]) for r in val_records],
        "empty_pct": [
            100.0 * float(r.get("empty_exact_grid", 0.0)) for r in val_records
        ],
        "wrong_pct": [
            100.0 * float(r.get("wrong_rule_exact_grid", 0.0)) for r in val_records
        ],
        "eval_sec": [float(r.get("eval_sec", 0.0)) for r in val_records],
    }
