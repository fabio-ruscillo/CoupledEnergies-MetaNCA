"""Unit tests for zero-sync diagnostics, live formatting, and batch analysis."""

import csv
import json

import torch

from ce_metanca.analysis import analyze_batch, export_batch_csv, prepare_plot_data
from ce_metanca.diagnostics import EpochAccumulator, format_epoch_line, timed_section


def test_epoch_accumulator_computes_exact_means_across_batches():
    """Verify on-device accumulation averages step scalars accurately."""
    acc = EpochAccumulator()
    acc.update({"loss": torch.tensor(2.0), "eta": torch.tensor(0.6)}, batch_episodes=4)
    acc.update({"loss": torch.tensor(1.0), "eta": torch.tensor(0.2)}, batch_episodes=4)
    means = acc.mean_dict()
    assert acc.steps == 2
    assert acc.episodes == 8
    assert abs(means["loss"] - 1.5) < 1e-6
    assert abs(means["eta"] - 0.4) < 1e-6


def test_timed_section_records_positive_elapsed_seconds():
    """Verify timed_section context manager measures positive wall-clock time."""
    with timed_section() as timer:
        _ = torch.ones(4, 4) + 1.0
    assert timer.seconds > 0.0


def test_format_epoch_line_includes_live_metrics_and_validation_row():
    """Verify live terminal formatter renders train throughput and causal scores."""
    record = {
        "epoch": 5,
        "train_loss": 1.25,
        "train_clean_pl": 1.1,
        "train_bridge_pl": 1.5,
        "train_eta_first": 0.60,
        "train_eta_final": 0.35,
        "train_rule_rms": 0.04,
        "train_grad_norm": 0.8,
        "episodes_per_sec": 120.0,
        "train_sec": 0.5,
        "elapsed_sec": 2.5,
        "train_exact_grid": 0.65,
        "val_loss": 1.35,
        "adapted_exact_grid": 0.40,
        "empty_exact_grid": 0.10,
        "wrong_rule_exact_grid": 0.05,
        "solver_mean_attempts": 32.0,
        "eval_sec": 0.8,
    }
    text = format_epoch_line(record, total_epochs=10)
    assert "[ep 05/10]" in text
    assert "120.0 ep/s" in text
    assert "val_loss=1.3500" in text
    assert "train=65.0% val=40.0%" in text


def test_analyze_batch_and_csv_export_aggregate_multiple_runs(tmp_path):
    """Verify batch analysis computes cross-seed mean/std and writes CSV cleanly."""
    run_dirs = []
    for idx, acc in enumerate((0.20, 0.40), start=1):
        rdir = tmp_path / f"seed_{idx}"
        rdir.mkdir()
        (rdir / "config.json").write_text(
            json.dumps({"train": {"seed": idx}}), encoding="utf-8"
        )
        rec = {
            "epoch": 1,
            "train_loss": 1.0 + idx,
            "train_sec": 2.0,
            "episodes_per_sec": 50.0,
            "adapted_exact_grid": acc,
            "empty_exact_grid": 0.05,
            "causal_gain_vs_empty": acc - 0.05,
        }
        (rdir / "history.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
        run_dirs.append(rdir)

    report = analyze_batch(run_dirs)
    assert report["num_runs"] == 2
    agg = report["aggregate"]["best_adapted_exact_grid"]
    assert abs(agg["mean"] - 0.30) < 1e-9
    assert abs(agg["std"] - 0.10) < 1e-9

    csv_path = tmp_path / "summary.csv"
    export_batch_csv(report, csv_path)
    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["seed"] == "1"


def test_prepare_plot_data_scales_percentages_for_plotting():
    """Verify numerical preprocessing converts exact-grid fractions into [0, 100]%."""
    records = [
        {"epoch": 1, "train_loss": 2.0, "train_sec": 0.4},
        {
            "epoch": 2,
            "train_loss": 1.5,
            "train_sec": 0.4,
            "adapted_exact_grid": 0.25,
            "empty_exact_grid": 0.05,
            "wrong_rule_exact_grid": 0.0,
            "eval_sec": 0.7,
        },
    ]
    series = prepare_plot_data(records)
    assert series["epochs"] == [1.0, 2.0]
    assert series["val_epochs"] == [2.0]
    assert series["adapted_pct"] == [25.0]
    assert series["empty_pct"] == [5.0]
