"""CLI tests for quiet execution, checkpoint restoration, and batch analysis."""

import json

import numpy as np

from ce_metanca.cli import build_parser, main
from ce_metanca.config import (
    ModelConfig,
    ProjectConfig,
    SolverConfig,
    TrainConfig,
    save_config,
)


def test_cli_solve_demo_executes_quietly():
    """Verify `ce-metanca solve-demo --quiet` runs without external dataset files."""
    parser = build_parser()
    args = parser.parse_args(["solve-demo", "--quiet"])
    assert args.command == "solve-demo"
    main(["solve-demo", "--quiet"])


def test_cli_train_eval_and_analyze_workflow(tmp_path):
    """Verify CLI train -> eval -> analyze pipeline preserves config and writes JSON."""
    data_dir = tmp_path / "data3"
    data_dir.mkdir()
    splits = {"train": ["r1"], "validation": ["r2", "r3"], "test": ["r4"]}
    (data_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    for rid in ("r1", "r2", "r3", "r4"):
        rdir = data_dir / "rules" / rid
        rdir.mkdir(parents=True)
        # 3 pairs per rule: valid for 2+1=3, 0 episodes if default 1+4=5 were used.
        inp = np.zeros((3, 2, 2), dtype=np.int64)
        out = np.ones((3, 2, 2), dtype=np.int64)
        np.savez(rdir / "examples.npz", inputs=inp, outputs=out)

    cfg = ProjectConfig(
        model=ModelConfig(
            num_colors=3,
            rule_grid_size=2,
            rule_channels=4,
            meta_hidden_channels=2,
            meta_steps=1,
            meta_mlp_hidden=8,
            active_channels=4,
            active_steps=1,
            active_mlp_hidden=8,
            energy_rank=2,
            local_edge_hidden=8,
            adaptation_rounds=1,
            jitter_max_rounds=1,
        ),
        solver=SolverConfig(
            relax_steps=1, gibbs_chains=1, gibbs_moves=2, gibbs_block=2
        ),
        train=TrainConfig(
            support_shots=2,
            queries_per_episode=1,
            batch_size=1,
            epochs=1,
            warmup_steps=0,
        ),
    )
    cfg_path = tmp_path / "cfg.json"
    save_config(cfg, cfg_path)
    out_dir = tmp_path / "out"
    main(
        [
            "train",
            "--dataset",
            str(data_dir),
            "--output",
            str(out_dir),
            "--config",
            str(cfg_path),
            "--device",
            "cpu",
            "--quiet",
        ]
    )

    eval_json = tmp_path / "eval.json"
    main(
        [
            "eval",
            "--checkpoint",
            str(out_dir / "best.pt"),
            "--dataset",
            str(data_dir),
            "--split",
            "validation",
            "--device",
            "cpu",
            "--save-json",
            str(eval_json),
            "--quiet",
        ]
    )
    metrics = json.loads(eval_json.read_text(encoding="utf-8"))
    assert metrics["episodes_evaluated"] == 2.0

    batch_json = tmp_path / "batch_report.json"
    main(
        [
            "analyze",
            "--runs",
            str(out_dir),
            "--save-json",
            str(batch_json),
            "--quiet",
        ]
    )
    report = json.loads(batch_json.read_text(encoding="utf-8"))
    assert report["num_runs"] == 1
