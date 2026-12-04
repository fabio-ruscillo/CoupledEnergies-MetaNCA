"""Unified CLI for training, frozen evaluation, batch analysis, and plotting."""

import argparse
import json
from pathlib import Path

import torch

from .analysis import analyze_batch, export_batch_csv, load_history, prepare_plot_data
from .config import ModelConfig, ProjectConfig, SolverConfig, TrainConfig, load_config
from .data import load_rule_dataset
from .energy import EnergyPotentials
from .model import CEMetaNCA
from .plotting import render_training_figure
from .solver import solve_query
from .trainer import evaluate_split, train_model


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _run_train(args: argparse.Namespace) -> None:
    config = load_config(args.config) if args.config else ProjectConfig()
    dataset = load_rule_dataset(args.dataset, num_colors=config.model.num_colors)
    ckpt = train_model(
        dataset,
        config,
        args.output,
        device=_resolve_device(args.device),
        max_eval_episodes=args.max_eval_episodes,
        resume_from=args.resume,
        verbose=not args.quiet,
    )
    if not args.quiet:
        print(f"Training complete. Checkpoint saved at: {ckpt}")


def _run_eval(args: argparse.Namespace) -> None:
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    raw_cfg = payload["config"]
    config = ProjectConfig(
        model=ModelConfig(**raw_cfg["model"]),
        solver=SolverConfig(**raw_cfg["solver"]),
        train=TrainConfig(**raw_cfg.get("train", {})),
    )
    device = _resolve_device(args.device)
    model = CEMetaNCA(config.model).to(device)
    model.load_state_dict(payload["model_state"])

    dataset = load_rule_dataset(args.dataset, num_colors=config.model.num_colors)
    metrics = evaluate_split(
        model,
        dataset,
        args.split,
        config,
        device=device,
        seed=args.seed,
        max_episodes=args.max_eval_episodes,
        episodes_per_rule=args.episodes_per_rule,
        include_causal_controls=True,
    )
    if args.save_json:
        target = Path(args.save_json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(json.dumps(metrics, indent=2))


def _run_analyze(args: argparse.Namespace) -> None:
    report = analyze_batch(args.runs)
    if args.save_json:
        target = Path(args.save_json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.save_csv:
        export_batch_csv(report, args.save_csv)
    if not args.quiet:
        print(json.dumps(report, indent=2))


def _run_plot(args: argparse.Namespace) -> None:
    records = load_history(args.history)
    series = prepare_plot_data(records)
    render_training_figure(series, args.output)
    if not args.quiet:
        print(f"Figure saved at: {args.output}")


def _run_solve_demo(args: argparse.Namespace) -> None:
    # Self-contained synthetic energy check: color 4 has cost 0, all others cost 1.
    initial = torch.zeros(3, 3, dtype=torch.long)
    unary = torch.ones(1, 9, 10)
    unary[:, :, 4] = 0.0
    pot = EnergyPotentials(
        unary=unary,
        edge_right=torch.zeros(1, 3, 2, 10, 10),
        edge_down=torch.zeros(1, 2, 3, 10, 10),
        p=torch.zeros(1, 9, 10, 2),
        q=torch.zeros(1, 9, 10, 2),
        height=3,
        width=3,
    )
    result = solve_query(pot, initial, SolverConfig(), seed=1)
    if not args.quiet:
        print("Solved grid:\n", result.grid)
        print(f"Final energy: {result.energy.item():.4f}")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser exposed as `ce-metanca`."""
    parser = argparse.ArgumentParser(
        prog="ce-metanca",
        description="Coupled Energy MetaLearnNCA for episodic ARC grid reasoning.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Run episodic meta-training.")
    p_train.add_argument(
        "--dataset", required=True, help="Path to rule dataset directory."
    )
    p_train.add_argument(
        "--output", required=True, help="Directory for checkpoints and logs."
    )
    p_train.add_argument("--config", default=None, help="Optional JSON config path.")
    p_train.add_argument(
        "--device", default="auto", help="Torch device (auto, cpu, cuda)."
    )
    p_train.add_argument("--max-eval-episodes", type=int, default=None)
    p_train.add_argument(
        "--resume", default=None, help="Optional path to last.pt to resume training."
    )
    p_train.add_argument("--quiet", action="store_true", help="Suppress stdout logs.")
    p_train.set_defaults(func=_run_train)

    p_eval = sub.add_parser(
        "eval", help="Evaluate a frozen checkpoint with causal controls."
    )
    p_eval.add_argument(
        "--checkpoint", required=True, help="Path to saved .pt checkpoint."
    )
    p_eval.add_argument(
        "--dataset", required=True, help="Path to rule dataset directory."
    )
    p_eval.add_argument("--split", default="validation", choices=("validation", "test"))
    p_eval.add_argument("--seed", type=int, default=1)
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--max-eval-episodes", type=int, default=None)
    p_eval.add_argument("--episodes-per-rule", type=int, default=None)
    p_eval.add_argument("--save-json", default=None)
    p_eval.add_argument("--quiet", action="store_true")
    p_eval.set_defaults(func=_run_eval)

    p_analyze = sub.add_parser(
        "analyze", help="Summarize one or multiple simulation run directories."
    )
    p_analyze.add_argument(
        "--runs", nargs="+", required=True, help="One or more run directories."
    )
    p_analyze.add_argument("--save-json", default=None, help="Optional JSON output.")
    p_analyze.add_argument("--save-csv", default=None, help="Optional CSV table path.")
    p_analyze.add_argument("--quiet", action="store_true")
    p_analyze.set_defaults(func=_run_analyze)

    p_plot = sub.add_parser(
        "plot", help="Render diagnostic curves from a saved history.jsonl."
    )
    p_plot.add_argument("--history", required=True, help="Path to history.jsonl.")
    p_plot.add_argument("--output", required=True, help="Output image path (.png).")
    p_plot.add_argument("--quiet", action="store_true")
    p_plot.set_defaults(func=_run_plot)

    p_demo = sub.add_parser(
        "solve-demo", help="Run a minimal dataset-free solver check."
    )
    p_demo.add_argument("--quiet", action="store_true")
    p_demo.set_defaults(func=_run_solve_demo)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
