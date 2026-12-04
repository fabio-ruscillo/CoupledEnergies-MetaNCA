"""Pure matplotlib rendering of precomputed diagnostic series (no preprocessing)."""

from pathlib import Path


def render_training_figure(
    series: dict[str, list[float]], output_path: str | Path
) -> None:
    """Render train/val losses, train vs val exact-grid, and wall-clock timings."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.5, 9.0), sharex=True)

    ax1.plot(series["epochs"], series["train_loss"], label="Train Funnel PL")
    ax1.plot(
        series["epochs"], series["clean_pl"], linestyle="--", label="Train Clean PL"
    )
    if series["val_epochs"] and any(series.get("val_loss", [])):
        ax1.plot(
            series["val_epochs"],
            series["val_loss"],
            marker="o",
            linewidth=1.8,
            label="Validation Funnel PL",
        )
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    if series["val_epochs"]:
        if any(series.get("train_exact_pct", [])):
            ax2.plot(
                series["val_epochs"],
                series["train_exact_pct"],
                marker="^",
                linestyle="-.",
                label="Train Exact (Solver)",
            )
        ax2.plot(
            series["val_epochs"],
            series["adapted_pct"],
            marker="o",
            label="Val Adapted S_rule",
        )
        ax2.plot(
            series["val_epochs"],
            series["empty_pct"],
            marker="x",
            linestyle="--",
            label="Val Empty M=0",
        )
        ax2.plot(
            series["val_epochs"],
            series["wrong_pct"],
            marker="s",
            linestyle=":",
            label="Val Wrong Rule",
        )
    ax2.set_ylabel("Exact Grid (%)")
    ax2.legend(loc="upper left")

    ax3.plot(series["epochs"], series["train_sec"], label="Train Epoch (s)")
    if series["val_epochs"]:
        ax3.plot(
            series["val_epochs"],
            series["eval_sec"],
            marker="o",
            linestyle="--",
            label="Eval (Train+Val) (s)",
        )
    ax3.set_ylabel("Time (s)")
    ax3.set_xlabel("Epoch")
    ax3.legend(loc="upper right")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
