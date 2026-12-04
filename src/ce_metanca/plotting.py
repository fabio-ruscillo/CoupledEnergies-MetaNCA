"""Pure matplotlib rendering of precomputed diagnostic series (no preprocessing)."""

from pathlib import Path


def render_training_figure(
    series: dict[str, list[float]], output_path: str | Path
) -> None:
    """Render loss, error-gate contraction, causal accuracy, and wall-clock timings."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.5, 8.5), sharex=True)

    ax1.plot(series["epochs"], series["train_loss"], label="Total Funnel PL")
    ax1.plot(series["epochs"], series["clean_pl"], linestyle="--", label="Clean PL")
    ax1.plot(series["epochs"], series["bridge_pl"], linestyle=":", label="Bridge PL")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    if series["val_epochs"]:
        ax2.plot(
            series["val_epochs"],
            series["adapted_pct"],
            marker="o",
            label="Adapted S_rule",
        )
        ax2.plot(
            series["val_epochs"],
            series["empty_pct"],
            marker="x",
            linestyle="--",
            label="Empty M=0",
        )
        ax2.plot(
            series["val_epochs"],
            series["wrong_pct"],
            marker="s",
            linestyle=":",
            label="Wrong Rule",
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
            label="Validation (s)",
        )
    ax3.set_ylabel("Time (s)")
    ax3.set_xlabel("Epoch")
    ax3.legend(loc="upper right")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
