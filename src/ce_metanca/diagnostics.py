"""Zero-overhead on-device accumulators, boundary timers, metrics, and live output."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import time

import torch
from torch import Tensor


@dataclass(frozen=True)
class GridMetrics:
    """Exact-grid and edit-decomposition scores on one or more grids."""

    exact_grid: float
    cell_accuracy: float
    changed_accuracy: float | None
    unchanged_accuracy: float | None
    edit_precision: float | None
    edit_recall: float | None


def _safe_ratio(numerator: Tensor, denominator: Tensor) -> float | None:
    denom = int(denominator.item())
    if denom == 0:
        return None
    return float(numerator.item()) / denom


def compute_grid_metrics(
    predicted: Tensor, target: Tensor, input_grid: Tensor
) -> GridMetrics:
    """Compute exact-grid, changed/unchanged accuracy, and edit precision/recall."""
    pred_flat = predicted.long().reshape(-1, predicted.shape[-2] * predicted.shape[-1])
    targ_flat = target.long().reshape_as(pred_flat)
    inp_flat = input_grid.long().reshape_as(pred_flat)

    correct = pred_flat == targ_flat
    exact = float(correct.all(dim=-1).float().mean().item())
    cell_acc = float(correct.float().mean().item())

    need_edit = targ_flat != inp_flat
    keep_same = ~need_edit
    pred_edit = pred_flat != inp_flat

    hits = (pred_edit & need_edit).sum()
    return GridMetrics(
        exact_grid=exact,
        cell_accuracy=cell_acc,
        changed_accuracy=_safe_ratio((correct & need_edit).sum(), need_edit.sum()),
        unchanged_accuracy=_safe_ratio((correct & keep_same).sum(), keep_same.sum()),
        edit_precision=_safe_ratio(hits, pred_edit.sum()),
        edit_recall=_safe_ratio(hits, need_edit.sum()),
    )


@dataclass
class SectionTiming:
    """Wall-clock duration populated at the exit of timed_section."""

    seconds: float = 0.0


@contextmanager
def timed_section(device: torch.device | None = None) -> Iterator[SectionTiming]:
    """Measure wall-clock seconds, syncing CUDA only at coarse phase boundaries."""
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    timing = SectionTiming()
    try:
        yield timing
    finally:
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
        timing.seconds = max(1e-9, time.perf_counter() - start)


def peak_memory_mb(device: torch.device) -> float:
    """Return peak allocated CUDA memory in MiB (0.0 when running on CPU)."""
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


class EpochAccumulator:
    """Accumulate detached per-step tensors on device and sync once per epoch."""

    def __init__(self) -> None:
        self._keys: tuple[str, ...] = ()
        self._sums: Tensor | None = None
        self.steps: int = 0
        self.episodes: int = 0

    def update(self, stats: dict[str, Tensor], *, batch_episodes: int) -> None:
        """Add detached scalar tensors in-place without host-device synchronization."""
        values = torch.stack([stats[k].detach().float() for k in stats])
        if self._sums is None:
            self._keys = tuple(stats.keys())
            self._sums = values.clone()
        else:
            self._sums.add_(values)
        self.steps += 1
        self.episodes += batch_episodes

    def mean_dict(self) -> dict[str, float]:
        """Transfer averaged epoch scalars to host in one single vector copy."""
        if self._sums is None or self.steps == 0:
            return {}
        means = (self._sums / float(self.steps)).cpu().tolist()
        return dict(zip(self._keys, means))


def format_epoch_line(record: dict[str, float | int], *, total_epochs: int) -> str:
    """Format a compact live terminal line from an epoch record dictionary."""
    epoch = int(record["epoch"])
    width = len(str(total_epochs))
    train_sec = float(record.get("train_sec", 0.0))
    elapsed = float(record.get("elapsed_sec", train_sec))
    avg_ep = elapsed / max(1, epoch)
    eta_min = avg_ep * max(0, total_epochs - epoch) / 60.0

    pl_ex = 100.0 * float(record.get("train_pl_exact", 0.0))
    tx_ex = 100.0 * float(record.get("train_traj_exact", 0.0))
    line = (
        f"[ep {epoch:0{width}d}/{total_epochs}] "
        f"loss={record['train_loss']:.4f} "
        f"(pl={record.get('train_clean_pl', 0.0):.3f}, "
        f"tx={record.get('train_traj_pl', 0.0):.3f}, "
        f"pl_ex={pl_ex:.1f}%, tx_ex={tx_ex:.1f}%) | "
        f"eta {record.get('train_eta_first', 0.0):.2f}->"
        f"{record.get('train_eta_final', 0.0):.2f} | "
        f"|S|={record.get('train_rule_rms', 0.0):.3f} | "
        f"grad={record.get('train_grad_norm', 0.0):.2f} | "
        f"{record.get('episodes_per_sec', 0.0):.1f} ep/s "
        f"({train_sec:.2f}s, ETA {eta_min:.1f}m)"
    )
    if "adapted_exact_grid" in record:
        tr_ex = 100.0 * float(record.get("train_exact_grid", 0.0))
        adapt = 100.0 * float(record["adapted_exact_grid"])
        ema = 100.0 * float(record.get("val_exact_ema", record["adapted_exact_grid"]))
        empty = 100.0 * float(record.get("empty_exact_grid", 0.0))
        wrong = 100.0 * float(record.get("wrong_rule_exact_grid", 0.0))
        vloss = float(record.get("val_loss", record.get("eval_loss", 0.0)))
        eval_sec = float(record.get("eval_sec", 0.0))
        moves = float(record.get("solver_mean_attempts", 0.0))
        line += (
            f"\n  -> eval: val_loss={vloss:.4f} | exact: train={tr_ex:.1f}% "
            f"val={adapt:.1f}% (ema={ema:.1f}%, empty={empty:.1f}%, "
            f"wrong={wrong:.1f}%) | gibbs={moves:.1f}mv [{eval_sec:.2f}s]"
        )
    return line
