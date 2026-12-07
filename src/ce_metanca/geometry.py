"""Spatial coordinate features and episode-consistent grid augmentations."""

from dataclasses import dataclass

import torch
from torch import Tensor


def _normalized_axis(
    length: int, *, device: torch.device | None, dtype: torch.dtype
) -> Tensor:
    # A singleton axis maps to 0.0 so its normalized position stays centered.
    if length == 1:
        return torch.zeros(1, device=device, dtype=dtype)
    return torch.linspace(-1.0, 1.0, length, device=device, dtype=dtype)


def coordinate_features(
    height: int,
    width: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build [3, H, W] normalized (y, x) coordinates and binary border mask."""
    y_axis = _normalized_axis(height, device=device, dtype=dtype)
    x_axis = _normalized_axis(width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y_axis, x_axis, indexing="ij")

    border = torch.zeros(height, width, device=device, dtype=dtype)
    border[0, :] = 1.0
    border[-1, :] = 1.0
    border[:, 0] = 1.0
    border[:, -1] = 1.0
    return torch.stack((yy, xx, border), dim=0)


def rule_coordinates(
    grid_size: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build [G*G, 2] normalized coordinates for the abstract rule lattice."""
    axis = _normalized_axis(grid_size, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((yy.reshape(-1), xx.reshape(-1)), dim=-1)


@dataclass(frozen=True)
class GridTransform:
    """Joint C4/D4 spatial symmetry and bijective color permutation."""

    quarter_turns: int
    palette: tuple[int, ...]
    flip_horizontal: bool = False

    def apply(self, grids: Tensor) -> Tensor:
        """Apply the same spatial and palette transform across an episode."""
        out = torch.flip(grids, dims=(-1,)) if self.flip_horizontal else grids
        if self.quarter_turns:
            out = torch.rot90(out, self.quarter_turns, dims=(-2, -1))
        lookup = torch.tensor(self.palette, device=grids.device, dtype=torch.long)
        return lookup[out.long()]

    def apply_pair(self, inputs: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
        """Transform both grids in one lookup allocation to cut CPU data overhead."""
        if self.flip_horizontal:
            inputs = torch.flip(inputs, dims=(-1,))
            targets = torch.flip(targets, dims=(-1,))
        if self.quarter_turns:
            inputs = torch.rot90(inputs, self.quarter_turns, dims=(-2, -1))
            targets = torch.rot90(targets, self.quarter_turns, dims=(-2, -1))
        lookup = torch.tensor(self.palette, device=inputs.device, dtype=torch.long)
        return lookup[inputs.long()], lookup[targets.long()]


def sample_episode_transform(
    num_colors: int,
    *,
    generator: torch.Generator,
    permute_all_colors: bool = False,
    dihedral: bool = False,
) -> GridTransform:
    """Sample one C4/D4 spatial transform and palette bijection for an episode."""
    flip = bool(torch.randint(2, (), generator=generator).item()) if dihedral else False
    turns = int(torch.randint(4, (), generator=generator).item())
    if permute_all_colors:
        full_perm = torch.randperm(num_colors, generator=generator)
        return GridTransform(turns, tuple(full_perm.tolist()), flip_horizontal=flip)
    # Background color 0 remains invariant when non-zero foreground symmetry is chosen.
    foreground = torch.randperm(num_colors - 1, generator=generator) + 1
    return GridTransform(turns, (0, *foreground.tolist()), flip_horizontal=flip)
