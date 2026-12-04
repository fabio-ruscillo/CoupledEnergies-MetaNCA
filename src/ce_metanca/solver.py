"""Energy-minimizing inference: Hopfield-NCA relaxation + Focused Gibbs + Greedy."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from .config import SolverConfig
from .energy import EnergyPotentials, compute_energy, compute_fields


@dataclass
class SearchResult:
    """Lowest-energy grid alongside per-chain attempt counts and stop flags."""

    grid: Tensor
    energy: Tensor
    attempts: Tensor
    stopped: Tensor


def _site_scale(potentials: EnergyPotentials, initial: Tensor) -> Tensor:
    """Compute per-query RMS field scale at initial grid (1.0 if flat)."""
    d0 = compute_fields(potentials, initial.reshape(1, -1))
    centered = d0 - d0.mean(dim=-1, keepdim=True)
    rms = centered.square().mean().sqrt()
    return torch.where(rms > 0.0, rms, d0.new_ones(()))


def _margins(costs: Tensor, grids: Tensor) -> Tensor:
    """Compute local stability margin min_{a != Z_i} D_i(a) - D_i(Z_i)."""
    current = costs.gather(-1, grids[..., None]).squeeze(-1)
    colors = torch.arange(costs.shape[-1], device=grids.device)
    alternatives = costs.masked_fill(colors == grids[..., None], torch.inf)
    return alternatives.amin(dim=-1) - current


def _broadcast_potentials(
    potentials: EnergyPotentials, chains: int
) -> EnergyPotentials:
    return EnergyPotentials(
        unary=potentials.unary.expand(chains, -1, -1),
        edge_right=potentials.edge_right.expand(chains, -1, -1, -1, -1),
        edge_down=potentials.edge_down.expand(chains, -1, -1, -1, -1),
        p=potentials.p.expand(chains, -1, -1, -1),
        q=potentials.q.expand(chains, -1, -1, -1),
        height=potentials.height,
        width=potentials.width,
    )


@torch.no_grad()
def hopfield_relaxation(
    potentials: EnergyPotentials,
    initial: Tensor,
    *,
    steps: int = 10,
    beta: float = 2.0,
    eta: float = 0.5,
) -> Tensor:
    """Run synchronous continuous Hopfield-NCA relaxation on a single query."""
    if steps == 0:
        return initial.clone()

    d0 = compute_fields(potentials, initial.reshape(1, -1))
    scale = _site_scale(potentials, initial)
    v = -d0 / scale
    for _ in range(steps):
        beliefs = torch.softmax(beta * v, dim=-1)
        d_cont = compute_fields(potentials, beliefs)
        v = (1.0 - eta) * v - eta * (d_cont / scale)
    return torch.softmax(beta * v, dim=-1).argmax(dim=-1).view_as(initial)


def _apply_single_site_delta(
    potentials: EnergyPotentials,
    costs: Tensor,
    sites: Tensor,
    old_colors: Tensor,
    new_colors: Tensor,
    height: int,
    width: int,
) -> None:
    """Update cached fields in-place for a batch of single-pixel changes."""
    chains = costs.shape[0]
    chain_idx = torch.arange(chains, device=costs.device)

    p0 = potentials.p[0]
    q0 = potentials.q[0]
    dp = p0[sites, new_colors] - p0[sites, old_colors]
    dq = q0[sites, new_colors] - q0[sites, old_colors]

    delta = 0.5 * (
        torch.einsum("ncr,br->bnc", p0, dq) + torch.einsum("ncr,br->bnc", q0, dp)
    )
    delta[chain_idx, sites] = 0.0
    costs.add_(delta)

    # Apply vectorized O(1) full-rank 4-neighbor updates across moved chains.
    moved = new_colors != old_colors
    rows = sites // width
    cols = sites % width
    e_r = potentials.edge_right[0]
    e_d = potentials.edge_down[0]

    if width > 1:
        has_right = moved & (cols + 1 < width)
        b = chain_idx[has_right]
        r, c = rows[has_right], cols[has_right]
        costs[b, r * width + c + 1] += (
            e_r[r, c, new_colors[b], :] - e_r[r, c, old_colors[b], :]
        )

        has_left = moved & (cols > 0)
        b = chain_idx[has_left]
        r, c = rows[has_left], cols[has_left]
        costs[b, r * width + c - 1] += (
            e_r[r, c - 1, :, new_colors[b]] - e_r[r, c - 1, :, old_colors[b]]
        )

    if height > 1:
        has_down = moved & (rows + 1 < height)
        b = chain_idx[has_down]
        r, c = rows[has_down], cols[has_down]
        costs[b, (r + 1) * width + c] += (
            e_d[r, c, new_colors[b], :] - e_d[r, c, old_colors[b], :]
        )

        has_up = moved & (rows > 0)
        b = chain_idx[has_up]
        r, c = rows[has_up], cols[has_up]
        costs[b, (r - 1) * width + c] += (
            e_d[r - 1, c, :, new_colors[b]] - e_d[r - 1, c, :, old_colors[b]]
        )


@torch.no_grad()
def greedy_sweep(
    potentials: EnergyPotentials, initial: Tensor, *, sweeps: int = 1
) -> SearchResult:
    """Deterministic zero-temperature row-major descent until fixed point."""
    if sweeps < 0:
        raise ValueError("sweeps must be nonnegative.")
    grid = initial.flatten().clone()
    height, width = potentials.height, potentials.width
    stopped = grid.new_zeros((), dtype=torch.bool)
    attempts = grid.new_zeros(())
    site_tensor = torch.empty(1, dtype=torch.long, device=grid.device)

    for _ in range(sweeps):
        previous = grid.clone()
        costs = compute_fields(potentials, grid[None])[0]
        for k in range(grid.numel()):
            old = grid[k : k + 1]
            local_costs = costs[k]
            minimum, best_c = local_costs.min(dim=0)
            new_c = torch.where(minimum < local_costs[old[0]], best_c, old[0])[None]
            # Update cached fields incrementally in-place without host scalar syncs.
            site_tensor.fill_(k)
            _apply_single_site_delta(
                potentials, costs[None], site_tensor, old, new_c, height, width
            )
            grid[k] = new_c[0]
        attempts += grid.numel()
        stopped = (grid == previous).all()
        if bool(stopped):
            break

    energy = compute_energy(potentials, grid[None])[0]
    return SearchResult(grid.view_as(initial), energy, attempts[None], stopped[None])


@torch.no_grad()
def focused_gibbs(
    potentials: EnergyPotentials,
    initial_grids: Tensor,
    *,
    seeds: tuple[int, ...],
    moves: int,
    temperature: float,
    margin: float | None = None,
    block: int = 16,
    min_attempts: int = 0,
    relative_scale: bool = True,
) -> SearchResult:
    """Parallel focused Gibbs search prioritizing sites with negative local margin."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply one distinct seed per chain.")
    if moves < 0 or block < 1 or min_attempts < 0:
        raise ValueError("Invalid move budget, block size, or min_attempts.")
    if not isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be positive and finite.")
    if margin is not None and (not isfinite(margin) or margin <= 0.0):
        raise ValueError("margin must be None or positive and finite.")

    chains = len(seeds)
    if initial_grids.dim() == 2:
        start_flat = initial_grids.reshape(1, -1)
        grids = start_flat.expand(chains, -1).clone()
    else:
        start_flat = initial_grids.reshape(chains, -1)
        grids = start_flat.clone()

    pot_b = _broadcast_potentials(potentials, chains)
    generators = [
        torch.Generator(device=grids.device).manual_seed(seed) for seed in seeds
    ]

    scale = (
        _site_scale(potentials, grids[0])
        if relative_scale
        else potentials.unary.new_ones(())
    )
    temp = scale * temperature
    num_colors = potentials.unary.shape[-1]

    best = grids.clone()
    best_energy = compute_energy(pot_b, grids)
    attempts = grids.new_zeros(chains)
    stopped = torch.zeros_like(attempts, dtype=torch.bool)
    chain_idx = torch.arange(chains, device=grids.device)

    for offset in range(0, moves + 1, block):
        costs = compute_fields(pot_b, grids)
        energy = compute_energy(pot_b, grids)
        if margin is not None and offset >= min_attempts:
            stopped |= (_margins(costs, grids) >= scale * margin).all(dim=1)
            if bool(stopped.all()):
                break
        count = min(block, moves - offset)
        if count == 0:
            break

        draws = torch.stack(
            [
                torch.rand(
                    count,
                    2,
                    device=grids.device,
                    dtype=torch.float64,
                    generator=g,
                )
                for g in generators
            ],
            dim=1,
        )
        active = ~stopped
        for uniforms in draws.unbind(dim=0):
            focus = _margins(costs, grids) < 0.0
            eligible = focus | ~focus.any(dim=1, keepdim=True)
            choice = (uniforms[:, 0] * eligible.sum(dim=1)).long()
            site = (eligible.cumsum(dim=1) <= choice[:, None]).sum(dim=1)

            old = grids[chain_idx, site]
            local = costs[chain_idx, site]
            probs = (-(local - local.amin(dim=1, keepdim=True)) / temp).softmax(dim=1)
            color = (probs.cumsum(dim=1) <= uniforms[:, 1:2]).sum(dim=1).clamp_max(
                num_colors - 1
            )
            color = torch.where(active, color, old)

            energy = energy + (local[chain_idx, color] - local[chain_idx, old])
            _apply_single_site_delta(
                potentials,
                costs,
                site,
                old,
                color,
                potentials.height,
                potentials.width,
            )
            grids[chain_idx, site] = color

            better = energy < best_energy
            best = torch.where(better[:, None], grids, best)
            best_energy = torch.where(better, energy, best_energy)

        attempts += active.long() * count
        best_energy = compute_energy(pot_b, best)

    if margin is not None and moves % block and moves >= min_attempts:
        final_costs = compute_fields(pot_b, grids)
        stopped |= (_margins(final_costs, grids) >= scale * margin).all(dim=1)

    finalists = torch.cat((start_flat, best, grids), dim=0)
    pot_fin = _broadcast_potentials(potentials, finalists.shape[0])
    energies = compute_energy(pot_fin, finalists)
    winner = int(energies.argmin().item())
    shape_2d = (potentials.height, potentials.width)
    return SearchResult(
        finalists[winner].view(shape_2d),
        energies[winner],
        attempts,
        stopped,
    )


@torch.no_grad()
def solve_query(
    potentials: EnergyPotentials,
    input_grid: Tensor,
    solver_cfg: SolverConfig,
    *,
    seed: int = 1,
) -> SearchResult:
    """Two-phase energy solver: Hopfield-NCA relaxation -> Focused Gibbs -> Greedy."""
    relaxed = hopfield_relaxation(
        potentials,
        input_grid,
        steps=solver_cfg.relax_steps,
        beta=solver_cfg.relax_beta,
        eta=solver_cfg.relax_eta,
    )
    unary_min = potentials.unary[0].argmin(dim=-1).view_as(input_grid)

    # Seed diverse chains across input copy, continuous relaxation, and unary minimum.
    candidates = (input_grid, relaxed, relaxed, unary_min)
    starts = torch.stack(
        [candidates[i % len(candidates)] for i in range(solver_cfg.gibbs_chains)],
        dim=0,
    )
    chain_seeds = tuple(seed + i for i in range(solver_cfg.gibbs_chains))

    gibbs_res = focused_gibbs(
        potentials,
        starts,
        seeds=chain_seeds,
        moves=solver_cfg.gibbs_moves,
        temperature=solver_cfg.temperature,
        margin=solver_cfg.margin_threshold,
        block=solver_cfg.gibbs_block,
        min_attempts=solver_cfg.min_attempts,
        relative_scale=True,
    )

    pool = torch.stack(
        (input_grid.flatten(), relaxed.flatten(), gibbs_res.grid.flatten())
    )
    pool_energies = compute_energy(_broadcast_potentials(potentials, 3), pool)
    best_idx = int(pool_energies.argmin().item())
    best_grid = pool[best_idx].view_as(input_grid)

    if solver_cfg.greedy_sweeps > 0:
        polished = greedy_sweep(potentials, best_grid, sweeps=solver_cfg.greedy_sweeps)
        best_grid = polished.grid
        final_energy = polished.energy
    else:
        final_energy = pool_energies[best_idx]

    return SearchResult(
        grid=best_grid,
        energy=final_energy,
        attempts=gibbs_res.attempts,
        stopped=gibbs_res.stopped,
    )
