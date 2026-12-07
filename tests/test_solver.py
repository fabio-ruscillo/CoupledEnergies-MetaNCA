"""Unit tests for Hopfield-NCA relaxation, greedy sweep, and Focused Gibbs."""

import torch

from ce_metanca.config import SolverConfig
from ce_metanca.energy import (
    EnergyPotentials,
    compute_energy,
    compute_fields,
    free_energy,
)
from ce_metanca.solver import (
    focused_gibbs,
    greedy_sweep,
    hopfield_relaxation,
    solve_batch,
    solve_query,
)


def _coupled_example() -> tuple[EnergyPotentials, torch.Tensor]:
    """Small 2x3 grid with unary, 4-neighbor, and global factor couplings."""
    gen = torch.Generator().manual_seed(12)
    pot = EnergyPotentials(
        unary=torch.randn(1, 6, 4, dtype=torch.float64, generator=gen),
        edge_right=torch.randn(1, 2, 2, 4, 4, dtype=torch.float64, generator=gen),
        edge_down=torch.randn(1, 1, 3, 4, 4, dtype=torch.float64, generator=gen),
        p=torch.randn(1, 6, 4, 2, dtype=torch.float64, generator=gen),
        q=torch.randn(1, 6, 4, 2, dtype=torch.float64, generator=gen),
        height=2,
        width=3,
    )
    grid = torch.randint(4, (2, 3), generator=gen)
    return pot, grid


def test_greedy_sweep_solves_simple_unary_minimum():
    """Verify greedy descent moves every pixel to the single lowest-cost color."""
    initial = torch.zeros(2, 3, dtype=torch.long)
    unary = torch.ones(1, 6, 4)
    unary[:, :, 2] = 0.0
    pot = EnergyPotentials(
        unary=unary,
        edge_right=torch.zeros(1, 2, 2, 4, 4),
        edge_down=torch.zeros(1, 1, 3, 4, 4),
        p=torch.zeros(1, 6, 4, 2),
        q=torch.zeros(1, 6, 4, 2),
        height=2,
        width=3,
    )
    res = greedy_sweep(pot, initial, sweeps=3)
    assert torch.equal(res.grid, torch.full((2, 3), 2))
    assert res.energy.item() == 0.0
    assert bool(res.stopped.item())
    # Sweep 1 sets all 6 sites to 2; sweep 2 confirms fixed point -> 12 visits.
    assert res.attempts.item() == 12


def test_cached_focused_gibbs_matches_exact_block_1_recomputation():
    """Verify O(1) 4-neighbor + GEMM field cache matches block=1 full rebuilds."""
    pot, grid = _coupled_example()
    fast = focused_gibbs(pot, grid, seeds=(3, 7), moves=20, temperature=1.0, block=5)
    ref = focused_gibbs(pot, grid, seeds=(3, 7), moves=20, temperature=1.0, block=1)
    assert torch.equal(fast.grid, ref.grid)
    expected_e = compute_energy(pot, fast.grid.reshape(1, -1))[0]
    torch.testing.assert_close(fast.energy, expected_e)


def test_focused_gibbs_early_stops_when_margin_already_exceeded():
    """Verify chains stop immediately at step 0 when all margins pass threshold."""
    initial = torch.zeros(2, 2, dtype=torch.long)
    unary = torch.ones(1, 4, 3)
    unary[:, :, 0] = 0.0
    pot = EnergyPotentials(
        unary=unary,
        edge_right=torch.zeros(1, 2, 1, 3, 3),
        edge_down=torch.zeros(1, 1, 2, 3, 3),
        p=torch.zeros(1, 4, 3, 2),
        q=torch.zeros(1, 4, 3, 2),
        height=2,
        width=2,
    )
    res = focused_gibbs(
        pot,
        initial,
        seeds=(1, 2),
        moves=16,
        temperature=0.1,
        margin=0.5,
        block=4,
        min_attempts=0,
        relative_scale=False,
    )
    assert res.stopped.all()
    assert res.attempts.tolist() == [0, 0]


def test_hopfield_relaxation_decreases_free_energy():
    """Verify continuous Hopfield-NCA updates reduce mean-field free energy."""
    pot, grid = _coupled_example()
    beta = 1.0
    eta = 0.2
    v = torch.zeros(1, 6, 4, dtype=torch.float64)
    f0 = free_energy(pot, torch.softmax(beta * v, dim=-1), beta)

    for _ in range(5):
        beliefs = torch.softmax(beta * v, dim=-1)
        d = compute_fields(pot, beliefs)
        v = (1.0 - eta) * v - eta * d
    f1 = free_energy(pot, torch.softmax(beta * v, dim=-1), beta)
    assert f1.item() <= f0.item() + 1e-12

    relaxed = hopfield_relaxation(pot, grid, steps=5, beta=2.0, eta=0.5)
    assert relaxed.shape == grid.shape


def test_solve_query_never_returns_higher_energy_than_input():
    """Verify full two-phase solver does not worsen energy relative to initial input."""
    pot, grid = _coupled_example()
    cfg = SolverConfig(relax_steps=4, gibbs_chains=2, gibbs_moves=16, gibbs_block=4)
    res = solve_query(pot, grid, cfg, seed=10)
    e_start = compute_energy(pot, grid.reshape(1, -1))[0]
    assert res.energy.item() <= e_start.item() + 1e-12


def test_solve_batch_lowers_energy_for_multiple_queries_simultaneously():
    """Verify batched solver never worsens energy across a batch of distinct queries."""
    gen = torch.Generator().manual_seed(21)
    pot = EnergyPotentials(
        unary=torch.randn(3, 6, 4, dtype=torch.float64, generator=gen),
        edge_right=torch.randn(3, 2, 2, 4, 4, dtype=torch.float64, generator=gen),
        edge_down=torch.randn(3, 1, 3, 4, 4, dtype=torch.float64, generator=gen),
        p=torch.randn(3, 6, 4, 2, dtype=torch.float64, generator=gen),
        q=torch.randn(3, 6, 4, 2, dtype=torch.float64, generator=gen),
        height=2,
        width=3,
    )
    grids = torch.randint(4, (3, 2, 3), generator=gen)
    cfg = SolverConfig(relax_steps=4, gibbs_chains=2, gibbs_moves=16, gibbs_block=4)
    res = solve_batch(pot, grids, cfg, seed=5)
    e_start = compute_energy(pot, grids.reshape(3, -1))
    assert res.grid.shape == (3, 2, 3)
    assert (res.energy <= e_start + 1e-12).all()


def test_cached_gibbs_and_solve_batch_with_8_neighbor_diagonal_edges():
    """Verify O(1) incremental diagonal field updates match block=1 recomputation."""
    gen = torch.Generator().manual_seed(33)
    pot1 = EnergyPotentials(
        unary=torch.randn(1, 6, 4, dtype=torch.float64, generator=gen),
        edge_right=torch.randn(1, 2, 2, 4, 4, dtype=torch.float64, generator=gen),
        edge_down=torch.randn(1, 1, 3, 4, 4, dtype=torch.float64, generator=gen),
        p=torch.randn(1, 6, 4, 2, dtype=torch.float64, generator=gen),
        q=torch.randn(1, 6, 4, 2, dtype=torch.float64, generator=gen),
        height=2,
        width=3,
        edge_dr=torch.randn(1, 1, 2, 4, 4, dtype=torch.float64, generator=gen),
        edge_dl=torch.randn(1, 1, 2, 4, 4, dtype=torch.float64, generator=gen),
    )
    grid1 = torch.randint(4, (2, 3), generator=gen)
    fast = focused_gibbs(pot1, grid1, seeds=(4, 9), moves=20, temperature=0.8, block=5)
    ref = focused_gibbs(pot1, grid1, seeds=(4, 9), moves=20, temperature=0.8, block=1)
    assert torch.equal(fast.grid, ref.grid)
    torch.testing.assert_close(
        fast.energy, compute_energy(pot1, fast.grid.reshape(1, -1))[0]
    )

    pot_b = EnergyPotentials(
        unary=torch.randn(2, 6, 4, dtype=torch.float64, generator=gen),
        edge_right=torch.randn(2, 2, 2, 4, 4, dtype=torch.float64, generator=gen),
        edge_down=torch.randn(2, 1, 3, 4, 4, dtype=torch.float64, generator=gen),
        p=torch.randn(2, 6, 4, 2, dtype=torch.float64, generator=gen),
        q=torch.randn(2, 6, 4, 2, dtype=torch.float64, generator=gen),
        height=2,
        width=3,
        edge_dr=torch.randn(2, 1, 2, 4, 4, dtype=torch.float64, generator=gen),
        edge_dl=torch.randn(2, 1, 2, 4, 4, dtype=torch.float64, generator=gen),
    )
    grids = torch.randint(4, (2, 2, 3), generator=gen)
    cfg = SolverConfig(
        relax_steps=4, gibbs_chains=2, gibbs_moves=16, gibbs_block=4, greedy_sweeps=2
    )
    res_b = solve_batch(pot_b, grids, cfg, seed=11)
    e0 = compute_energy(pot_b, grids.reshape(2, -1))
    assert (res_b.energy <= e0 + 1e-12).all()
    torch.testing.assert_close(
        res_b.energy, compute_energy(pot_b, res_b.grid.flatten(1))
    )
