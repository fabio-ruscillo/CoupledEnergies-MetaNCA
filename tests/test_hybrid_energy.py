"""Unit tests for FP32 Hybrid Classical Energy potentials, fields, and energies."""

import torch

from ce_metanca.energy import (
    EnergyPotentials,
    HybridEnergyHeads,
    compute_energy,
    compute_fields,
)


def _simple_potentials() -> EnergyPotentials:
    """Create a small 2x2 energy with 3 colors using deterministic seeded tensors."""
    gen = torch.Generator().manual_seed(4)
    unary = torch.randn(1, 4, 3, dtype=torch.float64, generator=gen)
    edge_right = torch.randn(1, 2, 1, 3, 3, dtype=torch.float64, generator=gen)
    edge_down = torch.randn(1, 1, 2, 3, 3, dtype=torch.float64, generator=gen)
    p = torch.randn(1, 4, 3, 2, dtype=torch.float64, generator=gen)
    q = torch.randn(1, 4, 3, 2, dtype=torch.float64, generator=gen)
    return EnergyPotentials(
        unary=unary,
        edge_right=edge_right,
        edge_down=edge_down,
        p=p,
        q=q,
        height=2,
        width=2,
    )


def test_fields_match_exact_single_pixel_energy_differences():
    """Verify D_k(c | Z) - D_k(v | Z) equals E(Z_{k<-c}) - E(Z_{k<-v}) everywhere."""
    pot = _simple_potentials()
    grid = torch.tensor([[0, 1, 2, 1]], dtype=torch.long)
    base_energy = compute_energy(pot, grid)[0]
    fields = compute_fields(pot, grid)[0]

    for site in range(4):
        old_color = int(grid[0, site].item())
        for color in range(3):
            edited = grid.clone()
            edited[0, site] = color
            expected_diff = compute_energy(pot, edited)[0] - base_energy
            actual_diff = fields[site, color] - fields[site, old_color]
            torch.testing.assert_close(actual_diff, expected_diff)


def test_soft_belief_fields_match_one_hot_discrete_fields():
    """Verify continuous beliefs reproduce discrete grid fields on one-hot inputs."""
    pot = _simple_potentials()
    grid = torch.tensor([[2, 0, 1, 2]], dtype=torch.long)
    one_hot = torch.nn.functional.one_hot(grid, num_classes=3).double()
    torch.testing.assert_close(compute_fields(pot, grid), compute_fields(pot, one_hot))
    torch.testing.assert_close(compute_energy(pot, grid), compute_energy(pot, one_hot))


def test_copy_well_favors_input_color_at_initialization():
    """Verify positive copy_bias_init lowers initial energy of copying input pixels."""
    heads = HybridEnergyHeads(
        active_channels=4,
        num_colors=3,
        energy_rank=2,
        local_hidden=8,
        copy_bias_init=2.0,
    )
    zero_features = torch.zeros(1, 4, 4)
    inp = torch.tensor([[[0, 1], [2, 0]]], dtype=torch.long)
    pot = heads(zero_features, inp)
    assert pot.unary.dtype == torch.float32
    diff = pot.unary[0, 1, 0] - pot.unary[0, 1, 1]
    assert diff.item() > 1.0


def test_potts_edge_head_produces_color_equivariant_diagonal():
    """Verify Potts scalar applies equal negative cost along the full color diagonal."""
    heads = HybridEnergyHeads(
        active_channels=4, num_colors=3, energy_rank=2, edge_rank=2, local_hidden=8
    )
    # Zero out MLP weights and set only the Potts output bias (slot 0) to 2.0.
    with torch.no_grad():
        for p in heads.right_edge_mlp.parameters():
            p.zero_()
        heads.right_edge_mlp[-1].bias[0] = 2.0

    pot = heads(torch.zeros(1, 2, 4), torch.tensor([[[0, 1]]], dtype=torch.long))
    expected = -2.0 * torch.eye(3)
    torch.testing.assert_close(pot.edge_right[0, 0, 0], expected)


def test_diagonal_8_neighbor_fields_match_exact_energy_differences_and_soft_beliefs():
    """Verify 8-neighbor diagonal couplings preserve exact discrete and soft fields."""
    gen = torch.Generator().manual_seed(19)
    pot = EnergyPotentials(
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
    grid = torch.tensor([[0, 3, 1, 2, 0, 1]], dtype=torch.long)
    base_e = compute_energy(pot, grid)[0]
    fields = compute_fields(pot, grid)[0]
    one_hot = torch.nn.functional.one_hot(grid, num_classes=4).double()
    torch.testing.assert_close(compute_fields(pot, grid), compute_fields(pot, one_hot))
    torch.testing.assert_close(compute_energy(pot, grid), compute_energy(pot, one_hot))

    for site in range(6):
        old_c = int(grid[0, site].item())
        for col in range(4):
            edited = grid.clone()
            edited[0, site] = col
            torch.testing.assert_close(
                fields[site, col] - fields[site, old_c],
                compute_energy(pot, edited)[0] - base_e,
            )
