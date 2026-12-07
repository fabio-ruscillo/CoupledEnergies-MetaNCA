"""Unit tests for Fixed Margin Cross-Entropy and Funnel Pseudolikelihood."""

import torch

from ce_metanca.energy import (
    EnergyPotentials,
    fixed_margin_cross_entropy,
    funnel_pseudolikelihood_loss,
)


def test_fixed_margin_ce_avoids_softmax_collapse_at_high_margin():
    """Verify target gradient stays nonzero and zero-sum past margin 16.6 in FP32."""
    # Margin is 20.0, beyond standard float32 softmax precision cliff (~16.6).
    logits = torch.tensor([[20.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    target = torch.tensor([0])
    loss = fixed_margin_cross_entropy(logits, target)
    loss.backward()
    grad = logits.grad[0]
    assert loss.item() > 0.0
    assert grad[0].item() < 0.0
    torch.testing.assert_close(grad.sum(), torch.tensor(0.0), atol=1e-12, rtol=0.0)


def test_funnel_pl_loss_matches_clean_loss_when_bridge_weight_is_zero():
    """Verify bridge_weight=0 reduces funnel_pseudolikelihood_loss to clean PL."""
    unary = torch.zeros(1, 4, 3)
    unary[:, :, 1] = -2.0
    pot = EnergyPotentials(
        unary=unary,
        edge_right=torch.zeros(1, 2, 1, 3, 3),
        edge_down=torch.zeros(1, 1, 2, 3, 3),
        p=torch.zeros(1, 4, 3, 2),
        q=torch.zeros(1, 4, 3, 2),
        height=2,
        width=2,
    )
    inp = torch.zeros(1, 2, 2, dtype=torch.long)
    targ = torch.ones(1, 2, 2, dtype=torch.long)
    loss, stats = funnel_pseudolikelihood_loss(
        pot, inp, targ, bridge_weight=0.0, energy_reg=0.0
    )
    torch.testing.assert_close(loss, stats["clean_pl"])
    assert stats["bridge_pl"].item() == 0.0


def test_changed_pixel_weight_increases_loss_contribution_of_edited_cells():
    """Verify changed_pixel_weight > 1 upweights edited pixels relative to copies."""
    unary = torch.zeros(1, 2, 3)
    # Site 0 is unchanged (0->0) and already right; site 1 is edited (0->1) and wrong.
    unary[0, 0, 0] = -4.0
    unary[0, 1, 0] = -4.0
    pot = EnergyPotentials(
        unary=unary,
        edge_right=torch.zeros(1, 1, 1, 3, 3),
        edge_down=torch.zeros(1, 0, 2, 3, 3),
        p=torch.zeros(1, 2, 3, 2),
        q=torch.zeros(1, 2, 3, 2),
        height=1,
        width=2,
    )
    inp = torch.tensor([[[0, 0]]], dtype=torch.long)
    targ = torch.tensor([[[0, 1]]], dtype=torch.long)
    uniform_loss, _ = funnel_pseudolikelihood_loss(
        pot, inp, targ, bridge_weight=0.0, changed_pixel_weight=1.0, energy_reg=0.0
    )
    weighted_loss, _ = funnel_pseudolikelihood_loss(
        pot, inp, targ, bridge_weight=0.0, changed_pixel_weight=3.0, energy_reg=0.0
    )
    assert weighted_loss.item() > uniform_loss.item()


def test_hopfield_trajectory_loss_backpropagates_to_energy_potentials():
    """Verify unrolled continuous Hopfield steps send gradients to U, L, P, Q."""
    gen = torch.Generator().manual_seed(7)
    unary = torch.randn(2, 4, 3, generator=gen, requires_grad=True)
    edge_r = torch.randn(2, 2, 1, 3, 3, generator=gen, requires_grad=True)
    edge_d = torch.randn(2, 1, 2, 3, 3, generator=gen, requires_grad=True)
    p = torch.randn(2, 4, 3, 2, generator=gen, requires_grad=True)
    q = torch.randn(2, 4, 3, 2, generator=gen, requires_grad=True)
    pot = EnergyPotentials(unary, edge_r, edge_d, p, q, height=2, width=2)

    inp = torch.zeros(2, 2, 2, dtype=torch.long)
    targ = torch.ones(2, 2, 2, dtype=torch.long)
    loss, stats = funnel_pseudolikelihood_loss(
        pot,
        inp,
        targ,
        bridge_weight=0.0,
        traj_weight=0.5,
        traj_steps=4,
        energy_reg=0.0,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert stats["traj_pl"].item() > 0.0
    assert edge_r.grad.abs().sum().item() > 0.0
    assert p.grad.abs().sum().item() > 0.0


def test_hard_pixel_and_contrastive_energy_losses_focus_on_near_exact_errors():
    """Verify hard_pixel_weight boosts worst-site gradients and 0-deg contrastive."""
    # 19 solved sites (margin +6) and 1 wrong site (margin -2) on a 1x20 grid.
    logits_base = torch.full((1, 20, 3), -3.0)
    logits_base[0, :, 1] = 3.0
    logits_base[0, 19, 1] = -1.0
    logits_base[0, 19, 0] = 1.0
    targets = torch.ones(1, 20, dtype=torch.long)

    l_a = logits_base.clone().requires_grad_(True)
    fixed_margin_cross_entropy(l_a, targets, hard_pixel_weight=0.0).backward()
    l_b = logits_base.clone().requires_grad_(True)
    fixed_margin_cross_entropy(l_b, targets, hard_pixel_weight=0.4).backward()
    # Worst pixel (site 19) receives much larger gradient magnitude under top-k focus.
    assert l_b.grad[0, 19].abs().sum().item() > 2.5 * l_a.grad[0, 19].abs().sum().item()

    # Contrastive loss must fire when input copy has lower energy than target, and stay
    # approximately scale-invariant when potentials are rescaled by 10x.
    unary = torch.zeros(1, 4, 3, dtype=torch.float64)
    unary[0, :, 0] = -4.0
    pot1 = EnergyPotentials(
        unary=unary.clone().requires_grad_(True),
        edge_right=torch.zeros(1, 2, 1, 3, 3, dtype=torch.float64),
        edge_down=torch.zeros(1, 1, 2, 3, 3, dtype=torch.float64),
        p=torch.zeros(1, 4, 3, 2, dtype=torch.float64),
        q=torch.zeros(1, 4, 3, 2, dtype=torch.float64),
        height=2,
        width=2,
    )
    pot10 = EnergyPotentials(
        unary=(unary * 10.0).clone().requires_grad_(True),
        edge_right=torch.zeros(1, 2, 1, 3, 3, dtype=torch.float64),
        edge_down=torch.zeros(1, 1, 2, 3, 3, dtype=torch.float64),
        p=torch.zeros(1, 4, 3, 2, dtype=torch.float64),
        q=torch.zeros(1, 4, 3, 2, dtype=torch.float64),
        height=2,
        width=2,
    )
    inp = torch.zeros(1, 2, 2, dtype=torch.long)
    targ = torch.ones(1, 2, 2, dtype=torch.long)
    _, st1 = funnel_pseudolikelihood_loss(
        pot1, inp, targ, bridge_weight=0.0, traj_weight=0.5, contrastive_weight=0.2
    )
    _, st10 = funnel_pseudolikelihood_loss(
        pot10, inp, targ, bridge_weight=0.0, traj_weight=0.5, contrastive_weight=0.2
    )
    assert st1["contrast_pl"].item() > 0.5
    torch.testing.assert_close(
        st1["contrast_pl"], st10["contrast_pl"], rtol=1e-3, atol=1e-3
    )
