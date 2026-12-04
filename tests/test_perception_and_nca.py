"""Unit tests for NCA perception filters, stochastic masks, and rule cross-read."""

import torch

from ce_metanca.nca import (
    ActiveGridNCA,
    CellPerception,
    MetaRuleNCA,
    RuleCrossReader,
    SupportResidualEncoder,
    apply_stochastic_mask,
)


def test_constant_grid_has_zero_sobel_and_laplacian_under_circular_padding():
    """Verify constant circular fields yield zero gradient and Laplacian responses."""
    perc = CellPerception(
        in_channels=2, circular=True, include_dilated_laplacian=False
    )
    state = torch.ones(1, 2, 4, 4)
    out = perc(state)
    # Channel 0 is identity (1.0); channels 1..3 are Sobel-x, Sobel-y, Laplacian (0.0).
    torch.testing.assert_close(out[:, 0], torch.ones(1, 4, 4))
    torch.testing.assert_close(out[:, 1:4], torch.zeros(1, 3, 4, 4))


def test_eval_mask_uses_deterministic_expectation():
    """Verify evaluation mode replaces Bernoulli masks with deterministic scaling."""
    delta = torch.ones(2, 4, 3, 3)
    masked = apply_stochastic_mask(delta, firing_rate=0.5, training=False)
    torch.testing.assert_close(masked, torch.full_like(delta, 0.5))


def test_rule_cross_reader_zero_when_memory_is_empty():
    """Verify an all-zero rule program produces zero correction on query pixels."""
    reader = RuleCrossReader(
        active_channels=8, rule_channels=4, rule_grid_size=2, num_heads=2
    )
    reader.eval()
    empty_rule = torch.zeros(1, 4, 2, 2)
    state = torch.ones(1, 8, 3, 3)
    keys, values = reader.project_rule(empty_rule)
    out = reader(state, keys, values)
    torch.testing.assert_close(out, state)


def test_active_nca_film_preserves_zero_contribution_for_empty_memory():
    """Verify bias-free FiLM projection leaves empty-memory dynamics untouched."""
    active = ActiveGridNCA(
        num_colors=3,
        active_channels=8,
        rule_channels=4,
        rule_grid_size=2,
        steps=2,
        hidden_dim=16,
        firing_rate=1.0,
    ).eval()
    # Non-zero update weights ensure FiLM would visibly alter output if non-zero.
    with torch.no_grad():
        active.update.fc2.weight.fill_(0.1)
        active.film_proj.weight.fill_(2.0)

    inp = torch.zeros(1, 3, 3, dtype=torch.long)
    empty_rule = torch.zeros(1, 4, 2, 2)
    out_with_film = active(inp, empty_rule)
    with torch.no_grad():
        active.film_proj.weight.zero_()
    out_zero_film = active(inp, empty_rule)
    torch.testing.assert_close(out_with_film, out_zero_film)


def test_support_encoder_produces_zero_stimulus_when_residuals_vanish():
    """Verify error gating shuts off memory writes when support residuals are zero."""
    encoder = SupportResidualEncoder(
        num_colors=3, rule_channels=4, meta_channels=2, rule_grid_size=2, d_model=8
    )
    rule_state = torch.zeros(1, 6, 2, 2)
    sx = torch.zeros(1, 1, 3, 3, dtype=torch.long)
    sy = torch.zeros(1, 1, 3, 3, dtype=torch.long)
    zero_res = torch.zeros(1, 1, 3, 3, 3)
    stimulus, eta = encoder(rule_state, sx, sy, zero_res, zero_res)
    assert torch.count_nonzero(eta) == 0
    assert torch.count_nonzero(stimulus) == 0


def test_meta_and_active_nca_output_shapes_and_gradients():
    """Verify MetaRuleNCA and ActiveGridNCA preserve shapes and pass gradients."""
    meta = MetaRuleNCA(
        rule_channels=4,
        meta_channels=2,
        grid_size=2,
        steps=2,
        hidden_dim=8,
        firing_rate=1.0,
    )
    active = ActiveGridNCA(
        num_colors=3,
        active_channels=8,
        rule_channels=4,
        rule_grid_size=2,
        steps=2,
        hidden_dim=16,
        firing_rate=1.0,
    )
    r0 = meta.initial_state(2, device=torch.device("cpu"), dtype=torch.float32)
    stim = torch.ones(2, 4, 2, 2)
    r_next = meta(r0, stim)
    s_rule = r_next[:, :4]
    h = active(torch.zeros(2, 3, 3, dtype=torch.long), s_rule)
    assert h.shape == (2, 9, 8)
    h.sum().backward()
    assert meta.update.fc1.weight.grad.abs().sum().item() > 0.0


def test_pre_rmsnorm_prevents_exponential_blowup_under_large_weights():
    """Verify deep NCA recurrences stay linearly bounded even with 10x weights."""
    torch.manual_seed(7)
    meta = MetaRuleNCA(
        rule_channels=4,
        meta_channels=2,
        grid_size=4,
        steps=12,
        hidden_dim=16,
        firing_rate=1.0,
    )
    with torch.no_grad():
        for p in meta.parameters():
            p.mul_(10.0)
    r0 = meta.initial_state(1, device=torch.device("cpu"), dtype=torch.float32)
    stim = torch.randn(1, 4, 4, 4) * 5.0
    out = meta(r0, stim)
    # 12 steps with per-step |delta| <= 1 cannot exceed magnitude 12.0.
    assert out.abs().max().item() <= 12.0
    assert torch.isfinite(out).all()
