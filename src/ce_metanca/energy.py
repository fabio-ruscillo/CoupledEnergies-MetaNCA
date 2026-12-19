"""FP32 hybrid classical energy potentials, exact fields, and funnel margin losses."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class EnergyPotentials:
    """Explicit energy coefficients for a batch of grids."""

    unary: Tensor
    edge_right: Tensor
    edge_down: Tensor
    p: Tensor
    q: Tensor
    height: int
    width: int
    edge_dr: Tensor | None = None
    edge_dl: Tensor | None = None

    def slice_item(self, index: int) -> "EnergyPotentials":
        """Extract a single-query EnergyPotentials view with batch size 1."""
        sl = slice(index, index + 1)
        return EnergyPotentials(
            unary=self.unary[sl],
            edge_right=self.edge_right[sl],
            edge_down=self.edge_down[sl],
            p=self.p[sl],
            q=self.q[sl],
            height=self.height,
            width=self.width,
            edge_dr=self.edge_dr[sl] if self.edge_dr is not None else None,
            edge_dl=self.edge_dl[sl] if self.edge_dl is not None else None,
        )


def _make_edge_mlp(
    active_channels: int, local_hidden: int, out_dim: int
) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(2 * active_channels, local_hidden),
        nn.ReLU(),
        nn.Linear(local_hidden, out_dim),
    )


class HybridEnergyHeads(nn.Module):
    """Map Active-NCA features H to FP32+ Potts + low-rank hybrid energy heads."""

    def __init__(
        self,
        active_channels: int = 32,
        color_channels: int = 0,
        num_colors: int = 10,
        energy_rank: int = 8,
        edge_rank: int = 4,
        local_hidden: int = 64,
        copy_bias_init: float = 1.0,
        use_diagonal_edges: bool = False,
        factorized: bool = False,
    ) -> None:
        super().__init__()
        self.color_channels = color_channels
        self.num_colors = num_colors
        self.energy_rank = energy_rank
        self.edge_rank = edge_rank
        self.use_diagonal_edges = use_diagonal_edges

        self.factorized = factorized
        self.unary_head = nn.Linear(active_channels, num_colors)
        if factorized:
            # Start with shared per-color scores. The residual can distinguish
            # target colors present only in demonstrations.
            nn.init.zeros_(self.unary_head.weight)
            nn.init.zeros_(self.unary_head.bias)
        gate_dim = (
            active_channels + color_channels
            if factorized and color_channels > 0
            else active_channels
        )
        self.copy_gate = nn.Linear(gate_dim, 1)
        # Positive initial copy-well bias starts grids near identity before editing.
        nn.init.constant_(self.copy_gate.bias, copy_bias_init)

        # Each neighbor edge predicts Potts agreement, input-edge copy, and low-rank.
        edge_out = 2 + 2 * num_colors * edge_rank
        self.right_edge_mlp = _make_edge_mlp(active_channels, local_hidden, edge_out)
        self.down_edge_mlp = _make_edge_mlp(active_channels, local_hidden, edge_out)
        if use_diagonal_edges:
            self.dr_edge_mlp = _make_edge_mlp(active_channels, local_hidden, edge_out)
            self.dl_edge_mlp = _make_edge_mlp(active_channels, local_hidden, edge_out)
        self.global_pq = nn.Linear(active_channels, 2 * num_colors * energy_rank)

        if color_channels > 0:
            # Shared S_10-equivariant heads score unseen query colors identically.
            pair_dim = 2 * color_channels
            self.col_ctx = nn.Linear(active_channels, color_channels)
            self.col_unary = nn.Sequential(
                nn.Linear(pair_dim, pair_dim),
                nn.ReLU(),
                nn.Linear(pair_dim, 1),
            )
            self.col_edge_r = nn.Linear(pair_dim, 2 * edge_rank)
            self.col_edge_d = nn.Linear(pair_dim, 2 * edge_rank)
            if use_diagonal_edges:
                self.col_edge_dr = nn.Linear(pair_dim, 2 * edge_rank)
                self.col_edge_dl = nn.Linear(pair_dim, 2 * edge_rank)
            self.col_pq = nn.Linear(pair_dim, 2 * energy_rank)

        self.register_buffer("color_eye", torch.eye(num_colors), persistent=False)

    def _eval_edges(
        self,
        mlp: nn.Module,
        left_or_top: Tensor,
        right_or_bottom: Tensor,
        x_a_oh: Tensor,
        x_b_oh: Tensor,
        rows: int,
        cols: int,
        *,
        col_edge_proj: nn.Linear | None = None,
        col_a: Tensor | None = None,
        col_b: Tensor | None = None,
    ) -> Tensor:
        batch = left_or_top.shape[0]
        c = self.num_colors
        if rows == 0 or cols == 0:
            return left_or_top.new_zeros(batch, rows, cols, c, c)

        raw = mlp(torch.cat((left_or_top, right_or_bottom), dim=-1))
        potts_w = raw[..., 0:1].unsqueeze(-1)
        copy_edge_w = raw[..., 1:2].unsqueeze(-1)
        factors = raw[..., 2:].view(batch, rows, cols, c, 2, self.edge_rank)
        f_u = factors[..., 0, :]
        f_v = factors[..., 1, :]
        if col_edge_proj is not None and col_a is not None and col_b is not None:
            ca = col_edge_proj(col_a).view(batch, rows, cols, c, 2, self.edge_rank)
            cb = col_edge_proj(col_b).view(batch, rows, cols, c, 2, self.edge_rank)
            f_u = f_u + ca[..., 0, :]
            f_v = f_v + cb[..., 1, :]
        low_rank = torch.einsum("bxyuk,bxyvk->bxyuv", f_u, f_v) / (
            self.edge_rank**0.5
        )
        eye = self.color_eye.to(raw.dtype)
        # Color-equivariant Potts + input-edge preservation cut edge overfitting.
        input_pair = x_a_oh.unsqueeze(-1) * x_b_oh.unsqueeze(-2)
        return -potts_w * eye - copy_edge_w * input_pair + low_rank

    def forward(
        self,
        features: Tensor,
        input_grids: Tensor,
        *,
        color_features: Tensor | None = None,
    ) -> EnergyPotentials:
        """Compute FP32+ energy coefficients from H [B, N, C_act] and [B, H, W] X."""
        batch, height, width = input_grids.shape
        sites = height * width
        # Evaluate energy heads in at least FP32 so small margin differences survive.
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            head_dtype = self.copy_gate.weight.dtype
            work_dtype = (
                torch.float64 if head_dtype == torch.float64 else torch.float32
            )
            h_work = features.to(work_dtype)
            x_oh_grid = F.one_hot(input_grids.long(), self.num_colors).to(work_dtype)
            x_oh = x_oh_grid.view(batch, sites, self.num_colors)

            col_pair: Tensor | None = None
            col_grid: Tensor | None = None
            c_work: Tensor | None = None
            if self.color_channels > 0 and color_features is not None:
                c_work = color_features.to(work_dtype)
                ctx = self.col_ctx(h_work).unsqueeze(-2).expand_as(c_work)
                col_pair = torch.cat((c_work, ctx), dim=-1)
                col_grid = col_pair.view(batch, height, width, self.num_colors, -1)

            if self.factorized:
                if col_pair is None or c_work is None:
                    raise ValueError("Factorized energies require color features.")
                self_idx = (
                    input_grids.long()
                    .view(batch, sites, 1, 1)
                    .expand(-1, -1, 1, self.color_channels)
                )
                c_self = c_work.gather(2, self_idx).squeeze(2)
                copy_logit = self.copy_gate(torch.cat((h_work, c_self), dim=-1))
                logits = self.col_unary(col_pair).squeeze(-1) + self.unary_head(h_work)
                copied = x_oh.bool()
                other = logits.masked_fill(copied, -torch.inf).log_softmax(-1)
                unary = torch.where(
                    copied, F.softplus(-copy_logit), F.softplus(copy_logit) - other
                )
            else:
                copy_logit = self.copy_gate(h_work)
                unary = self.unary_head(h_work) - copy_logit * x_oh
                if col_pair is not None:
                    unary = unary + self.col_unary(col_pair).squeeze(-1)

            h_grid = h_work.view(batch, height, width, -1)

            edge_right = self._eval_edges(
                self.right_edge_mlp,
                h_grid[:, :, :-1],
                h_grid[:, :, 1:],
                x_oh_grid[:, :, :-1],
                x_oh_grid[:, :, 1:],
                height,
                width - 1,
                col_edge_proj=self.col_edge_r if col_grid is not None else None,
                col_a=col_grid[:, :, :-1] if col_grid is not None else None,
                col_b=col_grid[:, :, 1:] if col_grid is not None else None,
            )
            edge_down = self._eval_edges(
                self.down_edge_mlp,
                h_grid[:, :-1, :],
                h_grid[:, 1:, :],
                x_oh_grid[:, :-1, :],
                x_oh_grid[:, 1:, :],
                height - 1,
                width,
                col_edge_proj=self.col_edge_d if col_grid is not None else None,
                col_a=col_grid[:, :-1, :] if col_grid is not None else None,
                col_b=col_grid[:, 1:, :] if col_grid is not None else None,
            )

            edge_dr: Tensor | None = None
            edge_dl: Tensor | None = None
            if self.use_diagonal_edges:
                edge_dr = self._eval_edges(
                    self.dr_edge_mlp,
                    h_grid[:, :-1, :-1],
                    h_grid[:, 1:, 1:],
                    x_oh_grid[:, :-1, :-1],
                    x_oh_grid[:, 1:, 1:],
                    height - 1,
                    width - 1,
                    col_edge_proj=self.col_edge_dr if col_grid is not None else None,
                    col_a=col_grid[:, :-1, :-1] if col_grid is not None else None,
                    col_b=col_grid[:, 1:, 1:] if col_grid is not None else None,
                )
                edge_dl = self._eval_edges(
                    self.dl_edge_mlp,
                    h_grid[:, :-1, 1:],
                    h_grid[:, 1:, :-1],
                    x_oh_grid[:, :-1, 1:],
                    x_oh_grid[:, 1:, :-1],
                    height - 1,
                    width - 1,
                    col_edge_proj=self.col_edge_dl if col_grid is not None else None,
                    col_a=col_grid[:, :-1, 1:] if col_grid is not None else None,
                    col_b=col_grid[:, 1:, :-1] if col_grid is not None else None,
                )

            # Intensive 1/sqrt(N*r) scaling keeps all-to-all global fields O(1)/site.
            pq_scale = max(1, sites * self.energy_rank) ** 0.5
            raw_pq = self.global_pq(h_work).view(
                batch, sites, self.num_colors, 2 * self.energy_rank
            )
            if col_pair is not None:
                raw_pq = raw_pq + self.col_pq(col_pair)
            pq = (raw_pq / pq_scale).view(
                batch, sites, self.num_colors, 2, self.energy_rank
            )
            p = pq[..., 0, :]
            q = pq[..., 1, :]

        if self.factorized:
            # Attenuate pairwise couplings symmetrically so unary localization leads.
            edge_right = 0.25 * edge_right
            edge_down = 0.25 * edge_down
            edge_dr = None if edge_dr is None else 0.25 * edge_dr
            edge_dl = None if edge_dl is None else 0.25 * edge_dl
            p = 0.5 * p
            q = 0.5 * q

        return EnergyPotentials(
            unary=unary,
            edge_right=edge_right,
            edge_down=edge_down,
            p=p,
            q=q,
            height=height,
            width=width,
            edge_dr=edge_dr,
            edge_dl=edge_dl,
        )


def _as_beliefs(potentials: EnergyPotentials, state: Tensor) -> Tensor:
    """Convert discrete [B, N] grids or soft [B, N, C] beliefs into [B, N, C]."""
    num_colors = potentials.unary.shape[-1]
    if state.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8):
        return F.one_hot(state.long(), num_colors).to(potentials.unary.dtype)
    return state.to(potentials.unary.dtype)


def _compute_discrete_fields(potentials: EnergyPotentials, z_flat: Tensor) -> Tensor:
    """Fast index-gather fields for discrete [B, N] grids (avoids one-hot einsums)."""
    batch, num_sites = z_flat.shape
    height, width = potentials.height, potentials.width
    num_colors = potentials.unary.shape[-1]
    z_grid = z_flat.long().view(batch, height, width)

    local = potentials.unary.new_zeros(batch, height, width, num_colors)
    if width > 1:
        idx_r = z_grid[:, :, 1:, None, None].expand(-1, -1, -1, num_colors, 1)
        local[:, :, :-1] += potentials.edge_right.gather(-1, idx_r).squeeze(-1)
        idx_l = z_grid[:, :, :-1, None, None].expand(-1, -1, -1, 1, num_colors)
        local[:, :, 1:] += potentials.edge_right.gather(-2, idx_l).squeeze(-2)
    if height > 1:
        idx_d = z_grid[:, 1:, :, None, None].expand(-1, -1, -1, num_colors, 1)
        local[:, :-1, :] += potentials.edge_down.gather(-1, idx_d).squeeze(-1)
        idx_u = z_grid[:, :-1, :, None, None].expand(-1, -1, -1, 1, num_colors)
        local[:, 1:, :] += potentials.edge_down.gather(-2, idx_u).squeeze(-2)
    if height > 1 and width > 1:
        if potentials.edge_dr is not None:
            idx_br = z_grid[:, 1:, 1:, None, None].expand(-1, -1, -1, num_colors, 1)
            local[:, :-1, :-1] += potentials.edge_dr.gather(-1, idx_br).squeeze(-1)
            idx_tl = z_grid[:, :-1, :-1, None, None].expand(-1, -1, -1, 1, num_colors)
            local[:, 1:, 1:] += potentials.edge_dr.gather(-2, idx_tl).squeeze(-2)
        if potentials.edge_dl is not None:
            idx_bl = z_grid[:, 1:, :-1, None, None].expand(-1, -1, -1, num_colors, 1)
            local[:, :-1, 1:] += potentials.edge_dl.gather(-1, idx_bl).squeeze(-1)
            idx_tr = z_grid[:, :-1, 1:, None, None].expand(-1, -1, -1, 1, num_colors)
            local[:, 1:, :-1] += potentials.edge_dl.gather(-2, idx_tr).squeeze(-2)

    rank = potentials.p.shape[-1]
    z_idx = z_flat.long()[:, :, None, None].expand(-1, -1, 1, rank)
    active_p = potentials.p.gather(2, z_idx).squeeze(2)
    active_q = potentials.q.gather(2, z_idx).squeeze(2)
    other_p = active_p.sum(dim=1, keepdim=True) - active_p
    other_q = active_q.sum(dim=1, keepdim=True) - active_q
    global_pair = 0.5 * (
        torch.einsum("bncr,bnr->bnc", potentials.p, other_q)
        + torch.einsum("bncr,bnr->bnc", potentials.q, other_p)
    )
    return potentials.unary + local.view(batch, num_sites, num_colors) + global_pair


def compute_fields(potentials: EnergyPotentials, state: Tensor) -> Tensor:
    """Compute exact per-site conditional costs D_i(c | state) of shape [B, N, C]."""
    if state.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8):
        return _compute_discrete_fields(potentials, state)

    beliefs = _as_beliefs(potentials, state)
    batch = beliefs.shape[0]
    height, width = potentials.height, potentials.width
    num_colors = potentials.unary.shape[-1]

    b_grid = beliefs.view(batch, height, width, num_colors)
    local = beliefs.new_zeros(batch, height, width, num_colors)

    if width > 1:
        local[:, :, :-1] += torch.einsum(
            "brcuv,brcv->brcu", potentials.edge_right, b_grid[:, :, 1:]
        )
        local[:, :, 1:] += torch.einsum(
            "brcu,brcuv->brcv", b_grid[:, :, :-1], potentials.edge_right
        )

    if height > 1:
        local[:, :-1, :] += torch.einsum(
            "brcuv,brcv->brcu", potentials.edge_down, b_grid[:, 1:, :]
        )
        local[:, 1:, :] += torch.einsum(
            "brcu,brcuv->brcv", b_grid[:, :-1, :], potentials.edge_down
        )

    if height > 1 and width > 1:
        if potentials.edge_dr is not None:
            local[:, :-1, :-1] += torch.einsum(
                "brcuv,brcv->brcu", potentials.edge_dr, b_grid[:, 1:, 1:]
            )
            local[:, 1:, 1:] += torch.einsum(
                "brcu,brcuv->brcv", b_grid[:, :-1, :-1], potentials.edge_dr
            )
        if potentials.edge_dl is not None:
            local[:, :-1, 1:] += torch.einsum(
                "brcuv,brcv->brcu", potentials.edge_dl, b_grid[:, 1:, :-1]
            )
            local[:, 1:, :-1] += torch.einsum(
                "brcu,brcuv->brcv", b_grid[:, :-1, 1:], potentials.edge_dl
            )

    # Subtract each site's own factor contribution so self-interactions vanish.
    active_p = torch.einsum("bnc,bncr->bnr", beliefs, potentials.p)
    active_q = torch.einsum("bnc,bncr->bnr", beliefs, potentials.q)
    other_p = active_p.sum(dim=1, keepdim=True) - active_p
    other_q = active_q.sum(dim=1, keepdim=True) - active_q
    global_pair = 0.5 * (
        torch.einsum("bncr,bnr->bnc", potentials.p, other_q)
        + torch.einsum("bncr,bnr->bnc", potentials.q, other_p)
    )

    flat_local = local.view(batch, height * width, num_colors)
    return potentials.unary + flat_local + global_pair


def _energy_from_discrete_fields(
    potentials: EnergyPotentials, z_flat: Tensor, fields: Tensor
) -> Tensor:
    """Compute exact E(z) = 0.5 * sum_i (U_i(z_i) + D_i(z_i | z)) in O(N)."""
    idx = z_flat.long().unsqueeze(-1)
    u_sel = potentials.unary.gather(-1, idx).squeeze(-1)
    d_sel = fields.gather(-1, idx).squeeze(-1)
    return 0.5 * (u_sel + d_sel).sum(dim=-1)


def compute_energy(potentials: EnergyPotentials, state: Tensor) -> Tensor:
    """Evaluate total scalar energy E(state) of shape [B]."""
    if state.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8):
        z_flat = state.reshape(state.shape[0], -1)
        fields = _compute_discrete_fields(potentials, z_flat)
        return _energy_from_discrete_fields(potentials, z_flat, fields)

    beliefs = _as_beliefs(potentials, state)
    batch = beliefs.shape[0]
    height, width = potentials.height, potentials.width
    num_colors = potentials.unary.shape[-1]

    unary_term = (beliefs * potentials.unary).sum(dim=(1, 2))
    b_grid = beliefs.view(batch, height, width, num_colors)

    local_term = beliefs.new_zeros(batch)
    if width > 1:
        local_term = local_term + torch.einsum(
            "brcu,brcuv,brcv->b",
            b_grid[:, :, :-1],
            potentials.edge_right,
            b_grid[:, :, 1:],
        )
    if height > 1:
        local_term = local_term + torch.einsum(
            "brcu,brcuv,brcv->b",
            b_grid[:, :-1, :],
            potentials.edge_down,
            b_grid[:, 1:, :],
        )
    if height > 1 and width > 1:
        if potentials.edge_dr is not None:
            local_term = local_term + torch.einsum(
                "brcu,brcuv,brcv->b",
                b_grid[:, :-1, :-1],
                potentials.edge_dr,
                b_grid[:, 1:, 1:],
            )
        if potentials.edge_dl is not None:
            local_term = local_term + torch.einsum(
                "brcu,brcuv,brcv->b",
                b_grid[:, :-1, 1:],
                potentials.edge_dl,
                b_grid[:, 1:, :-1],
            )

    active_p = torch.einsum("bnc,bncr->bnr", beliefs, potentials.p)
    active_q = torch.einsum("bnc,bncr->bnr", beliefs, potentials.q)
    cross = (active_p.sum(dim=1) * active_q.sum(dim=1)).sum(dim=-1)
    diagonal = (active_p * active_q).sum(dim=(1, 2))
    global_term = 0.5 * (cross - diagonal)

    return unary_term + local_term + global_term


def free_energy(potentials: EnergyPotentials, beliefs: Tensor, beta: float) -> Tensor:
    """Compute mean-field Hopfield free energy E(beliefs) - T * H(beliefs)."""
    safe = beliefs.clamp_min(1e-12)
    neg_entropy = (beliefs * safe.log()).sum(dim=(1, 2)) / beta
    return compute_energy(potentials, beliefs) + neg_entropy


def fixed_margin_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    *,
    weights: Tensor | None = None,
    hard_pixel_weight: float = 0.0,
    hard_topk: int = 4,
) -> Tensor:
    """Compute CE via softplus(-margin) with optional worst-site top-k focus.

    Follows Barron et al. (2026): excluding the target class from logsumexp keeps
    target gradients exact across FP32 and BF16 even at high confidence margins.
    Blending in top-k hardest pixels per grid directly targets exact-grid completion.
    """
    work_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    logits_fp = logits.to(work_dtype)
    flat_logits = logits_fp.reshape(-1, logits_fp.shape[-1])
    flat_targets = targets.reshape(-1).long()

    target_logits = flat_logits.gather(-1, flat_targets[:, None])
    is_target = F.one_hot(flat_targets, flat_logits.shape[-1]).bool()
    others = torch.where(is_target, -torch.inf, flat_logits - target_logits)
    margin = -torch.logsumexp(others, dim=-1)
    per_site = F.softplus(-margin)
    if weights is None:
        mean_loss = per_site.mean()
    else:
        flat_w = weights.reshape(-1).to(work_dtype)
        mean_loss = (per_site * flat_w).sum() / flat_w.sum().clamp_min(1e-12)

    if hard_pixel_weight <= 0.0 or logits_fp.dim() < 3:
        return mean_loss
    batch, sites, _ = logits_fp.shape
    site_grid = per_site.view(batch, sites)
    k = min(max(1, hard_topk), sites)
    hard_loss = site_grid.topk(k, dim=-1).values.mean()
    return (1.0 - hard_pixel_weight) * mean_loss + hard_pixel_weight * hard_loss


def funnel_pseudolikelihood_loss(
    potentials: EnergyPotentials,
    input_grids: Tensor,
    target_grids: Tensor,
    *,
    bridge_weight: float = 0.35,
    bridge_min_rate: float = 0.25,
    bridge_max_rate: float = 1.0,
    traj_weight: float = 0.0,
    traj_steps: int = 4,
    traj_beta: float = 2.0,
    traj_eta: float = 0.5,
    changed_pixel_weight: float = 1.0,
    hard_pixel_weight: float = 0.0,
    contrastive_weight: float = 0.0,
    energy_reg: float = 1e-4,
    direct_supervision: bool = False,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Combine clean PL, bridge PL, Hopfield trajectory, and contrastive energy loss."""
    flat_input = input_grids.long().flatten(1)
    flat_target = target_grids.long().flatten(1)

    pixel_weights: Tensor | None = None
    if changed_pixel_weight != 1.0:
        # Upweight edited cells so copy-heavy grids do not dominate gradients.
        pixel_weights = torch.where(
            flat_target != flat_input,
            potentials.unary.new_full(flat_target.shape, changed_pixel_weight),
            potentials.unary.new_ones(flat_target.shape),
        )

    clean_fields = compute_fields(potentials, flat_target)
    clean_loss = fixed_margin_cross_entropy(
        -clean_fields,
        flat_target,
        weights=pixel_weights,
        hard_pixel_weight=hard_pixel_weight,
    )
    pl_exact = (clean_fields.argmin(dim=-1) == flat_target).all(dim=-1).float().mean()

    if bridge_weight > 0.0:
        batch, sites = flat_input.shape
        rates = torch.empty(batch, 1, device=flat_input.device).uniform_(
            bridge_min_rate, bridge_max_rate, generator=generator
        )
        keep_input = torch.bernoulli(
            rates.expand(batch, sites), generator=generator
        ).bool()
        bridge_state = torch.where(keep_input, flat_input, flat_target)
        bridge_fields = compute_fields(potentials, bridge_state)
        bridge_loss = fixed_margin_cross_entropy(
            -bridge_fields,
            flat_target,
            weights=pixel_weights,
            hard_pixel_weight=hard_pixel_weight,
        )
    else:
        bridge_loss = clean_loss.new_zeros(())

    contrast_loss = clean_loss.new_zeros(())
    if traj_weight > 0.0 and traj_steps > 0:
        # Differentiable RMS scale (no detach) keeps zero radial drift (Euler's law)
        # while init_loss directly removes metastable Potts traps at X_q.
        d0 = compute_fields(potentials, flat_input)
        init_loss = fixed_margin_cross_entropy(
            -d0,
            flat_target,
            weights=pixel_weights,
            hard_pixel_weight=hard_pixel_weight,
        )
        centered = d0 - d0.mean(dim=-1, keepdim=True)
        scale = (centered.square().mean(dim=(1, 2), keepdim=True) + 1e-4).sqrt()
        v = -d0 / scale
        for _ in range(traj_steps):
            beliefs = torch.softmax(traj_beta * v, dim=-1)
            d_cont = compute_fields(potentials, beliefs)
            v = (1.0 - traj_eta) * v - traj_eta * (d_cont / scale)
        traj_logits = (2.0 * traj_beta) * v
        hop_loss = fixed_margin_cross_entropy(
            traj_logits,
            flat_target,
            weights=pixel_weights,
            hard_pixel_weight=hard_pixel_weight,
        )
        traj_loss = 0.5 * (init_loss + hop_loss)
        z_hard = traj_logits.argmax(dim=-1).detach()
        traj_exact = (z_hard == flat_target).all(dim=-1).float().mean()

        if contrastive_weight > 0.0:
            # Scale-invariant global energy ranking forces E(Y_q) < E(Z_hard), E(X_q).
            # Reuse clean_fields and d0 directly via E(z) = 0.5 * sum(U + D).
            sites_f = float(max(1, flat_target.shape[1]))
            norm_s = sites_f * scale.squeeze(-1).squeeze(-1)
            e_true = _energy_from_discrete_fields(potentials, flat_target, clean_fields)
            e_hard = compute_energy(potentials, z_hard)
            e_init = _energy_from_discrete_fields(potentials, flat_input, d0)
            ham_hard = (z_hard != flat_target).to(e_true.dtype).mean(dim=-1)
            ham_init = (flat_input != flat_target).to(e_true.dtype).mean(dim=-1)
            gap_hard = (e_true - e_hard) / norm_s + 0.5 * ham_hard
            gap_init = (e_true - e_init) / norm_s + 0.5 * ham_init
            c_hard = torch.where(
                ham_hard > 0.0, F.softplus(gap_hard), torch.zeros_like(gap_hard)
            )
            c_init = torch.where(
                ham_init > 0.0, F.softplus(gap_init), torch.zeros_like(gap_init)
            )
            contrast_loss = 0.5 * (c_hard.mean() + c_init.mean())
    else:
        traj_loss = clean_loss.new_zeros(())
        traj_exact = clean_loss.new_zeros(())

    # Normalized -log p unaries in v9 should not be pulled toward uniform entropy;
    # regularize only pairwise and global interaction couplings in direct mode.
    reg = potentials.p.square().mean() + potentials.q.square().mean()
    if not direct_supervision:
        reg = reg + potentials.unary.square().mean()
    if potentials.edge_right.numel() > 0:
        reg = reg + potentials.edge_right.square().mean()
    if potentials.edge_down.numel() > 0:
        reg = reg + potentials.edge_down.square().mean()
    if potentials.edge_dr is not None and potentials.edge_dr.numel() > 0:
        reg = reg + potentials.edge_dr.square().mean()
    if potentials.edge_dl is not None and potentials.edge_dl.numel() > 0:
        reg = reg + potentials.edge_dl.square().mean()

    clean_weight = 1.0 - bridge_weight - traj_weight
    total = (
        clean_weight * clean_loss
        + bridge_weight * bridge_loss
        + traj_weight * traj_loss
        + contrastive_weight * contrast_loss
        + energy_reg * reg
    )
    stats = {
        "clean_pl": clean_loss.detach(),
        "bridge_pl": bridge_loss.detach(),
        "traj_pl": traj_loss.detach(),
        "contrast_pl": contrast_loss.detach(),
        "energy_reg": reg.detach(),
        "pl_exact": pl_exact.detach(),
        "traj_exact": traj_exact.detach(),
    }
    if direct_supervision:
        # Unary costs are normalized negative log probabilities in v9.
        selected = potentials.unary.gather(-1, flat_target.unsqueeze(-1)).squeeze(-1)
        copied = F.one_hot(flat_input, potentials.unary.shape[-1]).bool()
        edit_cost = -torch.logsumexp(
            (-potentials.unary).masked_fill(copied, -torch.inf), dim=-1
        )
        changed = flat_target != flat_input
        binary = torch.where(changed, edit_cost, selected)
        color = torch.where(changed, selected - edit_cost, 0.0)
        stats["edit_bce"] = binary.mean().detach()
        stats["color_nll"] = (color.sum() / changed.sum().clamp_min(1)).detach()
        total = 0.5 * (total + selected.mean())
    return total, stats
