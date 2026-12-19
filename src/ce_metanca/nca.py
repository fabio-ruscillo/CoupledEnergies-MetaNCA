"""Cellular automata primitives: pure 3x3 perception, Meta-NCA, and Active-NCA."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .geometry import coordinate_features, rule_coordinates


@dataclass(frozen=True)
class EncodedSupportBank:
    """Token pool, structural region masks, and residual totals for one shape bank."""

    keys: Tensor
    values: Tensor
    masks: tuple[Tensor, Tensor, Tensor]
    log_counts: tuple[Tensor, Tensor, Tensor]
    occupancy_sum: Tensor
    active_shots_sum: Tensor
    num_shots: int
    changed_res_sum: Tensor
    changed_cells: Tensor
    kept_res_sum: Tensor
    kept_cells: Tensor


def _build_base_kernels() -> Tensor:
    """Return [5, 1, 3, 3] identity, Sobel, Engram 9-pt Laplacian, and saddle."""
    identity = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    sobel_x = (
        torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
    )
    sobel_y = sobel_x.T.clone()
    # EngramNCA isotropic 9-point 3x3 Laplacian: diagonals weighted half of cardinals.
    laplacian = (
        torch.tensor([[1.0, 2.0, 1.0], [2.0, -12.0, 2.0], [1.0, 2.0, 1.0]]) / 12.0
    )
    # Pure 3x3 diagonal saddle resolves main-diagonal vs anti-diagonal X-patterns.
    diag_saddle = (
        torch.tensor([[1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]]) * 0.25
    )
    return torch.stack(
        (identity, sobel_x, sobel_y, laplacian, diag_saddle), dim=0
    ).unsqueeze(1)


class CellPerception(nn.Module):
    """Apply fixed 3x3 differential stencils per channel (GPU conv, CPU slices)."""

    def __init__(
        self,
        in_channels: int,
        *,
        circular: bool = False,
        include_dilated_laplacian: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.circular = circular
        self.include_dilated_laplacian = include_dilated_laplacian

        base = _build_base_kernels()
        self.register_buffer("weight", base, persistent=False)
        if include_dilated_laplacian:
            self.register_buffer("dilated_lap_weight", base[3:4], persistent=False)

    @property
    def num_filters(self) -> int:
        return 6 if self.include_dilated_laplacian else 5

    def _forward_dilated(self, flat: Tensor, batch: int, channels: int) -> Tensor:
        height, width = flat.shape[-2], flat.shape[-1]
        lap_w = self.dilated_lap_weight.to(flat.dtype)
        if self.circular:
            padded = F.pad(flat, (2, 2, 2, 2), mode="circular")
            lap_d2 = F.conv2d(padded, lap_w, dilation=2)
        else:
            lap_d2 = F.conv2d(flat, lap_w, padding=2, dilation=2)
        return lap_d2.view(batch, channels, height, width)

    def _forward_cuda(self, state: Tensor) -> Tensor:
        batch, channels, height, width = state.shape
        flat = state.reshape(batch * channels, 1, height, width)
        weight = self.weight.to(state.dtype)
        if self.circular:
            local = F.conv2d(F.pad(flat, (1, 1, 1, 1), mode="circular"), weight)
        else:
            local = F.conv2d(flat, weight, padding=1)
        grouped = local.view(batch, channels * 5, height, width)
        if not self.include_dilated_laplacian:
            return grouped
        return torch.cat(
            (grouped, self._forward_dilated(flat, batch, channels)), dim=1
        )

    def forward(self, state: Tensor) -> Tensor:
        """Return [B, num_filters * C, H, W] perceived neighborhood features."""
        if state.is_cuda:
            return self._forward_cuda(state)

        batch, channels, height, width = state.shape
        pad_mode = "circular" if self.circular else "constant"
        p = F.pad(state, (1, 1, 1, 1), mode=pad_mode)
        tl, tc, tr = p[:, :, :-2, :-2], p[:, :, :-2, 1:-1], p[:, :, :-2, 2:]
        ml, mr = p[:, :, 1:-1, :-2], p[:, :, 1:-1, 2:]
        bl, bc, br = p[:, :, 2:, :-2], p[:, :, 2:, 1:-1], p[:, :, 2:, 2:]

        sobel_x = ((tr - tl) + 2.0 * (mr - ml) + (br - bl)) * 0.125
        sobel_y = ((bl - tl) + 2.0 * (bc - tc) + (br - tr)) * 0.125
        lap = (2.0 * (tc + bc + ml + mr) + (tl + tr + bl + br) - 12.0 * state) / 12.0
        saddle = ((tl + br) - (tr + bl)) * 0.25
        grouped = torch.stack((state, sobel_x, sobel_y, lap, saddle), dim=2).flatten(
            1, 2
        )
        if not self.include_dilated_laplacian:
            return grouped

        flat = state.reshape(batch * channels, 1, height, width)
        return torch.cat(
            (grouped, self._forward_dilated(flat, batch, channels)), dim=1
        )


class CellularUpdateBlock(nn.Module):
    """Pointwise two-layer residual MLP with optional FiLM rule modulation."""

    def __init__(
        self,
        perc_channels: int,
        hidden_channels: int,
        out_channels: int,
        *,
        init_scale: float = 0.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(perc_channels, hidden_channels)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_channels, out_channels, bias=False)
        if init_scale == 0.0:
            # Zero output weights preserve identity transitions at initialization.
            nn.init.zeros_(self.fc2.weight)
        else:
            nn.init.normal_(self.fc2.weight, mean=0.0, std=init_scale)

    def forward(
        self, perceived: Tensor, *, film: Tensor | None = None
    ) -> Tensor:
        """Map perceived features [B, P, H, W] to bounded [-1, 1] residual deltas."""
        nhwc = perceived.permute(0, 2, 3, 1)
        # Compute soft-RMS norm denominator in FP32+ to prevent BF16 square overflow.
        rms_dtype = torch.float64 if nhwc.dtype == torch.float64 else torch.float32
        inv_rms = torch.rsqrt(
            1.0 + nhwc.to(rms_dtype).square().mean(dim=-1, keepdim=True)
        ).to(nhwc.dtype)
        normed = nhwc * inv_rms
        hidden = F.relu(self.fc1(normed))
        if film is not None:
            gamma, beta = film.permute(0, 2, 3, 1).chunk(2, dim=-1)
            if gamma.shape[0] != hidden.shape[0]:
                # Broadcast per-grid rule FiLM across per-color planes without copying.
                bs = gamma.shape[0]
                colors = hidden.shape[0] // bs
                grouped = hidden.view(bs, colors, *hidden.shape[1:])
                g = torch.tanh(gamma).unsqueeze(1)
                b = torch.tanh(beta).unsqueeze(1)
                hidden = ((1.0 + g) * grouped + b).reshape_as(hidden)
            else:
                hidden = (1.0 + torch.tanh(gamma)) * hidden + torch.tanh(beta)
        raw_delta = self.fc2(self.drop(hidden))
        return torch.tanh(raw_delta).permute(0, 3, 1, 2)


def apply_stochastic_mask(
    delta: Tensor,
    firing_rate: float,
    *,
    training: bool,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Gate residual updates stochastically in training and by expectation in eval."""
    if firing_rate == 1.0:
        return delta
    if not training:
        # Deterministic expectation removes mask variance from frozen evaluation.
        return delta * firing_rate

    probs = torch.full(
        (delta.shape[0], 1, delta.shape[2], delta.shape[3]),
        firing_rate,
        device=delta.device,
        dtype=delta.dtype,
    )
    return delta * torch.bernoulli(probs, generator=generator)


def _exact_cross_attention(
    queries: Tensor, keys: Tensor, values: Tensor
) -> Tensor:
    """Evaluate small-register cross-attention in FP32+ without BF16 SDPA NaNs."""
    orig_dtype = queries.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    scale = 1.0 / math.sqrt(queries.shape[-1])
    with torch.amp.autocast(device_type=queries.device.type, enabled=False):
        q = queries.to(work_dtype)
        k = keys.to(work_dtype)
        v = values.to(work_dtype)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v)
    return out.to(orig_dtype)


class SupportResidualEncoder(nn.Module):
    """Propagate support pairs + residuals via local 3x3 NCA steps into rule stimuli."""

    def __init__(
        self,
        num_colors: int,
        rule_channels: int,
        meta_channels: int,
        rule_grid_size: int,
        d_model: int = 32,
        color_channels: int = 0,
        support_steps: int = 6,
        hidden_dim: int = 64,
        firing_rate: float = 0.5,
        dropout: float = 0.0,
        region_readout: bool = False,
    ) -> None:
        super().__init__()
        self.num_colors = num_colors
        self.rule_channels = rule_channels
        self.rule_grid_size = rule_grid_size
        self.color_channels = color_channels
        self.support_steps = support_steps
        self.region_merge = (
            nn.Linear(3 * rule_channels + 6, rule_channels, bias=False)
            if region_readout
            else None
        )
        self.firing_rate = firing_rate
        self.num_heads = 4 if rule_channels % 4 == 0 else 1
        self.head_dim = rule_channels // self.num_heads

        if color_channels > 0:
            # Shared 3x3 cellular stream across all 10 colors for S_10 symmetry.
            self.color_stem = nn.Conv2d(8, color_channels, kernel_size=3, padding=1)
            self.color_perc = CellPerception(
                color_channels, circular=False, include_dilated_laplacian=False
            )
            col_perc_ch = (
                self.color_perc.num_filters * color_channels + 2 * color_channels + 8
            )
            self.color_update = CellularUpdateBlock(
                col_perc_ch,
                max(16, 3 * color_channels),
                color_channels,
                init_scale=0.0,
                dropout=dropout,
            )

        in_channels = 5 * num_colors + 3 + 2 * color_channels
        self.stem = nn.Conv2d(in_channels, d_model, kernel_size=3, padding=1)
        # Local 3x3 NCA steps with clamped sensory anchor correlate distant edits.
        self.perception = CellPerception(
            d_model, circular=False, include_dilated_laplacian=False
        )
        perc_channels = self.perception.num_filters * d_model + in_channels
        self.update = CellularUpdateBlock(
            perc_channels,
            hidden_dim,
            d_model,
            init_scale=0.0,
            dropout=dropout,
        )
        self.pos_proj = nn.Linear(3, d_model)
        self.cell_query = nn.Linear(rule_channels + meta_channels + 2, rule_channels)
        self.key_proj = nn.Linear(d_model, rule_channels)
        self.val_proj = nn.Linear(d_model, rule_channels)
        # Normalize attention keys and queries to prevent softmax logit saturation.
        self.q_norm = nn.LayerNorm(rule_channels)
        self.k_norm = nn.LayerNorm(rule_channels)
        self.register_buffer(
            "rule_coords", rule_coordinates(rule_grid_size), persistent=False
        )

    def _project_rule_queries(self, rule_state: Tensor) -> Tensor:
        """Project [B, C_rule + C_meta, G, G] into [B, heads, G*G, head_dim] queries."""
        batch = rule_state.shape[0]
        dtype = rule_state.dtype
        r_tokens = rule_state.flatten(2).transpose(1, 2)
        r_coords = self.rule_coords.to(dtype).unsqueeze(0).expand(batch, -1, -1)
        queries = self.q_norm(self.cell_query(torch.cat((r_tokens, r_coords), dim=-1)))
        return queries.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)

    def _support_tokens(
        self,
        support_inputs: Tensor,
        support_targets: Tensor,
        e_pl: Tensor,
        e_init: Tensor,
        *,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Extract local sensory features shared by both readout protocols."""
        batch, shots, height, width = support_inputs.shape
        bs = batch * shots
        x_oh = F.one_hot(support_inputs.long(), self.num_colors).to(dtype)
        y_oh = F.one_hot(support_targets.long(), self.num_colors).to(dtype)
        diff = y_oh - x_oh
        e_pl_d = e_pl.to(dtype)
        e_init_d = e_init.to(dtype)

        coords = coordinate_features(
            height, width, device=support_inputs.device, dtype=dtype
        )
        coords_hw = coords.permute(1, 2, 0).expand(batch, shots, height, width, 3)

        packed = torch.cat((x_oh, y_oh, diff, e_pl_d, e_init_d, coords_hw), dim=-1)
        packed = packed.reshape(bs, height, width, -1).permute(0, 3, 1, 2)
        if self.color_channels > 0:
            col_inv = self._encode_color_invariant(
                x_oh, y_oh, diff, e_pl_d, e_init_d, coords, generator=generator
            )
            packed = torch.cat((packed, col_inv), dim=1)

        state = F.relu(self.stem(packed))
        for _ in range(self.support_steps):
            delta = self._supp_main_delta(state, packed)
            state = state + apply_stochastic_mask(
                delta, self.firing_rate, training=self.training, generator=generator
            )

        tokens = state.flatten(2).transpose(1, 2)
        coord_tokens = coords.flatten(1).transpose(0, 1).unsqueeze(0)
        tokens = tokens + self.pos_proj(coord_tokens)

        return tokens, x_oh

    def encode_support_bank(
        self,
        support_inputs: Tensor,
        support_targets: Tensor,
        e_pl: Tensor,
        e_init: Tensor,
        *,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> EncodedSupportBank:
        """Run local 3x3 cellular steps per shot and pack tokens for joint pooling."""
        batch, shots, height, width = support_inputs.shape
        bs = batch * shots
        sites = height * width
        tokens, x_oh = self._support_tokens(
            support_inputs, support_targets, e_pl, e_init,
            dtype=dtype, generator=generator,
        )
        keys = (
            self.k_norm(self.key_proj(tokens))
            .view(batch, shots * sites, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        values = (
            self.val_proj(tokens)
            .view(batch, shots * sites, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        changed = support_inputs.ne(support_targets).view(batch, shots, sites)
        counts = x_oh.view(bs, sites, self.num_colors).sum(dim=1)
        # Tied modal colors share background status under full S_10 palette permutation.
        modal = counts == counts.amax(dim=1, keepdim=True)
        bg = modal.gather(1, support_inputs.reshape(bs, sites).long()).view(
            batch, shots, sites
        )
        raw_masks = (changed, ~changed & ~bg, ~changed & bg)

        flat_masks: list[Tensor] = []
        log_counts: list[Tensor] = []
        occ_list: list[Tensor] = []
        act_list: list[Tensor] = []
        for m_shot in raw_masks:
            cnt = m_shot.to(work_dtype).sum(dim=-1)
            # Subtracting log(region_count) equalizes prior mass across grid scales.
            l_cnt = cnt.clamp_min(1.0).log().unsqueeze(-1).expand(-1, -1, sites)
            flat_masks.append(m_shot.reshape(batch, shots * sites))
            log_counts.append(l_cnt.reshape(batch, shots * sites))
            occ_list.append((cnt / float(max(1, sites))).sum(dim=-1))
            act_list.append((cnt > 0.0).to(work_dtype).sum(dim=-1))

        max_cell_norm = math.sqrt(2.0)
        norm_dtype = torch.float64 if e_pl.dtype == torch.float64 else torch.float32
        cell_res = (
            torch.linalg.vector_norm(e_pl.to(norm_dtype), dim=-1)
            + torch.linalg.vector_norm(e_init.to(norm_dtype), dim=-1)
        ) / (2.0 * max_cell_norm)
        flat_res = cell_res.reshape(batch, -1)
        changed_f = changed.to(norm_dtype).reshape(batch, -1)
        kept_f = 1.0 - changed_f
        chg_res = (flat_res * changed_f).sum(dim=-1)
        chg_sum = changed_f.sum(dim=-1)
        kep_res = (flat_res * kept_f).sum(dim=-1)
        kep_sum = kept_f.sum(dim=-1)

        return EncodedSupportBank(
            keys=keys,
            values=values,
            masks=(flat_masks[0], flat_masks[1], flat_masks[2]),
            log_counts=(log_counts[0], log_counts[1], log_counts[2]),
            occupancy_sum=torch.stack(occ_list, dim=-1),
            active_shots_sum=torch.stack(act_list, dim=-1),
            num_shots=shots,
            changed_res_sum=chg_res,
            changed_cells=chg_sum,
            kept_res_sum=kep_res,
            kept_cells=kep_sum,
        )

    def pool_joint_supports(
        self,
        rule_state: Tensor,
        banks: tuple[EncodedSupportBank, ...] | list[EncodedSupportBank],
    ) -> tuple[Tensor, Tensor]:
        """Internalize all demonstrations together via joint cross-shot pooling."""
        if self.region_merge is None:
            raise RuntimeError("pool_joint_supports requires region_readout=True.")
        batch = rule_state.shape[0]
        orig_dtype = rule_state.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

        queries = self._project_rule_queries(rule_state)
        keys = (
            banks[0].keys
            if len(banks) == 1
            else torch.cat([b.keys for b in banks], dim=2)
        )
        values = (
            banks[0].values
            if len(banks) == 1
            else torch.cat([b.values for b in banks], dim=2)
        )
        total_shots = float(max(1, sum(b.num_shots for b in banks)))

        with torch.amp.autocast(device_type=queries.device.type, enabled=False):
            scores = (
                queries.to(work_dtype) @ keys.to(work_dtype).transpose(-1, -2)
            ) / math.sqrt(self.head_dim)
            v_fp = values.to(work_dtype)
            parts: list[Tensor] = []
            min_val = torch.finfo(work_dtype).min
            for r_idx in range(3):
                mask = (
                    banks[0].masks[r_idx]
                    if len(banks) == 1
                    else torch.cat([b.masks[r_idx] for b in banks], dim=1)
                )
                l_cnt = (
                    banks[0].log_counts[r_idx]
                    if len(banks) == 1
                    else torch.cat([b.log_counts[r_idx] for b in banks], dim=1)
                )
                valid = mask[:, None, None, :]
                adj_scores = scores - l_cnt[:, None, None, :]
                masked = torch.where(valid, adj_scores, min_val)
                # Joint softmax across all demonstrations lets rule clauses specialize
                # across registers without averaging incompatible shots together.
                weights = masked.softmax(dim=-1) * valid
                read = weights @ v_fp
                parts.append(read.transpose(1, 2).flatten(2))

            occ_tot = torch.stack([b.occupancy_sum for b in banks], dim=0).sum(dim=0)
            act_tot = torch.stack([b.active_shots_sum for b in banks], dim=0).sum(dim=0)
            occ_mean = occ_tot / total_shots
            act_mean = act_tot / total_shots
            meta_ctx = torch.cat((occ_mean, act_mean), dim=-1)[:, None, :].expand(
                -1, queries.shape[2], -1
            )
            parts.append(meta_ctx)

            chg_res = torch.stack([b.changed_res_sum for b in banks], dim=0).sum(dim=0)
            chg_tot = torch.stack([b.changed_cells for b in banks], dim=0).sum(dim=0)
            kep_res = torch.stack([b.kept_res_sum for b in banks], dim=0).sum(dim=0)
            kep_tot = torch.stack([b.kept_cells for b in banks], dim=0).sum(dim=0)
            # Average residuals separately over edited and preserved regions so sparse
            # edits avoid area dilution yet contract smoothly without clamping.
            eta_chg = chg_res / chg_tot.clamp_min(1.0)
            eta_kep = kep_res / kep_tot.clamp_min(1.0)
            eta_fp = torch.maximum(eta_chg, eta_kep).clamp(0.0, 1.0)

        merged = self.region_merge(torch.cat(parts, dim=-1).to(orig_dtype))
        delta_a = merged.view(
            batch, self.rule_grid_size, self.rule_grid_size, self.rule_channels
        ).permute(0, 3, 1, 2)
        eta = eta_fp.to(orig_dtype).unsqueeze(1)
        stimulus = delta_a * eta[:, :, None, None]
        return stimulus, eta

    def _supp_color_delta(self, z_col: Tensor, col_packed: Tensor) -> Tensor:
        colors = self.num_colors
        bs = z_col.shape[0] // colors
        height, width = z_col.shape[-2], z_col.shape[-1]
        z_view = z_col.view(bs, colors, self.color_channels, height, width)
        c_stats = (
            torch.cat(
                (
                    z_view.mean(dim=1, keepdim=True),
                    z_view.amax(dim=1, keepdim=True),
                ),
                dim=2,
            )
            .expand(-1, colors, -1, -1, -1)
            .reshape(bs * colors, 2 * self.color_channels, height, width)
        )
        c_in = torch.cat((self.color_perc(z_col), c_stats, col_packed), dim=1)
        return self.color_update(c_in)

    def _supp_main_delta(self, state: Tensor, packed: Tensor) -> Tensor:
        return self.update(torch.cat((self.perception(state), packed), dim=1))

    def _encode_color_invariant(
        self,
        x_oh: Tensor,
        y_oh: Tensor,
        diff: Tensor,
        e_pl: Tensor,
        e_init: Tensor,
        coords: Tensor,
        *,
        generator: torch.Generator | None,
    ) -> Tensor:
        """Run shared per-color 3x3 steps and pool [mean_c, max_c] per pixel."""
        batch, shots, height, width, colors = x_oh.shape
        bs = batch * shots
        per_col = torch.stack((x_oh, y_oh, diff, e_pl, e_init), dim=-1)
        per_col = per_col.permute(0, 1, 4, 5, 2, 3).reshape(
            bs * colors, 5, height, width
        )
        coords_col = coords.unsqueeze(0).expand(bs * colors, -1, -1, -1)
        col_packed = torch.cat((per_col, coords_col), dim=1)

        z_col = F.relu(self.color_stem(col_packed))
        col_steps = min(4, max(2, self.support_steps // 2)) if self.support_steps else 0
        for _ in range(col_steps):
            c_delta = self._supp_color_delta(z_col, col_packed)
            z_col = z_col + apply_stochastic_mask(
                c_delta, self.firing_rate, training=self.training, generator=generator
            )

        z_final = z_col.view(bs, colors, self.color_channels, height, width)
        return torch.cat((z_final.mean(dim=1), z_final.amax(dim=1)), dim=1)

    def forward(
        self,
        rule_state: Tensor,
        support_inputs: Tensor,
        support_targets: Tensor,
        e_pl: Tensor,
        e_init: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Encode [B, s, H, W] supports + residuals into [B, C_rule, G, G] stimulus."""
        if self.region_merge is not None:
            bank = self.encode_support_bank(
                support_inputs,
                support_targets,
                e_pl,
                e_init,
                dtype=rule_state.dtype,
                generator=generator,
            )
            return self.pool_joint_supports(rule_state, (bank,))

        batch, shots, height, width = support_inputs.shape
        bs = batch * shots
        dtype = rule_state.dtype
        tokens, _ = self._support_tokens(
            support_inputs, support_targets, e_pl, e_init,
            dtype=dtype, generator=generator,
        )

        keys = (
            self.k_norm(self.key_proj(tokens))
            .view(bs, -1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        values = (
            self.val_proj(tokens)
            .view(bs, -1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        # Repeat current rule state across support shots for order-invariant readout.
        queries = (
            self._project_rule_queries(rule_state)
            .transpose(1, 2)
            .unsqueeze(1)
            .expand(-1, shots, -1, -1, -1)
            .reshape(bs, -1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        attended = _exact_cross_attention(queries, keys, values)
        delta_a = (
            attended.transpose(1, 2)
            .reshape(
                batch,
                shots,
                self.rule_grid_size,
                self.rule_grid_size,
                self.rule_channels,
            )
            .permute(0, 1, 4, 2, 3)
        )

        # Scale write strength by normalized residual norm so zero error stops edits.
        max_cell_norm = math.sqrt(2.0)
        norm_dtype = torch.float64 if e_pl.dtype == torch.float64 else torch.float32
        eta_fp = (
            (
                torch.linalg.vector_norm(e_pl.to(norm_dtype), dim=-1)
                + torch.linalg.vector_norm(e_init.to(norm_dtype), dim=-1)
            )
            / (2.0 * max_cell_norm)
        ).mean(dim=(-2, -1))
        eta = eta_fp.clamp(0.0, 1.0).to(dtype)

        stimulus = (delta_a * eta[:, :, None, None, None]).mean(dim=1)
        return stimulus, eta


class MetaRuleNCA(nn.Module):
    """Abstract 6x6 cellular optimizer refining the persistent rule memory."""

    def __init__(
        self,
        rule_channels: int = 24,
        meta_channels: int = 16,
        grid_size: int = 6,
        steps: int = 6,
        hidden_dim: int = 128,
        firing_rate: float = 0.5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.rule_channels = rule_channels
        self.meta_channels = meta_channels
        self.total_channels = rule_channels + meta_channels
        self.grid_size = grid_size
        self.steps = steps
        self.firing_rate = firing_rate

        in_channels = self.total_channels + rule_channels
        # Circular boundaries avoid privileged edge cells on the abstract rule lattice.
        self.perception = CellPerception(
            in_channels, circular=True, include_dilated_laplacian=False
        )
        # Small non-zero init ensures round-1 gradients flow cleanly through the writer.
        self.update = CellularUpdateBlock(
            self.perception.num_filters * in_channels,
            hidden_dim,
            self.total_channels,
            init_scale=1e-2,
            dropout=dropout,
        )

    def initial_state(
        self, batch_size: int, *, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        """Create an empty [B, C_rule + C_meta, G, G] rule memory."""
        return torch.zeros(
            batch_size,
            self.total_channels,
            self.grid_size,
            self.grid_size,
            device=device,
            dtype=dtype,
        )

    def _meta_delta(self, state: Tensor, stimulus: Tensor) -> Tensor:
        return self.update(self.perception(torch.cat((state, stimulus), dim=1)))

    def forward(
        self,
        rule_state: Tensor,
        stimulus: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Evolve rule memory for N_meta steps driven by constant round stimulus."""
        state = rule_state
        for _ in range(self.steps):
            delta = self._meta_delta(state, stimulus)
            state = state + apply_stochastic_mask(
                delta, self.firing_rate, training=self.training, generator=generator
            )
        return state


class RuleCrossReader(nn.Module):
    """Multi-head cross-attention from grid pixels to abstract rule registers."""

    def __init__(
        self,
        active_channels: int = 32,
        rule_channels: int = 24,
        rule_grid_size: int = 6,
        num_heads: int = 2,
    ) -> None:
        super().__init__()
        self.active_channels = active_channels
        self.rule_channels = rule_channels
        self.rule_grid_size = rule_grid_size
        self.num_heads = num_heads
        self.head_dim = active_channels // num_heads

        self.norm = nn.LayerNorm(active_channels)
        self.q_proj = nn.Linear(active_channels, active_channels)
        self.k_proj = nn.Linear(rule_channels + 2, active_channels)
        # Value and output projections omit bias so empty rule memory contributes 0.
        self.v_proj = nn.Linear(rule_channels, active_channels, bias=False)
        self.out_proj = nn.Linear(active_channels, active_channels, bias=False)
        self.register_buffer(
            "rule_coords", rule_coordinates(rule_grid_size), persistent=False
        )

    def project_rule(self, rule_program: Tensor) -> tuple[Tensor, Tensor]:
        """Precompute [B, heads, G*G, head_dim] keys and values once per query."""
        batch = rule_program.shape[0]
        s_tokens = rule_program.flatten(2).transpose(1, 2)
        coords_b = (
            self.rule_coords.to(rule_program.dtype).unsqueeze(0).expand(batch, -1, -1)
        )

        keys = self.k_proj(torch.cat((s_tokens, coords_b), dim=-1))
        values = self.v_proj(s_tokens)

        keys = keys.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        return keys, values

    def read_message(self, state_grid: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        """Compute rule message [B, C_active, H, W] (exact zero when S_rule == 0)."""
        batch, channels, height, width = state_grid.shape
        tokens = state_grid.flatten(2).transpose(1, 2)
        queries = self.q_proj(self.norm(tokens))
        queries = queries.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attended = _exact_cross_attention(queries, keys, values)
        merged = attended.transpose(1, 2).reshape(batch, height * width, channels)
        out = self.out_proj(merged).transpose(1, 2)
        return out.view(batch, channels, height, width)

    def forward(self, state_grid: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        """Add rule-conditioned readout to [B, C_active, H, W] pixel states."""
        return state_grid + self.read_message(state_grid, keys, values)


class ActiveGridNCA(nn.Module):
    """2D cellular grid dynamics building contextual features H for energy heads."""

    def __init__(
        self,
        num_colors: int = 10,
        active_channels: int = 32,
        color_channels: int = 0,
        color_update_every: int = 2,
        rule_channels: int = 24,
        rule_grid_size: int = 6,
        steps: int = 12,
        hidden_dim: int = 64,
        firing_rate: float = 0.5,
        use_dilated_laplacian: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_colors = num_colors
        self.active_channels = active_channels
        self.color_channels = color_channels
        self.color_update_every = color_update_every
        self.steps = steps
        self.firing_rate = firing_rate

        sensory_channels = num_colors + 3
        self.stem = nn.Conv2d(
            sensory_channels, active_channels, kernel_size=3, padding=1
        )
        num_heads = 4 if active_channels % 4 == 0 else 2
        self.cross_read = RuleCrossReader(
            active_channels=active_channels,
            rule_channels=rule_channels,
            rule_grid_size=rule_grid_size,
            num_heads=num_heads,
        )
        if color_channels > 0:
            # Coupled per-color 3x3 cellular stream handles unseen query hues cleanly.
            self.color_stem = nn.Conv2d(4, color_channels, kernel_size=3, padding=1)
            self.color_perc = CellPerception(
                color_channels,
                circular=False,
                include_dilated_laplacian=use_dilated_laplacian,
            )
            self.h_to_col = nn.Conv2d(active_channels, color_channels, kernel_size=1)
            color_hidden = max(16, 3 * color_channels)
            self.color_film_proj = nn.Linear(
                active_channels, 2 * color_hidden, bias=False
            )
            col_perc_ch = (
                self.color_perc.num_filters * color_channels + 3 * color_channels + 4
            )
            self.color_update = CellularUpdateBlock(
                col_perc_ch,
                color_hidden,
                color_channels,
                init_scale=0.0,
                dropout=dropout,
            )

        # Zero padding preserves real ARC grid borders; 3x3 locality is default.
        self.perception = CellPerception(
            active_channels,
            circular=False,
            include_dilated_laplacian=use_dilated_laplacian,
        )
        perc_channels = (
            self.perception.num_filters * active_channels
            + sensory_channels
            + 2 * color_channels
        )
        # Bias-free FiLM projection keeps gamma = beta = 0 when rule memory is empty.
        self.film_proj = nn.Linear(active_channels, 2 * hidden_dim, bias=False)
        self.update = CellularUpdateBlock(
            perc_channels,
            hidden_dim,
            active_channels,
            init_scale=0.0,
            dropout=dropout,
        )

    def _color_delta(
        self,
        z_col: Tensor,
        col_summary: Tensor,
        state_plus_msg: Tensor,
        msg: Tensor,
        col_sensory: Tensor,
    ) -> Tensor:
        batch, _, height, width = col_summary.shape
        # Pack [mean_c, max_c, h_ctx] once at [B, 3*C_col, H, W] before 10x broadcast.
        shared_ctx = (
            torch.cat((col_summary, self.h_to_col(state_plus_msg)), dim=1)
            .unsqueeze(1)
            .expand(-1, self.num_colors, -1, -1, -1)
            .reshape(batch * self.num_colors, 3 * self.color_channels, height, width)
        )
        c_film = self.color_film_proj(msg.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        c_in = torch.cat((self.color_perc(z_col), shared_ctx, col_sensory), dim=1)
        return self.color_update(c_in, film=c_film)

    def _summarize_colors(self, z_col: Tensor, batch: int) -> Tensor:
        height, width = z_col.shape[-2], z_col.shape[-1]
        z_view = z_col.view(
            batch, self.num_colors, self.color_channels, height, width
        )
        return torch.cat((z_view.mean(dim=1), z_view.amax(dim=1)), dim=1)

    def _main_delta(
        self,
        state_plus_msg: Tensor,
        msg: Tensor,
        sensory: Tensor,
        col_summary: Tensor | None,
    ) -> Tensor:
        film = self.film_proj(msg.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        if col_summary is not None:
            perceived = torch.cat(
                (self.perception(state_plus_msg), sensory, col_summary), dim=1
            )
        else:
            perceived = torch.cat((self.perception(state_plus_msg), sensory), dim=1)
        return msg + self.update(perceived, film=film)

    def _step_coupled_det(
        self,
        state: Tensor,
        z_col: Tensor,
        col_summary: Tensor,
        keys: Tensor,
        values: Tensor,
        sensory: Tensor,
        col_sensory: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        rate = self.firing_rate
        msg = torch.tanh(self.cross_read.read_message(state, keys, values))
        state_plus_msg = state + msg
        c_delta = self._color_delta(
            z_col, col_summary, state_plus_msg, msg, col_sensory
        )
        z_next = z_col + (c_delta if rate == 1.0 else c_delta * rate)
        summary_next = self._summarize_colors(z_next, state.shape[0])
        m_delta = self._main_delta(state_plus_msg, msg, sensory, summary_next)
        state_next = state + (m_delta if rate == 1.0 else m_delta * rate)
        return state_next, z_next, summary_next

    def _step_main_det(
        self,
        state: Tensor,
        col_summary: Tensor | None,
        keys: Tensor,
        values: Tensor,
        sensory: Tensor,
    ) -> Tensor:
        rate = self.firing_rate
        msg = torch.tanh(self.cross_read.read_message(state, keys, values))
        m_delta = self._main_delta(state + msg, msg, sensory, col_summary)
        return state + (m_delta if rate == 1.0 else m_delta * rate)

    def forward_with_colors(
        self,
        input_grids: Tensor,
        rule_program: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Run T_lat steps -> ([B, H*W, C_active], [B, H*W, C, C_color] | None)."""
        batch, height, width = input_grids.shape
        dtype = rule_program.dtype
        x_oh = F.one_hot(input_grids.long(), self.num_colors).permute(0, 3, 1, 2)
        x_oh_d = x_oh.to(dtype)
        coords = coordinate_features(
            height, width, device=input_grids.device, dtype=dtype
        )
        # Keep original input and geometry clamped at every recurrent step.
        sensory = torch.cat(
            (x_oh_d, coords.unsqueeze(0).expand(batch, -1, -1, -1)), dim=1
        )

        state = F.relu(self.stem(sensory))
        keys, values = self.cross_read.project_rule(rule_program)

        z_col: Tensor | None = None
        col_sensory: Tensor | None = None
        col_summary: Tensor | None = None
        if self.color_channels > 0:
            x_col = x_oh_d.reshape(batch * self.num_colors, 1, height, width)
            coords_col = coords.unsqueeze(0).expand(
                batch * self.num_colors, -1, -1, -1
            )
            col_sensory = torch.cat((x_col, coords_col), dim=1)
            z_col = F.relu(self.color_stem(col_sensory))
            col_summary = self._summarize_colors(z_col, batch)

        deterministic = self.firing_rate == 1.0 or not self.training

        for step_idx in range(self.steps):
            do_color = (
                z_col is not None
                and col_sensory is not None
                and col_summary is not None
                and step_idx % self.color_update_every == 0
            )
            if deterministic:
                if do_color:
                    assert z_col is not None and col_sensory is not None
                    assert col_summary is not None
                    state, z_col, col_summary = self._step_coupled_det(
                        state,
                        z_col,
                        col_summary,
                        keys,
                        values,
                        sensory,
                        col_sensory,
                    )
                else:
                    state = self._step_main_det(
                        state, col_summary, keys, values, sensory
                    )
            else:
                # Odd tanh bound on msg preserves exact 0 when S_rule == 0.
                msg = torch.tanh(self.cross_read.read_message(state, keys, values))
                state_plus_msg = state + msg
                if do_color:
                    assert z_col is not None and col_sensory is not None
                    assert col_summary is not None
                    c_delta = self._color_delta(
                        z_col, col_summary, state_plus_msg, msg, col_sensory
                    )
                    z_col = z_col + apply_stochastic_mask(
                        c_delta,
                        self.firing_rate,
                        training=self.training,
                        generator=generator,
                    )
                    col_summary = self._summarize_colors(z_col, batch)

                delta = self._main_delta(state_plus_msg, msg, sensory, col_summary)
                state = state + apply_stochastic_mask(
                    delta,
                    self.firing_rate,
                    training=self.training,
                    generator=generator,
                )

        flat_state = state.flatten(2).transpose(1, 2)
        if z_col is None:
            return flat_state, None
        flat_col = (
            z_col.view(batch, self.num_colors, self.color_channels, height * width)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        return flat_state, flat_col

    def forward(
        self,
        input_grids: Tensor,
        rule_program: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Run T_lat cellular steps on [B, H, W] inputs -> [B, H*W, C_active] H."""
        return self.forward_with_colors(input_grids, rule_program, generator=generator)[
            0
        ]
