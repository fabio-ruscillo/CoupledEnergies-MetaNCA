"""Cellular automata primitives: pure 3x3 perception, Meta-NCA, and Active-NCA."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .geometry import coordinate_features, rule_coordinates


def _build_base_kernels() -> Tensor:
    """Return fixed [4, 1, 3, 3] identity, Sobel-x, Sobel-y, and Laplacian stencils."""
    identity = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    sobel_x = (
        torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
    )
    sobel_y = sobel_x.T.clone()
    laplacian = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    return torch.stack((identity, sobel_x, sobel_y, laplacian), dim=0).unsqueeze(1)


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
        return 5 if self.include_dilated_laplacian else 4

    def _forward_cuda(self, state: Tensor) -> Tensor:
        batch, channels, height, width = state.shape
        flat = state.reshape(batch * channels, 1, height, width)
        weight = self.weight.to(state.dtype)
        if self.circular:
            local = F.conv2d(F.pad(flat, (1, 1, 1, 1), mode="circular"), weight)
        else:
            local = F.conv2d(flat, weight, padding=1)
        grouped = local.view(batch, channels * 4, height, width)
        if not self.include_dilated_laplacian:
            return grouped

        lap_w = self.dilated_lap_weight.to(state.dtype)
        if self.circular:
            lap_d2 = F.conv2d(
                F.pad(flat, (2, 2, 2, 2), mode="circular"), lap_w, dilation=2
            )
        else:
            lap_d2 = F.conv2d(flat, lap_w, padding=2, dilation=2)
        return torch.cat((grouped, lap_d2.view(batch, channels, height, width)), dim=1)

    def forward(self, state: Tensor) -> Tensor:
        """Return [B, num_filters * C, H, W] perceived neighborhood features."""
        if state.is_cuda:
            return self._forward_cuda(state)

        pad_mode = "circular" if self.circular else "constant"
        p = F.pad(state, (1, 1, 1, 1), mode=pad_mode)
        tl, tc, tr = p[:, :, :-2, :-2], p[:, :, :-2, 1:-1], p[:, :, :-2, 2:]
        ml, mr = p[:, :, 1:-1, :-2], p[:, :, 1:-1, 2:]
        bl, bc, br = p[:, :, 2:, :-2], p[:, :, 2:, 1:-1], p[:, :, 2:, 2:]

        sobel_x = ((tr - tl) + 2.0 * (mr - ml) + (br - bl)) * 0.125
        sobel_y = ((bl - tl) + 2.0 * (bc - tc) + (br - tr)) * 0.125
        lap = (tc + bc + ml + mr) - 4.0 * state
        grouped = torch.stack((state, sobel_x, sobel_y, lap), dim=2).flatten(1, 2)
        if not self.include_dilated_laplacian:
            return grouped

        p2 = F.pad(state, (2, 2, 2, 2), mode=pad_mode)
        lap_d2 = (
            p2[:, :, :-4, 2:-2]
            + p2[:, :, 4:, 2:-2]
            + p2[:, :, 2:-2, :-4]
            + p2[:, :, 2:-2, 4:]
        ) - 4.0 * state
        return torch.cat((grouped, lap_d2), dim=1)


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
        """Map perceived features [B, P, H, W] to residual deltas [B, C, H, W]."""
        nhwc = perceived.permute(0, 2, 3, 1)
        hidden = F.relu(self.fc1(nhwc))
        if film is not None:
            # Bounded FiLM lets the rule gate filters without recurrent runaway.
            gamma, beta = film.permute(0, 2, 3, 1).chunk(2, dim=-1)
            hidden = (1.0 + torch.tanh(gamma)) * hidden + torch.tanh(beta)
        return self.fc2(self.drop(hidden)).permute(0, 3, 1, 2)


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


class SupportResidualEncoder(nn.Module):
    """Propagate support pairs + residuals via local 3x3 NCA steps into rule stimuli."""

    def __init__(
        self,
        num_colors: int,
        rule_channels: int,
        meta_channels: int,
        rule_grid_size: int,
        d_model: int = 32,
        support_steps: int = 6,
        hidden_dim: int = 64,
        firing_rate: float = 0.5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_colors = num_colors
        self.rule_channels = rule_channels
        self.rule_grid_size = rule_grid_size
        self.support_steps = support_steps
        self.firing_rate = firing_rate

        in_channels = 5 * num_colors + 3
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
        batch, shots, height, width = support_inputs.shape
        dtype = rule_state.dtype
        x_oh = F.one_hot(support_inputs.long(), self.num_colors).to(dtype)
        y_oh = F.one_hot(support_targets.long(), self.num_colors).to(dtype)
        diff = y_oh - x_oh

        coords = coordinate_features(
            height, width, device=rule_state.device, dtype=dtype
        )
        coords_hw = coords.permute(1, 2, 0).expand(batch, shots, height, width, 3)

        packed = torch.cat(
            (x_oh, y_oh, diff, e_pl.to(dtype), e_init.to(dtype), coords_hw), dim=-1
        )
        packed = packed.reshape(batch * shots, height, width, -1).permute(0, 3, 1, 2)
        state = F.relu(self.stem(packed))
        for _ in range(self.support_steps):
            # Keep support grids and residuals clamped at every local cellular step.
            perceived = torch.cat((self.perception(state), packed), dim=1)
            delta = self.update(perceived)
            state = state + apply_stochastic_mask(
                delta, self.firing_rate, training=self.training, generator=generator
            )

        tokens = state.flatten(2).transpose(1, 2)
        coord_tokens = coords.flatten(1).transpose(0, 1).unsqueeze(0)
        tokens = tokens + self.pos_proj(coord_tokens)

        keys = self.k_norm(self.key_proj(tokens))
        values = self.val_proj(tokens)

        # Repeat current rule state across support shots for order-invariant readout.
        r_tokens = rule_state.flatten(2).transpose(1, 2)
        r_coords = self.rule_coords.to(dtype).unsqueeze(0).expand(batch, -1, -1)
        queries = self.q_norm(
            self.cell_query(torch.cat((r_tokens, r_coords), dim=-1))
        )
        queries = (
            queries.unsqueeze(1)
            .expand(-1, shots, -1, -1)
            .reshape(batch * shots, -1, self.rule_channels)
        )

        scale = math.sqrt(self.rule_channels)
        attn = F.softmax(torch.bmm(queries, keys.transpose(1, 2)) / scale, dim=-1)
        delta_a = torch.bmm(attn, values).view(
            batch, shots, self.rule_grid_size, self.rule_grid_size, self.rule_channels
        )
        delta_a = delta_a.permute(0, 1, 4, 2, 3)

        # Scale write strength by normalized residual norm so zero error stops edits.
        max_cell_norm = math.sqrt(2.0)
        eta = (
            (e_pl.norm(dim=-1) + e_init.norm(dim=-1)) / (2.0 * max_cell_norm)
        ).mean(dim=(-2, -1))
        eta = eta.clamp(0.0, 1.0)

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
            delta = self.update(self.perception(torch.cat((state, stimulus), dim=1)))
            state = state + apply_stochastic_mask(
                delta, self.firing_rate, training=self.training, generator=generator
            )
        # Smooth odd saturation preserves 0 at empty memory while preventing |S| blowup.
        return 4.0 * torch.tanh(state / 4.0)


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

        attended = F.scaled_dot_product_attention(queries, keys, values)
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
        self.steps = steps
        self.firing_rate = firing_rate

        sensory_channels = num_colors + 3
        self.stem = nn.Conv2d(
            sensory_channels, active_channels, kernel_size=3, padding=1
        )
        self.cross_read = RuleCrossReader(
            active_channels=active_channels,
            rule_channels=rule_channels,
            rule_grid_size=rule_grid_size,
            num_heads=2,
        )
        # Zero padding preserves real ARC grid borders; 3x3 locality is default.
        self.perception = CellPerception(
            active_channels,
            circular=False,
            include_dilated_laplacian=use_dilated_laplacian,
        )
        perc_channels = (
            self.perception.num_filters * active_channels + sensory_channels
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

    def forward(
        self,
        input_grids: Tensor,
        rule_program: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Run T_lat cellular steps on [B, H, W] inputs -> [B, H*W, C_active] H."""
        batch, height, width = input_grids.shape
        dtype = rule_program.dtype
        x_oh = F.one_hot(input_grids.long(), self.num_colors).permute(0, 3, 1, 2)
        coords = coordinate_features(
            height, width, device=input_grids.device, dtype=dtype
        )
        # Keep original input and geometry clamped at every recurrent step.
        sensory = torch.cat(
            (x_oh.to(dtype), coords.unsqueeze(0).expand(batch, -1, -1, -1)), dim=1
        )

        state = F.relu(self.stem(sensory))
        keys, values = self.cross_read.project_rule(rule_program)

        for _ in range(self.steps):
            # Include rule message in delta and FiLM so rules route directional filters.
            msg = self.cross_read.read_message(state, keys, values)
            film = self.film_proj(msg.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            perceived = torch.cat((self.perception(state + msg), sensory), dim=1)
            delta = msg + self.update(perceived, film=film)
            state = state + apply_stochastic_mask(
                delta, self.firing_rate, training=self.training, generator=generator
            )

        # Smooth odd saturation bounds bilinear energy heads against recurrent spikes.
        state = 8.0 * torch.tanh(state / 8.0)
        return state.flatten(2).transpose(1, 2)
