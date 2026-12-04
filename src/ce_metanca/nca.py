"""Cellular automata primitives: perception, Meta-NCA writer, and Active-NCA reader."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .geometry import coordinate_features, rule_coordinates


def build_perception_kernels() -> Tensor:
    """Return fixed [4, 1, 3, 3] identity, Sobel-x, Sobel-y, and Laplacian filters."""
    identity = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    sobel_x = (
        torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
    )
    sobel_y = sobel_x.T.clone()
    laplacian = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    return torch.stack((identity, sobel_x, sobel_y, laplacian), dim=0).unsqueeze(1)


class CellPerception(nn.Module):
    """Apply fixed differential filters depthwise to every channel of a 2D state."""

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

        base = build_perception_kernels()
        # Repeat per channel so depthwise conv2d keeps each channel independent.
        self.register_buffer(
            "weight", base.repeat(in_channels, 1, 1, 1), persistent=False
        )
        if include_dilated_laplacian:
            self.register_buffer(
                "dilated_lap_weight",
                base[3:4].repeat(in_channels, 1, 1, 1),
                persistent=False,
            )

    @property
    def num_filters(self) -> int:
        return 5 if self.include_dilated_laplacian else 4

    def forward(self, state: Tensor) -> Tensor:
        """Return [B, num_filters * C, H, W] perceived neighborhood features."""
        weight = self.weight.to(state.dtype)
        if self.circular:
            local = F.conv2d(
                F.pad(state, (1, 1, 1, 1), mode="circular"),
                weight,
                groups=self.in_channels,
            )
        else:
            # Native zero padding avoids allocating an extra padded tensor per step.
            local = F.conv2d(state, weight, padding=1, groups=self.in_channels)
        # Reorder [B, C, 4, H, W] -> [B, 4*C, H, W] so per-channel filters stay grouped.
        grouped = local.view(
            state.shape[0], self.in_channels, 4, state.shape[2], state.shape[3]
        ).flatten(1, 2)
        if not self.include_dilated_laplacian:
            return grouped

        # Dilated Laplacian (d=2) halves signal traversal time across ARC grids.
        lap_w = self.dilated_lap_weight.to(state.dtype)
        if self.circular:
            lap_d2 = F.conv2d(
                F.pad(state, (2, 2, 2, 2), mode="circular"),
                lap_w,
                groups=self.in_channels,
                dilation=2,
            )
        else:
            lap_d2 = F.conv2d(
                state, lap_w, padding=2, groups=self.in_channels, dilation=2
            )
        return torch.cat((grouped, lap_d2), dim=1)


class CellularUpdateBlock(nn.Module):
    """Pointwise 1x1 two-layer residual MLP shared across all cells."""

    def __init__(
        self,
        perc_channels: int,
        hidden_channels: int,
        out_channels: int,
        *,
        init_scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(perc_channels, hidden_channels, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False)
        if init_scale == 0.0:
            # Zero output weights preserve identity transitions at initialization.
            nn.init.zeros_(self.fc2.weight)
        else:
            nn.init.normal_(self.fc2.weight, mean=0.0, std=init_scale)

    def forward(self, perceived: Tensor) -> Tensor:
        """Map perceived features [B, P, H, W] to residual state deltas [B, C, H, W]."""
        return self.fc2(F.relu(self.fc1(perceived)))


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
    """Map support pairs and energy residuals into error-gated rule stimuli."""

    def __init__(
        self,
        num_colors: int,
        rule_channels: int,
        meta_channels: int,
        rule_grid_size: int,
        d_model: int = 32,
    ) -> None:
        super().__init__()
        self.num_colors = num_colors
        self.rule_channels = rule_channels
        self.rule_grid_size = rule_grid_size

        in_channels = 5 * num_colors + 3
        self.stem = nn.Conv2d(in_channels, d_model, kernel_size=3, padding=1)
        self.pos_proj = nn.Linear(3, d_model)
        self.cell_query = nn.Linear(rule_channels + meta_channels + 2, rule_channels)
        self.key_proj = nn.Linear(d_model, rule_channels)
        self.val_proj = nn.Linear(d_model, rule_channels)
        # Cache fixed rule lattice coordinates once to avoid per-round reallocation.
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

        # Concatenate grids and analytical residuals to locate both edits and failures.
        packed = torch.cat(
            (x_oh, y_oh, diff, e_pl.to(dtype), e_init.to(dtype), coords_hw), dim=-1
        )
        packed = packed.reshape(batch * shots, height, width, -1).permute(0, 3, 1, 2)
        tokens = F.relu(self.stem(packed)).flatten(2).transpose(1, 2)
        coord_tokens = coords.flatten(1).transpose(0, 1).unsqueeze(0)
        tokens = tokens + self.pos_proj(coord_tokens)

        keys = self.key_proj(tokens)
        values = self.val_proj(tokens)

        # Repeat current rule state across support shots for order-invariant readout.
        r_tokens = rule_state.flatten(2).transpose(1, 2)
        r_coords = self.rule_coords.to(dtype).unsqueeze(0).expand(batch, -1, -1)
        queries = self.cell_query(torch.cat((r_tokens, r_coords), dim=-1))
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
        steps: int = 4,
        hidden_dim: int = 128,
        firing_rate: float = 0.5,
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
        steps: int = 8,
        hidden_dim: int = 64,
        firing_rate: float = 0.5,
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
        # Zero padding preserves real ARC grid borders instead of wrapping objects.
        self.perception = CellPerception(
            active_channels, circular=False, include_dilated_laplacian=True
        )
        perc_channels = (
            self.perception.num_filters * active_channels + sensory_channels
        )
        self.update = CellularUpdateBlock(
            perc_channels, hidden_dim, active_channels, init_scale=0.0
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
            # Include rule message in delta so step-0 gradients reach the rule writer.
            msg = self.cross_read.read_message(state, keys, values)
            perceived = torch.cat((self.perception(state + msg), sensory), dim=1)
            delta = msg + self.update(perceived)
            state = state + apply_stochastic_mask(
                delta, self.firing_rate, training=self.training, generator=generator
            )

        return state.flatten(2).transpose(1, 2)
