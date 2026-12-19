"""End-to-end CE-MetaNCA model coupling Meta-NCA, Active-NCA, and Hybrid Energies."""

from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import ModelConfig, TrainConfig
from .energy import (
    EnergyPotentials,
    HybridEnergyHeads,
    compute_fields,
    funnel_pseudolikelihood_loss,
)
from .nca import ActiveGridNCA, MetaRuleNCA, SupportResidualEncoder


@dataclass(frozen=True)
class AdaptationTrace:
    """Per-round adapted rule programs and normalized error gate values."""

    programs: tuple[Tensor, ...]
    error_gates: tuple[Tensor, ...]


def _repeat_rule(rule_program: Tensor, repeats: int) -> Tensor:
    """Broadcast [B, C, G, G] across `repeats` grids -> [B * repeats, C, G, G]."""
    return (
        rule_program.unsqueeze(1)
        .expand(-1, repeats, -1, -1, -1)
        .reshape(rule_program.shape[0] * repeats, *rule_program.shape[1:])
    )


def _slice_potentials(pot: EnergyPotentials, sl: slice) -> EnergyPotentials:
    """Slice a batch range out of fused EnergyPotentials."""
    return EnergyPotentials(
        unary=pot.unary[sl],
        edge_right=pot.edge_right[sl],
        edge_down=pot.edge_down[sl],
        p=pot.p[sl],
        q=pot.q[sl],
        height=pot.height,
        width=pot.width,
        edge_dr=pot.edge_dr[sl] if pot.edge_dr is not None else None,
        edge_dl=pot.edge_dl[sl] if pot.edge_dl is not None else None,
    )


class CEMetaNCA(nn.Module):
    """Coupled Energy MetaLearnNCA for episodic ARC grid reasoning."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.active_nca = ActiveGridNCA(
            num_colors=config.num_colors,
            active_channels=config.active_channels,
            color_channels=config.color_channels,
            color_update_every=config.color_update_every,
            rule_channels=config.rule_channels,
            rule_grid_size=config.rule_grid_size,
            steps=config.active_steps,
            hidden_dim=config.active_mlp_hidden,
            firing_rate=config.firing_rate,
            use_dilated_laplacian=config.use_dilated_laplacian,
            dropout=config.dropout,
        )
        self.energy_heads = HybridEnergyHeads(
            active_channels=config.active_channels,
            color_channels=config.color_channels,
            num_colors=config.num_colors,
            energy_rank=config.energy_rank,
            edge_rank=config.edge_rank,
            local_hidden=config.local_edge_hidden,
            copy_bias_init=config.copy_bias_init,
            use_diagonal_edges=config.use_diagonal_edges,
            factorized=config.v9,
        )
        self.support_encoder = SupportResidualEncoder(
            num_colors=config.num_colors,
            rule_channels=config.rule_channels,
            meta_channels=config.meta_hidden_channels,
            rule_grid_size=config.rule_grid_size,
            d_model=config.active_channels,
            color_channels=config.color_channels,
            support_steps=config.support_steps,
            region_readout=config.v9,
            hidden_dim=config.active_mlp_hidden,
            firing_rate=config.firing_rate,
            dropout=config.dropout,
        )
        self.meta_nca = MetaRuleNCA(
            rule_channels=config.rule_channels,
            meta_channels=config.meta_hidden_channels,
            grid_size=config.rule_grid_size,
            steps=config.meta_steps,
            hidden_dim=config.meta_mlp_hidden,
            firing_rate=config.firing_rate,
            dropout=config.dropout,
        )

    def empty_rule_program(
        self,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Return an all-zero rule memory [B, C_rule, G, G] for causal controls."""
        return torch.zeros(
            batch_size,
            self.config.rule_channels,
            self.config.rule_grid_size,
            self.config.rule_grid_size,
            device=device,
            dtype=dtype,
        )

    def encode_query_energy(
        self,
        query_inputs: Tensor,
        rule_program: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> EnergyPotentials:
        """Run Active-NCA once on [B, H, W] queries and emit FP32+ energy heads."""
        features, col_features = self.active_nca.forward_with_colors(
            query_inputs, rule_program, generator=generator
        )
        return self.energy_heads(
            features, query_inputs, color_features=col_features
        )

    def _support_residuals(
        self,
        support_inputs: Tensor,
        support_targets: Tensor,
        rule_program: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, EnergyPotentials]:
        """Compute O(1) analytical energy residuals on Y_s and X_s without a solver."""
        batch, shots, height, width = support_inputs.shape
        flat_x = support_inputs.reshape(batch * shots, height, width)
        flat_y = support_targets.reshape(batch * shots, height, width)
        rep_rule = _repeat_rule(rule_program, shots)

        potentials = self.encode_query_energy(flat_x, rep_rule, generator=generator)
        y_oh = F.one_hot(flat_y.long(), self.config.num_colors).to(
            potentials.unary.dtype
        )

        fields_pl = compute_fields(potentials, flat_y.flatten(1))
        fields_init = compute_fields(potentials, flat_x.flatten(1))
        flat_y_oh = y_oh.view(batch * shots, -1, self.config.num_colors)
        e_pl = (flat_y_oh - torch.softmax(-fields_pl, dim=-1)).view(
            batch, shots, height, width, self.config.num_colors
        )
        e_init = (flat_y_oh - torch.softmax(-fields_init, dim=-1)).view(
            batch, shots, height, width, self.config.num_colors
        )
        return e_pl, e_init, potentials

    def adapt_rule(
        self,
        support_inputs: Tensor,
        support_targets: Tensor,
        *,
        rounds: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, AdaptationTrace]:
        """Closed-loop support adaptation returning S_rule^(K) and round trace."""
        if rounds is not None and rounds < 0:
            raise ValueError("rounds must be nonnegative.")
        total_rounds = self.config.adaptation_rounds if rounds is None else rounds
        batch = support_inputs.shape[0]
        param_dtype = next(self.parameters()).dtype
        rule_state = self.meta_nca.initial_state(
            batch, device=support_inputs.device, dtype=param_dtype
        )
        if total_rounds == 0:
            return rule_state[:, : self.config.rule_channels], AdaptationTrace((), ())

        programs: list[Tensor] = []
        gates: list[Tensor] = []
        for _ in range(total_rounds):
            current_program = rule_state[:, : self.config.rule_channels]
            e_pl, e_init, _ = self._support_residuals(
                support_inputs, support_targets, current_program, generator=generator
            )
            stimulus, eta = self.support_encoder(
                rule_state,
                support_inputs,
                support_targets,
                e_pl,
                e_init,
                generator=generator,
            )
            rule_state = self.meta_nca(rule_state, stimulus, generator=generator)
            programs.append(rule_state[:, : self.config.rule_channels])
            gates.append(eta.detach())

        return programs[-1], AdaptationTrace(tuple(programs), tuple(gates))

    def adapt_rule_heterogeneous(
        self,
        supports: Sequence[tuple[Tensor, Tensor]],
        *,
        rounds: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, AdaptationTrace]:
        """Adapt rule memory on supports with arbitrary per-shot (H_s, W_s) shapes."""
        if not supports:
            raise ValueError("supports must contain at least one (X_s, Y_s) pair.")
        if rounds is not None and rounds < 0:
            raise ValueError("rounds must be nonnegative.")
        total_rounds = self.config.adaptation_rounds if rounds is None else rounds
        param_dtype = next(self.parameters()).dtype
        device = supports[0][0].device
        rule_state = self.meta_nca.initial_state(1, device=device, dtype=param_dtype)
        if total_rounds == 0:
            return rule_state[:, : self.config.rule_channels], AdaptationTrace((), ())

        if self.support_encoder.region_merge is not None:
            by_shape: dict[tuple[int, int], tuple[list[Tensor], list[Tensor]]] = {}
            for sx_g, sy_g in supports:
                skey = (int(sx_g.shape[-2]), int(sx_g.shape[-1]))
                if skey not in by_shape:
                    by_shape[skey] = ([], [])
                by_shape[skey][0].append(sx_g)
                by_shape[skey][1].append(sy_g)
            shape_groups = [
                (
                    torch.stack(xs, dim=0).unsqueeze(0),
                    torch.stack(ys, dim=0).unsqueeze(0),
                )
                for xs, ys in by_shape.values()
            ]
            programs: list[Tensor] = []
            gates: list[Tensor] = []
            for _ in range(total_rounds):
                cur_program = rule_state[:, : self.config.rule_channels]
                banks = []
                for sx_grp, sy_grp in shape_groups:
                    e_pl, e_init, _ = self._support_residuals(
                        sx_grp, sy_grp, cur_program, generator=generator
                    )
                    banks.append(
                        self.support_encoder.encode_support_bank(
                            sx_grp,
                            sy_grp,
                            e_pl,
                            e_init,
                            dtype=rule_state.dtype,
                            generator=generator,
                        )
                    )
                stimulus, eta = self.support_encoder.pool_joint_supports(
                    rule_state, banks
                )
                rule_state = self.meta_nca(rule_state, stimulus, generator=generator)
                programs.append(rule_state[:, : self.config.rule_channels])
                gates.append(eta.detach())
            return programs[-1], AdaptationTrace(tuple(programs), tuple(gates))

        programs = []
        gates = []
        for _ in range(total_rounds):
            cur_program = rule_state[:, : self.config.rule_channels]
            stim_parts: list[Tensor] = []
            eta_parts: list[Tensor] = []
            for sx_g, sy_g in supports:
                sx_b = sx_g.unsqueeze(0).unsqueeze(0)
                sy_b = sy_g.unsqueeze(0).unsqueeze(0)
                e_pl, e_init, _ = self._support_residuals(
                    sx_b, sy_b, cur_program, generator=generator
                )
                stim_b, eta_b = self.support_encoder(
                    rule_state, sx_b, sy_b, e_pl, e_init, generator=generator
                )
                stim_parts.append(stim_b)
                eta_parts.append(eta_b)
            stimulus = torch.stack(stim_parts, dim=0).mean(dim=0)
            eta = torch.cat(eta_parts, dim=1)
            rule_state = self.meta_nca(rule_state, stimulus, generator=generator)
            programs.append(rule_state[:, : self.config.rule_channels])
            gates.append(eta.detach())

        return programs[-1], AdaptationTrace(tuple(programs), tuple(gates))

    def forward(
        self,
        support_inputs: Tensor,
        support_targets: Tensor,
        query_inputs: Tensor,
        query_targets: Tensor,
        *,
        train_cfg: TrainConfig,
        rule_ids: tuple[str, ...] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Delegate forward() to episode_loss() so DistributedDataParallel hooks run."""
        return self.episode_loss(
            support_inputs,
            support_targets,
            query_inputs,
            query_targets,
            train_cfg=train_cfg,
            rule_ids=rule_ids,
            generator=generator,
        )

    def _compute_causal_rule_focus(
        self,
        final_pot: EnergyPotentials,
        query_inputs: Tensor,
        query_targets: Tensor,
        final_rule: Tensor,
        rule_ids: tuple[str, ...] | None,
    ) -> tuple[Tensor, Tensor]:
        """Focus meta-gradients on episodes not yet beating a mismatched rule memory."""
        batch, num_queries, height, width = query_inputs.shape
        if batch < 2:
            zero = final_pot.unary.new_zeros(())
            return zero, zero

        if rule_ids is None:
            raise ValueError("Rule contrast requires base rule IDs for each episode.")
        if len(rule_ids) != batch:
            raise ValueError("Expected one rule ID per episode.")
        bases = [rid.split("@", 1)[0] for rid in rule_ids]
        if len(set(bases)) == 1:
            zero = final_pot.unary.new_zeros(())
            return zero, zero

        # A different base is available for every row, even with repeated scales.
        wrong_idx = [
            next(
                j for j in range(i + 1, i + batch)
                if bases[j % batch] != base
            ) % batch
            for i, base in enumerate(bases)
        ]
        # Compare first query of each episode against a detached mismatched rule.
        q0_x = query_inputs[:, 0]
        q0_y = query_targets[:, 0].long().flatten(1)
        pos_u = final_pot.unary.view(batch, num_queries, height * width, -1)[:, 0]
        ell_pos = pos_u.gather(-1, q0_y.unsqueeze(-1)).squeeze(-1).mean(dim=-1)

        with torch.no_grad():
            wrong_rule = final_rule.detach()[wrong_idx]
            neg_pot = self.encode_query_energy(q0_x, wrong_rule)
            ell_neg_raw = (
                neg_pot.unary.gather(-1, q0_y.unsqueeze(-1)).squeeze(-1).mean(dim=-1)
            )
            # Bound the reference at chance and train only the correct pairing.
            ell_neg = ell_neg_raw.clamp_max(math.log(self.config.num_colors))

        focus = F.softplus(2.0 * (ell_pos - ell_neg + 0.10)).mean()
        gain = (ell_neg_raw - ell_pos.detach()).mean()
        return focus, gain

    def episode_loss(
        self,
        support_inputs: Tensor,
        support_targets: Tensor,
        query_inputs: Tensor,
        query_targets: Tensor,
        *,
        train_cfg: TrainConfig,
        rule_ids: tuple[str, ...] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute Algorithm 1 episode loss and detached on-device diagnostics."""
        if self.config.jitter_max_rounds > self.config.adaptation_rounds:
            rand_device = (
                generator.device if generator is not None else support_inputs.device
            )
            rounds = int(
                torch.randint(
                    self.config.adaptation_rounds,
                    self.config.jitter_max_rounds + 1,
                    (),
                    device=rand_device,
                    generator=generator,
                ).item()
            )
        else:
            rounds = self.config.adaptation_rounds

        final_rule, trace = self.adapt_rule(
            support_inputs, support_targets, rounds=rounds, generator=generator
        )

        # Early supervision gives the first write its own query gradient.
        supervise_indices = (0, rounds - 1) if rounds > 1 else (0,)
        weights = (0.25, 0.75) if rounds > 1 else (1.0,)

        batch, num_queries, height, width = query_inputs.shape
        flat_qx = query_inputs.reshape(batch * num_queries, height, width)
        flat_qy = query_targets.reshape(batch * num_queries, height, width)

        loss_dtype = (
            torch.float64 if final_rule.dtype == torch.float64 else torch.float32
        )
        # Fuse query rounds (and final-round supports when same HxW) in one batch.
        num_sup = len(supervise_indices)
        q_rules = [
            _repeat_rule(trace.programs[i], num_queries) for i in supervise_indices
        ]
        shots = support_inputs.shape[1]
        s_h, s_w = support_inputs.shape[-2:]
        fuse_supports = train_cfg.support_loss_weight > 0.0 and (s_h, s_w) == (
            height,
            width,
        )
        if fuse_supports:
            flat_sx = support_inputs.reshape(batch * shots, s_h, s_w)
            rep_rules = torch.cat(
                [*q_rules, _repeat_rule(final_rule, shots)], dim=0
            )
            fused_in = torch.cat([flat_qx.repeat(num_sup, 1, 1), flat_sx], dim=0)
        else:
            rep_rules = torch.cat(q_rules, dim=0)
            fused_in = flat_qx.repeat(num_sup, 1, 1)

        fused_pot = self.encode_query_energy(fused_in, rep_rules, generator=generator)

        chunk = batch * num_queries
        total_loss = flat_qx.new_zeros((), dtype=loss_dtype)
        last_stats: dict[str, Tensor] = {}

        for s_idx, weight in enumerate(weights):
            q_pot = _slice_potentials(
                fused_pot, slice(s_idx * chunk, (s_idx + 1) * chunk)
            )
            q_loss, last_stats = funnel_pseudolikelihood_loss(
                q_pot,
                flat_qx,
                flat_qy,
                direct_supervision=self.config.v9,
                bridge_weight=train_cfg.bridge_weight,
                bridge_min_rate=train_cfg.bridge_min_rate,
                bridge_max_rate=train_cfg.bridge_max_rate,
                traj_weight=train_cfg.traj_weight,
                traj_steps=train_cfg.traj_steps,
                traj_beta=train_cfg.traj_beta,
                traj_eta=train_cfg.traj_eta,
                changed_pixel_weight=train_cfg.changed_pixel_weight,
                hard_pixel_weight=train_cfg.hard_pixel_weight,
                contrastive_weight=train_cfg.contrastive_weight,
                energy_reg=train_cfg.energy_reg,
                generator=generator,
            )
            total_loss = total_loss + weight * q_loss

        if train_cfg.support_loss_weight > 0.0:
            flat_sx = support_inputs.reshape(batch * shots, s_h, s_w)
            flat_sy = support_targets.reshape(batch * shots, s_h, s_w)
            if fuse_supports:
                supp_pot = _slice_potentials(fused_pot, slice(num_sup * chunk, None))
            else:
                supp_pot = self.encode_query_energy(
                    flat_sx, _repeat_rule(final_rule, shots), generator=generator
                )
            supp_loss, _ = funnel_pseudolikelihood_loss(
                supp_pot,
                flat_sx,
                flat_sy,
                direct_supervision=self.config.v9,
                bridge_weight=train_cfg.bridge_weight,
                bridge_min_rate=train_cfg.bridge_min_rate,
                bridge_max_rate=train_cfg.bridge_max_rate,
                traj_weight=train_cfg.traj_weight,
                traj_steps=train_cfg.traj_steps,
                traj_beta=train_cfg.traj_beta,
                traj_eta=train_cfg.traj_eta,
                changed_pixel_weight=train_cfg.changed_pixel_weight,
                hard_pixel_weight=train_cfg.hard_pixel_weight,
                contrastive_weight=train_cfg.contrastive_weight,
                energy_reg=train_cfg.energy_reg,
                generator=generator,
            )
            total_loss = total_loss + train_cfg.support_loss_weight * supp_loss
        else:
            supp_loss = total_loss.new_zeros(())

        causal_gain = total_loss.new_zeros(())
        if self.config.v9 and train_cfg.rule_contrast_weight > 0.0:
            c_focus, causal_gain = self._compute_causal_rule_focus(
                q_pot, query_inputs, query_targets, final_rule, rule_ids
            )
            total_loss = total_loss + train_cfg.rule_contrast_weight * c_focus

        # Keep per-step diagnostics on device to avoid host-GPU sync stalls in training.
        stats = {
            "loss": total_loss.detach(),
            "clean_pl": last_stats["clean_pl"],
            "bridge_pl": last_stats["bridge_pl"],
            "traj_pl": last_stats["traj_pl"],
            "contrast_pl": last_stats["contrast_pl"],
            "energy_reg": last_stats["energy_reg"],
            "pl_exact": last_stats["pl_exact"],
            "traj_exact": last_stats["traj_exact"],
            "support_pl": supp_loss.detach(),
            "eta_first": trace.error_gates[0].mean(),
            "eta_final": trace.error_gates[-1].mean(),
            "rule_rms": final_rule.detach().float().square().mean().sqrt(),
        }
        if self.config.v9:
            stats["edit_bce"] = last_stats["edit_bce"]
            stats["color_nll"] = last_stats["color_nll"]
            stats["causal_nll_gain"] = causal_gain
        return total_loss, stats
