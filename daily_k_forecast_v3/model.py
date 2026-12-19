"""V3 spatial sequence forecaster (B0-B3 missing-tolerant modes) and cross-sectional pairwise ranking loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from daily_k_forecast_v2.model import (
    ForecastOutput,
    GatedStateSpaceScan,
    GroupedBarEncoder,
    TemporalConv,
    with_missing_mask,
)
from daily_k_forecast_v2.targets import HORIZON_TARGET_COLUMNS
from daily_k_forecast_v2.tokenize import COARSE_SIZE, FINE_SIZE

MinuteMode = Literal["none", "values", "mask_only"]


class SpatialSequenceForecasterV3(nn.Module):
    """V3 multi-horizon daily sequence forecaster matching V2 SSM geometry with strict missing tolerance.

    Modes:
      - ``minute_mode="none"`` (B0, B1, R0-R3): pure daily SSM encoder.
      - ``minute_mode="values"`` (B2): adds missing-tolerant gated projections per frequency section.
        Whenever a frequency section is completely missing (all NaN) at a timestep, its residual
        contribution is guaranteed bit-for-bit ``0.0`` (zero bias leak).
      - ``minute_mode="mask_only"`` (B3): adds a branch conditioned EXCLUSIVELY on binary
        availability flags (``torch.isfinite(section).any(-1)``), reading ZERO numerical minute
        values and yielding ``0.0`` when all minute sections are absent.
    """

    def __init__(
        self,
        n_features: int,
        horizon: int = 5,
        context_indices: Sequence[int] = (),
        pattern_indices: Sequence[int] = (),
        token_count: int = 0,
        d_model: int = 32,
        backbone: str = "ssm",
        dropout: float = 0.1,
        feature_groups: Optional[Mapping[str, Sequence[int]]] = None,
        gate_patterns: bool = False,
        frequency_sizes: Optional[Mapping[str, int]] = None,
        minute_mode: MinuteMode = "none",
    ) -> None:
        super().__init__()
        if minute_mode not in ("none", "values", "mask_only"):
            raise ValueError(f"Unknown minute_mode: {minute_mode!r}")
        self.horizon = int(horizon)
        self.n_features = int(n_features)
        self.token_count = int(token_count)
        self.d_model = int(d_model)
        self.backbone = str(backbone)
        self.minute_mode: MinuteMode = minute_mode

        if not 1 <= self.horizon <= 5 or self.n_features < 1:
            raise ValueError("Expected at least one feature and horizon in [1, 5]")

        freq_dict = dict(frequency_sizes or {})
        if minute_mode == "none" and freq_dict:
            raise ValueError("frequency_sizes must be empty when minute_mode='none'")
        if minute_mode in ("values", "mask_only") and not freq_dict:
            raise ValueError(f"frequency_sizes must be non-empty when minute_mode={minute_mode!r}")

        self.frequency_sizes = freq_dict
        self.daily_features = self.n_features - sum(freq_dict.values())
        self.base_count = self.daily_features - len(context_indices) - len(pattern_indices)
        if self.base_count < 1 or any(size < 1 for size in freq_dict.values()):
            raise ValueError("Expected positive daily base features and positive frequency sizes")
        if list(context_indices) + list(pattern_indices) != list(range(self.base_count, self.daily_features)):
            raise ValueError("Expected daily features ordered as [base, context, pattern]")

        self.pattern_start = self.base_count + len(context_indices)
        if feature_groups is None:
            if gate_patterns:
                raise ValueError("Grouped pattern gating requires feature_groups")
            self.grouped_bar = None
            self.bar = nn.Linear(self.base_count * 2, d_model)
        else:
            self.grouped_bar = GroupedBarEncoder(self.daily_features, feature_groups, d_model, gate_patterns)

        if self.token_count:
            self.coarse = nn.Embedding(self.token_count * (COARSE_SIZE + 1), 4)
            self.fine = nn.Embedding(self.token_count * (FINE_SIZE + 1), 4)
            self.token_project = nn.Linear(self.token_count * 4, d_model, bias=False)
            self.register_buffer("token_offset", torch.arange(self.token_count), persistent=False)

        if self.grouped_bar is None:
            if context_indices:
                self.context = nn.Sequential(nn.Linear(len(context_indices) * 2, d_model), nn.GELU())
            if pattern_indices:
                self.pattern = nn.Linear(len(pattern_indices) * 2, d_model, bias=False)
                self.pattern_gate = nn.Linear(d_model, d_model)
            if context_indices or pattern_indices:
                self.spatial_gate = nn.Linear(d_model * 2, d_model)

        # Frequency / minute-availability branch
        self.frequency_projections = nn.ModuleDict()
        self.frequency_gates = nn.ModuleDict()
        self.mask_projection: Optional[nn.Sequential] = None
        self.mask_gate: Optional[nn.Linear] = None

        if minute_mode == "values":
            for name, size in freq_dict.items():
                self.frequency_projections[name] = nn.Sequential(nn.Linear(size * 2, d_model), nn.GELU())
                gate = nn.Linear(d_model, 1)
                nn.init.zeros_(gate.weight)
                nn.init.constant_(gate.bias, -1.0)
                self.frequency_gates[name] = gate
        elif minute_mode == "mask_only":
            self.mask_projection = nn.Sequential(nn.Linear(len(freq_dict), d_model), nn.GELU())
            self.mask_gate = nn.Linear(d_model, 1)
            nn.init.zeros_(self.mask_gate.weight)
            nn.init.constant_(self.mask_gate.bias, -1.0)

        # Temporal backbone (exact V2 SSM geometry: dilated convs 1,2,4 + GatedStateSpaceScan)
        self.local = nn.Sequential(*(TemporalConv(d_model, dilation, dropout) for dilation in (1, 2, 4)))
        if backbone == "ssm":
            self.encoder = GatedStateSpaceScan(d_model, state_size=3, dropout=dropout)
        elif backbone == "gru":
            self.encoder = nn.GRU(d_model, d_model, batch_first=True)
        elif backbone == "transformer":
            self.encoder = nn.TransformerEncoderLayer(d_model, 4, d_model * 3, dropout, batch_first=True)
            self.position = nn.Parameter(torch.randn(512, d_model) * 0.02)
        else:
            raise ValueError(f"Unknown backbone {backbone!r}")

        self.summary = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.horizon_embedding = nn.Embedding(self.horizon, d_model)
        self.quantile_head = nn.Linear(d_model, len(HORIZON_TARGET_COLUMNS) * 3)
        self.direction_head = nn.Linear(d_model, 1)
        self.register_buffer("horizon_ids", torch.arange(self.horizon), persistent=False)

    def compute_frequency_residual(self, bar: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        """Compute frequency-branch residual with bit-exact 0.0 output whenever a section is all-missing."""
        zeros = torch.zeros_like(bar)
        if self.minute_mode == "none" or not self.frequency_sizes:
            return zeros

        sections = extra.split(tuple(self.frequency_sizes.values()), dim=-1)
        if self.minute_mode == "values":
            residual = zeros
            for (name, projection), section in zip(self.frequency_projections.items(), sections):
                available = torch.isfinite(section).any(dim=-1, keepdim=True)
                # Explicit torch.where guarantees exact 0.0 (no bias leak, no NaN gradient) when unavailable
                projected = projection(with_missing_mask(section))
                gate = self.frequency_gates[name](bar).sigmoid()
                contrib = torch.where(available, projected * gate, zeros)
                residual = residual + contrib
            return residual / (len(self.frequency_sizes) ** 0.5)

        # minute_mode == "mask_only": strictly binary presence flags, ZERO numerical minute values read
        assert self.mask_projection is not None and self.mask_gate is not None
        avail_flags = torch.cat(
            [torch.isfinite(section).any(dim=-1, keepdim=True).to(dtype=bar.dtype) for section in sections],
            dim=-1,
        )
        any_avail = avail_flags.sum(dim=-1, keepdim=True) > 0
        projected = self.mask_projection(avail_flags)
        gate = self.mask_gate(bar).sigmoid()
        return torch.where(any_avail, projected * gate, zeros)

    def encode(self, x: torch.Tensor, bins: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.n_features:
            raise ValueError(f"Expected [batch, time, {self.n_features}], got {tuple(x.shape)}")
        extra = x[..., self.daily_features :]
        daily = x[..., : self.daily_features]

        if self.grouped_bar is None:
            bar = self.bar(with_missing_mask(daily[..., : self.base_count]))
        else:
            bar = self.grouped_bar(daily)

        if self.token_count:
            if bins is None or bins.shape[-1] != self.token_count:
                raise ValueError(f"Expected fine-bin IDs with last dim {self.token_count}")
            bins_long = bins.long()
            coarse_ids = bins_long // (FINE_SIZE // COARSE_SIZE)
            coarse = self.coarse(coarse_ids + self.token_offset * (COARSE_SIZE + 1))
            fine = self.fine(bins_long + self.token_offset * (FINE_SIZE + 1))
            bar = bar + self.token_project((coarse + fine).flatten(-2))

        if self.grouped_bar is None:
            has_context = self.pattern_start > self.base_count
            if has_context:
                spatial = self.context(with_missing_mask(daily[..., self.base_count : self.pattern_start]))
            else:
                spatial = torch.zeros_like(bar)
            if self.pattern_start < self.daily_features:
                motif = self.pattern(with_missing_mask(daily[..., self.pattern_start :]))
                spatial = spatial + motif * self.pattern_gate(spatial + bar).sigmoid()
            if self.base_count < self.daily_features:
                bar = bar + spatial * self.spatial_gate(torch.cat((bar, spatial), dim=-1)).sigmoid()

        if self.frequency_sizes:
            bar = bar + self.compute_frequency_residual(bar, extra)

        sequence = self.local(bar)
        if self.backbone == "transformer":
            sequence = self.encoder(sequence + self.position[: sequence.shape[1]])
        elif self.backbone == "gru":
            sequence, _ = self.encoder(sequence)
        else:
            sequence = self.encoder(sequence)
        return sequence

    def forward(self, x: torch.Tensor, bins: torch.Tensor | None = None) -> ForecastOutput:
        sequence = self.encode(x, bins)
        last5 = sequence[:, -min(5, sequence.shape[1]) :].mean(dim=1)
        summary = self.summary(torch.cat((sequence[:, -1], sequence.mean(dim=1), last5), dim=-1))
        decoded = F.gelu(summary[:, None] + self.horizon_embedding(self.horizon_ids))
        raw = self.quantile_head(decoded).reshape(x.shape[0], self.horizon, len(HORIZON_TARGET_COLUMNS), 3)
        center, left, right = raw.unbind(-1)
        low = center - F.softplus(left)
        high = center + F.softplus(right)
        quantiles = torch.stack((low, center, high), dim=-1)
        # Upper and lower excursions (channels 1 and 2) are non-negative; open gap, close return, delta vol are signed
        quantiles = torch.cat(
            (quantiles[:, :, :1], F.softplus(quantiles[:, :, 1:3]), quantiles[:, :, 3:]),
            dim=2,
        )
        return ForecastOutput(quantiles, self.direction_head(decoded).squeeze(-1))


def forecast_loss_v3(
    output: ForecastOutput,
    target_scaled: torch.Tensor,
    *,
    full_close_h5: torch.Tensor | None = None,
    direction_weight: float = 0.35,
) -> torch.Tensor:
    """Horizon-weighted masked pinball loss + cumulative full-return close direction BCE loss.

    When ``full_close_h5`` is supplied (e.g. residual learning in R2/R3 where ``target_scaled[:, -1, 3]``
    is a scaled residual), the H5 direction head ALWAYS targets ``full_close_h5 > 0`` (excluding flats).
    """
    valid = torch.isfinite(target_scaled)
    clean = torch.where(valid, target_scaled, torch.zeros_like(target_scaled))
    quantiles = output.quantiles.float()
    levels = quantiles.new_tensor([0.1, 0.5, 0.9])
    error = clean.unsqueeze(-1) - quantiles
    pinball = torch.maximum(levels * error, (levels - 1.0) * error).mean(dim=-1)
    weights = quantiles.new_tensor([1.0, 0.6, 0.45, 0.35, 0.3])[: target_scaled.shape[1]][None, :, None]
    pinball_loss = (pinball * valid * weights).sum() / (valid * weights).sum().clamp_min(1.0)

    # Direction target: ALWAYS full return > 0 (flat returns excluded from BCE)
    close_for_dir = clean[:, :, 3].clone()
    dir_finite = valid[:, :, 3].clone()
    if full_close_h5 is not None:
        h5_fin = torch.isfinite(full_close_h5)
        close_for_dir[:, -1] = torch.where(h5_fin, full_close_h5.float(), torch.zeros_like(close_for_dir[:, -1]))
        dir_finite[:, -1] = h5_fin

    direction_valid = dir_finite & close_for_dir.ne(0.0)
    bce = F.binary_cross_entropy_with_logits(
        output.direction_logits.float(),
        close_for_dir.gt(0.0).float(),
        reduction="none",
    )
    direction_weights = weights.squeeze(-1) * direction_valid
    dir_loss = (bce * direction_weights).sum() / direction_weights.sum().clamp_min(1.0)
    return pinball_loss + float(direction_weight) * dir_loss


def cross_sectional_pairwise_ranking_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    date_ids: torch.Tensor,
    *,
    score_scale: float = 1.0,
    tie_eps: float = 0.0,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Exact within-date pairwise logistic ranking loss, equal-weighted across valid dates.

    Properties guaranteed by construction:
      - Strictly within-date: pairs are NEVER formed across distinct ``date_ids``.
      - Full ordered pairs ``(i, j)`` with ``targets[i] > targets[j] + tie_eps`` (ties excluded).
      - Permutation-invariant over stocks within each date (computed in float64).
      - Equal-weighted across dates that have at least one valid non-tied pair.
      - Safe edge cases: all-flat, single-stock, or all-missing batches return exact ``0.0``
        attached to ``scores`` (zero NaN loss, finite zero gradients).
    """
    if scores.ndim != 1 or targets.ndim != 1 or date_ids.ndim != 1:
        raise ValueError("scores, targets, and date_ids must be 1-D tensors")
    if not (len(scores) == len(targets) == len(date_ids)):
        raise ValueError("scores, targets, and date_ids must have identical length")

    safe_scores = torch.where(torch.isfinite(scores), scores, torch.zeros_like(scores))
    zero_connected = safe_scores.sum() * 0.0
    if len(scores) < 2:
        return zero_connected

    inv_scale = 1.0 / max(float(score_scale), 1e-6)
    finite_mask = torch.isfinite(scores) & torch.isfinite(targets)
    if finite_mask.sum().item() < 2:
        return zero_connected

    unique_dates = torch.unique(date_ids[finite_mask], sorted=True)
    date_losses: list[torch.Tensor] = []

    for d in unique_dates:
        idx = torch.nonzero((date_ids == d) & finite_mask, as_tuple=False).squeeze(-1)
        n_d = int(idx.numel())
        if n_d < 2:
            continue

        s_d = scores.index_select(0, idx).to(torch.float64) * inv_scale
        y_d = targets.index_select(0, idx).to(torch.float64)

        if n_d <= chunk_size:
            dy = y_d.unsqueeze(1) - y_d.unsqueeze(0)
            valid_pairs = dy > float(tie_eps)
            n_pairs = int(valid_pairs.sum().item())
            if n_pairs == 0:
                continue
            ds = s_d.unsqueeze(1) - s_d.unsqueeze(0)
            pair_losses = F.softplus(-ds[valid_pairs])
            date_losses.append(pair_losses.mean())
        else:
            # Memory-bounded exact all-pairs accumulation for large cross-sections (e.g. 5000 stocks)
            pair_loss_sum = s_d.new_zeros(())
            n_pairs_total = 0
            for start in range(0, n_d, chunk_size):
                end = min(start + chunk_size, n_d)
                dy_blk = y_d[start:end].unsqueeze(1) - y_d.unsqueeze(0)
                valid_blk = dy_blk > float(tie_eps)
                cnt = int(valid_blk.sum().item())
                if cnt == 0:
                    continue
                ds_blk = s_d[start:end].unsqueeze(1) - s_d.unsqueeze(0)
                pair_loss_sum = pair_loss_sum + F.softplus(-ds_blk[valid_blk]).sum()
                n_pairs_total += cnt
            if n_pairs_total > 0:
                date_losses.append(pair_loss_sum / float(n_pairs_total))

    if not date_losses:
        return zero_connected

    mean_loss = torch.stack(date_losses).mean()
    return mean_loss.to(dtype=scores.dtype)


@dataclass(frozen=True)
class LossBreakdown:
    total: torch.Tensor
    forecast: torch.Tensor
    ranking: torch.Tensor


def combined_v3_loss(
    output: ForecastOutput,
    target_scaled: torch.Tensor,
    full_close_h5: torch.Tensor,
    base_pred_h5: torch.Tensor,
    date_ids: torch.Tensor,
    *,
    target_scale_h5_close: float,
    resid_scale_h5: float | None = None,
    use_residual: bool = False,
    use_ranking: bool = False,
    ranking_weight: float = 0.5,
    direction_weight: float = 0.35,
) -> LossBreakdown:
    """Unified V3.0 / V3.1 objective combining pinball+direction loss with optional residual & ranking loss."""
    f_loss = forecast_loss_v3(
        output,
        target_scaled,
        full_close_h5=full_close_h5,
        direction_weight=direction_weight,
    )

    h5_q50_scaled = output.quantiles[:, -1, 3, 1].float()
    if use_residual:
        if resid_scale_h5 is None:
            raise ValueError("resid_scale_h5 is required when use_residual=True")
        deployable_score = base_pred_h5.float() + h5_q50_scaled * float(resid_scale_h5)
    else:
        deployable_score = h5_q50_scaled * float(target_scale_h5_close)

    if use_ranking and float(ranking_weight) > 0.0:
        r_loss = cross_sectional_pairwise_ranking_loss(
            deployable_score,
            full_close_h5.float(),
            date_ids,
            score_scale=float(target_scale_h5_close),
        )
        total = f_loss + float(ranking_weight) * r_loss
    else:
        r_loss = deployable_score.sum() * 0.0
        total = f_loss

    return LossBreakdown(total=total, forecast=f_loss.detach(), ranking=r_loss.detach())
