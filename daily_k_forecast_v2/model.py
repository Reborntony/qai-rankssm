"""Spatially conditioned, direct multi-horizon candle sequence models."""

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .targets import HORIZON_TARGET_COLUMNS
from .tokenize import COARSE_SIZE, FINE_SIZE


@dataclass(frozen=True)
class ForecastOutput:
    quantiles: torch.Tensor
    direction_logits: torch.Tensor


class TemporalConv(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = 2 * dilation
        self.norm = nn.LayerNorm(width)
        self.depthwise = nn.Conv1d(width, width, 3, dilation=dilation, groups=width)
        self.mix = nn.Linear(width, width * 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        signal = F.pad(self.norm(x).transpose(1, 2), (self.pad, 0))
        return x + self.dropout(F.glu(self.mix(self.depthwise(signal).transpose(1, 2)), dim=-1))


def diagonal_scan(decay: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
    """Parallel prefix of s[t] = decay[t] * s[t-1] + update[t], with s[-1] = 0."""
    stride = 1
    while stride < decay.shape[1]:
        later = decay[:, stride:]
        update = torch.cat((update[:, :stride], update[:, stride:] + later * update[:, :-stride]), dim=1)
        decay = torch.cat((decay[:, :stride], later * decay[:, :-stride]), dim=1)
        stride *= 2
    return update


class GatedStateSpaceScan(nn.Module):
    def __init__(self, width: int, state_size: int, dropout: float) -> None:
        super().__init__()
        self.state_size = state_size
        self.input = nn.Linear(width, 2 * width * state_size)
        self.output = nn.Linear(width * state_size, width)
        self.output_gate = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.log_timescales = nn.Parameter(torch.linspace(0.69, 4.16, state_size).repeat(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        signal = self.norm(x)
        value, speed = self.input(signal).chunk(2, dim=-1)
        rate = self.log_timescales.float().neg().exp() * (0.5 + F.softplus(speed.float()))
        decay = (-rate).exp()
        state = diagonal_scan(decay, -torch.expm1(-rate) * value.float().tanh())
        return x + self.dropout(self.output(state)) * self.output_gate(signal).sigmoid()


def with_missing_mask(x: torch.Tensor) -> torch.Tensor:
    present = torch.isfinite(x)
    return torch.cat((torch.where(present, x, 0.0), ~present), dim=-1)


class GroupedBarEncoder(nn.Module):
    """Fuse same-session semantic groups before passing one vector per bar to the temporal backbone."""

    def __init__(self, n_features: int, groups: Mapping[str, Sequence[int]], width: int,
                 gate_patterns: bool) -> None:
        super().__init__()
        indices = [index for group_indices in groups.values() for index in group_indices]
        if sorted(indices) != list(range(n_features)) or any(not group for group in groups.values()):
            raise ValueError("Same-session groups must partition all input features")
        self.projections = nn.ModuleDict({
            group: nn.Linear(len(group_indices) * 2, width, bias=group != "pattern_events")
            for group, group_indices in groups.items()
        })
        for group, group_indices in groups.items():
            self.register_buffer(f"indices_{group}", torch.tensor(group_indices, dtype=torch.long), persistent=False)
        if gate_patterns and not {"trend_volatility", "price_location", "pattern_events"}.issubset(groups):
            raise ValueError("Pattern gating needs trend, price location and pattern-event groups")
        self.pattern_gate = nn.Linear(width * 2, width) if gate_patterns else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        groups = {
            group: F.gelu(projection(with_missing_mask(x.index_select(-1, getattr(self, f"indices_{group}")))))
            for group, projection in self.projections.items()
        }
        if self.pattern_gate is not None:
            context = torch.cat((groups["trend_volatility"], groups["price_location"]), dim=-1)
            groups["pattern_events"] = groups["pattern_events"] * self.pattern_gate(context).sigmoid()
        return torch.stack(tuple(groups.values())).sum(dim=0) / len(groups) ** 0.5


class SpatialSequenceForecaster(nn.Module):
    """Encode historical daily bars and jointly predict their next 1–5 successors."""

    def __init__(
        self,
        n_features: int,
        horizon: int = 5,
        context_indices: Sequence[int] = (),
        pattern_indices: Sequence[int] = (),
        token_count: int = 0,
        d_model: int = 48,
        backbone: str = "ssm",
        dropout: float = 0.1,
        feature_groups: Optional[Mapping[str, Sequence[int]]] = None,
        gate_patterns: bool = False,
        frequency_sizes: Optional[Mapping[str, int]] = None,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.n_features = n_features
        self.token_count = token_count
        self.backbone = backbone
        if not 1 <= horizon <= 5 or n_features < 1:
            raise ValueError("Expected at least one feature and horizon in [1, 5]")
        frequency_sizes = dict(frequency_sizes or {})
        self.daily_features = n_features - sum(frequency_sizes.values())
        self.base_count = self.daily_features - len(context_indices) - len(pattern_indices)
        if self.base_count < 1 or any(size < 1 for size in frequency_sizes.values()):
            raise ValueError("Expected daily features and positive frequency sizes")
        if list(context_indices) + list(pattern_indices) != list(range(self.base_count, self.daily_features)):
            raise ValueError("Expected features ordered as base, context, pattern")
        self.pattern_start = self.base_count + len(context_indices)
        if feature_groups is None:
            if gate_patterns:
                raise ValueError("Grouped pattern gating requires same-session groups")
            self.grouped_bar = None
            self.bar = nn.Linear(self.base_count * 2, d_model)
        else:
            self.grouped_bar = GroupedBarEncoder(self.daily_features, feature_groups, d_model, gate_patterns)
        if token_count:
            self.coarse = nn.Embedding(token_count * (COARSE_SIZE + 1), 4)
            self.fine = nn.Embedding(token_count * (FINE_SIZE + 1), 4)
            self.token_project = nn.Linear(token_count * 4, d_model, bias=False)
            self.register_buffer("token_offset", torch.arange(token_count), persistent=False)
        if self.grouped_bar is None:
            if context_indices:
                self.context = nn.Sequential(nn.Linear(len(context_indices) * 2, d_model), nn.GELU())
            if pattern_indices:
                self.pattern = nn.Linear(len(pattern_indices) * 2, d_model, bias=False)
                self.pattern_gate = nn.Linear(d_model, d_model)
            if context_indices or pattern_indices:
                self.spatial_gate = nn.Linear(d_model * 2, d_model)
        self.local = nn.Sequential(*(TemporalConv(d_model, dilation, dropout) for dilation in (1, 2, 4)))
        if backbone == "ssm":
            self.encoder = GatedStateSpaceScan(d_model, state_size=3, dropout=dropout)
        elif backbone == "gru":
            self.encoder = nn.GRU(d_model, d_model, batch_first=True)
        elif backbone == "transformer":
            self.encoder = nn.TransformerEncoderLayer(d_model, 4, d_model * 3, dropout, batch_first=True)
            self.position = nn.Parameter(torch.randn(512, d_model) * 0.02)
        else:
            raise ValueError(f"Unknown backbone {backbone}")
        hidden = nn.Sequential(nn.LayerNorm(d_model * 3), nn.Linear(d_model * 3, d_model), nn.GELU(), nn.Dropout(dropout))
        self.summary = hidden
        self.horizon_embedding = nn.Embedding(horizon, d_model)
        self.quantile_head = nn.Linear(d_model, len(HORIZON_TARGET_COLUMNS) * 3)
        self.direction_head = nn.Linear(d_model, 1)
        self.register_buffer("horizon_ids", torch.arange(horizon), persistent=False)
        self.frequency_sizes = frequency_sizes
        self.frequency_projections = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(size * 2, d_model), nn.GELU())
            for name, size in frequency_sizes.items()
        })
        self.frequency_gates = nn.ModuleDict({name: nn.Linear(d_model, 1) for name in frequency_sizes})
        for gate in self.frequency_gates.values():
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -1.0)

    def encode(self, x: torch.Tensor, bins: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.n_features:
            raise ValueError(f"Expected [batch, time, {self.n_features}]")
        extra = x[..., self.daily_features:]
        x = x[..., :self.daily_features]
        if self.grouped_bar is None:
            bar = self.bar(with_missing_mask(x[..., :self.base_count]))
        else:
            bar = self.grouped_bar(x)
        if self.token_count:
            if bins is None or bins.shape[-1] != self.token_count:
                raise ValueError("Expected fine-bin IDs for every token facet")
            bins = bins.long()
            coarse_ids = bins // (FINE_SIZE // COARSE_SIZE)
            coarse = self.coarse(coarse_ids + self.token_offset * (COARSE_SIZE + 1))
            fine = self.fine(bins + self.token_offset * (FINE_SIZE + 1))
            bar = bar + self.token_project((coarse + fine).flatten(-2))
        if self.grouped_bar is None:
            has_context = self.pattern_start > self.base_count
            if has_context:
                spatial = self.context(with_missing_mask(x[..., self.base_count:self.pattern_start]))
            else:
                spatial = torch.zeros_like(bar)
            if self.pattern_start < self.daily_features:
                motif = self.pattern(with_missing_mask(x[..., self.pattern_start:]))
                spatial = spatial + motif * self.pattern_gate(spatial + bar).sigmoid()
            if self.base_count < self.daily_features:
                bar = bar + spatial * self.spatial_gate(torch.cat((bar, spatial), dim=-1)).sigmoid()
        if self.frequency_sizes:
            residual = torch.zeros_like(bar)
            sections = extra.split(tuple(self.frequency_sizes.values()), dim=-1)
            for (name, projection), section in zip(self.frequency_projections.items(), sections):
                available = torch.isfinite(section).any(dim=-1, keepdim=True)
                gate = self.frequency_gates[name](bar).sigmoid() * available
                residual = residual + projection(with_missing_mask(section)) * gate
            bar = bar + residual / len(self.frequency_sizes) ** 0.5
        sequence = self.local(bar)
        if self.backbone == "transformer":
            sequence = self.encoder(sequence + self.position[:sequence.shape[1]])
        elif self.backbone == "gru":
            sequence, _ = self.encoder(sequence)
        else:
            sequence = self.encoder(sequence)
        return sequence

    def forward(self, x: torch.Tensor, bins: torch.Tensor | None = None) -> ForecastOutput:
        sequence = self.encode(x, bins)
        summary = self.summary(torch.cat((sequence[:, -1], sequence.mean(1), sequence[:, -5:].mean(1)), dim=-1))
        decoded = F.gelu(summary[:, None] + self.horizon_embedding(self.horizon_ids))
        raw = self.quantile_head(decoded).reshape(x.shape[0], self.horizon, len(HORIZON_TARGET_COLUMNS), 3)
        center, left, right = raw.unbind(-1)
        low = center - F.softplus(left)
        high = center + F.softplus(right)
        quantiles = torch.stack((low, center, high), dim=-1)
        quantiles = torch.cat((quantiles[:, :, :1], F.softplus(quantiles[:, :, 1:3]), quantiles[:, :, 3:]), dim=2)
        return ForecastOutput(quantiles, self.direction_head(decoded).squeeze(-1))


def forecast_loss(output: ForecastOutput, target: torch.Tensor, direction_weight: float = 0.35) -> torch.Tensor:
    """Horizon-weighted masked pinball loss and cumulative close-direction loss."""
    valid = torch.isfinite(target)
    clean = torch.where(valid, target, 0.0)
    quantiles = output.quantiles.float()
    levels = quantiles.new_tensor([0.1, 0.5, 0.9])
    error = clean.unsqueeze(-1) - quantiles
    pinball = torch.maximum(levels * error, (levels - 1) * error).mean(-1)
    weights = quantiles.new_tensor([1.0, 0.6, 0.45, 0.35, 0.3])[:target.shape[1]][None, :, None]
    loss = (pinball * valid * weights).sum() / (valid * weights).sum().clamp_min(1)
    close = clean[:, :, 3]
    direction_valid = valid[:, :, 3] & close.ne(0)
    bce = F.binary_cross_entropy_with_logits(output.direction_logits.float(), close.gt(0).float(), reduction="none")
    direction_weights = weights.squeeze(-1) * direction_valid
    return loss + direction_weight * (bce * direction_weights).sum() / direction_weights.sum().clamp_min(1)
