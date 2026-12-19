"""Standard academic time-series baselines (DLinear-Rank, PatchTST-Rank) for XTAI-FM V3.2.

Implements paper-grade, strictly causal Track A (`A_ohlcva`) neural sequence baselines trained
under the EXACT same cross-sectional pairwise ranking objective (`combined_v3_loss`),
`DateBatchSampler`, chronological splits, train-only standardization, seeds `(7, 19, 37)`,
and 3-seed equal-weight ensemble as `XTAI-FM R1` (`r1_date_ranking`):

1. ``DLinearRankForecaster`` (``dlinear_rank``):
   Zeng et al. (AAAI 2023) moving-average trend/seasonal series decomposition strictly inside
   the causal ``[t - lookback + 1 .. t]`` window, followed by channel-individual temporal
   linear projections and a quantile/direction multi-horizon forecast head.

2. ``PatchTSTRankForecaster`` (``patchtst_rank``):
   Nie et al. (ICLR 2023) channel-independent overlapping temporal patching with a shared
   Pre-LN Transformer encoder and causal per-window instance normalization, followed by a
   quantile/direction multi-horizon forecast head.

Strict Causality Guarantees:
- Both models operate strictly sample-by-sample over ``x[:, :, :]`` (no cross-sample mixing
  in ``forward``), so perturbing any stock ``j != i`` or any date ``t2 != t1`` leaves stock
  ``i`` on date ``t1`` bit-identical.
- Moving-average decomposition and RevIN-style normalization operate strictly within the
  causal ``[t - lookback + 1 .. t]`` window, so perturbing any bar ``> t`` leaves day-``t``
  outputs bit-identical.
- Enforces ``assert_holdout_sealed`` on all panel dates (hard-blocks dates ``> 20260924``).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from daily_k_forecast_v2.metrics import ohlc_components

from .config import (
    HORIZON,
    LOOKBACK_DEFAULT,
    MF_PANEL_96_PATH,
    MIN_STOCKS_PER_DAY,
    PANEL_512_PATH,
    PRICE_FIELDS,
    SEED_ENSEMBLE,
    TRAIN_SEEDS,
    WORKTREE_ROOT,
    assert_not_in_main_repo,
    make_canonical_prediction_frame,
    sha256_file,
    sha256_json,
    validate_prediction_schema,
    write_json,
    write_prediction_parquet,
)
from .dataset import (
    CandleWindowsV3,
    PanelV3,
    RandomWindowSampler,
    build_actuals_dict,
    prepare_panel_v3,
    split_windows_v3,
)
from .metrics import evaluate_predictions, strip_private_frames
from .model import ForecastOutput, combined_v3_loss
from .protocol import FROZEN_FOLDS
from .train import (
    TrainConfigV3,
    _FastWindowLoader,
    _make_loader,
    _prepare_shared_tensors,
    _quick_daily_spearman,
    ensemble_seed_predictions,
    resolve_device,
    set_deterministic_seed,
)
from .v32_protocol import (
    SEALED_HOLDOUT_AFTER_DATE,
    V32_BASELINES_KRONOS_DIR,
    assert_holdout_sealed,
)


# ---------------------------------------------------------------------------
# 1. Standard Academic Architectures (Track A OHLCVA -> ForecastOutput)
# ---------------------------------------------------------------------------
class _SeriesMovingAvgDecomp(nn.Module):
    """DLinear moving-average decomposition strictly inside a causal [t-L+1..t] window."""

    def __init__(self, kernel_size: int = 5) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
        self.kernel_size = int(kernel_size)
        self.pad = (self.kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=self.kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, L, F]
        if self.pad > 0:
            front = x[:, :1, :].expand(-1, self.pad, -1)
            end = x[:, -1:, :].expand(-1, self.pad, -1)
            padded = torch.cat([front, x, end], dim=1)
        else:
            padded = x
        trend = self.avg(padded.transpose(1, 2)).transpose(1, 2)
        seasonal = x - trend
        return seasonal, trend


def _build_forecast_output(raw_q: torch.Tensor, direction_logits: torch.Tensor, horizon: int) -> ForecastOutput:
    """Convert raw quantile parameters [B, H, 5, 3] into ordered [q10 <= q50 <= q90] ForecastOutput with non-negative wicks."""
    q50 = raw_q[..., 1]
    q10 = q50 - F.softplus(raw_q[..., 0])
    q90 = q50 + F.softplus(raw_q[..., 2])
    quantiles = torch.stack((q10, q50, q90), dim=-1)
    # Enforce non-negative upper/lower wicks (channels 1:3) matching SpatialSequenceForecasterV3
    quantiles = torch.cat((quantiles[:, :, :1], F.softplus(quantiles[:, :, 1:3]), quantiles[:, :, 3:]), dim=2)
    if quantiles.shape[1] != horizon or direction_logits.shape[1] != horizon:
        raise ValueError("ForecastOutput horizon mismatch")
    return ForecastOutput(quantiles=quantiles, direction_logits=direction_logits)


class DLinearRankForecaster(nn.Module):
    """Standard DLinear (Zeng et al., AAAI 2023) adapted to multi-horizon quantile + ranking output.

    Applies moving-average trend/seasonal decomposition strictly inside each ``[t-L+1..t]``
    window, followed by channel-individual temporal linear projections (vectorized via
    ``torch.einsum`` for exact mathematical equivalence with zero Python loops) and a compact
    output head producing ``ForecastOutput(quantiles=[B, H, 5, 3], direction_logits=[B, H])``.
    """

    def __init__(
        self,
        n_features: int,
        *,
        lookback: int = LOOKBACK_DEFAULT,
        horizon: int = HORIZON,
        kernel_size: int = 5,
        proj_dim: int = 8,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.kernel_size = int(kernel_size)
        self.proj_dim = int(proj_dim)
        self.hidden_dim = int(hidden_dim)

        self.decomp = _SeriesMovingAvgDecomp(kernel_size=self.kernel_size)

        # Channel-individual linear weights [F, proj_dim, L] for seasonal and trend components
        bound = 1.0 / math.sqrt(max(1, self.lookback))
        self.seasonal_weight = nn.Parameter(torch.empty(self.n_features, self.proj_dim, self.lookback))
        self.seasonal_bias = nn.Parameter(torch.zeros(self.n_features, self.proj_dim))
        self.trend_weight = nn.Parameter(torch.empty(self.n_features, self.proj_dim, self.lookback))
        self.trend_bias = nn.Parameter(torch.zeros(self.n_features, self.proj_dim))
        nn.init.uniform_(self.seasonal_weight, -bound, bound)
        nn.init.uniform_(self.trend_weight, -bound, bound)

        fused_in = self.n_features * self.proj_dim + self.n_features
        self.fuse = nn.Sequential(
            nn.LayerNorm(fused_in),
            nn.Dropout(dropout),
            nn.Linear(fused_in, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.hidden_dim),
        )
        self.quantile_head = nn.Linear(self.hidden_dim, self.horizon * 5 * 3)
        self.direction_head = nn.Linear(self.hidden_dim, self.horizon)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor | None = None) -> ForecastOutput:
        del tokens  # Standard DLinear operates purely on continuous Track A features
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor [B, L, F], got shape {tuple(x.shape)}")
        bsz, seq_len, n_feat = x.shape
        if seq_len != self.lookback or n_feat != self.n_features:
            raise ValueError(
                f"DLinearRankForecaster expected [B, {self.lookback}, {self.n_features}], got {tuple(x.shape)}"
            )

        finite_mask = torch.isfinite(x)
        x_clean = torch.where(finite_mask, x, torch.zeros_like(x))
        seasonal, trend = self.decomp(x_clean)

        # Channel-individual temporal linear projections: [B, L, F] x [F, P, L] -> [B, F, P]
        s_proj = torch.einsum("blf,fpl->bfp", seasonal, self.seasonal_weight) + self.seasonal_bias
        t_proj = torch.einsum("blf,fpl->bfp", trend, self.trend_weight) + self.trend_bias
        ch_out = (s_proj + t_proj).reshape(bsz, self.n_features * self.proj_dim)

        # Append finite availability ratio across window per channel (purely <= t)
        avail = finite_mask.to(x_clean.dtype).mean(dim=1)  # [B, F]
        hidden = self.fuse(torch.cat([ch_out, avail], dim=-1))
        raw_q = self.quantile_head(hidden).view(bsz, self.horizon, 5, 3)
        dir_logits = self.direction_head(hidden)
        return _build_forecast_output(raw_q, dir_logits, self.horizon)


class _PatchTransformerBlock(nn.Module):
    """Fast Pre-LN Transformer encoder block using native fused PyTorch SDPA."""

    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.attn_drop = float(dropout)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, self.d_model * 3)
        self.proj = nn.Linear(self.d_model, self.d_model)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, ff_dim)
        self.ff2 = nn.Linear(ff_dim, self.d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0, is_causal=False
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.drop1(self.proj(attn))
        x = x + self.drop2(self.ff2(F.gelu(self.ff1(self.norm2(x)))))
        return x


class PatchTSTRankForecaster(nn.Module):
    """Standard PatchTST (Nie et al., ICLR 2023) adapted to multi-horizon quantile + ranking output.

    Strictly channel-independent temporal patching along the causal ``[t-L+1..t]`` time axis
    (``patch_len=8, stride=8 -> 4`` exact patches covering ``lookback=32``), shared Pre-LN
    SDPA Transformer encoder applied independently to each channel, and per-channel linear
    pooling into a multi-horizon ``ForecastOutput`` head.
    """

    def __init__(
        self,
        n_features: int,
        *,
        lookback: int = LOOKBACK_DEFAULT,
        horizon: int = HORIZON,
        n_continuous: int | None = None,
        n_pattern_streams: int = 8,
        patch_len: int = 8,
        stride: int = 8,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int = 64,
        ch_out_dim: int = 8,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        use_revin: bool = True,
        encoder_chunk_size: int = 32768,
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        if self.lookback < self.patch_len:
            raise ValueError(f"lookback ({self.lookback}) must be >= patch_len ({self.patch_len})")
        self.n_patches = (self.lookback - self.patch_len) // self.stride + 1
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.ff_dim = int(ff_dim)
        self.ch_out_dim = int(ch_out_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_revin = bool(use_revin)
        self.encoder_chunk_size = int(encoder_chunk_size)

        if n_continuous is not None and 0 < int(n_continuous) < self.n_features:
            self.n_continuous = int(n_continuous)
            self.n_pattern = self.n_features - self.n_continuous
            self.n_pattern_streams = int(n_pattern_streams)
            self.pattern_stream_proj: nn.Linear | None = nn.Linear(self.n_pattern, self.n_pattern_streams)
            self.n_streams = self.n_continuous + self.n_pattern_streams
        else:
            self.n_continuous = self.n_features
            self.n_pattern = 0
            self.n_pattern_streams = 0
            self.pattern_stream_proj = None
            self.n_streams = self.n_features

        if self.use_revin:
            self.revin_weight = nn.Parameter(torch.ones(1, 1, self.n_streams))
            self.revin_bias = nn.Parameter(torch.zeros(1, 1, self.n_streams))

        # Shared channel-independent patch embedding + learnable positional encoding
        self.patch_proj = nn.Linear(self.patch_len, self.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, self.d_model))
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
        self.embed_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [_PatchTransformerBlock(self.d_model, self.n_heads, self.ff_dim, dropout=dropout) for _ in range(self.n_layers)]
        )
        self.enc_norm = nn.LayerNorm(self.d_model)

        # Shared per-channel patch flatten projection -> [B, n_streams, ch_out_dim]
        self.channel_head = nn.Linear(self.n_patches * self.d_model, self.ch_out_dim)

        fused_in = self.n_streams * self.ch_out_dim + self.n_features
        self.fuse = nn.Sequential(
            nn.LayerNorm(fused_in),
            nn.Dropout(dropout),
            nn.Linear(fused_in, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.hidden_dim),
        )
        self.quantile_head = nn.Linear(self.hidden_dim, self.horizon * 5 * 3)
        self.direction_head = nn.Linear(self.hidden_dim, self.horizon)

    def _encode_patches(self, patches: torch.Tensor) -> torch.Tensor:
        # patches: [B * S, N_patches, patch_len]
        total = patches.shape[0]
        if total <= self.encoder_chunk_size:
            h = self.embed_drop(self.patch_proj(patches) + self.pos_embed)
            for blk in self.blocks:
                h = blk(h)
            h = self.enc_norm(h)
            return self.channel_head(h.reshape(total, self.n_patches * self.d_model))

        chunks: list[torch.Tensor] = []
        for start in range(0, total, self.encoder_chunk_size):
            sub = patches[start : start + self.encoder_chunk_size]
            h = self.embed_drop(self.patch_proj(sub) + self.pos_embed)
            for blk in self.blocks:
                h = blk(h)
            h = self.enc_norm(h)
            chunks.append(self.channel_head(h.reshape(sub.shape[0], self.n_patches * self.d_model)))
        return torch.cat(chunks, dim=0)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor | None = None) -> ForecastOutput:
        del tokens  # Standard PatchTST operates purely on continuous Track A features
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor [B, L, F], got shape {tuple(x.shape)}")
        bsz, seq_len, n_feat = x.shape
        if seq_len != self.lookback or n_feat != self.n_features:
            raise ValueError(
                f"PatchTSTRankForecaster expected [B, {self.lookback}, {self.n_features}], got {tuple(x.shape)}"
            )

        finite_mask = torch.isfinite(x)
        x_clean = torch.where(finite_mask, x, torch.zeros_like(x))

        # Preserve continuous OHLCVA+context series as individual channel-independent streams;
        # pointwise-project sparse binary candlestick indicators (zero cross-time mixing).
        if self.pattern_stream_proj is not None:
            x_cont = x_clean[:, :, : self.n_continuous]
            x_pat = self.pattern_stream_proj(x_clean[:, :, self.n_continuous :])
            streams = torch.cat([x_cont, x_pat], dim=-1)  # [B, L, n_streams]
        else:
            streams = x_clean

        # Causal per-window instance normalization (RevIN) strictly over [t-L+1..t]
        if self.use_revin:
            mean = streams.mean(dim=1, keepdim=True)
            var = (streams - mean).pow(2).mean(dim=1, keepdim=True)
            std = torch.sqrt(var + 1e-2)
            x_norm = ((streams - mean) / std) * self.revin_weight + self.revin_bias
        else:
            x_norm = streams

        # Channel-independent overlapping patching: [B, L, S] -> [B, S, N_patches, patch_len]
        patches = x_norm.transpose(1, 2).unfold(dimension=-1, size=self.patch_len, step=self.stride)
        patches_flat = patches.contiguous().view(bsz * self.n_streams, self.n_patches, self.patch_len)

        ch_repr = self._encode_patches(patches_flat).view(bsz, self.n_streams * self.ch_out_dim)
        avail = finite_mask.to(x_clean.dtype).mean(dim=1)  # [B, F]
        hidden = self.fuse(torch.cat([ch_repr, avail], dim=-1))
        raw_q = self.quantile_head(hidden).view(bsz, self.horizon, 5, 3)
        dir_logits = self.direction_head(hidden)
        return _build_forecast_output(raw_q, dir_logits, self.horizon)


def build_academic_model(
    arch: str,
    *,
    n_features: int,
    n_continuous: int | None = None,
    lookback: int = LOOKBACK_DEFAULT,
    horizon: int = HORIZON,
    dropout: float = 0.1,
    d_model: int = 32,
) -> nn.Module:
    """Instantiate a registered V3.2 academic baseline architecture."""
    key = arch.lower().strip()
    if key in ("dlinear", "dlinear_rank"):
        return DLinearRankForecaster(
            n_features=n_features,
            lookback=lookback,
            horizon=horizon,
            kernel_size=5,
            proj_dim=4,
            hidden_dim=64,
            dropout=dropout,
        )
    if key in ("patchtst", "patchtst_rank"):
        return PatchTSTRankForecaster(
            n_features=n_features,
            lookback=lookback,
            horizon=horizon,
            n_continuous=n_continuous,
            n_pattern_streams=8,
            patch_len=8,
            stride=8,
            d_model=d_model,
            n_heads=4,
            n_layers=2,
            ff_dim=max(64, d_model * 2),
            ch_out_dim=8,
            hidden_dim=64,
            dropout=dropout,
            use_revin=True,
        )
    raise ValueError(f"Unknown academic baseline architecture: {arch!r}")


# ---------------------------------------------------------------------------
# 2. Equal-Objective Training & Canonical Prediction Generation (Matches R1)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AcademicBaselineConfig:
    """Training specification mirroring XTAI-FM R1 (`r1_date_ranking`) 1:1."""

    model_name: str  # "dlinear_rank" or "patchtst_rank"
    arch: str  # "dlinear_rank" or "patchtst_rank"
    track: str = "A_ohlcva"
    lookback: int = LOOKBACK_DEFAULT
    horizon: int = HORIZON
    feature_mode: str = "patterns"
    d_model: int = 32
    dropout: float = 0.1
    sampler_type: str = "date"
    batch_size: int = 256
    epochs: int = 4
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    direction_weight: float = 0.35
    use_ranking: bool = True
    ranking_weight: float = 0.5
    grad_clip: float = 1.0
    use_bf16: bool = True
    seeds: tuple[int, ...] = TRAIN_SEEDS
    num_threads: int = 4

    def to_train_cfg(self) -> TrainConfigV3:
        return TrainConfigV3(
            arm_name=self.model_name,
            track=self.track,
            lookback=self.lookback,
            horizon=self.horizon,
            d_model=self.d_model,
            backbone=self.arch,
            dropout=self.dropout,
            feature_mode=self.feature_mode,
            use_tokens=False,
            frequencies=(),
            minute_mode="none",
            min_intraday_days=0,
            sampler_type=self.sampler_type,
            batch_size=self.batch_size,
            epochs=self.epochs,
            max_steps=None,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            direction_weight=self.direction_weight,
            use_ranking=self.use_ranking,
            ranking_weight=self.ranking_weight,
            use_residual=False,
            grad_clip=self.grad_clip,
            seeds=self.seeds,
            num_threads=self.num_threads,
        )


def predict_academic_to_canonical_frame(
    model: nn.Module,
    panel: PanelV3,
    x_tensor: torch.Tensor,
    tokens_tensor: torch.Tensor,
    target_scaled_tensor: torch.Tensor,
    full_close_h5_tensor: torch.Tensor,
    base_pred_h5_tensor: torch.Tensor,
    standardizer: Any,
    eval_indices: np.ndarray,
    *,
    cfg: AcademicBaselineConfig,
    fold_id: str,
    seed: int,
    has_minute: np.ndarray | bool,
    device: torch.device,
    eval_batch_size: int = 512,
    enforce_sealed_holdout: bool = True,
) -> pd.DataFrame:
    """Run deterministic inference on ``eval_indices`` and construct canonical 63-col Parquet frame."""
    idx = np.asarray(eval_indices, dtype=np.int64)
    if enforce_sealed_holdout:
        assert_holdout_sealed(panel.rows.iloc[idx]["stock_date_int"].to_numpy(dtype=np.int64))
    date_ids = panel.rows["stock_date_int"].to_numpy(dtype=np.int64)
    ds = CandleWindowsV3(
        x_tensor,
        tokens_tensor,
        target_scaled_tensor,
        full_close_h5_tensor,
        base_pred_h5_tensor,
        date_ids,
        idx,
        cfg.lookback,
    )
    eval_sampler = RandomWindowSampler(len(ds), batch_size=eval_batch_size, shuffle=False, seed=seed)
    loader = _FastWindowLoader(ds, eval_sampler)

    model.eval()
    amp_enabled = bool(cfg.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported() and "patchtst" in cfg.arch.lower())
    q_parts: list[np.ndarray] = []
    p_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for xb, _, _, _, _, _, _ in loader:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(xb.to(device, non_blocking=True))
            q_parts.append(out.quantiles.float().cpu().numpy())
            p_parts.append(out.direction_logits.float().sigmoid().cpu().numpy())

    q_scaled = np.concatenate(q_parts, axis=0).astype(np.float64)
    p_up = np.concatenate(p_parts, axis=0).astype(np.float64)
    q_full = q_scaled * standardizer.target_scale.astype(np.float64)[None, :, :, None]

    if not np.isfinite(q_full).all() or not np.isfinite(p_up).all():
        raise RuntimeError(f"Non-finite predictions emitted for {cfg.model_name} fold={fold_id} seed={seed}")

    median = q_full[..., 1]
    preds: dict[str, np.ndarray] = {}
    for step in range(cfg.horizon):
        comps = ohlc_components(median[:, step])
        for j, field_name in enumerate(PRICE_FIELDS):
            preds[f"h{step + 1}_pred_{field_name}_log_relative"] = comps[:, j]
        preds[f"h{step + 1}_p_up"] = p_up[:, step]
        preds[f"h{step + 1}_close_q10_log_relative"] = q_full[:, step, 3, 0]
        preds[f"h{step + 1}_close_q90_log_relative"] = q_full[:, step, 3, 2]

    score_primary = q_full[:, cfg.horizon - 1, 3, 1].astype(np.float64, copy=False)
    keys = panel.rows.iloc[idx][["stock_code", "stock_date_int"]].rename(columns={"stock_date_int": "stock_date"})
    actuals = build_actuals_dict(panel, idx, horizon=cfg.horizon)
    hm = has_minute if isinstance(has_minute, (bool, np.bool_)) else np.asarray(has_minute, dtype=bool)[idx]
    return make_canonical_prediction_frame(
        keys=keys,
        actuals=actuals,
        predictions=preds,
        score_primary=score_primary,
        model_name=cfg.model_name,
        track=cfg.track,
        fold_id=fold_id,
        seed=int(seed),
        has_minute=hm,
    )


def train_academic_baseline_single_seed(
    panel: PanelV3,
    *,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    valid_asof_indices: np.ndarray,
    test_asof_indices: np.ndarray,
    cfg: AcademicBaselineConfig,
    fold_id: str,
    seed: int,
    out_dir: Path,
    has_minute: np.ndarray | bool = False,
    device: torch.device | None = None,
    resume: bool = True,
    data_fingerprint: str = "",
    precomputed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train one deterministic seed of an academic baseline with exact R1 objective & checkpointing."""
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_holdout_sealed(panel.rows["stock_date_int"].to_numpy(dtype=np.int64))

    dev = device if device is not None else resolve_device("auto")
    torch.set_num_threads(cfg.num_threads)
    torch.set_float32_matmul_precision("high")

    tag = f"{cfg.model_name}__{fold_id}__seed{int(seed)}"
    ckpt_path = out_dir / "checkpoints" / f"{tag}.pt"
    meta_path = out_dir / "checkpoints" / f"{tag}_meta.json"
    valid_pred_path = out_dir / "predictions" / f"{tag}_valid.parquet"
    test_pred_path = out_dir / "predictions" / f"{tag}_test.parquet"

    config_payload = {
        "cfg": asdict(cfg),
        "fold_id": fold_id,
        "seed": int(seed),
        "n_train": int(len(train_indices)),
        "n_valid": int(len(valid_indices)),
        "n_valid_asof": int(len(valid_asof_indices)),
        "n_test_asof": int(len(test_asof_indices)),
        "train_idx_hash": sha256_json(
            [int(train_indices[0]), int(train_indices[-1]), int(len(train_indices)), int(train_indices.sum())]
        ),
        "data_fingerprint": data_fingerprint,
    }
    config_hash = sha256_json(config_payload)

    if resume and ckpt_path.exists() and meta_path.exists() and valid_pred_path.exists() and test_pred_path.exists():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing_meta.get("config_hash") == config_hash:
                validate_prediction_schema(pd.read_parquet(test_pred_path), strict=True)
                validate_prediction_schema(pd.read_parquet(valid_pred_path), strict=True)
                return existing_meta
        except Exception:
            pass

    t0 = time.perf_counter()
    set_deterministic_seed(seed)

    train_cfg = cfg.to_train_cfg()
    pack = (
        precomputed
        if precomputed is not None
        else _prepare_shared_tensors(
            panel,
            train_indices=train_indices,
            cfg=train_cfg,
            side_features=None,
            oof_bundle=None,
            device=dev,
        )
    )
    feat_names = pack["feat_names"]
    n_cont = int(pack["n_cont"])
    standardizer = pack["standardizer"]
    x_tensor = pack["x_tensor"]
    tokens_tensor = pack["tokens_tensor"]
    target_scaled_tensor = pack["target_scaled_tensor"]
    full_close_h5_tensor = pack["full_close_h5_tensor"]
    base_pred_h5_tensor = pack["base_pred_h5_tensor"]
    date_ids_all = panel.rows["stock_date_int"].to_numpy(dtype=np.int64)

    set_deterministic_seed(seed)
    model = build_academic_model(
        cfg.arch,
        n_features=len(feat_names),
        n_continuous=n_cont,
        lookback=cfg.lookback,
        horizon=cfg.horizon,
        dropout=cfg.dropout,
        d_model=cfg.d_model,
    ).to(dev)
    param_count = int(sum(p.numel() for p in model.parameters()))

    train_ds = CandleWindowsV3(
        x_tensor,
        tokens_tensor,
        target_scaled_tensor,
        full_close_h5_tensor,
        base_pred_h5_tensor,
        date_ids_all,
        train_indices,
        cfg.lookback,
    )
    valid_ds = CandleWindowsV3(
        x_tensor,
        tokens_tensor,
        target_scaled_tensor,
        full_close_h5_tensor,
        base_pred_h5_tensor,
        date_ids_all,
        valid_indices,
        cfg.lookback,
    )

    pin = dev.type == "cuda"
    train_loader, train_sampler = _make_loader(
        train_ds, sampler_type=cfg.sampler_type, batch_size=cfg.batch_size, shuffle=True, seed=seed, pin_memory=pin
    )
    val_sampler_type = "date" if cfg.use_ranking else "random"
    valid_loader, _ = _make_loader(
        valid_ds,
        sampler_type=val_sampler_type,
        batch_size=max(cfg.batch_size, 512),
        shuffle=False,
        seed=seed,
        pin_memory=pin,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    h5_close_scale = float(standardizer.target_scale[cfg.horizon - 1, 3])
    amp_enabled = bool(cfg.use_bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported() and "patchtst" in cfg.arch.lower())

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_step = 0
    global_step = 0

    for epoch in range(1, cfg.epochs + 1):
        train_sampler.set_epoch(epoch - 1)
        model.train(True)
        tr_total_t = torch.zeros((), dtype=torch.float64, device=dev)
        tr_forecast_t = torch.zeros((), dtype=torch.float64, device=dev)
        tr_ranking_t = torch.zeros((), dtype=torch.float64, device=dev)
        tr_count = 0

        for xb, _, yb, full_h5, base_h5, d_ids, _ in train_loader:
            if xb.device != dev:
                xb = xb.to(dev, non_blocking=True)
                yb = yb.to(dev, non_blocking=True)
                full_h5 = full_h5.to(dev, non_blocking=True)
                base_h5 = base_h5.to(dev, non_blocking=True)
                d_ids = d_ids.to(dev, non_blocking=True)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(xb)
            out_fp32 = ForecastOutput(quantiles=out.quantiles.float(), direction_logits=out.direction_logits.float())
            loss_bd = combined_v3_loss(
                out_fp32,
                yb,
                full_h5,
                base_h5,
                d_ids,
                target_scale_h5_close=h5_close_scale,
                resid_scale_h5=None,
                use_residual=False,
                use_ranking=cfg.use_ranking,
                ranking_weight=cfg.ranking_weight,
                direction_weight=cfg.direction_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss_bd.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            global_step += 1

            bsz = int(len(yb))
            tr_total_t.add_(loss_bd.total.detach().to(torch.float64) * bsz)
            tr_forecast_t.add_(loss_bd.forecast.to(torch.float64) * bsz)
            tr_ranking_t.add_(loss_bd.ranking.to(torch.float64) * bsz)
            tr_count += bsz

        model.train(False)
        val_total = 0.0
        val_forecast = 0.0
        val_ranking = 0.0
        val_count = 0
        val_scores_list: list[np.ndarray] = []
        val_targets_list: list[np.ndarray] = []
        val_dates_list: list[np.ndarray] = []

        with torch.inference_mode():
            for xb, _, yb, full_h5, base_h5, d_ids, _ in valid_loader:
                if xb.device != dev:
                    xb = xb.to(dev, non_blocking=True)
                    yb = yb.to(dev, non_blocking=True)
                    full_h5 = full_h5.to(dev, non_blocking=True)
                    base_h5 = base_h5.to(dev, non_blocking=True)
                    d_ids = d_ids.to(dev, non_blocking=True)
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    out = model(xb)
                out_fp32 = ForecastOutput(quantiles=out.quantiles.float(), direction_logits=out.direction_logits.float())
                loss_bd = combined_v3_loss(
                    out_fp32,
                    yb,
                    full_h5,
                    base_h5,
                    d_ids,
                    target_scale_h5_close=h5_close_scale,
                    resid_scale_h5=None,
                    use_residual=False,
                    use_ranking=cfg.use_ranking,
                    ranking_weight=cfg.ranking_weight,
                    direction_weight=cfg.direction_weight,
                )
                bsz = int(len(yb))
                val_total += float(loss_bd.total.item()) * bsz
                val_forecast += float(loss_bd.forecast.item()) * bsz
                val_ranking += float(loss_bd.ranking.item()) * bsz
                val_count += bsz

                pred_score = out.quantiles[:, -1, 3, 1].float().cpu().numpy() * h5_close_scale
                val_scores_list.append(pred_score)
                val_targets_list.append(full_h5.float().cpu().numpy())
                val_dates_list.append(d_ids.cpu().numpy())

        ep_tr_loss = float(tr_total_t.item()) / max(1, tr_count)
        ep_val_loss = val_total / max(1, val_count)
        ep_val_ic = _quick_daily_spearman(
            np.concatenate(val_dates_list),
            np.concatenate(val_scores_list),
            np.concatenate(val_targets_list),
        )
        history.append(
            {
                "epoch": int(epoch),
                "global_step": int(global_step),
                "train_loss": float(ep_tr_loss),
                "train_forecast_loss": float(tr_forecast_t.item()) / max(1, tr_count),
                "train_ranking_loss": float(tr_ranking_t.item()) / max(1, tr_count),
                "val_loss": float(ep_val_loss),
                "val_forecast_loss": float(val_forecast / max(1, val_count)),
                "val_ranking_loss": float(val_ranking / max(1, val_count)),
                "val_h5_rank_ic": ep_val_ic,
            }
        )
        if math.isfinite(ep_val_loss) and ep_val_loss < best_val_loss:
            best_val_loss = ep_val_loss
            best_epoch = int(epoch)
            best_step = int(global_step)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError(f"{tag} failed to produce a finite validation loss")

    model.load_state_dict(best_state)
    valid_frame = predict_academic_to_canonical_frame(
        model,
        panel,
        x_tensor,
        tokens_tensor,
        target_scaled_tensor,
        full_close_h5_tensor,
        base_pred_h5_tensor,
        standardizer,
        valid_asof_indices,
        cfg=cfg,
        fold_id=fold_id,
        seed=seed,
        has_minute=has_minute,
        device=dev,
    )
    test_frame = predict_academic_to_canonical_frame(
        model,
        panel,
        x_tensor,
        tokens_tensor,
        target_scaled_tensor,
        full_close_h5_tensor,
        base_pred_h5_tensor,
        standardizer,
        test_asof_indices,
        cfg=cfg,
        fold_id=fold_id,
        seed=seed,
        has_minute=has_minute,
        device=dev,
    )

    valid_sha = write_prediction_parquet(valid_frame, valid_pred_path)
    test_sha = write_prediction_parquet(test_frame, test_pred_path)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    staging_ckpt = ckpt_path.with_suffix(".pt.partial")
    torch.save(
        {
            "state_dict": best_state,
            "arch": cfg.arch,
            "n_features": len(feat_names),
            "standardizer": standardizer.to_dict(),
            "cfg": asdict(cfg),
            "fold_id": fold_id,
            "seed": int(seed),
            "config_hash": config_hash,
        },
        staging_ckpt,
    )
    staging_ckpt.replace(ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2) if dev.type == "cuda" else 0.0
    elapsed_sec = round(time.perf_counter() - t0, 3)

    meta = {
        "model_name": cfg.model_name,
        "arch": cfg.arch,
        "track": cfg.track,
        "fold_id": fold_id,
        "seed": int(seed),
        "config_hash": config_hash,
        "device": str(dev),
        "parameters": param_count,
        "n_features": int(len(feat_names)),
        "train_rows": int(len(train_indices)),
        "valid_rows": int(len(valid_indices)),
        "valid_asof_rows": int(len(valid_asof_indices)),
        "test_asof_rows": int(len(test_asof_indices)),
        "total_optimizer_steps": int(global_step),
        "best_epoch": int(best_epoch),
        "best_step": int(best_step),
        "best_val_loss": float(best_val_loss),
        "selection_criterion": "min_val_total_loss",
        "elapsed_seconds": float(elapsed_sec),
        "peak_vram_mb": float(peak_vram_mb),
        "standardizer_fit_rows": int(standardizer.fit_row_count),
        "standardizer_fit_max_date": int(standardizer.fit_max_date_int),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "valid_prediction_path": str(valid_pred_path),
        "valid_prediction_sha256": valid_sha,
        "test_prediction_path": str(test_pred_path),
        "test_prediction_sha256": test_sha,
        "cfg": asdict(cfg),
        "epochs": history,
    }
    write_json(meta_path, meta)
    return meta


def train_academic_baseline_multiseed(
    panel: PanelV3,
    *,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    valid_asof_indices: np.ndarray,
    test_asof_indices: np.ndarray,
    cfg: AcademicBaselineConfig,
    fold_id: str,
    out_dir: Path,
    has_minute: np.ndarray | bool = False,
    device: torch.device | None = None,
    resume: bool = True,
    data_fingerprint: str = "",
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
) -> dict[str, Any]:
    """Train all seeds in ``cfg.seeds`` and emit equal-weight ensemble canonical Parquets + metrics."""
    dev = device if device is not None else resolve_device("auto")
    seed_metas: list[dict[str, Any]] = []
    valid_frames: list[pd.DataFrame] = []
    test_frames: list[pd.DataFrame] = []

    shared_pack: dict[str, Any] | None = None
    try:
        for seed in cfg.seeds:
            tag = f"{cfg.model_name}__{fold_id}__seed{int(seed)}"
            need_compute = not (
                resume
                and (out_dir / "checkpoints" / f"{tag}.pt").exists()
                and (out_dir / "checkpoints" / f"{tag}_meta.json").exists()
                and (out_dir / "predictions" / f"{tag}_valid.parquet").exists()
                and (out_dir / "predictions" / f"{tag}_test.parquet").exists()
            )
            if need_compute and shared_pack is None:
                shared_pack = _prepare_shared_tensors(
                    panel,
                    train_indices=train_indices,
                    cfg=cfg.to_train_cfg(),
                    side_features=None,
                    oof_bundle=None,
                    device=dev,
                )
            meta = train_academic_baseline_single_seed(
                panel,
                train_indices=train_indices,
                valid_indices=valid_indices,
                valid_asof_indices=valid_asof_indices,
                test_asof_indices=test_asof_indices,
                cfg=cfg,
                fold_id=fold_id,
                seed=int(seed),
                out_dir=out_dir,
                has_minute=has_minute,
                device=dev,
                resume=resume,
                data_fingerprint=data_fingerprint,
                precomputed=shared_pack,
            )
            seed_metas.append(meta)
            valid_frames.append(pd.read_parquet(meta["valid_prediction_path"]))
            test_frames.append(pd.read_parquet(meta["test_prediction_path"]))
    finally:
        if shared_pack is not None:
            shared_pack.clear()
            del shared_pack
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    ens_valid = ensemble_seed_predictions(
        valid_frames, model_name=cfg.model_name, track=cfg.track, fold_id=fold_id, seed=SEED_ENSEMBLE
    )
    ens_test = ensemble_seed_predictions(
        test_frames, model_name=cfg.model_name, track=cfg.track, fold_id=fold_id, seed=SEED_ENSEMBLE
    )

    ens_valid_path = out_dir / "predictions" / f"{cfg.model_name}__{fold_id}__ensemble_valid.parquet"
    ens_test_path = out_dir / "predictions" / f"{cfg.model_name}__{fold_id}__ensemble_test.parquet"
    ens_valid_sha = write_prediction_parquet(ens_valid, ens_valid_path)
    ens_test_sha = write_prediction_parquet(ens_test, ens_test_path)

    per_seed_test_ic: dict[str, float | None] = {}
    for meta, tf in zip(seed_metas, test_frames):
        ev_s = evaluate_predictions(tf, min_stocks_per_day=min_stocks_per_day)
        per_seed_test_ic[str(meta["seed"])] = ev_s["primary_rank_ic"]["mean_rank_ic"]

    ev_val = evaluate_predictions(ens_valid, min_stocks_per_day=min_stocks_per_day)
    ev_test = evaluate_predictions(ens_test, min_stocks_per_day=min_stocks_per_day)

    return {
        "model_name": cfg.model_name,
        "arch": cfg.arch,
        "track": cfg.track,
        "fold_id": fold_id,
        "seeds": [int(s) for s in cfg.seeds],
        "seed_runs": seed_metas,
        "per_seed_test_rank_ic": per_seed_test_ic,
        "ensemble_valid_path": str(ens_valid_path),
        "ensemble_valid_sha256": ens_valid_sha,
        "ensemble_test_path": str(ens_test_path),
        "ensemble_test_sha256": ens_test_sha,
        "ensemble_valid_metrics": strip_private_frames(ev_val),
        "ensemble_test_metrics": strip_private_frames(ev_test),
        "total_optimizer_steps_per_seed": [int(m["total_optimizer_steps"]) for m in seed_metas],
        "total_elapsed_seconds": round(sum(float(m["elapsed_seconds"]) for m in seed_metas), 3),
        "max_peak_vram_mb": round(max(float(m["peak_vram_mb"]) for m in seed_metas), 2),
    }


def run_academic_baselines_suite(
    *,
    out_dir: Path = V32_BASELINES_KRONOS_DIR / "academic_baselines",
    universes: Sequence[str] = ("panel_96_v2", "panel_512_fixed"),
    models: Sequence[str] = ("dlinear_rank", "patchtst_rank"),
    seeds: tuple[int, ...] = TRAIN_SEEDS,
    device: str = "auto",
    resume: bool = True,
) -> dict[str, Any]:
    """Run DLinear-Rank and PatchTST-Rank on panel_96_v2 (fold_2026) and FULL panel_512_fixed (3 folds)."""
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)

    folds_by_id = {f["fold_id"]: f for f in FROZEN_FOLDS}
    universe_specs: dict[str, dict[str, Any]] = {
        "panel_96_v2": {
            "source_path": MF_PANEL_96_PATH,
            "folds": ["fold_2026"],
            "epochs": 4,
            "batch_size": 256,
        },
        "panel_512_fixed": {
            "source_path": PANEL_512_PATH,
            "folds": ["fold_2024", "fold_2025", "fold_2026"],
            "epochs": 3,
            "batch_size": 2048,
        },
    }

    summary_path = out_dir / "academic_baselines_summary.json"
    if resume and summary_path.exists():
        try:
            suite_results = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            suite_results = {}
    else:
        suite_results = {}
    suite_results.setdefault("suite", "v32_academic_sequence_baselines")
    suite_results["device"] = str(dev)
    suite_results["sealed_holdout_after_date"] = SEALED_HOLDOUT_AFTER_DATE
    suite_results.setdefault("universes", {})

    for uname in universes:
        if uname not in universe_specs:
            raise ValueError(f"Unsupported universe for academic baselines: {uname!r}")
        spec = universe_specs[uname]
        src_path = Path(spec["source_path"])
        src_sha = sha256_file(src_path)
        panel_cache = (
            WORKTREE_ROOT
            / "tmp"
            / "daily_k_forecast_v3"
            / "_panel_cache"
            / f"panel512_{src_sha[:16]}_20160104_{SEALED_HOLDOUT_AFTER_DATE}.pkl"
        )
        if uname == "panel_512_fixed" and panel_cache.is_file():
            with panel_cache.open("rb") as f:
                panel = pickle.load(f)
            print(f"[academic_baselines] loaded cached panel_512_fixed ({len(panel.rows):,} rows)", flush=True)
        else:
            panel = prepare_panel_v3(
                src_path,
                end_date=SEALED_HOLDOUT_AFTER_DATE,
                horizon=HORIZON,
            )
        assert_holdout_sealed(panel.rows["stock_date_int"].to_numpy(dtype=np.int64))

        u_out = out_dir / uname
        u_entry = suite_results["universes"].setdefault(
            uname,
            {
                "source_path": str(src_path),
                "source_sha256": src_sha,
                "panel_audit": panel.audit,
                "folds": {},
            },
        )
        for fid in spec["folds"]:
            f_spec = folds_by_id[fid]
            splits = split_windows_v3(
                panel,
                lookback=LOOKBACK_DEFAULT,
                train_end=f_spec["train_end"],
                valid_end=f_spec["valid_end"],
                test_end=f_spec["test_end"],
            )
            f_entry = u_entry["folds"].setdefault(fid, {"splits_audit": splits.audit, "models": {}})
            f_entry["splits_audit"] = splits.audit
            f_entry.setdefault("models", {})
            for mname in models:
                # Keep PatchTST below 1.2 GB VRAM (zero WDDM paging on 8GB RTX 4070) while
                # preserving complete-date DateBatchSampler grouping (1 full date per batch on panel_512).
                bs = 512 if (uname == "panel_512_fixed" and mname == "patchtst_rank") else int(spec["batch_size"])
                cfg = AcademicBaselineConfig(
                    model_name=mname,
                    arch=mname,
                    batch_size=bs,
                    epochs=int(spec["epochs"]),
                    seeds=seeds,
                )
                print(
                    f"[academic_baselines] {uname} | {fid} | {mname} | "
                    f"train={len(splits.train_indices)} valid={len(splits.valid_indices)} "
                    f"test_asof={len(splits.test_asof_indices)} epochs={cfg.epochs} bs={cfg.batch_size}",
                    flush=True,
                )
                res = train_academic_baseline_multiseed(
                    panel,
                    train_indices=splits.train_indices,
                    valid_indices=splits.valid_indices,
                    valid_asof_indices=splits.valid_asof_indices,
                    test_asof_indices=splits.test_asof_indices,
                    cfg=cfg,
                    fold_id=fid,
                    out_dir=u_out / fid,
                    device=dev,
                    resume=resume,
                    data_fingerprint=src_sha,
                )
                test_ic = res["ensemble_test_metrics"]["primary_rank_ic"]["mean_rank_ic"]
                val_ic = res["ensemble_valid_metrics"]["primary_rank_ic"]["mean_rank_ic"]
                print(
                    f"  -> DONE {uname}/{fid}/{mname}: val_IC={val_ic} test_IC={test_ic} "
                    f"per_seed={res['per_seed_test_rank_ic']} elapsed={res['total_elapsed_seconds']}s "
                    f"vram={res['max_peak_vram_mb']}MB",
                    flush=True,
                )
                f_entry["models"][mname] = res
            u_entry["folds"][fid] = f_entry
        suite_results["universes"][uname] = u_entry
        write_json(out_dir / "academic_baselines_summary.json", suite_results)

    write_json(out_dir / "academic_baselines_summary.json", suite_results)
    return suite_results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run V3.2 DLinear-Rank and PatchTST-Rank baselines.")
    parser.add_argument("--out-dir", type=Path, default=V32_BASELINES_KRONOS_DIR / "academic_baselines")
    parser.add_argument("--universes", nargs="+", default=["panel_96_v2", "panel_512_fixed"])
    parser.add_argument("--models", nargs="+", default=["dlinear_rank", "patchtst_rank"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    run_academic_baselines_suite(
        out_dir=args.out_dir,
        universes=args.universes,
        models=args.models,
        device=args.device,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
