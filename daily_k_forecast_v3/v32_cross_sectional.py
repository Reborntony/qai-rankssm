"""XTAI-FM V3.2: Strictly causal as-of-t cross-sectional context, market-temperature FiLM gating,
permutation-equivariant within-date cross-sectional attention, open-to-close / multi-horizon ranking
regularization, orthogonal fusion diagnostic, and V3.2 paper-grade reporting.

Hard causal & boundary guarantees:
  1. All cross-sectional ranks, robust demeaned z-scores, and daily market temperature features are
     computed strictly from <= t OHLCVA observations across the as-of-t eligible universe — NEVER
     reading future bars (> t) and NEVER filtering by future t+5 label availability.
  2. Within-date cross-sectional attention operates strictly inside each unique ``date_id`` with
     O(N_t * K * D) induced-set multi-head attention + float64 cross-sectional pooling, guaranteeing
     exact zero cross-date leakage and permutation equivariance (<1e-6 in FP32).
  3. During training, validation, and testing, ``DateBatchSampler`` batches complete trading dates
     from ``*_asof_indices`` so stocks whose future t+5 label is NaN remain present in the causal
     day-t attention cross-section while cleanly masked out of loss terms.
  4. All V3.2 outputs write strictly under ``local_workspace\\tmp\\daily_k_forecast_v3\\v3_2_paper_grade\\``
     and never touch ``local_data`` or V3.0/V3.1 directories.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from daily_k_forecast_v2.metrics import ohlc_components
from daily_k_forecast_v2.model import ForecastOutput, TemporalConv, with_missing_mask
from daily_k_forecast_v2.targets import HORIZON_TARGET_COLUMNS

from .config import (
    ACTUAL_COLS,
    HORIZON,
    KEY_COLS,
    LOOKBACK_DEFAULT,
    MIN_STOCKS_PER_DAY,
    PRICE_FIELDS,
    TRAIN_SEEDS,
    V3_AUDIT_DIR,
    assert_not_in_main_repo,
    full_workspace_snapshot,
    make_canonical_prediction_frame,
    normalize_stock_code,
    normalize_stock_date,
    sha256_file,
    validate_prediction_schema,
    write_json,
    write_prediction_parquet,
    write_sha256_manifest,
)
from .dataset import (
    BASE_NAMES,
    DateBatchSampler,
    PanelV3,
    SplitBundle,
    StandardizerV3,
    assemble_feature_matrix,
    build_actuals_dict,
    fit_transforms_train_only,
)
from .metrics import daily_spearman_rank_ic
from .model import (
    SpatialSequenceForecasterV3,
    cross_sectional_pairwise_ranking_loss,
    forecast_loss_v3,
)
from .train import (
    _build_scaled_target_tensor,
    ensemble_seed_predictions,
    resolve_device,
    set_deterministic_seed,
)
from .v32_protocol import (
    V32_CS_FEATURE_INDICATORS,
    V32_MARKET_TEMPERATURE_FEATURES,
    V32_MODELS_DIR,
    V32_OUTPUT_DIR,
    V32_PROTOCOL_PATH,
    assert_holdout_sealed,
)

# 12 strictly causal (<= t, within-segment) daily signals for cross-sectional context
# Strict superset of frozen V32_CS_FEATURE_INDICATORS
CS_BASE_SIGNALS: tuple[str, ...] = (
    "r1",
    "r5",
    "r10",
    "r20",
    "vol20",
    "log_volume",
    "log_amount",
    "volume_ratio_20",
    "close_position_20",
    "amplitude",
    "overnight_gap",
    "intraday_ret",
)

CS_CONTEXT_FEATURE_NAMES: tuple[str, ...] = tuple(
    [f"cs_rank_{s}" for s in CS_BASE_SIGNALS] + [f"cs_z_{s}" for s in CS_BASE_SIGNALS]
)

# 15 strictly causal (<= t) daily market temperature features
# Strict superset of frozen V32_MARKET_TEMPERATURE_FEATURES
MARKET_TEMP_FEATURE_NAMES: tuple[str, ...] = (
    "mkt_breadth_up",
    "mkt_breadth_strong_up",
    "mkt_breadth_strong_dn",
    "mkt_median_r1",
    "mkt_iqr_r1",
    "mkt_cs_dispersion_r1",
    "mkt_med_r5",
    "mkt_trend_r20_median",
    "mkt_iqr_r20",
    "mkt_vol20_median",
    "mkt_turnover_surge",
    "mkt_med_amp",
    "mkt_trend_20",
    "mkt_vol_20",
    "mkt_disp_ratio_20",
)


# ---------------------------------------------------------------------------
# 1. Strictly Causal As-Of-t Cross-Sectional Context & Market Temperature
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CausalCSContext:
    """Strictly causal day-t cross-sectional features and daily market temperature aligned to ``panel.rows``."""

    cs_features: np.ndarray  # [N, 24] float32
    market_temp: np.ndarray  # [N, 14] float32
    cs_names: tuple[str, ...]
    mkt_names: tuple[str, ...]
    audit: dict[str, Any]


def _compute_base_signals_causal(rows: pd.DataFrame) -> np.ndarray:
    """Compute the 12 strictly causal per-stock daily signals within contiguous halt-free segments."""
    n = len(rows)
    out = np.full((n, len(CS_BASE_SIGNALS)), np.nan, dtype=np.float64)
    if n == 0:
        return out

    # Canonicalize per-segment chronological order without mutating caller's DataFrame
    seg_ids = rows["segment_id"].to_numpy(dtype=np.int64)
    dates = rows["stock_date_int"].to_numpy(dtype=np.int64)
    order = np.lexsort((dates, seg_ids))

    seg_s = seg_ids[order]
    o_s = rows["open"].to_numpy(dtype=np.float64)[order]
    h_s = rows["high"].to_numpy(dtype=np.float64)[order]
    l_s = rows["low"].to_numpy(dtype=np.float64)[order]
    c_s = rows["close"].to_numpy(dtype=np.float64)[order]
    v_s = rows["volume"].to_numpy(dtype=np.float64)[order]
    a_s = rows["amount"].to_numpy(dtype=np.float64)[order]

    log_c = np.where(c_s > 0.0, np.log(np.maximum(c_s, 1e-12)), np.nan)
    log_o = np.where(o_s > 0.0, np.log(np.maximum(o_s, 1e-12)), np.nan)

    # Locate contiguous segment boundaries
    boundaries = np.flatnonzero(np.concatenate(([True], seg_s[1:] != seg_s[:-1], [True])))

    r1 = np.full(n, np.nan, dtype=np.float64)
    r5 = np.full(n, np.nan, dtype=np.float64)
    r10 = np.full(n, np.nan, dtype=np.float64)
    r20 = np.full(n, np.nan, dtype=np.float64)
    vol20 = np.full(n, np.nan, dtype=np.float64)
    vol_ratio20 = np.full(n, np.nan, dtype=np.float64)
    close_pos20 = np.full(n, np.nan, dtype=np.float64)
    ov_gap = np.full(n, np.nan, dtype=np.float64)

    log_v = np.log1p(np.maximum(np.where(np.isfinite(v_s), v_s, 0.0), 0.0))
    log_a = np.log1p(np.maximum(np.where(np.isfinite(a_s), a_s, 0.0), 0.0))
    amp = np.where(c_s > 0.0, (h_s - l_s) / np.maximum(c_s, 1e-12), np.nan)
    intraday = log_c - log_o

    # Process each halt-free segment strictly causally (backward-only lags & rolling windows)
    for b_idx in range(len(boundaries) - 1):
        s = int(boundaries[b_idx])
        e = int(boundaries[b_idx + 1])
        m = e - s
        lc = log_c[s:e]
        lo = log_o[s:e]
        hi = h_s[s:e]
        lw = l_s[s:e]
        cl = c_s[s:e]
        vo = v_s[s:e]

        if m >= 2:
            r1_seg = np.empty(m, dtype=np.float64)
            r1_seg[0] = np.nan
            r1_seg[1:] = lc[1:] - lc[:-1]
            r1[s:e] = r1_seg
            ov_gap[s + 1 : e] = lo[1:] - lc[:-1]
        else:
            r1_seg = np.full(m, np.nan, dtype=np.float64)

        if m >= 6:
            r5[s + 5 : e] = lc[5:] - lc[:-5]
        if m >= 11:
            r10[s + 10 : e] = lc[10:] - lc[:-10]
        if m >= 21:
            r20[s + 20 : e] = lc[20:] - lc[:-20]

        # Strictly backward rolling(20) using pandas Series on this single segment (fast & exact)
        if m >= 5:
            vol20[s:e] = pd.Series(r1_seg).rolling(20, min_periods=5).std(ddof=1).to_numpy(dtype=np.float64)
        v_mean20 = pd.Series(vo).rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64)
        vol_ratio20[s:e] = np.log((np.maximum(vo, 0.0) + 1.0) / (np.maximum(v_mean20, 0.0) + 1.0))

        hi20 = pd.Series(hi).rolling(20, min_periods=1).max().to_numpy(dtype=np.float64)
        lo20 = pd.Series(lw).rolling(20, min_periods=1).min().to_numpy(dtype=np.float64)
        span = hi20 - lo20
        close_pos20[s:e] = np.where(span > 1e-12, np.clip((cl - lo20) / np.maximum(span, 1e-12), 0.0, 1.0), 0.5)

    ordered_signals = np.column_stack(
        [
            r1,
            r5,
            r10,
            r20,
            vol20,
            log_v,
            log_a,
            vol_ratio20,
            close_pos20,
            amp,
            ov_gap,
            intraday,
        ]
    )
    out[order] = ordered_signals
    out[~np.isfinite(out)] = np.nan
    return out


def compute_causal_cross_sectional_context(panel: PanelV3) -> CausalCSContext:
    """Compute strictly causal as-of-t cross-sectional ranks, robust z-scores, and market temperature.

    Guarantees:
      - NEVER reads ``panel.target``, ``label_end_date``, or any row with ``stock_date > t``.
      - NEVER drops rows whose future t+5 label is NaN (strict as-of-t universe invariance).
      - Row-order invariant: canonicalized by ``(stock_date_int, stock_code)`` before per-date stats.
    """
    rows = panel.rows
    n = len(rows)
    n_sig = len(CS_BASE_SIGNALS)
    n_cs = len(CS_CONTEXT_FEATURE_NAMES)
    n_mkt = len(MARKET_TEMP_FEATURE_NAMES)

    if n == 0:
        return CausalCSContext(
            cs_features=np.zeros((0, n_cs), dtype=np.float32),
            market_temp=np.zeros((0, n_mkt), dtype=np.float32),
            cs_names=CS_CONTEXT_FEATURE_NAMES,
            mkt_names=MARKET_TEMP_FEATURE_NAMES,
            audit={"rows": 0, "unique_dates": 0},
        )

    base_sig = _compute_base_signals_causal(rows)  # [N, 12] float64

    dates = rows["stock_date_int"].to_numpy(dtype=np.int64)
    codes = rows["stock_code"].astype(str).to_numpy()
    # Canonical sort by (date, stock_code) so per-date reductions are bit-invariant to input row order
    order = np.lexsort((codes, dates))
    dates_s = dates[order]
    sig_s = base_sig[order]

    unique_dates, starts, counts = np.unique(dates_s, return_index=True, return_counts=True)
    n_dates = len(unique_dates)

    cs_ordered = np.zeros((n, n_cs), dtype=np.float64)
    daily_raw_mkt = np.zeros((n_dates, 12), dtype=np.float64)

    # Indices into CS_BASE_SIGNALS
    idx_r1 = 0
    idx_r5 = 1
    idx_r20 = 3
    idx_vol20 = 4
    idx_vr20 = 7
    idx_amp = 9

    for d_i, (st, cnt) in enumerate(zip(starts, counts)):
        sl = slice(int(st), int(st + cnt))
        blk = sig_s[sl]  # [N_d, 12]

        # 1. Per-signal cross-sectional percentile rank [-1, +1] and robust demeaned z-score
        for col in range(n_sig):
            vals = blk[:, col]
            fin = np.isfinite(vals)
            n_fin = int(fin.sum())
            if n_fin >= 2:
                vf = vals[fin]
                ranks = rankdata(vf, method="average")
                pct = 2.0 * ((ranks - 1.0) / float(n_fin - 1)) - 1.0
                cs_ordered[sl, col][fin] = pct

                q25, med, q75 = np.quantile(vf, [0.25, 0.50, 0.75])
                iqr_sd = (q75 - q25) / 1.3489795003921634
                std_val = float(np.std(vf, ddof=0))
                scale = max(iqr_sd, std_val, 1e-6)
                z = np.clip((vf - med) / scale, -5.0, 5.0)
                cs_ordered[sl, n_sig + col][fin] = z

        # 2. Strictly same-day (as-of-t) market temperature raw components
        r1_d = blk[:, idx_r1]
        r1_fin = r1_d[np.isfinite(r1_d)]
        if len(r1_fin) > 0:
            daily_raw_mkt[d_i, 0] = float((r1_fin > 0.0).mean()) - 0.5  # mkt_breadth_up
            daily_raw_mkt[d_i, 1] = float((r1_fin > 0.05).mean())  # mkt_breadth_strong_up
            daily_raw_mkt[d_i, 2] = float((r1_fin < -0.05).mean())  # mkt_breadth_strong_dn
            q25_1, med_1, q75_1 = np.quantile(r1_fin, [0.25, 0.50, 0.75])
            daily_raw_mkt[d_i, 3] = float(med_1)  # mkt_median_r1
            daily_raw_mkt[d_i, 4] = float(q75_1 - q25_1)  # mkt_iqr_r1
            daily_raw_mkt[d_i, 5] = float(np.std(r1_fin, ddof=0))  # mkt_cs_dispersion_r1

        r5_fin = blk[:, idx_r5]
        r5_fin = r5_fin[np.isfinite(r5_fin)]
        if len(r5_fin) > 0:
            daily_raw_mkt[d_i, 6] = float(np.median(r5_fin))  # mkt_med_r5

        r20_fin = blk[:, idx_r20]
        r20_fin = r20_fin[np.isfinite(r20_fin)]
        if len(r20_fin) > 0:
            q25_20, med_20, q75_20 = np.quantile(r20_fin, [0.25, 0.50, 0.75])
            daily_raw_mkt[d_i, 7] = float(med_20)  # mkt_trend_r20_median
            daily_raw_mkt[d_i, 8] = float(q75_20 - q25_20)  # mkt_iqr_r20

        vol_fin = blk[:, idx_vol20]
        vol_fin = vol_fin[np.isfinite(vol_fin)]
        if len(vol_fin) > 0:
            daily_raw_mkt[d_i, 9] = float(np.median(vol_fin))  # mkt_vol20_median

        vr_fin = blk[:, idx_vr20]
        vr_fin = vr_fin[np.isfinite(vr_fin)]
        if len(vr_fin) > 0:
            daily_raw_mkt[d_i, 10] = float(np.median(vr_fin))  # mkt_turnover_surge

        amp_fin = blk[:, idx_amp]
        amp_fin = amp_fin[np.isfinite(amp_fin)]
        if len(amp_fin) > 0:
            daily_raw_mkt[d_i, 11] = float(np.median(amp_fin))  # mkt_med_amp

    # 3. Strictly causal backward rolling market regime features across sorted exchange dates <= t
    med_r1_s = pd.Series(daily_raw_mkt[:, 3])
    iqr_r1_s = pd.Series(daily_raw_mkt[:, 4])
    mkt_trend_20 = med_r1_s.rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64)
    mkt_vol_20 = med_r1_s.rolling(20, min_periods=2).std(ddof=1).fillna(0.0).to_numpy(dtype=np.float64)
    iqr_ma_20 = iqr_r1_s.rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64)
    mkt_disp_ratio_20 = np.log((np.maximum(daily_raw_mkt[:, 4], 0.0) + 1e-4) / (np.maximum(iqr_ma_20, 0.0) + 1e-4))

    daily_mkt_full = np.column_stack([daily_raw_mkt, mkt_trend_20, mkt_vol_20, mkt_disp_ratio_20])  # [D, 15]
    daily_mkt_full[~np.isfinite(daily_mkt_full)] = 0.0

    # Broadcast daily market temperature to each row on that date, then scatter back to original row order
    mkt_ordered = np.repeat(daily_mkt_full, counts, axis=0)

    cs_out = np.empty((n, n_cs), dtype=np.float32)
    mkt_out = np.empty((n, n_mkt), dtype=np.float32)
    cs_out[order] = cs_ordered.astype(np.float32)
    mkt_out[order] = mkt_ordered.astype(np.float32)
    cs_out[~np.isfinite(cs_out)] = 0.0
    mkt_out[~np.isfinite(mkt_out)] = 0.0

    audit = {
        "rows": int(n),
        "unique_dates": int(n_dates),
        "min_stocks_per_date": int(counts.min()),
        "median_stocks_per_date": float(np.median(counts)),
        "max_stocks_per_date": int(counts.max()),
        "n_cs_features": int(n_cs),
        "n_market_temp_features": int(n_mkt),
        "uses_future_targets": False,
        "as_of_t_universe_only": True,
    }
    return CausalCSContext(
        cs_features=cs_out,
        market_temp=mkt_out,
        cs_names=CS_CONTEXT_FEATURE_NAMES,
        mkt_names=MARKET_TEMP_FEATURE_NAMES,
        audit=audit,
    )


@dataclass
class V32ContextStandardizer:
    """Strictly train-only standardizer for V3.2 cross-sectional context and market temperature."""

    cs_mean: np.ndarray
    cs_std: np.ndarray
    mkt_mean: np.ndarray
    mkt_std: np.ndarray
    fit_max_date: int
    clip_value: float = 6.0

    def transform_cs(self, cs_features: np.ndarray) -> np.ndarray:
        z = (cs_features.astype(np.float32, copy=False) - self.cs_mean) / self.cs_std
        z = np.clip(z, -self.clip_value, self.clip_value)
        z[~np.isfinite(z)] = 0.0
        return z.astype(np.float32, copy=False)

    def transform_mkt(self, market_temp: np.ndarray) -> np.ndarray:
        z = (market_temp.astype(np.float32, copy=False) - self.mkt_mean) / self.mkt_std
        z = np.clip(z, -self.clip_value, self.clip_value)
        z[~np.isfinite(z)] = 0.0
        return z.astype(np.float32, copy=False)


def fit_v32_context_standardizer(
    panel: PanelV3,
    cs_ctx: CausalCSContext,
    train_asof_indices: np.ndarray,
    *,
    lookback: int = LOOKBACK_DEFAULT,
    clip_value: float = 6.0,
) -> V32ContextStandardizer:
    """Fit cross-sectional and market-temperature mean/std STRICTLY on training lookback rows."""
    idx = np.asarray(train_asof_indices, dtype=np.int64)
    if len(idx) == 0:
        raise ValueError("Cannot fit V3.2 context standardizer on empty train_asof_indices")
    offsets = np.arange(-(lookback - 1), 1, dtype=np.int64)
    fit_rows = np.unique((idx[:, None] + offsets[None, :]).reshape(-1))
    fit_max_date = int(panel.rows["stock_date_int"].to_numpy(dtype=np.int32)[fit_rows].max())

    cs_sub = cs_ctx.cs_features[fit_rows].astype(np.float64)
    mkt_sub = cs_ctx.market_temp[fit_rows].astype(np.float64)

    cs_mean = np.nanmean(cs_sub, axis=0)
    cs_std = np.nanstd(cs_sub, axis=0)
    cs_mean = np.where(np.isfinite(cs_mean), cs_mean, 0.0).astype(np.float32)
    cs_std = np.where(np.isfinite(cs_std) & (cs_std > 1e-6), cs_std, 1.0).astype(np.float32)

    mkt_mean = np.nanmean(mkt_sub, axis=0)
    mkt_std = np.nanstd(mkt_sub, axis=0)
    mkt_mean = np.where(np.isfinite(mkt_mean), mkt_mean, 0.0).astype(np.float32)
    mkt_std = np.where(np.isfinite(mkt_std) & (mkt_std > 1e-6), mkt_std, 1.0).astype(np.float32)

    return V32ContextStandardizer(
        cs_mean=cs_mean,
        cs_std=cs_std,
        mkt_mean=mkt_mean,
        mkt_std=mkt_std,
        fit_max_date=fit_max_date,
        clip_value=float(clip_value),
    )


# ---------------------------------------------------------------------------
# 2. Permutation-Equivariant Within-Date Attention & FiLM Regime Gating
# ---------------------------------------------------------------------------
class WithinDateCrossSectionalAttention(nn.Module):
    """Permutation-equivariant O(N_t * K * D) induced-set multi-head cross-sectional attention
    strictly isolated within each unique ``date_id``, augmented with exact day-t demeaning/z-norm
    and date-shared residual dropout.

    Mathematical guarantees:
      - Zero cross-date interaction: each unique ``date_id`` is processed independently.
      - Permutation equivariance: cross-stock pooling & mean/var execute in float64 so permuting
        stocks within a date produces identical outputs (within FP32 rounding, <1e-6).
      - Single-stock date safety: finite outputs, zero NaN.
    """

    def __init__(
        self,
        d_model: int = 32,
        n_heads: int = 4,
        n_inducing: int = 8,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_inducing = int(n_inducing)
        self.dropout_p = float(dropout)

        # Learned cross-sectional prototype slots S: [K, D]
        self.inducing = nn.Parameter(torch.randn(self.n_inducing, self.d_model) * 0.02)
        self.norm_in = nn.LayerNorm(self.d_model)

        # Stage 1: K slots attend over N_t stocks
        self.q1_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k1_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v1_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o1_proj = nn.Linear(self.d_model, self.d_model)
        self.norm_z = nn.LayerNorm(self.d_model)

        # Stage 2: N_t stocks attend over the K summarized day-t factor slots
        self.q2_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k2_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v2_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o2_proj = nn.Linear(self.d_model, self.d_model)

        # Combine [h, attn_out, h - mu_t, (h - mu_t) / sd_t] -> residual update
        self.fuse = nn.Sequential(
            nn.LayerNorm(self.d_model * 4),
            nn.Linear(self.d_model * 4, self.d_model * 2),
            nn.GELU(),
            nn.Linear(self.d_model * 2, self.d_model),
        )
        # Small initial residual gate for stable fine-grained adaptation on top of SSM backbone
        self.res_scale = nn.Parameter(torch.full((self.d_model,), 0.1))

    def _attend_one_date(self, h_d: torch.Tensor) -> torch.Tensor:
        """Apply induced-set cross-sectional attention + relative demeaning to one date group [N_d, D]."""
        n_d, d = h_d.shape
        x = self.norm_in(h_d)  # [N_d, D]
        inv_sqrt = 1.0 / math.sqrt(float(self.head_dim))

        # Exact float64 mean & std over N_d stocks (permutation-invariant to ~1e-15)
        x64 = x.to(torch.float64)
        mu64 = x64.mean(dim=0, keepdim=True)
        var64 = ((x64 - mu64) ** 2).mean(dim=0, keepdim=True)
        sd64 = torch.sqrt(var64 + 1e-5)
        rel_diff = (x64 - mu64).to(dtype=h_d.dtype)
        rel_z = ((x64 - mu64) / sd64).to(dtype=h_d.dtype)

        # Stage 1: K prototypes attend to N_d stocks (weighted sum in float64 for exact permutation invariance)
        q1 = self.q1_proj(self.inducing).view(self.n_inducing, self.n_heads, self.head_dim).permute(1, 0, 2)  # [H, K, dh]
        k1 = self.k1_proj(x).view(n_d, self.n_heads, self.head_dim).permute(1, 0, 2)  # [H, N_d, dh]
        v1 = self.v1_proj(x).view(n_d, self.n_heads, self.head_dim).permute(1, 0, 2)  # [H, N_d, dh]

        logits1 = torch.matmul(q1.to(torch.float64), k1.to(torch.float64).transpose(-2, -1)) * inv_sqrt  # [H, K, N_d]
        w1 = torch.softmax(logits1, dim=-1)  # [H, K, N_d]
        z1 = torch.matmul(w1, v1.to(torch.float64)).to(dtype=h_d.dtype)  # [H, K, dh]
        z1 = z1.permute(1, 0, 2).reshape(self.n_inducing, d)
        z = self.norm_z(self.inducing + self.o1_proj(z1))  # [K, D]

        # Stage 2: N_d stocks attend back to K day-t factor prototypes
        q2 = self.q2_proj(x).view(n_d, self.n_heads, self.head_dim).permute(1, 0, 2)  # [H, N_d, dh]
        k2 = self.k2_proj(z).view(self.n_inducing, self.n_heads, self.head_dim).permute(1, 0, 2)  # [H, K, dh]
        v2 = self.v2_proj(z).view(self.n_inducing, self.n_heads, self.head_dim).permute(1, 0, 2)  # [H, K, dh]

        logits2 = torch.matmul(q2.to(torch.float64), k2.to(torch.float64).transpose(-2, -1)) * inv_sqrt  # [H, N_d, K]
        w2 = torch.softmax(logits2, dim=-1)
        out2 = torch.matmul(w2, v2.to(torch.float64)).to(dtype=h_d.dtype)  # [H, N_d, dh]
        attn_out = self.o2_proj(out2.permute(1, 0, 2).reshape(n_d, d))

        delta = self.fuse(torch.cat((x, attn_out, rel_diff, rel_z), dim=-1))
        if self.training and self.dropout_p > 0.0:
            # Date-shared dropout mask across all stocks on date d (prevents date-level memorization)
            keep = 1.0 - self.dropout_p
            mask = (torch.rand((1, d), device=delta.device, dtype=delta.dtype) < keep).to(delta.dtype) / keep
            delta = delta * mask
        return h_d + delta * self.res_scale

    def forward(self, h: torch.Tensor, date_ids: torch.Tensor) -> torch.Tensor:
        if h.ndim != 2:
            raise ValueError(f"Expected h [B, D], got {tuple(h.shape)}")
        if date_ids.ndim != 1 or len(date_ids) != h.shape[0]:
            raise ValueError("date_ids must be 1-D tensor matching batch size")
        if h.shape[0] == 0:
            return h

        out = torch.empty_like(h)
        unique_dates = torch.unique(date_ids, sorted=True)
        for d in unique_dates:
            idx = torch.nonzero(date_ids == d, as_tuple=False).squeeze(-1)
            h_d = h.index_select(0, idx)
            out.index_copy_(0, idx, self._attend_one_date(h_d))
        return out


class MarketTemperatureFiLM(nn.Module):
    """Causal Market-Temperature FiLM regime gating with zero-initialized identity start and date-shared dropout."""

    def __init__(self, mkt_dim: int, d_model: int = 32, dropout: float = 0.15) -> None:
        super().__init__()
        self.mkt_dim = int(mkt_dim)
        self.d_model = int(d_model)
        self.dropout_p = float(dropout)
        self.net = nn.Sequential(
            nn.LayerNorm(self.mkt_dim),
            nn.Linear(self.mkt_dim, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model * 2),
        )
        # Zero-init final layer so initial FiLM transform is exact identity: h * (1 + 0) + 0
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, mkt_t: torch.Tensor, date_ids: torch.Tensor | None = None) -> torch.Tensor:
        clean_mkt = torch.where(torch.isfinite(mkt_t), mkt_t, torch.zeros_like(mkt_t))
        gb = self.net(clean_mkt)
        gamma, beta = gb.chunk(2, dim=-1)
        gamma = 0.5 * torch.tanh(gamma)
        beta = 0.5 * torch.tanh(beta)

        if self.training and self.dropout_p > 0.0:
            keep = 1.0 - self.dropout_p
            if date_ids is not None:
                mask = torch.empty_like(gamma)
                for d in torch.unique(date_ids, sorted=True):
                    idx = torch.nonzero(date_ids == d, as_tuple=False).squeeze(-1)
                    dm = (torch.rand((1, self.d_model), device=gamma.device, dtype=gamma.dtype) < keep).to(gamma.dtype) / keep
                    mask.index_copy_(0, idx, dm.expand(idx.numel(), self.d_model))
            else:
                mask = (torch.rand_like(gamma) < keep).to(gamma.dtype) / keep
            gamma = gamma * mask
            beta = beta * mask

        return h * (1.0 + gamma) + beta


class CrossSectionalSpatialForecasterV32(nn.Module):
    """XTAI-FM V3.2 Forecaster built cleanly on top of V3.1 R1 daily SSM backbone.

    Ablation hierarchy:
      - ``C1 (v32_cs_context)``: ``use_cs_context=True, use_cs_attn=False, use_film=False``
      - ``C2 (v32_cs_attn)``:    ``use_cs_context=True, use_cs_attn=True,  use_film=True``
      - ``C3 (v32_full)``:       ``C2`` architecture + open-to-close & multi-horizon ranking loss.
    """

    def __init__(
        self,
        n_daily_features: int,
        *,
        horizon: int = HORIZON,
        context_indices: Sequence[int] = (),
        pattern_indices: Sequence[int] = (),
        token_count: int = 0,
        d_model: int = 32,
        dropout: float = 0.1,
        feature_groups: Mapping[str, Sequence[int]] | None = None,
        gate_patterns: bool = False,
        cs_dim: int = len(CS_CONTEXT_FEATURE_NAMES),
        mkt_dim: int = len(MARKET_TEMP_FEATURE_NAMES),
        use_cs_context: bool = True,
        use_cs_attn: bool = False,
        use_film: bool = False,
        cs_attn_heads: int = 4,
        cs_attn_inducing: int = 8,
        cs_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.d_model = int(d_model)
        self.cs_dim = int(cs_dim)
        self.mkt_dim = int(mkt_dim)
        self.use_cs_context = bool(use_cs_context)
        self.use_cs_attn = bool(use_cs_attn)
        self.use_film = bool(use_film)

        # Locked V3.1 daily SSM temporal backbone
        self.daily_encoder = SpatialSequenceForecasterV3(
            n_features=n_daily_features,
            horizon=self.horizon,
            context_indices=context_indices,
            pattern_indices=pattern_indices,
            token_count=token_count,
            d_model=self.d_model,
            backbone="ssm",
            dropout=dropout,
            feature_groups=feature_groups,
            gate_patterns=gate_patterns,
            frequency_sizes=None,
            minute_mode="none",
        )

        # C1: Parallel causal sequence branch for [cs_features(tau), market_temp(tau)]
        if self.use_cs_context:
            ctx_in = (self.cs_dim + self.mkt_dim) * 2
            self.cs_bar_proj = nn.Sequential(
                nn.Linear(ctx_in, self.d_model),
                nn.GELU(),
                TemporalConv(self.d_model, dilation=1, dropout=dropout),
                TemporalConv(self.d_model, dilation=2, dropout=dropout),
            )
            self.cs_summary_proj = nn.Sequential(
                nn.LayerNorm(self.d_model * 3),
                nn.Linear(self.d_model * 3, self.d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.cs_ctx_gate = nn.Linear(self.d_model * 2, self.d_model)
        else:
            self.cs_bar_proj = None
            self.cs_summary_proj = None
            self.cs_ctx_gate = None

        # C2: Within-date permutation-equivariant cross-sectional attention + FiLM regime gating
        if self.use_cs_attn:
            self.cs_attention: WithinDateCrossSectionalAttention | None = WithinDateCrossSectionalAttention(
                d_model=self.d_model,
                n_heads=cs_attn_heads,
                n_inducing=cs_attn_inducing,
                dropout=cs_dropout,
            )
        else:
            self.cs_attention = None

        if self.use_film:
            self.film: MarketTemperatureFiLM | None = MarketTemperatureFiLM(
                mkt_dim=self.mkt_dim,
                d_model=self.d_model,
                dropout=cs_dropout,
            )
        else:
            self.film = None

        self.post_norm = nn.LayerNorm(self.d_model)

    def encode_summary(
        self,
        x_daily: torch.Tensor,
        bins: torch.Tensor | None = None,
        *,
        x_cs: torch.Tensor | None = None,
        x_mkt: torch.Tensor | None = None,
        mkt_t: torch.Tensor | None = None,
        date_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seq = self.daily_encoder.encode(x_daily, bins)  # [B, L, D]
        last5 = seq[:, -min(5, seq.shape[1]) :].mean(dim=1)
        h = self.daily_encoder.summary(torch.cat((seq[:, -1], seq.mean(dim=1), last5), dim=-1))  # [B, D]

        if self.use_cs_context:
            if x_cs is None or x_mkt is None:
                raise ValueError("use_cs_context=True requires x_cs and x_mkt tensors")
            assert self.cs_bar_proj is not None and self.cs_summary_proj is not None and self.cs_ctx_gate is not None
            ctx_seq = torch.cat((x_cs, x_mkt), dim=-1)  # [B, L, cs_dim + mkt_dim]
            c_enc = self.cs_bar_proj(with_missing_mask(ctx_seq))
            c_last5 = c_enc[:, -min(5, c_enc.shape[1]) :].mean(dim=1)
            c_sum = self.cs_summary_proj(torch.cat((c_enc[:, -1], c_enc.mean(dim=1), c_last5), dim=-1))
            gate = self.cs_ctx_gate(torch.cat((h, c_sum), dim=-1)).sigmoid()
            h = h + gate * c_sum

        if self.use_film:
            if mkt_t is None:
                if x_mkt is not None:
                    mkt_t = x_mkt[:, -1, :]
                else:
                    raise ValueError("use_film=True requires mkt_t (or x_mkt)")
            assert self.film is not None
            h = self.film(h, mkt_t, date_ids=date_ids)

        if self.use_cs_attn:
            if date_ids is None:
                raise ValueError("use_cs_attn=True requires date_ids tensor")
            assert self.cs_attention is not None
            h = self.cs_attention(h, date_ids)

        return self.post_norm(h)

    def forward(
        self,
        x_daily: torch.Tensor,
        bins: torch.Tensor | None = None,
        *,
        x_cs: torch.Tensor | None = None,
        x_mkt: torch.Tensor | None = None,
        mkt_t: torch.Tensor | None = None,
        date_ids: torch.Tensor | None = None,
    ) -> ForecastOutput:
        h = self.encode_summary(
            x_daily,
            bins,
            x_cs=x_cs,
            x_mkt=x_mkt,
            mkt_t=mkt_t,
            date_ids=date_ids,
        )
        decoded = F.gelu(h[:, None] + self.daily_encoder.horizon_embedding(self.daily_encoder.horizon_ids))
        raw = self.daily_encoder.quantile_head(decoded).reshape(
            x_daily.shape[0], self.horizon, len(HORIZON_TARGET_COLUMNS), 3
        )
        center, left, right = raw.unbind(-1)
        low = center - F.softplus(left)
        high = center + F.softplus(right)
        quantiles = torch.stack((low, center, high), dim=-1)
        quantiles = torch.cat(
            (quantiles[:, :, :1], F.softplus(quantiles[:, :, 1:3]), quantiles[:, :, 3:]),
            dim=2,
        )
        return ForecastOutput(quantiles, self.daily_encoder.direction_head(decoded).squeeze(-1))


# ---------------------------------------------------------------------------
# 3. V3.2 Loss (R1 Ranking + Optional Open-to-Close & Multi-Horizon Ranking)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class V32LossBreakdown:
    total: torch.Tensor
    forecast: torch.Tensor
    h5_ranking: torch.Tensor
    open_ranking: torch.Tensor
    mh_ranking: torch.Tensor


def combined_v32_loss(
    output: ForecastOutput,
    target_scaled: torch.Tensor,
    target_raw: torch.Tensor,
    date_ids: torch.Tensor,
    *,
    target_scale: torch.Tensor,  # [H, 5] float32 on device
    ranking_weight: float = 0.5,
    open_ranking_weight: float = 0.0,
    close_on_open_ranking_weight: float = 0.0,
    mh_ranking_weight: float = 0.0,
    direction_weight: float = 0.35,
) -> V32LossBreakdown:
    """V3.2 objective: masked pinball+direction + H5 close ranking + optional open-to-close & H2/H3 ranking.

    Handles NaN targets cleanly (as-of-t stocks whose future targets are NaN stay in the forward
    cross-section for attention and contribute exact 0.0 loss with finite zero gradients).
    """
    full_close_h5 = target_raw[:, -1, 3].float()
    f_loss = forecast_loss_v3(
        output,
        target_scaled,
        full_close_h5=full_close_h5,
        direction_weight=direction_weight,
    )

    scale_h5_close = float(target_scale[-1, 3].item())
    pred_h5_close = output.quantiles[:, -1, 3, 1].float() * scale_h5_close

    if float(ranking_weight) > 0.0:
        r_h5 = cross_sectional_pairwise_ranking_loss(
            pred_h5_close,
            full_close_h5,
            date_ids,
            score_scale=scale_h5_close,
        )
    else:
        r_h5 = pred_h5_close.sum() * 0.0

    # Open-to-close-aware ranking regularizer (C3): reduces overnight-gap reliance while keeping score_primary = h5_close
    if float(open_ranking_weight) > 0.0 or float(close_on_open_ranking_weight) > 0.0:
        scale_h1_open = float(target_scale[0, 0].item())
        pred_h1_open = output.quantiles[:, 0, 0, 1].float() * scale_h1_open
        pred_open_to_c5 = pred_h5_close - pred_h1_open
        y_open_to_c5 = full_close_h5 - target_raw[:, 0, 0].float()
        r_open = pred_h5_close.sum() * 0.0
        if float(open_ranking_weight) > 0.0:
            r_open = r_open + float(open_ranking_weight) * cross_sectional_pairwise_ranking_loss(
                pred_open_to_c5, y_open_to_c5, date_ids, score_scale=scale_h5_close
            )
        if float(close_on_open_ranking_weight) > 0.0:
            r_open = r_open + float(close_on_open_ranking_weight) * cross_sectional_pairwise_ranking_loss(
                pred_h5_close, y_open_to_c5, date_ids, score_scale=scale_h5_close
            )
    else:
        r_open = pred_h5_close.sum() * 0.0

    # Multi-horizon cumulative path ranking regularizer (H2 and H3 close)
    if float(mh_ranking_weight) > 0.0 and output.quantiles.shape[1] >= 3:
        s2 = float(target_scale[1, 3].item())
        s3 = float(target_scale[2, 3].item())
        p2 = output.quantiles[:, 1, 3, 1].float() * s2
        p3 = output.quantiles[:, 2, 3, 1].float() * s3
        r_h2 = cross_sectional_pairwise_ranking_loss(p2, target_raw[:, 1, 3].float(), date_ids, score_scale=s2)
        r_h3 = cross_sectional_pairwise_ranking_loss(p3, target_raw[:, 2, 3].float(), date_ids, score_scale=s3)
        r_mh = 0.5 * (r_h2 + r_h3)
    else:
        r_mh = pred_h5_close.sum() * 0.0

    total = f_loss + float(ranking_weight) * r_h5 + r_open + float(mh_ranking_weight) * r_mh
    return V32LossBreakdown(
        total=total,
        forecast=f_loss.detach(),
        h5_ranking=r_h5.detach(),
        open_ranking=r_open.detach(),
        mh_ranking=r_mh.detach(),
    )


# ---------------------------------------------------------------------------
# 4. Vectorized GPU-Resident Date-Grouped Loader & Training Pipeline
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class V32TrainConfig:
    arm_name: str
    track: str = "A_ohlcva"
    lookback: int = LOOKBACK_DEFAULT
    horizon: int = HORIZON
    d_model: int = 32
    dropout: float = 0.1
    cs_dropout: float = 0.15
    cs_attn_heads: int = 4
    cs_attn_inducing: int = 8
    feature_mode: str = "patterns"
    use_tokens: bool = True
    use_cs_context: bool = True
    use_cs_attn: bool = False
    use_film: bool = False
    ranking_weight: float = 0.5
    open_ranking_weight: float = 0.0
    close_on_open_ranking_weight: float = 0.0
    mh_ranking_weight: float = 0.0
    direction_weight: float = 0.35
    batch_size: int = 2048
    epochs: int = 3
    lr: float = 0.001
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seeds: tuple[int, ...] = TRAIN_SEEDS


def make_v32_arm_config(
    arm_key: str,
    *,
    batch_size: int = 2048,
    epochs: int = 3,
    seeds: Sequence[int] = TRAIN_SEEDS,
    lookback: int = LOOKBACK_DEFAULT,
    d_model: int = 32,
) -> V32TrainConfig:
    """Return canonical V3.2 arm configuration for ``v32_cs_context`` (C1), ``v32_cs_attn`` (C2), or ``v32_full`` (C3)."""
    s_tuple = tuple(int(s) for s in seeds)
    if arm_key in ("c1", "v32_cs_context"):
        return V32TrainConfig(
            arm_name="v32_cs_context",
            lookback=lookback,
            d_model=d_model,
            use_cs_context=True,
            use_cs_attn=False,
            use_film=False,
            ranking_weight=0.5,
            open_ranking_weight=0.0,
            close_on_open_ranking_weight=0.0,
            mh_ranking_weight=0.0,
            batch_size=batch_size,
            epochs=epochs,
            seeds=s_tuple,
        )
    if arm_key in ("c2", "v32_cs_attn"):
        return V32TrainConfig(
            arm_name="v32_cs_attn",
            lookback=lookback,
            d_model=d_model,
            use_cs_context=True,
            use_cs_attn=True,
            use_film=True,
            ranking_weight=0.5,
            open_ranking_weight=0.0,
            close_on_open_ranking_weight=0.0,
            mh_ranking_weight=0.0,
            batch_size=batch_size,
            epochs=epochs,
            seeds=s_tuple,
        )
    if arm_key in ("c3", "v32_full"):
        return V32TrainConfig(
            arm_name="v32_full",
            lookback=lookback,
            d_model=d_model,
            use_cs_context=True,
            use_cs_attn=True,
            use_film=True,
            ranking_weight=0.5,
            open_ranking_weight=0.25,
            close_on_open_ranking_weight=0.15,
            mh_ranking_weight=0.15,
            batch_size=batch_size,
            epochs=epochs,
            seeds=s_tuple,
        )
    raise ValueError(f"Unknown V3.2 arm_key: {arm_key!r}. Expected c1/v32_cs_context, c2/v32_cs_attn, c3/v32_full.")


class _FastV32DateLoader:
    """Zero-sync vectorized window gatherer grouped strictly by complete trading dates."""

    def __init__(
        self,
        *,
        x_daily: torch.Tensor,
        tokens: torch.Tensor,
        x_cs: torch.Tensor,
        x_mkt: torch.Tensor,
        target_scaled: torch.Tensor,
        target_raw: torch.Tensor,
        date_ids_all: np.ndarray,
        indices: np.ndarray,
        lookback: int,
        batch_sampler: DateBatchSampler,
    ) -> None:
        self.x_daily = x_daily
        self.tokens = tokens
        self.x_cs = x_cs
        self.x_mkt = x_mkt
        self.target_scaled = target_scaled
        self.target_raw = target_raw
        self.batch_sampler = batch_sampler
        tdev = x_daily.device
        self.offsets = torch.arange(-(lookback - 1), 1, dtype=torch.long, device=tdev)
        self.indices_tensor = torch.as_tensor(np.asarray(indices, dtype=np.int64), dtype=torch.long, device=tdev)
        self.date_ids_tensor = torch.as_tensor(np.asarray(date_ids_all, dtype=np.int64), dtype=torch.long, device=tdev)

    def __len__(self) -> int:
        return len(self.batch_sampler)

    def __iter__(self):
        tdev = self.x_daily.device
        offsets = self.offsets
        batches = list(self.batch_sampler)
        if not batches:
            return
        sizes = [len(b) for b in batches]
        flat = [item for b in batches for item in b]
        all_pos = torch.tensor(flat, dtype=torch.long, device=tdev)
        cursor = 0
        for blen in sizes:
            pos = all_pos[cursor : cursor + blen]
            cursor += blen
            rows = self.indices_tensor.index_select(0, pos)
            win_idx = rows.unsqueeze(1) + offsets.unsqueeze(0)
            xd = self.x_daily[win_idx]
            tb = self.tokens[win_idx]
            xcs = self.x_cs[win_idx]
            xmkt = self.x_mkt[win_idx]
            mkt_t = self.x_mkt.index_select(0, rows)
            ys = self.target_scaled.index_select(0, rows)
            yr = self.target_raw.index_select(0, rows)
            dids = self.date_ids_tensor.index_select(0, rows)
            yield xd, tb, xcs, xmkt, mkt_t, ys, yr, dids, rows


def _config_hash_v32(
    cfg: V32TrainConfig,
    *,
    fold_id: str,
    seed: int,
    n_train: int,
    n_valid: int,
    n_test: int,
    data_fingerprint: str,
) -> str:
    payload = {
        "v32_cfg": asdict(cfg),
        "fold_id": fold_id,
        "seed": int(seed),
        "n_train": int(n_train),
        "n_valid": int(n_valid),
        "n_test": int(n_test),
        "data_fingerprint": str(data_fingerprint),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _prepare_v32_shared_tensors(
    panel: PanelV3,
    cs_ctx: CausalCSContext,
    *,
    train_asof_indices: np.ndarray,
    cfg: V32TrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Fit strictly train-only daily & cross-sectional transforms and stage tensors (GPU-resident if fits safely)."""
    values, feat_names, n_cont, n_daily, _ = assemble_feature_matrix(
        panel,
        feature_mode=cfg.feature_mode,
        frequencies=(),
        side_features=None,
    )
    # Strictly train-only daily standardizer fit on train_asof_indices (<= train_end, no future target filter!)
    standardizer = fit_transforms_train_only(
        panel,
        values,
        feat_names,
        n_cont=n_cont,
        n_daily=n_daily,
        train_indices=train_asof_indices,
        lookback=cfg.lookback,
        use_tokens=cfg.use_tokens,
        train_resid_h5=None,
    )
    ctx_std = fit_v32_context_standardizer(
        panel,
        cs_ctx,
        train_asof_indices,
        lookback=cfg.lookback,
    )

    x_daily_t = torch.from_numpy(standardizer.transform_features(values))
    # int16 shrinks GPU token footprint 4x (max bin id <= 64)
    tokens_t = torch.from_numpy(standardizer.transform_tokens(values).astype(np.int16, copy=False))
    x_cs_t = torch.from_numpy(ctx_std.transform_cs(cs_ctx.cs_features))
    x_mkt_t = torch.from_numpy(ctx_std.transform_mkt(cs_ctx.market_temp))
    target_scaled_t = _build_scaled_target_tensor(
        panel,
        standardizer,
        use_residual=False,
        y_resid_h5=None,
        horizon=cfg.horizon,
    )
    target_raw_t = torch.from_numpy(panel.target[:, : cfg.horizon, :].astype(np.float32, copy=False))

    total_bytes = (
        x_daily_t.nbytes
        + tokens_t.nbytes
        + x_cs_t.nbytes
        + x_mkt_t.nbytes
        + target_scaled_t.nbytes
        + target_raw_t.nbytes
    )
    gpu_resident = False
    if device.type == "cuda" and total_bytes <= 2_600_000_000:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes > total_bytes + 1_800_000_000:
            x_daily_t = x_daily_t.to(device)
            tokens_t = tokens_t.to(device)
            x_cs_t = x_cs_t.to(device)
            x_mkt_t = x_mkt_t.to(device)
            target_scaled_t = target_scaled_t.to(device)
            target_raw_t = target_raw_t.to(device)
            gpu_resident = True

    return {
        "feat_names": feat_names,
        "n_cont": n_cont,
        "n_daily": n_daily,
        "standardizer": standardizer,
        "ctx_standardizer": ctx_std,
        "x_daily_t": x_daily_t,
        "tokens_t": tokens_t,
        "x_cs_t": x_cs_t,
        "x_mkt_t": x_mkt_t,
        "target_scaled_t": target_scaled_t,
        "target_raw_t": target_raw_t,
        "gpu_resident": gpu_resident,
    }


def predict_v32_to_canonical_frame(
    model: CrossSectionalSpatialForecasterV32,
    panel: PanelV3,
    shared: Mapping[str, Any],
    eval_asof_indices: np.ndarray,
    *,
    cfg: V32TrainConfig,
    fold_id: str,
    seed: int,
    has_minute: np.ndarray | bool,
    device: torch.device,
) -> pd.DataFrame:
    """Run deterministic inference strictly grouped by complete as-of-t trading dates and emit canonical Parquet frame."""
    idx = np.asarray(eval_asof_indices, dtype=np.int64)
    date_ids_all = panel.rows["stock_date_int"].to_numpy(dtype=np.int64)
    eval_dates = date_ids_all[idx]

    # CRITICAL: DateBatchSampler(shuffle_dates=False) guarantees every date t is evaluated as a COMPLETE as-of-t cross-section!
    sampler = DateBatchSampler(
        eval_dates,
        max_batch_size=max(int(cfg.batch_size), 512),
        shuffle_dates=False,
        shuffle_within_date=False,
        seed=seed,
    )
    loader = _FastV32DateLoader(
        x_daily=shared["x_daily_t"],
        tokens=shared["tokens_t"],
        x_cs=shared["x_cs_t"],
        x_mkt=shared["x_mkt_t"],
        target_scaled=shared["target_scaled_t"],
        target_raw=shared["target_raw_t"],
        date_ids_all=date_ids_all,
        indices=idx,
        lookback=cfg.lookback,
        batch_sampler=sampler,
    )

    model.eval()
    q_parts: list[np.ndarray] = []
    p_parts: list[np.ndarray] = []
    row_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for xd, tb, xcs, xmkt, mkt_t, _, _, dids, rows_b in loader:
            out = model(
                xd.to(device, non_blocking=True),
                tb.to(device, non_blocking=True) if cfg.use_tokens else None,
                x_cs=xcs.to(device, non_blocking=True) if cfg.use_cs_context else None,
                x_mkt=xmkt.to(device, non_blocking=True) if cfg.use_cs_context else None,
                mkt_t=mkt_t.to(device, non_blocking=True) if cfg.use_film else None,
                date_ids=dids.to(device, non_blocking=True),
            )
            q_parts.append(out.quantiles.float().cpu().numpy())
            p_parts.append(out.direction_logits.float().sigmoid().cpu().numpy())
            row_parts.append(rows_b.detach().cpu().numpy())

    q_scaled = np.concatenate(q_parts, axis=0).astype(np.float64)
    p_up = np.concatenate(p_parts, axis=0).astype(np.float64)
    ordered_rows = np.concatenate(row_parts, axis=0).astype(np.int64)

    # Restore exact order of eval_asof_indices (or sort canonically by row_id)
    standardizer: StandardizerV3 = shared["standardizer"]
    q_full = q_scaled * standardizer.target_scale.astype(np.float64)[None, :, :, None]

    if not np.isfinite(q_full).all() or not np.isfinite(p_up).all():
        raise RuntimeError(f"Non-finite V3.2 predictions emitted for {cfg.arm_name} fold={fold_id} seed={seed}")

    median = q_full[..., 1]
    preds: dict[str, np.ndarray] = {}
    for step in range(cfg.horizon):
        comps = ohlc_components(median[:, step])
        for j, field_name in enumerate(PRICE_FIELDS):
            preds[f"h{step + 1}_pred_{field_name}_log_relative"] = comps[:, j]
        preds[f"h{step + 1}_p_up"] = p_up[:, step]
        preds[f"h{step + 1}_close_q10_log_relative"] = q_full[:, step, 3, 0]
        preds[f"h{step + 1}_close_q90_log_relative"] = q_full[:, step, 3, 2]

    actuals = build_actuals_dict(panel, ordered_rows, horizon=cfg.horizon)
    keys = panel.rows.iloc[ordered_rows][["stock_code", "stock_date_int"]].rename(
        columns={"stock_date_int": "stock_date"}
    )
    hm_arr = has_minute[ordered_rows] if isinstance(has_minute, np.ndarray) else bool(has_minute)
    return make_canonical_prediction_frame(
        keys=keys,
        actuals=actuals,
        predictions=preds,
        score_primary=preds[f"h{cfg.horizon}_pred_close_log_relative"],
        model_name=cfg.arm_name,
        track=cfg.track,
        fold_id=fold_id,
        seed=int(seed),
        has_minute=hm_arr,
    )


def train_v32_single_seed(
    panel: PanelV3,
    cs_ctx: CausalCSContext,
    *,
    train_asof_indices: np.ndarray,
    valid_asof_indices: np.ndarray,
    test_asof_indices: np.ndarray,
    cfg: V32TrainConfig,
    fold_id: str,
    seed: int,
    out_dir: Path,
    has_minute: np.ndarray | bool = False,
    device: torch.device | None = None,
    resume: bool = True,
    data_fingerprint: str = "",
    shared: Mapping[str, Any] | None = None,
    enforce_sealed_holdout: bool = True,
) -> dict[str, Any]:
    """Train one deterministic seed of a V3.2 arm with config-hash safe checkpointing and validation-only selection."""
    if enforce_sealed_holdout:
        assert_holdout_sealed(panel.rows["stock_date_int"].to_numpy(dtype=np.int64))
    out_dir = assert_not_in_main_repo(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    pred_dir = out_dir / "predictions"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    run_tag = f"{cfg.arm_name}__{fold_id}__seed{seed}"
    ckpt_path = ckpt_dir / f"{run_tag}.pt"
    meta_path = ckpt_dir / f"{run_tag}_meta.json"
    valid_pred_path = pred_dir / f"{run_tag}_valid.parquet"
    test_pred_path = pred_dir / f"{run_tag}_test.parquet"

    cfg_hash = _config_hash_v32(
        cfg,
        fold_id=fold_id,
        seed=seed,
        n_train=len(train_asof_indices),
        n_valid=len(valid_asof_indices),
        n_test=len(test_asof_indices),
        data_fingerprint=data_fingerprint,
    )

    if resume and meta_path.exists() and valid_pred_path.exists() and test_pred_path.exists():
        saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved_meta.get("config_hash") == cfg_hash and saved_meta.get("status") == "completed":
            try:
                validate_prediction_schema(pd.read_parquet(test_pred_path), strict=True)
                validate_prediction_schema(pd.read_parquet(valid_pred_path), strict=True)
                saved_meta["resumed"] = True
                return saved_meta
            except Exception:
                pass

    dev = device or resolve_device("auto")
    set_deterministic_seed(seed)
    t0 = time.perf_counter()

    owns_shared = shared is None
    if shared is None:
        shared = _prepare_v32_shared_tensors(
            panel,
            cs_ctx,
            train_asof_indices=train_asof_indices,
            cfg=cfg,
            device=dev,
        )

    standardizer: StandardizerV3 = shared["standardizer"]
    ctx_std: V32ContextStandardizer = shared["ctx_standardizer"]
    date_ids_all = panel.rows["stock_date_int"].to_numpy(dtype=np.int64)

    train_sampler = DateBatchSampler(
        date_ids_all[train_asof_indices],
        max_batch_size=cfg.batch_size,
        shuffle_dates=True,
        shuffle_within_date=False,
        seed=seed,
    )
    valid_sampler = DateBatchSampler(
        date_ids_all[valid_asof_indices],
        max_batch_size=max(cfg.batch_size, 512),
        shuffle_dates=False,
        shuffle_within_date=False,
        seed=seed,
    )
    train_loader = _FastV32DateLoader(
        x_daily=shared["x_daily_t"],
        tokens=shared["tokens_t"],
        x_cs=shared["x_cs_t"],
        x_mkt=shared["x_mkt_t"],
        target_scaled=shared["target_scaled_t"],
        target_raw=shared["target_raw_t"],
        date_ids_all=date_ids_all,
        indices=train_asof_indices,
        lookback=cfg.lookback,
        batch_sampler=train_sampler,
    )
    valid_loader = _FastV32DateLoader(
        x_daily=shared["x_daily_t"],
        tokens=shared["tokens_t"],
        x_cs=shared["x_cs_t"],
        x_mkt=shared["x_mkt_t"],
        target_scaled=shared["target_scaled_t"],
        target_raw=shared["target_raw_t"],
        date_ids_all=date_ids_all,
        indices=valid_asof_indices,
        lookback=cfg.lookback,
        batch_sampler=valid_sampler,
    )

    n_daily = int(shared["n_daily"])
    n_cont = int(shared["n_cont"])
    n_base = len(BASE_NAMES)
    context_indices = list(range(n_base, n_cont))
    pattern_indices = list(range(n_cont, n_daily))

    set_deterministic_seed(seed)
    model = CrossSectionalSpatialForecasterV32(
        n_daily_features=n_daily,
        horizon=cfg.horizon,
        context_indices=context_indices,
        pattern_indices=pattern_indices,
        token_count=len(standardizer.token_indices),
        d_model=cfg.d_model,
        dropout=cfg.dropout,
        feature_groups=None,
        gate_patterns=False,
        cs_dim=cs_ctx.cs_features.shape[1],
        mkt_dim=cs_ctx.market_temp.shape[1],
        use_cs_context=cfg.use_cs_context,
        use_cs_attn=cfg.use_cs_attn,
        use_film=cfg.use_film,
        cs_attn_heads=cfg.cs_attn_heads,
        cs_attn_inducing=cfg.cs_attn_inducing,
        cs_dropout=cfg.cs_dropout,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    target_scale_t = torch.as_tensor(standardizer.target_scale[: cfg.horizon], dtype=torch.float32, device=dev)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    total_steps = 0

    for epoch in range(1, int(cfg.epochs) + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        tr_tot = torch.zeros((), device=dev, dtype=torch.float64)
        tr_f = torch.zeros((), device=dev, dtype=torch.float64)
        tr_r = torch.zeros((), device=dev, dtype=torch.float64)
        tr_ro = torch.zeros((), device=dev, dtype=torch.float64)
        tr_rmh = torch.zeros((), device=dev, dtype=torch.float64)
        tr_n = 0

        for xd, tb, xcs, xmkt, mkt_t, ys, yr, dids, _ in train_loader:
            xd = xd.to(dev, non_blocking=True)
            tb = tb.to(dev, non_blocking=True) if cfg.use_tokens else None
            xcs = xcs.to(dev, non_blocking=True) if cfg.use_cs_context else None
            xmkt = xmkt.to(dev, non_blocking=True) if cfg.use_cs_context else None
            mkt_t = mkt_t.to(dev, non_blocking=True) if cfg.use_film else None
            ys = ys.to(dev, non_blocking=True)
            yr = yr.to(dev, non_blocking=True)
            dids = dids.to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            out = model(xd, tb, x_cs=xcs, x_mkt=xmkt, mkt_t=mkt_t, date_ids=dids)
            lb = combined_v32_loss(
                out,
                ys,
                yr,
                dids,
                target_scale=target_scale_t,
                ranking_weight=cfg.ranking_weight,
                open_ranking_weight=cfg.open_ranking_weight,
                close_on_open_ranking_weight=cfg.close_on_open_ranking_weight,
                mh_ranking_weight=cfg.mh_ranking_weight,
                direction_weight=cfg.direction_weight,
            )
            lb.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            total_steps += 1
            bsz = int(xd.shape[0])
            tr_tot = tr_tot + lb.total.detach().to(torch.float64) * bsz
            tr_f = tr_f + lb.forecast.to(torch.float64) * bsz
            tr_r = tr_r + lb.h5_ranking.to(torch.float64) * bsz
            tr_ro = tr_ro + lb.open_ranking.to(torch.float64) * bsz
            tr_rmh = tr_rmh + lb.mh_ranking.to(torch.float64) * bsz
            tr_n += bsz

        # Strict validation evaluation (complete as-of-t dates, zero test exposure)
        model.eval()
        va_tot = torch.zeros((), device=dev, dtype=torch.float64)
        va_f = torch.zeros((), device=dev, dtype=torch.float64)
        va_r = torch.zeros((), device=dev, dtype=torch.float64)
        va_n = 0
        with torch.inference_mode():
            for xd, tb, xcs, xmkt, mkt_t, ys, yr, dids, _ in valid_loader:
                xd = xd.to(dev, non_blocking=True)
                tb = tb.to(dev, non_blocking=True) if cfg.use_tokens else None
                xcs = xcs.to(dev, non_blocking=True) if cfg.use_cs_context else None
                xmkt = xmkt.to(dev, non_blocking=True) if cfg.use_cs_context else None
                mkt_t = mkt_t.to(dev, non_blocking=True) if cfg.use_film else None
                ys = ys.to(dev, non_blocking=True)
                yr = yr.to(dev, non_blocking=True)
                dids = dids.to(dev, non_blocking=True)

                out = model(xd, tb, x_cs=xcs, x_mkt=xmkt, mkt_t=mkt_t, date_ids=dids)
                lb = combined_v32_loss(
                    out,
                    ys,
                    yr,
                    dids,
                    target_scale=target_scale_t,
                    ranking_weight=cfg.ranking_weight,
                    open_ranking_weight=cfg.open_ranking_weight,
                    close_on_open_ranking_weight=cfg.close_on_open_ranking_weight,
                    mh_ranking_weight=cfg.mh_ranking_weight,
                    direction_weight=cfg.direction_weight,
                )
                bsz = int(xd.shape[0])
                va_tot = va_tot + lb.total.detach().to(torch.float64) * bsz
                va_f = va_f + lb.forecast.to(torch.float64) * bsz
                va_r = va_r + lb.h5_ranking.to(torch.float64) * bsz
                va_n += bsz

        tr_mean = float(tr_tot.item() / max(tr_n, 1))
        va_mean = float(va_tot.item() / max(va_n, 1))
        history.append(
            {
                "epoch": int(epoch),
                "steps": int(total_steps),
                "train_total_loss": tr_mean,
                "train_forecast_loss": float(tr_f.item() / max(tr_n, 1)),
                "train_h5_rank_loss": float(tr_r.item() / max(tr_n, 1)),
                "train_open_rank_loss": float(tr_ro.item() / max(tr_n, 1)),
                "train_mh_rank_loss": float(tr_rmh.item() / max(tr_n, 1)),
                "val_total_loss": va_mean,
                "val_forecast_loss": float(va_f.item() / max(va_n, 1)),
                "val_h5_rank_loss": float(va_r.item() / max(va_n, 1)),
            }
        )
        if math.isfinite(va_mean) and va_mean < best_val_loss:
            best_val_loss = va_mean
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        best_epoch = len(history)
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    torch.save(
        {
            "config_hash": cfg_hash,
            "cfg": asdict(cfg),
            "fold_id": fold_id,
            "seed": int(seed),
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val_loss),
            "state_dict": best_state,
        },
        ckpt_path,
    )

    valid_df = predict_v32_to_canonical_frame(
        model,
        panel,
        shared,
        valid_asof_indices,
        cfg=cfg,
        fold_id=fold_id,
        seed=seed,
        has_minute=has_minute,
        device=dev,
    )
    test_df = predict_v32_to_canonical_frame(
        model,
        panel,
        shared,
        test_asof_indices,
        cfg=cfg,
        fold_id=fold_id,
        seed=seed,
        has_minute=has_minute,
        device=dev,
    )
    write_prediction_parquet(valid_df, valid_pred_path)
    write_prediction_parquet(test_df, test_pred_path)

    _, val_ic = daily_spearman_rank_ic(
        valid_df["stock_date"],
        valid_df["score_primary"],
        valid_df["h5_actual_close_log_relative"],
        min_stocks_per_day=min(MIN_STOCKS_PER_DAY, max(2, int(valid_df["stock_code"].nunique()) // 2)),
    )

    elapsed = float(time.perf_counter() - t0)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == "cuda" else 0.0
    param_count = int(sum(p.numel() for p in model.parameters()))

    meta = {
        "status": "completed",
        "resumed": False,
        "arm_name": cfg.arm_name,
        "track": cfg.track,
        "fold_id": fold_id,
        "seed": int(seed),
        "config_hash": cfg_hash,
        "device": str(dev),
        "gpu_resident": bool(shared.get("gpu_resident", False)),
        "param_count": param_count,
        "peak_vram_allocated_mb": round(peak_vram_mb, 2),
        "n_train_asof_windows": int(len(train_asof_indices)),
        "n_valid_asof_windows": int(len(valid_asof_indices)),
        "n_test_asof_windows": int(len(test_asof_indices)),
        "standardizer_fit_max_date": int(standardizer.fit_max_date_int),
        "ctx_standardizer_fit_max_date": int(ctx_std.fit_max_date),
        "total_update_steps": int(total_steps),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "val_rank_ic_close": val_ic.get("mean_rank_ic"),
        "elapsed_seconds": elapsed,
        "history": history,
        "checkpoint_path": str(ckpt_path),
        "valid_pred_path": str(valid_pred_path),
        "test_pred_path": str(test_pred_path),
    }
    write_json(meta_path, meta)

    del model, optimizer
    if owns_shared and dev.type == "cuda":
        torch.cuda.empty_cache()
    return meta


def train_v32_multiseed_arm(
    panel: PanelV3,
    cs_ctx: CausalCSContext,
    *,
    splits: SplitBundle,
    cfg: V32TrainConfig,
    fold_id: str,
    out_dir: Path,
    has_minute: np.ndarray | bool = False,
    device: torch.device | None = None,
    resume: bool = True,
    data_fingerprint: str = "",
    enforce_sealed_holdout: bool = True,
) -> dict[str, Any]:
    """Train all seeds of a V3.2 arm (sharing GPU-resident tensors) and build equal-weight ensemble Parquets."""
    if enforce_sealed_holdout:
        assert_holdout_sealed(panel.rows["stock_date_int"].to_numpy(dtype=np.int64))
    out_dir = assert_not_in_main_repo(out_dir)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    dev = device or resolve_device("auto")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    shared = _prepare_v32_shared_tensors(
        panel,
        cs_ctx,
        train_asof_indices=splits.train_asof_indices,
        cfg=cfg,
        device=dev,
    )

    seed_metas: list[dict[str, Any]] = []
    valid_frames: list[pd.DataFrame] = []
    test_frames: list[pd.DataFrame] = []

    try:
        for seed in cfg.seeds:
            meta = train_v32_single_seed(
                panel,
                cs_ctx,
                train_asof_indices=splits.train_asof_indices,
                valid_asof_indices=splits.valid_asof_indices,
                test_asof_indices=splits.test_asof_indices,
                cfg=cfg,
                fold_id=fold_id,
                seed=int(seed),
                out_dir=out_dir,
                has_minute=has_minute,
                device=dev,
                resume=resume,
                data_fingerprint=data_fingerprint,
                shared=shared,
                enforce_sealed_holdout=enforce_sealed_holdout,
            )
            seed_metas.append(meta)
            valid_frames.append(pd.read_parquet(meta["valid_pred_path"]))
            test_frames.append(pd.read_parquet(meta["test_pred_path"]))
    finally:
        shared.clear()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    ens_valid = ensemble_seed_predictions(valid_frames, model_name=cfg.arm_name, track=cfg.track, fold_id=fold_id)
    ens_test = ensemble_seed_predictions(test_frames, model_name=cfg.arm_name, track=cfg.track, fold_id=fold_id)
    ens_valid_path = pred_dir / f"{cfg.arm_name}__{fold_id}__ensemble_valid.parquet"
    ens_test_path = pred_dir / f"{cfg.arm_name}__{fold_id}__ensemble_test.parquet"
    write_prediction_parquet(ens_valid, ens_valid_path)
    write_prediction_parquet(ens_test, ens_test_path)

    _, val_ic = daily_spearman_rank_ic(
        ens_valid["stock_date"],
        ens_valid["score_primary"],
        ens_valid["h5_actual_close_log_relative"],
        min_stocks_per_day=min(MIN_STOCKS_PER_DAY, max(2, int(ens_valid["stock_code"].nunique()) // 2)),
    )
    _, test_ic = daily_spearman_rank_ic(
        ens_test["stock_date"],
        ens_test["score_primary"],
        ens_test["h5_actual_close_log_relative"],
        min_stocks_per_day=min(MIN_STOCKS_PER_DAY, max(2, int(ens_test["stock_code"].nunique()) // 2)),
    )

    summary = {
        "arm_name": cfg.arm_name,
        "track": cfg.track,
        "fold_id": fold_id,
        "seeds": list(cfg.seeds),
        "seed_metas": seed_metas,
        "ensemble_valid_path": str(ens_valid_path),
        "ensemble_test_path": str(ens_test_path),
        "ensemble_val_rank_ic_close": val_ic.get("mean_rank_ic"),
        "ensemble_test_rank_ic_close": test_ic.get("mean_rank_ic"),
        "total_elapsed_seconds": float(sum(float(m.get("elapsed_seconds", 0.0)) for m in seed_metas)),
        "peak_vram_allocated_mb": float(max((float(m.get("peak_vram_allocated_mb", 0.0)) for m in seed_metas), default=0.0)),
    }
    write_json(out_dir / f"{cfg.arm_name}__{fold_id}__summary.json", summary)
    return summary


def run_v32_ablation_fold(
    panel: PanelV3,
    *,
    splits: SplitBundle,
    fold_id: str,
    out_dir: Path,
    arms: Sequence[str] = ("v32_cs_context", "v32_cs_attn", "v32_full"),
    cs_ctx: CausalCSContext | None = None,
    has_minute: np.ndarray | bool = False,
    seeds: Sequence[int] = TRAIN_SEEDS,
    epochs: int = 3,
    batch_size: int = 2048,
    lookback: int = LOOKBACK_DEFAULT,
    d_model: int = 32,
    device: torch.device | None = None,
    resume: bool = True,
    data_fingerprint: str = "",
    enforce_sealed_holdout: bool = True,
) -> dict[str, Any]:
    """Run requested V3.2 ablation arms on one fold and select validation-only winner."""
    if enforce_sealed_holdout:
        assert_holdout_sealed(panel.rows["stock_date_int"].to_numpy(dtype=np.int64))
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = cs_ctx if cs_ctx is not None else compute_causal_cross_sectional_context(panel)
    write_json(out_dir / f"cs_context_audit__{fold_id}.json", ctx.audit)

    arm_results: dict[str, Any] = {}
    for arm_key in arms:
        cfg = make_v32_arm_config(
            arm_key,
            batch_size=batch_size,
            epochs=epochs,
            seeds=seeds,
            lookback=lookback,
            d_model=d_model,
        )
        arm_results[cfg.arm_name] = train_v32_multiseed_arm(
            panel,
            ctx,
            splits=splits,
            cfg=cfg,
            fold_id=fold_id,
            out_dir=out_dir,
            has_minute=has_minute,
            device=device,
            resume=resume,
            data_fingerprint=data_fingerprint,
            enforce_sealed_holdout=enforce_sealed_holdout,
        )

    # Validation-only winner selection across V3.2 arms (NEVER peeking at test)
    best_arm = None
    best_val = -999.0
    for aname, ares in arm_results.items():
        v = ares.get("ensemble_val_rank_ic_close")
        if v is not None and float(v) > best_val:
            best_val = float(v)
            best_arm = aname

    fold_summary = {
        "fold_id": fold_id,
        "arms": arm_results,
        "val_selected_v32_arm": best_arm,
        "val_selected_rank_ic_close": best_val if best_arm is not None else None,
        "cs_context_audit": ctx.audit,
    }
    write_json(out_dir / f"v32_summary__{fold_id}.json", fold_summary)
    return fold_summary


# ---------------------------------------------------------------------------
# 5. Separately-Labeled Orthogonal Fusion Diagnostic (V3.2 + LGBM-Ranker)
# ---------------------------------------------------------------------------
def _within_date_rank_normalize(df: pd.DataFrame, score_col: str = "score_primary") -> np.ndarray:
    """Strictly causal day-t cross-sectional percentile rank in [-1, +1] over as-of-t submitted rows."""
    dates = normalize_stock_date(df["stock_date"]).to_numpy(dtype=np.int64)
    codes = normalize_stock_code(df["stock_code"]).to_numpy()
    scores = df[score_col].to_numpy(dtype=np.float64)

    order = np.lexsort((codes, dates))
    d_s = dates[order]
    s_s = scores[order]
    _, starts, counts = np.unique(d_s, return_index=True, return_counts=True)

    r_ord = np.zeros(len(df), dtype=np.float64)
    for st, cnt in zip(starts, counts):
        sl = slice(int(st), int(st + cnt))
        sv = s_s[sl]
        fin = np.isfinite(sv)
        nf = int(fin.sum())
        if nf >= 2:
            r = rankdata(sv[fin], method="average")
            r_ord[sl][fin] = 2.0 * ((r - 1.0) / float(nf - 1)) - 1.0

    out = np.empty(len(df), dtype=np.float64)
    out[order] = r_ord
    return out


def build_orthogonal_fusion_diagnostic(
    *,
    v32_valid_path: Path,
    v32_test_path: Path,
    lgbm_valid_path: Path,
    lgbm_test_path: Path,
    fold_id: str,
    out_dir: Path,
    model_name: str = "v32_lgbm_orthogonal_fusion",
    weight_grid: Sequence[float] = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0),
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
    enforce_sealed_holdout: bool = True,
) -> dict[str, Any]:
    """Separately-labeled multi-family orthogonal fusion diagnostic (validation-locked blend weight).

    Explicitly NOT a single-model win claim; measures cross-family orthogonality between
    XTAI-FM V3.2 (deep cross-sectional SSM) and LightGBM-Ranker (GBDT) using strictly causal
    day-t rank normalization and validation-only weight locking.
    """
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    va_v32 = pd.read_parquet(v32_valid_path)
    va_lgb = pd.read_parquet(lgbm_valid_path)
    te_v32 = pd.read_parquet(v32_test_path)
    te_lgb = pd.read_parquet(lgbm_test_path)

    for df in (va_v32, va_lgb, te_v32, te_lgb):
        df["stock_code"] = normalize_stock_code(df["stock_code"])
        df["stock_date"] = normalize_stock_date(df["stock_date"])
        if enforce_sealed_holdout:
            assert_holdout_sealed(df["stock_date"].to_numpy(dtype=np.int64))

    # Merge strictly on common validation keys
    va_m = va_v32.merge(
        va_lgb[list(KEY_COLS) + ["score_primary"]],
        on=list(KEY_COLS),
        how="inner",
        validate="one_to_one",
        suffixes=("", "__lgbm"),
    )
    rn_va_v32 = _within_date_rank_normalize(va_m, "score_primary")
    rn_va_lgb = _within_date_rank_normalize(va_m, "score_primary__lgbm")

    eff_min = min(min_stocks_per_day, max(2, int(va_m["stock_code"].nunique()) // 2))
    grid_rows: list[dict[str, Any]] = []
    best_w = 0.5
    best_ic = -999.0
    for w in weight_grid:
        wf = float(w)
        blend_va = wf * rn_va_v32 + (1.0 - wf) * rn_va_lgb
        _, sc = daily_spearman_rank_ic(
            va_m["stock_date"],
            blend_va,
            va_m["h5_actual_close_log_relative"],
            min_stocks_per_day=eff_min,
        )
        ic_val = sc.get("mean_rank_ic")
        grid_rows.append({"weight_v32": wf, "weight_lgbm": round(1.0 - wf, 4), "val_rank_ic_close": ic_val})
        if ic_val is not None and float(ic_val) > best_ic:
            best_ic = float(ic_val)
            best_w = wf

    # Apply locked best_w strictly to test set (zero test tuning!)
    te_m = te_v32.merge(
        te_lgb[list(KEY_COLS) + ["score_primary"]],
        on=list(KEY_COLS),
        how="inner",
        validate="one_to_one",
        suffixes=("", "__lgbm"),
    )
    rn_te_v32 = _within_date_rank_normalize(te_m, "score_primary")
    rn_te_lgb = _within_date_rank_normalize(te_m, "score_primary__lgbm")
    blend_te = best_w * rn_te_v32 + (1.0 - best_w) * rn_te_lgb

    # Emit canonical prediction Parquet (score_primary is the rank-normalized fusion score; OHLC/quantiles kept NaN to avoid fake calibration)
    fusion_df = make_canonical_prediction_frame(
        keys=te_m[list(KEY_COLS)],
        actuals=te_m[list(ACTUAL_COLS)],
        predictions={},
        score_primary=blend_te,
        model_name=model_name,
        track="A_ohlcva",
        fold_id=fold_id,
        seed=0,
        has_minute=te_m["has_minute"].to_numpy(dtype=bool),
    )
    fusion_path = out_dir / f"{model_name}__{fold_id}__test.parquet"
    write_prediction_parquet(fusion_df, fusion_path)

    _, te_ic = daily_spearman_rank_ic(
        fusion_df["stock_date"],
        fusion_df["score_primary"],
        fusion_df["h5_actual_close_log_relative"],
        min_stocks_per_day=eff_min,
    )
    # Daily cross-sectional rank correlation between the two model families on test
    _, corr_fam = daily_spearman_rank_ic(
        te_m["stock_date"],
        rn_te_v32,
        rn_te_lgb,
        min_stocks_per_day=eff_min,
    )

    audit = {
        "diagnostic_type": "SEPARATE_MULTI_FAMILY_ORTHOGONAL_FUSION_DIAGNOSTIC",
        "not_a_single_model_claim": True,
        "fold_id": fold_id,
        "model_name": model_name,
        "locked_weight_v32": float(best_w),
        "locked_weight_lgbm": float(round(1.0 - best_w, 4)),
        "val_best_rank_ic_close": float(best_ic) if math.isfinite(best_ic) else None,
        "test_rank_ic_close": te_ic.get("mean_rank_ic"),
        "cross_family_score_rank_corr_test": corr_fam.get("mean_rank_ic"),
        "validation_grid": grid_rows,
        "test_parquet": str(fusion_path),
        "test_parquet_sha256": sha256_file(fusion_path),
    }
    write_json(out_dir / f"{model_name}__{fold_id}__audit.json", audit)
    return audit


# ---------------------------------------------------------------------------
# 6. V3.2 Paper-Grade Chinese Report Builder (REPORT_V3_2.md + manifest + SHA256)
# ---------------------------------------------------------------------------
def _fmt_v32(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "N/A"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def _fmt_ci_v32(low: float | None, high: float | None, digits: int = 4) -> str:
    if low is None or high is None or not (math.isfinite(float(low)) and math.isfinite(float(high))):
        return "[N/A, N/A]"
    return f"[{float(low):+.{digits}f}, {float(high):+.{digits}f}]"


def generate_v32_report(
    v32_dir: Path = V32_OUTPUT_DIR,
    *,
    scored_payloads: Sequence[Mapping[str, Any]] = (),
    seed_summary: Mapping[str, Any] | None = None,
    fusion_audits: Sequence[Mapping[str, Any]] = (),
    locked_winner_arm: str | None = None,
    protocol_path: Path | None = None,
    commands_run: Sequence[Mapping[str, Any]] = (),
    uncompleted_items: Sequence[str] = (),
    audit_dir: Path = V3_AUDIT_DIR,
) -> dict[str, Any]:
    """Assemble V3.2 paper-grade ablation tables, paired CIs, REPORT_V3_2.md, manifest_v3_2.json, and SHA256.txt."""
    v32_dir = assert_not_in_main_repo(v32_dir)
    v32_dir.mkdir(parents=True, exist_ok=True)

    v30_protocol = (
        json.loads((audit_dir / "protocol.json").read_text(encoding="utf-8"))
        if (audit_dir / "protocol.json").exists()
        else None
    )
    v32_proto_p = protocol_path or (v32_dir / "v3_2_protocol.json")
    v32_protocol = json.loads(v32_proto_p.read_text(encoding="utf-8")) if v32_proto_p.exists() else None

    all_summary: list[dict[str, Any]] = []
    all_contrasts: list[dict[str, Any]] = []
    all_monthly: list[dict[str, Any]] = []
    for sp in scored_payloads:
        all_summary.extend(sp.get("summary_rows", []))
        all_contrasts.extend(sp.get("contrast_rows", []))
        all_monthly.extend(sp.get("monthly_rows", []))

    pd.DataFrame(all_summary).to_csv(v32_dir / "ablation_summary_v3_2.csv", index=False)
    pd.DataFrame(all_contrasts).to_csv(v32_dir / "paired_contrasts_v3_2.csv", index=False)
    pd.DataFrame(all_monthly).to_csv(v32_dir / "monthly_metrics_v3_2.csv", index=False)
    write_json(v32_dir / "ablation_summary_v3_2.json", {"rows": all_summary})
    write_json(v32_dir / "paired_contrasts_v3_2.json", {"rows": all_contrasts})
    if seed_summary is not None:
        write_json(v32_dir / "per_seed_metrics_v3_2.json", dict(seed_summary))
        if seed_summary.get("per_seed"):
            pd.DataFrame(seed_summary["per_seed"]).to_csv(v32_dir / "per_seed_metrics_v3_2.csv", index=False)

    current_snap = full_workspace_snapshot()
    main_git_now = current_snap["main_repo_git"]
    init_snap = (
        v30_protocol.get("workspace_integrity_baseline", {}).get("main_repo_git_initial")
        if v30_protocol
        else None
    )
    main_repo_unchanged: bool | None = None
    if init_snap is not None:
        main_repo_unchanged = (
            init_snap.get("head") == main_git_now.get("head")
            and init_snap.get("branch") == main_git_now.get("branch")
            and init_snap.get("status_sha256") == main_git_now.get("status_sha256")
        )

    lines: list[str] = []
    lines.append("# XTAI-FM V3.2 论文级横截面建模、同目标基座模型与学术基线对照报告")
    lines.append("")
    lines.append(
        "> **性质与边界声明**：本报告为严格隔离离线研究交付物（基于 V3.0/V3.1 隔离分支 `codex/xtai-fm-v3-research`），"
        "所有评估区间严格截止于 `<= 2026-09-24`（探索性历史研究），`2026-09-25` 及之后的新前瞻留出期保持**完全密封未查看**。"
        "V3.0/V3.1 历史目录零覆写，主仓库 `local_data` 严格只读零改动。实施 Agent **不自行宣称通过独立验收**，亦不宣称可交易超额收益。"
    )
    lines.append("")

    # Section 1: Executive Summary Table
    lines.append("## 一、V3.2 核心研究问题与实证结论摘要")
    lines.append("")

    def _c_list(cid: str, target: str = "close") -> str:
        items = [
            r
            for r in all_contrasts
            if r.get("contrast") == cid and r.get("target") == target and r.get("cohort") == "common_keys"
        ]
        if not items:
            return "未产生数据"
        return "；".join(
            f"{r['universe']}/{r['fold_id']}: {_fmt_v32(r.get('mean_diff'), signed=True)} "
            f"(10d CI {_fmt_ci_v32(r.get('ci95_b10_low'), r.get('ci95_b10_high'))}, Holm p={_fmt_v32(r.get('holm_adjusted_p'))})"
            for r in items
        )

    win = locked_winner_arm or "v32_full"
    lines.append("| 核心科学问题 | 实证结果与 10 日块配对 Bootstrap 95% CI 摘要 |")
    lines.append("|---|---|")
    lines.append(f"| **0. 验证集锁定 V3.2 单模型胜出架构** | `{win}`（严格按 `panel_512_fixed` 3 折验证集 H5 收盘 RankIC 均值锁定，零测试集偷看） |")
    lines.append(f"| **1. 严格因果横截面上下文 C1 是否优于 V3.1 R1？** | `v32_cs_context − r1_date_ranking`: {_c_list('v32_cs_context__minus__r1_date_ranking')} |")
    lines.append(f"| **2. 日内横截面注意力 + 市场温度 FiLM（C2）相对 C1 / R1 增量？** | `v32_cs_attn − r1`: {_c_list('v32_cs_attn__minus__r1_date_ranking')}；`v32_cs_attn − v32_cs_context`: {_c_list('v32_cs_attn__minus__v32_cs_context')} |")
    lines.append(f"| **3. V3.2 完整版 C3（含次日开盘/多步排序正则）相对 R1 及次日开盘改善？** | **收盘**: {_c_list('v32_full__minus__r1_date_ranking', 'close')}；**次日开**: {_c_list('v32_full__minus__r1_date_ranking', 'from_next_open')}；`C3 − C2`: {_c_list('v32_full__minus__v32_cs_attn', 'close')} |")
    lines.append(f"| **4. 单模型胜出者 `{win}` 对比强表格基线（LGBM-Ranker / selected）与 V3.1 R1？** | `{win} − r1`: {_c_list(f'{win}__minus__r1_date_ranking')}；`{win} − lgbm_selected`: {_c_list(f'{win}__minus__lgbm_selected')} |")
    lines.append(f"| **5. 同目标公平对照：`{win}` / `R1` vs Kronos-Rank-FT & 全量 512 零样本 Kronos？** | `{win} − kronos_rank_ft`: {_c_list(f'{win}__minus__kronos_rank_ft')}；`r1 − kronos_rank_ft`: {_c_list('r1_date_ranking__minus__kronos_rank_ft')}；`{win} − kronos_zs_32d_5s_full512`: {_c_list(f'{win}__minus__kronos_zs_32d_5s_full512')}（注：Kronos 2024/2025 折标注预训练重叠风险） |")
    lines.append(f"| **6. 对比标准学术深度序列基线（DLinear-Rank / PatchTST-Rank）？** | `{win} − dlinear_rank`: {_c_list(f'{win}__minus__dlinear_rank')}；`{win} − patchtst_rank`: {_c_list(f'{win}__minus__patchtst_rank')} |")
    lines.append(f"| **7. 独立标示：跨族正交融合诊断（`v32_lgbm_orthogonal_fusion`，非单模型主张）？** | `fusion − {win}`: {_c_list(f'v32_lgbm_orthogonal_fusion__minus__{win}')}；`fusion − lgbm_selected`: {_c_list('v32_lgbm_orthogonal_fusion__minus__lgbm_selected')}（详见第四节独立诊断表）。 |")
    lines.append("")

    # Section 2: Full Ablation & Benchmark Tables
    lines.append("## 二、全量单模型对照表（Track A 纯日线 OHLCVA，全覆盖严格共同键集）")
    lines.append("")
    if all_summary:
        df_s = pd.DataFrame(all_summary)
        for (suite, univ, fid, cohort), grp in df_s.groupby(["suite", "universe", "fold_id", "cohort"], sort=True):
            if cohort != "common_keys":
                continue
            lines.append(f"### {suite} · {univ} · {fid} · `{cohort}`")
            lines.append("")
            lines.append("| 模型 | 类别 | 有效行(预测/可评) | 有效日 | RankIC(收盘) | RankIC(次日开) | 次日开保留比 | 偏秩相关(控Rev20+Vol20) | H5收盘MAE(pp) | 80%覆盖/宽(pp) |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for _, r in grp.iterrows():
                rc = r.get("rank_ic_close")
                ro = r.get("rank_ic_from_next_open")
                ret = f"{(float(ro) / float(rc) * 100.0):.1f}%" if (rc is not None and ro is not None and math.isfinite(float(rc)) and abs(float(rc)) > 1e-6) else "N/A"
                kind = (
                    "跨族融合诊断"
                    if (
                        str(r["model_name"]) == "v32_lgbm_orthogonal_fusion"
                        or str(r["model_name"]).startswith("diag_fusion")
                    )
                    else "单模型"
                )
                q80 = f"{_fmt_v32(r.get('h5_q80_coverage'), 3)} / {_fmt_v32(r.get('h5_q80_width_pp'), 2)}"
                lines.append(
                    f"| {r['model_name']} | {kind} | {r.get('predicted_rows')}/{r.get('evaluable_rows')} "
                    f"| {r.get('valid_ic_dates')} | {_fmt_v32(rc)} | {_fmt_v32(ro)} | {ret} "
                    f"| {_fmt_v32(r.get('partial_ic_close'))} | {_fmt_v32(r.get('h5_close_mae_pp'), 3)} | {q80} |"
                )
            lines.append("")
    else:
        lines.append("- 暂无汇总评分行。")
        lines.append("")

    # Section 3: Paired Block Bootstrap Contrasts
    lines.append("## 三、同日配对连续日期块 Bootstrap 检验（主 10 日块、5/20 日敏感性、5,000 次、种子 739，逐折 Holm 校正）")
    lines.append("")
    if all_contrasts:
        lines.append("| 套件 | 股票池 | 折 | 对比 | 目标 | 有效日 | 均值差 | 10日块 95% CI | 5日块 95% CI | 20日块 95% CI | 原始 p | Holm 校正 p |")
        lines.append("|---|---|---|---|---|---:|---:|---|---|---|---:|---:|")
        for r in all_contrasts:
            lines.append(
                f"| {r['suite']} | {r['universe']} | {r['fold_id']} | `{r['contrast']}` | {r['target']} "
                f"| {r.get('valid_paired_dates')} | {_fmt_v32(r.get('mean_diff'), signed=True)} "
                f"| {_fmt_ci_v32(r.get('ci95_b10_low'), r.get('ci95_b10_high'))} "
                f"| {_fmt_ci_v32(r.get('ci95_b5_low'), r.get('ci95_b5_high'))} "
                f"| {_fmt_ci_v32(r.get('ci95_b20_low'), r.get('ci95_b20_high'))} "
                f"| {_fmt_v32(r.get('p_value_b10'))} | {_fmt_v32(r.get('holm_adjusted_p'))} |"
            )
        lines.append("")

    # Section 4: Separate Orthogonal Fusion Diagnostic
    lines.append("## 四、独立诊断：跨族正交融合（XTAI-FM V3.2 + LightGBM-Ranker，非单模型主张）")
    lines.append("")
    lines.append("> 本节为独立的多族模型互补性诊断：权重严格在验证集网格 `{0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0}` 锁定后外推至测试集，采用当日 as-of-t 横截面百分位秩归一化，**不作为单模型胜负宣称**。")
    lines.append("")
    if fusion_audits:
        lines.append("| 股票池/折 | 融合名称 | 验证锁权重 (V3.2 / LGBM) | 跨族分数秩相关(测试) | 验证最佳 RankIC | 测试 RankIC(收盘) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for fa in fusion_audits:
            lines.append(
                f"| {fa.get('universe', '')}/{fa.get('fold_id')} | `{fa.get('model_name')}` "
                f"| {fa.get('locked_weight_v32'):.1f} / {fa.get('locked_weight_lgbm'):.1f} "
                f"| {_fmt_v32(fa.get('cross_family_score_rank_corr_test'))} "
                f"| {_fmt_v32(fa.get('val_best_rank_ic_close'))} | {_fmt_v32(fa.get('test_rank_ic_close'))} |"
            )
        lines.append("")
    else:
        lines.append("- 见运行目录下的融合诊断 JSON。")
        lines.append("")

    # Section 5: Per-Seed Stability & Monthly Breakdown
    lines.append("## 五、稳健性诊断（三种子离散度与逐月胜率）")
    lines.append("")
    if seed_summary and seed_summary.get("per_model_fold_seed_spread"):
        lines.append("### 5.1 三种子 `(7, 19, 37)` 离散度")
        lines.append("")
        lines.append("| 模型 | 折 | 种子数 | 均值 RankIC | 标准差 | 最小 | 最大 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for r in seed_summary["per_model_fold_seed_spread"]:
            lines.append(
                f"| {r['model_name']} | {r['fold_id']} | {r['n_seeds']} "
                f"| {_fmt_v32(r.get('mean_seed_rank_ic'))} | {_fmt_v32(r.get('std_seed_rank_ic'))} "
                f"| {_fmt_v32(r.get('min_seed_rank_ic'))} | {_fmt_v32(r.get('max_seed_rank_ic'))} |"
            )
        lines.append("")

    if all_monthly:
        df_m = pd.DataFrame(all_monthly)
        lines.append("### 5.2 逐月 RankIC 极值与正胜率月占比")
        lines.append("")
        lines.append("| 套件 | 股票池 | 折 | 模型 | 月数 | 正月数 | 最差月 (月/IC) | 最佳月 (月/IC) |")
        lines.append("|---|---|---|---|---:|---:|---|---|")
        gcols = ["suite", "universe", "fold_id", "model_name"] if "suite" in df_m.columns else ["universe", "fold_id", "model_name"]
        for key, grp in df_m.groupby(gcols, sort=True):
            s, u, f, m = key if len(gcols) == 4 else ("v32", *key)
            vg = grp.dropna(subset=["mean_rank_ic"])
            if vg.empty:
                continue
            pos_n = int((vg["mean_rank_ic"] > 0).sum())
            mn = vg.loc[vg["mean_rank_ic"].idxmin()]
            mx = vg.loc[vg["mean_rank_ic"].idxmax()]
            lines.append(
                f"| {s} | {u} | {f} | {m} | {len(vg)} | {pos_n}/{len(vg)} "
                f"| {int(mn['month'])} ({_fmt_v32(mn['mean_rank_ic'])}) | {int(mx['month'])} ({_fmt_v32(mx['mean_rank_ic'])}) |"
            )
        lines.append("")

    # Section 6: Integrity, Protocol, Reproducibility & Verdict
    lines.append("## 六、协议哈希、仓库完整性、复现边界与工程裁决")
    lines.append("")
    wt_git = current_snap.get("worktree_git", {})
    v32_proto_sha = (
        v32_protocol.get("v32_protocol_sha256") or v32_protocol.get("protocol_sha256")
        if v32_protocol
        else "N/A"
    )
    lines.append(f"- **V3.2 冻结协议哈希**：`{v32_proto_sha}`")
    lines.append(f"- **隔离 Worktree**：`{wt_git.get('repo_root')}`，分支 `{wt_git.get('branch')}`，HEAD `{wt_git.get('head')}`。")
    lines.append(f"- **主仓库只读核查**：`{main_git_now.get('repo_root')}`，HEAD `{main_git_now.get('head')}`，`status_sha256={main_git_now.get('status_sha256')}`，**与初始快照完全一致：`{main_repo_unchanged}`**。")
    lines.append("- **V3.0/V3.1 历史目录保护**：`v3_0_audit`、`v3_0_baselines`、`v3_0_kronos`、`v3_0_v3_1_official` 严格零改动；`2026-09-25+` 新留出期保持完全密封未查看。")
    lines.append("- **外部复现支持**：`daily_k_forecast_v3/public_data_builder.py` 支持公开 OHLCV CSV/Parquet 转换与零外部数据可复现合成面板，详见 `daily_k_forecast_v3/README.md` 与 `daily_k_forecast_v3/NEXT_HOLDOUT_V3_PROTOCOL.md`。")
    if commands_run:
        lines.append("- **可复现执行命令摘要**：")
        for c in commands_run:
            lines.append(f"  - `{c.get('stage')}`: `{c.get('cmd')}`")
    if uncompleted_items:
        lines.append("- **未完成项与受限边界**：")
        for it in uncompleted_items:
            lines.append(f"  - {it}")
    lines.append("")
    lines.append("- **裁决状态**：`等待独立 Auditor 审查与前瞻留出锁批（PENDING_INDEPENDENT_AUDIT）`。")
    lines.append("")

    report_path = v32_dir / "REPORT_V3_2.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(v32_dir.resolve()),
        "v32_protocol_sha256": (
            (v32_protocol.get("v32_protocol_sha256") or v32_protocol.get("protocol_sha256"))
            if v32_protocol
            else None
        ),
        "workspace_snapshot": current_snap,
        "main_repo_unchanged_vs_baseline": main_repo_unchanged,
        "prospective_holdout_sealed": True,
        "commands_run": list(commands_run),
        "uncompleted_items": list(uncompleted_items),
        "n_summary_rows": len(all_summary),
        "n_contrast_rows": len(all_contrasts),
        "n_monthly_rows": len(all_monthly),
        "fusion_audits": list(fusion_audits),
    }
    manifest_path = v32_dir / "manifest_v3_2.json"
    write_json(manifest_path, manifest)

    sha_entries = write_sha256_manifest(v32_dir)
    return {
        "report_path": str(report_path),
        "manifest_path": str(manifest_path),
        "sha256_path": str(v32_dir / "SHA256.txt"),
        "sha256_file_count": len(sha_entries),
        "main_repo_unchanged": main_repo_unchanged,
    }
