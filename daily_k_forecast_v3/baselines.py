"""Strictly causal simple factors and strong tabular baselines (Ridge, LightGBM) for XTAI-FM V3.

All features and factors use strictly <= t daily OHLCVA information within continuous
trading segments (never crossing trading halts, never peeking at future bars or labels).
All imputers, scalers, and models fit strictly on the training fold; all hyperparameters,
early stopping, and variant selections occur strictly on the validation fold.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .config import (
    ACTUAL_COLS,
    HORIZON,
    KEY_COLS,
    LOOKBACK_DEFAULT,
    MIN_STOCKS_PER_DAY,
    PRICE_FIELDS,
    SEED_DETERMINISTIC,
    SEED_ENSEMBLE,
    TRAIN_SEEDS,
    make_canonical_prediction_frame,
    normalize_stock_code,
    normalize_stock_date,
    sha256_file,
    sha256_json,
    write_json,
    write_prediction_parquet,
)
from .metrics import (
    daily_spearman_rank_ic,
    evaluate_predictions,
    recompute_actuals_from_raw_panel,
    strip_private_frames,
)

SIMPLE_FACTOR_NAMES: tuple[str, ...] = (
    "prev_close_flat",
    "reversal1",
    "reversal5",
    "reversal20",
    "lowvol20",
)

RIDGE_ALPHA_GRID: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)

# Strictly causal Track A daily feature specification with explicit theoretical max lookback
TRACK_A_BASE_FEATURES: tuple[str, ...] = (
    "log_open",
    "log_high",
    "log_low",
    "log_close",
    "log_volume",
    "log_amount",
)

TRACK_A_CONTEXT_FEATURES: tuple[str, ...] = (
    "body_pct",
    "range_pct",
    "body_range_ratio",
    "upper_shadow_ratio",
    "lower_shadow_ratio",
    "close_location",
    "gap_pct",
    "return_1",
    "return_2",
    "return_3",
    "return_5",
    "return_10",
    "return_20",
    "range_ratio_5",
    "range_ratio_20",
    "body_ratio_5",
    "body_ratio_20",
    "volume_ratio_5",
    "volume_ratio_20",
    "volume_percentile_20",
    "volume_percentile_60",
    "close_position_20",
    "close_position_60",
    "close_position_120",
    "distance_high_20",
    "distance_low_20",
    "distance_high_60",
    "distance_low_60",
    "distance_high_120",
    "distance_low_120",
    "ma_gap_5",
    "ma_gap_20",
    "ma_gap_60",
    "trend_slope_5",
    "trend_slope_20",
    "trend_slope_60",
    "atr_pct_14",
    "atr_pct_20",
    "consecutive_up_3",
    "consecutive_down_3",
    "inside_bar",
    "outside_bar",
)

TRACK_A_EXTRA_CAUSAL_FEATURES: tuple[str, ...] = (
    "vol_5",
    "vol_10",
    "vol_20",
    "vol_ratio_5_20",
    "amount_ratio_5",
    "amount_ratio_20",
    "amount_percentile_20",
    "return_1_lag1",
    "return_1_lag2",
    "return_1_lag3",
    "return_1_lag5",
    "range_pct_mean_5",
    "range_pct_mean_20",
    "close_location_mean_5",
    "close_location_mean_20",
    "body_pct_mean_5",
    "volume_ratio_mean_5",
)


@dataclass
class PreparedBaselinePanel:
    """Strictly causal panel with as-of-t eligibility, Track A features, simple factors, and targets."""

    keys: pd.DataFrame  # stock_code, stock_date, session, segment_age, label_end_date, has_minute
    actuals: pd.DataFrame  # ACTUAL_COLS (NaN where future t+h bar is unavailable)
    simple_factors: pd.DataFrame  # KEY_COLS + SIMPLE_FACTOR_NAMES
    features: pd.DataFrame  # KEY_COLS + Track A feature columns
    feature_names: list[str]
    feature_manifest: dict[str, Any]
    calendar: np.ndarray  # sorted int32 YYYYMMDD exchange calendar


# ---------------------------------------------------------------------------
# Internal Causal Preprocessing Helpers
# ---------------------------------------------------------------------------
def _safe_div_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(b != 0.0, a / b, np.nan)
    out[~np.isfinite(out)] = np.nan
    return out


def _standardize_raw_daily(
    raw_panel: pd.DataFrame,
    *,
    max_date: int | None = None,
    a_share_only: bool = False,
    require_positive_amount: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Validate and filter raw daily bars, returning sorted valid rows + full exchange calendar."""
    rename_map: dict[str, str] = {}
    if "code" in raw_panel.columns and "stock_code" not in raw_panel.columns:
        rename_map["code"] = "stock_code"
    if "date" in raw_panel.columns and "stock_date" not in raw_panel.columns:
        rename_map["date"] = "stock_date"
    if "physical_volume" in raw_panel.columns and "volume" not in raw_panel.columns:
        rename_map["physical_volume"] = "volume"

    df = raw_panel.rename(columns=rename_map).copy()
    required = {"stock_code", "stock_date", *PRICE_FIELDS, "volume", "amount"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Raw daily panel missing columns: {sorted(missing)}")

    df["stock_code"] = normalize_stock_code(df["stock_code"])
    df["stock_date"] = normalize_stock_date(df["stock_date"])
    if max_date is not None:
        df = df.loc[df["stock_date"] <= int(max_date)].copy()
    if df.duplicated(list(KEY_COLS)).any():
        raise ValueError(f"Duplicate (stock_code, stock_date) in raw panel: {int(df.duplicated(list(KEY_COLS)).sum())}")

    calendar = np.sort(df["stock_date"].unique()).astype(np.int32)
    date_to_session = pd.Series(np.arange(len(calendar), dtype=np.int32), index=calendar)

    price = df[list(PRICE_FIELDS)].to_numpy(dtype=np.float64)
    vol = pd.to_numeric(df["volume"], errors="coerce").to_numpy(dtype=np.float64)
    amt = pd.to_numeric(df["amount"], errors="coerce").to_numpy(dtype=np.float64)
    valid = (
        np.isfinite(price).all(axis=1)
        & (price > 0.0).all(axis=1)
        & (price[:, 1] >= np.maximum(price[:, 0], np.maximum(price[:, 2], price[:, 3])))
        & (price[:, 2] <= np.minimum(price[:, 0], np.minimum(price[:, 1], price[:, 3])))
        & np.isfinite(vol)
        & (vol > 0.0)
        & np.isfinite(amt)
        & ((amt > 0.0) if require_positive_amount else (amt >= 0.0))
    )
    if a_share_only:
        valid &= df["stock_code"].str.startswith(("00", "30", "60", "68")).to_numpy()
    if "factor" in df.columns:
        fac = pd.to_numeric(df["factor"], errors="coerce").to_numpy(dtype=np.float64)
        valid &= np.isfinite(fac) & (fac > 0.0)
    if "price_comparable" in df.columns:
        valid &= df["price_comparable"].eq(True).to_numpy()
    if "trading_valid" in df.columns:
        valid &= df["trading_valid"].eq(True).to_numpy()

    clean = df.loc[valid, ["stock_code", "stock_date", *PRICE_FIELDS, "volume", "amount"]].copy()
    clean = clean.sort_values(["stock_code", "stock_date"], kind="mergesort").reset_index(drop=True)
    clean["session"] = clean["stock_date"].map(date_to_session).to_numpy(dtype=np.int32)
    boundaries = (
        clean["session"].diff().ne(1) | clean["stock_code"].ne(clean["stock_code"].shift(1))
    ).cumsum().to_numpy(dtype=np.int64)
    clean["segment_id"] = boundaries
    clean["segment_age"] = clean.groupby("segment_id", sort=False).cumcount().to_numpy(dtype=np.int32)
    return clean, calendar


def _segment_shift(series: pd.Series, seg_ids: pd.Series, periods: int = 1) -> pd.Series:
    return series.groupby(seg_ids, sort=False).shift(periods)


def _segment_rolling_mean(series: pd.Series, seg_ids: pd.Series, window: int, min_periods: int) -> pd.Series:
    return (
        series.groupby(seg_ids, sort=False)
        .rolling(window, min_periods=min_periods)
        .mean()
        .reset_index(level=0, drop=True)
    )


def _segment_rolling_std(series: pd.Series, seg_ids: pd.Series, window: int, min_periods: int) -> pd.Series:
    return (
        series.groupby(seg_ids, sort=False)
        .rolling(window, min_periods=min_periods)
        .std(ddof=1)
        .reset_index(level=0, drop=True)
    )


def _segment_rolling_median(series: pd.Series, seg_ids: pd.Series, window: int, min_periods: int) -> pd.Series:
    return (
        series.groupby(seg_ids, sort=False)
        .rolling(window, min_periods=min_periods)
        .median()
        .reset_index(level=0, drop=True)
    )


def _segment_rolling_max(series: pd.Series, seg_ids: pd.Series, window: int, min_periods: int) -> pd.Series:
    return (
        series.groupby(seg_ids, sort=False)
        .rolling(window, min_periods=min_periods)
        .max()
        .reset_index(level=0, drop=True)
    )


def _segment_rolling_min(series: pd.Series, seg_ids: pd.Series, window: int, min_periods: int) -> pd.Series:
    return (
        series.groupby(seg_ids, sort=False)
        .rolling(window, min_periods=min_periods)
        .min()
        .reset_index(level=0, drop=True)
    )


def _segment_rolling_rank_pct(series: pd.Series, seg_ids: pd.Series, window: int, min_periods: int) -> pd.Series:
    return (
        series.groupby(seg_ids, sort=False)
        .rolling(window, min_periods=min_periods)
        .rank(pct=True)
        .reset_index(level=0, drop=True)
    )


def _segment_rolling_sum(series: pd.Series, seg_ids: pd.Series, window: int, min_periods: int) -> pd.Series:
    return (
        series.groupby(seg_ids, sort=False)
        .rolling(window, min_periods=min_periods)
        .sum()
        .reset_index(level=0, drop=True)
    )


# ---------------------------------------------------------------------------
# 1. Strictly Causal Simple Factors
# ---------------------------------------------------------------------------
def compute_causal_simple_factors(
    raw_panel: pd.DataFrame,
    *,
    respect_segments: bool = True,
) -> pd.DataFrame:
    """Compute strictly causal simple factors using ONLY <= t daily close bars.

    Factors:
    - ``prev_close_flat``: 0.0 (error baseline only; constant score -> NO valid RankIC)
    - ``reversal1``: ``-log(C[t] / C[t-1])``
    - ``reversal5``: ``-log(C[t] / C[t-5])``
    - ``reversal20``: ``-log(C[t] / C[t-20])``
    - ``lowvol20``: ``-std(last 20 daily log returns, ddof=1)``

    When ``respect_segments=True`` (default), lags/rolling windows NEVER cross trading halts.
    """
    clean, _ = _standardize_raw_daily(raw_panel)
    group_key = clean["segment_id"] if respect_segments else clean["stock_code"]
    log_c = np.log(clean["close"].astype(np.float64))
    r1 = log_c.groupby(group_key, sort=False).diff(1)
    r5 = log_c.groupby(group_key, sort=False).diff(5)
    r20 = log_c.groupby(group_key, sort=False).diff(20)
    vol20 = r1.groupby(group_key, sort=False).transform(lambda s: s.rolling(20, min_periods=20).std(ddof=1))

    out = pd.DataFrame(
        {
            "stock_code": clean["stock_code"].to_numpy(),
            "stock_date": clean["stock_date"].to_numpy(dtype=np.int32),
            "segment_age": clean["segment_age"].to_numpy(dtype=np.int32),
            "prev_close_flat": np.zeros(len(clean), dtype=np.float64),
            "reversal1": (-r1).to_numpy(dtype=np.float64),
            "reversal5": (-r5).to_numpy(dtype=np.float64),
            "reversal20": (-r20).to_numpy(dtype=np.float64),
            "lowvol20": (-vol20).to_numpy(dtype=np.float64),
        }
    )
    return out


# ---------------------------------------------------------------------------
# 2. Strictly Causal Track A Tabular Feature Builder
# ---------------------------------------------------------------------------
def build_track_a_panel(
    raw_panel: pd.DataFrame,
    *,
    horizon: int = HORIZON,
    minute_keys: pd.DataFrame | None = None,
    has_minute_keys: pd.DataFrame | None = None,
    include_patterns: bool = False,
    max_date: int | None = None,
    a_share_only: bool = False,
    require_positive_amount: bool = False,
) -> PreparedBaselinePanel:
    """Build strictly causal Track A daily OHLCVA tabular features + simple factors + actuals.

    Every feature at row ``(stock_code, t)`` depends strictly on valid bars ``<= t`` within the
    same continuous trading segment (split at halts). Zero lookahead; future-tradable status is
    NEVER used as an admission condition at ``t``.
    """
    if minute_keys is None and has_minute_keys is not None:
        minute_keys = has_minute_keys
    clean, calendar = _standardize_raw_daily(
        raw_panel,
        max_date=max_date,
        a_share_only=a_share_only,
        require_positive_amount=require_positive_amount,
    )
    seg = clean["segment_id"]

    op = clean["open"].astype(np.float64)
    hi = clean["high"].astype(np.float64)
    lo = clean["low"].astype(np.float64)
    cl = clean["close"].astype(np.float64)
    vol = clean["volume"].astype(np.float64).clip(lower=0.0)
    amt = clean["amount"].astype(np.float64).clip(lower=0.0)

    prev_c = _segment_shift(cl, seg, 1)
    log_c = np.log(cl)
    r1 = log_c.groupby(seg, sort=False).diff(1)
    r2 = log_c.groupby(seg, sort=False).diff(2)
    r3 = log_c.groupby(seg, sort=False).diff(3)
    r5 = log_c.groupby(seg, sort=False).diff(5)
    r10 = log_c.groupby(seg, sort=False).diff(10)
    r20 = log_c.groupby(seg, sort=False).diff(20)
    r60 = log_c.groupby(seg, sort=False).diff(60)

    log_vol = np.log1p(vol)
    log_amt = np.log1p(amt)
    log_vol_prev = _segment_shift(log_vol, seg, 1)
    log_amt_prev = _segment_shift(log_amt, seg, 1)

    candle_range = (hi - lo).clip(lower=0.0)
    body = cl - op
    abs_body = body.abs()
    upper = hi - np.maximum(op, cl)
    lower = np.minimum(op, cl) - lo
    true_range = pd.concat([hi - lo, (hi - prev_c).abs(), (lo - prev_c).abs()], axis=1).max(axis=1)

    atr14 = _segment_rolling_mean(true_range, seg, 14, 5)
    atr20 = _segment_rolling_mean(true_range, seg, 20, 8)
    range_pct = pd.Series(_safe_div_np(candle_range.to_numpy(), prev_c.to_numpy()), index=clean.index)
    body_pct = pd.Series(_safe_div_np(body.to_numpy(), prev_c.to_numpy()), index=clean.index)
    close_loc = pd.Series(_safe_div_np((cl - lo).to_numpy(), candle_range.to_numpy()), index=clean.index)

    range_pct_prev = _segment_shift(range_pct, seg, 1)
    abs_body_pct_prev = _segment_shift(body_pct.abs(), seg, 1)
    vol_prev = _segment_shift(vol, seg, 1)
    amt_prev = _segment_shift(amt, seg, 1)
    hi_prev = _segment_shift(hi, seg, 1)
    lo_prev = _segment_shift(lo, seg, 1)

    def _roll_pos(w: int) -> np.ndarray:
        mp = max(5, w // 2)
        h_max = _segment_rolling_max(hi_prev, seg, w, mp).to_numpy()
        l_min = _segment_rolling_min(lo_prev, seg, w, mp).to_numpy()
        return _safe_div_np(cl.to_numpy() - l_min, h_max - l_min)

    vol5 = _segment_rolling_std(r1, seg, 5, 5)
    vol10 = _segment_rolling_std(r1, seg, 10, 10)
    vol20 = _segment_rolling_std(r1, seg, 20, 20)

    vol_ratio_5 = pd.Series(
        _safe_div_np(vol.to_numpy(), _segment_rolling_mean(vol_prev, seg, 5, 3).to_numpy()), index=clean.index
    )
    vol_ratio_20 = pd.Series(
        _safe_div_np(vol.to_numpy(), _segment_rolling_mean(vol_prev, seg, 20, 5).to_numpy()), index=clean.index
    )
    amt_ratio_5 = pd.Series(
        _safe_div_np(amt.to_numpy(), _segment_rolling_mean(amt_prev, seg, 5, 3).to_numpy()), index=clean.index
    )
    amt_ratio_20 = pd.Series(
        _safe_div_np(amt.to_numpy(), _segment_rolling_mean(amt_prev, seg, 20, 5).to_numpy()), index=clean.index
    )

    up_flag = (r1 > 0.0).astype(np.float64)
    down_flag = (r1 < 0.0).astype(np.float64)

    feat_dict: dict[str, np.ndarray] = {
        # Base 6 channels (matching V2 data.py)
        "log_open": np.log(op.to_numpy() / prev_c.to_numpy()),
        "log_high": np.log(hi.to_numpy() / prev_c.to_numpy()),
        "log_low": np.log(lo.to_numpy() / prev_c.to_numpy()),
        "log_close": r1.to_numpy(dtype=np.float64),
        "log_volume": (log_vol - _segment_rolling_median(log_vol_prev, seg, 20, 5)).to_numpy(dtype=np.float64),
        "log_amount": (log_amt - _segment_rolling_median(log_amt_prev, seg, 20, 5)).to_numpy(dtype=np.float64),
        # Context 42 channels (matching V2 patterns._context_channels)
        "body_pct": body_pct.to_numpy(dtype=np.float64),
        "range_pct": range_pct.to_numpy(dtype=np.float64),
        "body_range_ratio": _safe_div_np(abs_body.to_numpy(), candle_range.to_numpy()),
        "upper_shadow_ratio": _safe_div_np(upper.to_numpy(), candle_range.to_numpy()),
        "lower_shadow_ratio": _safe_div_np(lower.to_numpy(), candle_range.to_numpy()),
        "close_location": close_loc.to_numpy(dtype=np.float64),
        "gap_pct": _safe_div_np((op - prev_c).to_numpy(), prev_c.to_numpy()),
        "return_1": r1.to_numpy(dtype=np.float64),
        "return_2": r2.to_numpy(dtype=np.float64),
        "return_3": r3.to_numpy(dtype=np.float64),
        "return_5": r5.to_numpy(dtype=np.float64),
        "return_10": r10.to_numpy(dtype=np.float64),
        "return_20": r20.to_numpy(dtype=np.float64),
        "range_ratio_5": _safe_div_np(range_pct.to_numpy(), _segment_rolling_mean(range_pct_prev, seg, 5, 3).to_numpy()),
        "range_ratio_20": _safe_div_np(range_pct.to_numpy(), _segment_rolling_mean(range_pct_prev, seg, 20, 5).to_numpy()),
        "body_ratio_5": _safe_div_np(body_pct.abs().to_numpy(), _segment_rolling_mean(abs_body_pct_prev, seg, 5, 3).to_numpy()),
        "body_ratio_20": _safe_div_np(body_pct.abs().to_numpy(), _segment_rolling_mean(abs_body_pct_prev, seg, 20, 5).to_numpy()),
        "volume_ratio_5": vol_ratio_5.to_numpy(dtype=np.float64),
        "volume_ratio_20": vol_ratio_20.to_numpy(dtype=np.float64),
        "volume_percentile_20": _segment_rolling_rank_pct(vol, seg, 20, 5).to_numpy(dtype=np.float64),
        "volume_percentile_60": _segment_rolling_rank_pct(vol, seg, 60, 10).to_numpy(dtype=np.float64),
        "close_position_20": _roll_pos(20),
        "close_position_60": _roll_pos(60),
        "close_position_120": _roll_pos(120),
        "distance_high_20": _safe_div_np(cl.to_numpy(), _segment_rolling_max(hi_prev, seg, 20, 5).to_numpy()) - 1.0,
        "distance_low_20": _safe_div_np(cl.to_numpy(), _segment_rolling_min(lo_prev, seg, 20, 5).to_numpy()) - 1.0,
        "distance_high_60": _safe_div_np(cl.to_numpy(), _segment_rolling_max(hi_prev, seg, 60, 10).to_numpy()) - 1.0,
        "distance_low_60": _safe_div_np(cl.to_numpy(), _segment_rolling_min(lo_prev, seg, 60, 10).to_numpy()) - 1.0,
        "distance_high_120": _safe_div_np(cl.to_numpy(), _segment_rolling_max(hi_prev, seg, 120, 20).to_numpy()) - 1.0,
        "distance_low_120": _safe_div_np(cl.to_numpy(), _segment_rolling_min(lo_prev, seg, 120, 20).to_numpy()) - 1.0,
        "ma_gap_5": _safe_div_np(cl.to_numpy(), _segment_rolling_mean(cl, seg, 5, 3).to_numpy()) - 1.0,
        "ma_gap_20": _safe_div_np(cl.to_numpy(), _segment_rolling_mean(cl, seg, 20, 5).to_numpy()) - 1.0,
        "ma_gap_60": _safe_div_np(cl.to_numpy(), _segment_rolling_mean(cl, seg, 60, 10).to_numpy()) - 1.0,
        "trend_slope_5": (r5 / 5.0).to_numpy(dtype=np.float64),
        "trend_slope_20": (r20 / 20.0).to_numpy(dtype=np.float64),
        "trend_slope_60": (r60 / 60.0).to_numpy(dtype=np.float64),
        "atr_pct_14": _safe_div_np(atr14.to_numpy(), prev_c.to_numpy()),
        "atr_pct_20": _safe_div_np(atr20.to_numpy(), prev_c.to_numpy()),
        "consecutive_up_3": _segment_rolling_sum(up_flag, seg, 3, 3).to_numpy(dtype=np.float64),
        "consecutive_down_3": _segment_rolling_sum(down_flag, seg, 3, 3).to_numpy(dtype=np.float64),
        "inside_bar": ((hi < hi_prev) & (lo > lo_prev)).astype(np.float64).to_numpy(),
        "outside_bar": ((hi > hi_prev) & (lo < lo_prev)).astype(np.float64).to_numpy(),
        # Additional strictly causal Track A volatility / amount / lag features
        "vol_5": vol5.to_numpy(dtype=np.float64),
        "vol_10": vol10.to_numpy(dtype=np.float64),
        "vol_20": vol20.to_numpy(dtype=np.float64),
        "vol_ratio_5_20": _safe_div_np(vol5.to_numpy(), vol20.to_numpy()),
        "amount_ratio_5": amt_ratio_5.to_numpy(dtype=np.float64),
        "amount_ratio_20": amt_ratio_20.to_numpy(dtype=np.float64),
        "amount_percentile_20": _segment_rolling_rank_pct(amt, seg, 20, 5).to_numpy(dtype=np.float64),
        "return_1_lag1": _segment_shift(r1, seg, 1).to_numpy(dtype=np.float64),
        "return_1_lag2": _segment_shift(r1, seg, 2).to_numpy(dtype=np.float64),
        "return_1_lag3": _segment_shift(r1, seg, 3).to_numpy(dtype=np.float64),
        "return_1_lag5": _segment_shift(r1, seg, 5).to_numpy(dtype=np.float64),
        "range_pct_mean_5": _segment_rolling_mean(range_pct, seg, 5, 3).to_numpy(dtype=np.float64),
        "range_pct_mean_20": _segment_rolling_mean(range_pct, seg, 20, 5).to_numpy(dtype=np.float64),
        "close_location_mean_5": _segment_rolling_mean(close_loc, seg, 5, 3).to_numpy(dtype=np.float64),
        "close_location_mean_20": _segment_rolling_mean(close_loc, seg, 20, 5).to_numpy(dtype=np.float64),
        "body_pct_mean_5": _segment_rolling_mean(body_pct, seg, 5, 3).to_numpy(dtype=np.float64),
        "volume_ratio_mean_5": _segment_rolling_mean(vol_ratio_20, seg, 5, 3).to_numpy(dtype=np.float64),
    }

    # Optional V2 active attachment candlestick patterns (strictly read-only import from V2)
    pattern_names: list[str] = []
    if include_patterns:
        from daily_k_forecast_v2.catalog import ACTIVE_IDS, attachment_patterns
        from daily_k_forecast_v2.patterns import _talib_channels

        active_cols = [f"attachment_{idx:03d}" for idx in ACTIVE_IDS]
        pat_blocks: list[pd.DataFrame] = []
        for _, bars in clean.groupby("segment_id", sort=False):
            pats = attachment_patterns(bars, _talib_channels(bars))[active_cols]
            pat_blocks.append(pats)
        pat_df = pd.concat(pat_blocks, axis=0).reindex(clean.index)
        for col in active_cols:
            arr = pat_df[col].to_numpy(dtype=np.float64)
            arr[~np.isfinite(arr)] = np.nan
            feat_dict[col] = arr
        pattern_names = active_cols

    # Replace inf with NaN (never fill NaN with 0!)
    feature_names = list(feat_dict.keys())
    for col in feature_names:
        arr = feat_dict[col]
        arr[~np.isfinite(arr)] = np.nan
        feat_dict[col] = arr.astype(np.float32)

    features_df = pd.DataFrame(
        {
            "stock_code": clean["stock_code"].to_numpy(),
            "stock_date": clean["stock_date"].to_numpy(dtype=np.int32),
            **feat_dict,
        }
    )

    simple_factors_df = pd.DataFrame(
        {
            "stock_code": clean["stock_code"].to_numpy(),
            "stock_date": clean["stock_date"].to_numpy(dtype=np.int32),
            "prev_close_flat": np.zeros(len(clean), dtype=np.float64),
            "reversal1": (-r1).to_numpy(dtype=np.float64),
            "reversal5": (-r5).to_numpy(dtype=np.float64),
            "reversal20": (-r20).to_numpy(dtype=np.float64),
            "lowvol20": (-vol20).to_numpy(dtype=np.float64),
        }
    )

    # Independent actual targets computed directly from clean continuous valid segments & exchange calendar
    n_clean = len(clean)
    codes_arr = clean["stock_code"].to_numpy()
    sess_arr = clean["session"].to_numpy(dtype=np.int32)
    seg_age_arr = clean["segment_age"].to_numpy(dtype=np.int32)
    cur_close_arr = clean["close"].to_numpy(dtype=np.float64)
    price_arrs = {f: clean[f].to_numpy(dtype=np.float64) for f in PRICE_FIELDS}
    actual_dict: dict[str, np.ndarray] = {}
    for step in range(1, horizon + 1):
        consec = np.zeros(n_clean, dtype=bool)
        if n_clean > step:
            consec[:-step] = (
                (codes_arr[:-step] == codes_arr[step:])
                & ((sess_arr[step:] - sess_arr[:-step]) == step)
                & ((seg_age_arr[step:] - seg_age_arr[:-step]) == step)
            )
        for field in PRICE_FIELDS:
            out_a = np.full(n_clean, np.nan, dtype=np.float64)
            if n_clean > step:
                ok_idx = np.flatnonzero(consec[:-step])
                if len(ok_idx):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        val = np.log(price_arrs[field][ok_idx + step] / cur_close_arr[ok_idx])
                    out_a[ok_idx] = np.where(np.isfinite(val), val, np.nan)
            actual_dict[f"h{step}_actual_{field}_log_relative"] = out_a
    actuals_aligned = pd.DataFrame(actual_dict)

    # Calendar-based label realization date for t + horizon (depends ONLY on exchange calendar, NOT stock future!)
    session_idx = clean["session"].to_numpy(dtype=np.int32)
    end_idx = session_idx + int(horizon)
    label_end_date = np.where(
        end_idx < len(calendar),
        calendar[np.minimum(end_idx, len(calendar) - 1)],
        np.int32(99991231),
    ).astype(np.int32)

    if minute_keys is not None and len(minute_keys) > 0:
        mk = pd.DataFrame(
            {
                "stock_code": normalize_stock_code(minute_keys["stock_code"]),
                "stock_date": normalize_stock_date(minute_keys["stock_date"]),
                "_has_minute": True,
            }
        ).drop_duplicates(list(KEY_COLS))
        hm = clean[list(KEY_COLS)].merge(mk, on=list(KEY_COLS), how="left", validate="one_to_one")["_has_minute"]
        has_minute = hm.eq(True).to_numpy(dtype=bool)
    else:
        has_minute = np.zeros(len(clean), dtype=bool)

    keys_df = pd.DataFrame(
        {
            "stock_code": clean["stock_code"].to_numpy(),
            "stock_date": clean["stock_date"].to_numpy(dtype=np.int32),
            "session": session_idx,
            "segment_age": clean["segment_age"].to_numpy(dtype=np.int32),
            "label_end_date": label_end_date,
            "has_minute": has_minute,
        }
    )

    manifest = {
        "track": "A_ohlcva",
        "available_at": "t_close_after_daily_bar_settlement",
        "max_feature_lookback_trading_days": 120,
        "respect_trading_halts": True,
        "include_patterns": bool(include_patterns),
        "feature_count": len(feature_names),
        "feature_groups": {
            "base_ohlcva": list(TRACK_A_BASE_FEATURES),
            "context_42": list(TRACK_A_CONTEXT_FEATURES),
            "causal_vol_amount_lags": list(TRACK_A_EXTRA_CAUSAL_FEATURES),
            "attachment_patterns": pattern_names,
        },
        "feature_names": feature_names,
        "feature_list_sha256": sha256_json(feature_names),
        "total_valid_bars": int(len(clean)),
        "unique_stocks": int(clean["stock_code"].nunique()),
        "calendar_days": int(len(calendar)),
        "calendar_start": int(calendar[0]) if len(calendar) else None,
        "calendar_end": int(calendar[-1]) if len(calendar) else None,
    }

    return PreparedBaselinePanel(
        keys=keys_df,
        actuals=actuals_aligned[list(ACTUAL_COLS)],
        simple_factors=simple_factors_df,
        features=features_df,
        feature_names=feature_names,
        feature_manifest=manifest,
        calendar=calendar,
    )


# ---------------------------------------------------------------------------
# 3. Split Masks (Strict Label-Realization Boundary Isolation & Zero Future Admission)
# ---------------------------------------------------------------------------
def compute_fold_masks(
    panel: PreparedBaselinePanel,
    *,
    train_end: int,
    valid_end: int,
    test_end: int,
    lookback: int = LOOKBACK_DEFAULT,
    train_start: int | None = None,
    valid_start: int | None = None,
    test_start: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute boolean row masks for train, valid, and test splits.

    - As-of-t eligibility requires ONLY ``segment_age >= lookback - 1`` (strictly causal).
    - Train mask: ``label_end_date <= train_end`` (strictly realized by train_end) AND finite h5 actual.
    - Valid mask: ``stock_date > train_end`` AND ``label_end_date <= valid_end`` AND finite h5 actual.
    - Test eligible mask (prediction universe): ``stock_date > valid_end`` AND ``label_end_date <= test_end``
      AND causal ``segment_age >= lookback - 1`` — does NOT filter on future-tradable/finite label!
    - Test evaluable mask: ``test_eligible & finite(h5_actual)`` (tracked explicitly for coverage accounting).
    """
    dates = panel.keys["stock_date"].to_numpy(dtype=np.int32)
    end_dates = panel.keys["label_end_date"].to_numpy(dtype=np.int32)
    seg_age = panel.keys["segment_age"].to_numpy(dtype=np.int32)
    y_h5 = panel.actuals["h5_actual_close_log_relative"].to_numpy(dtype=np.float64)
    has_label = np.isfinite(y_h5)

    causal_ok = seg_age >= (int(lookback) - 1)

    train_mask = causal_ok & (end_dates <= int(train_end)) & has_label
    if train_start is not None:
        train_mask &= dates >= int(train_start)

    valid_mask = causal_ok & (dates > int(train_end)) & (end_dates <= int(valid_end)) & has_label
    if valid_start is not None:
        valid_mask &= dates >= int(valid_start)

    # Test universe uses ONLY exchange-calendar boundary + as-of-t causal history (NO future label check!)
    test_eligible_mask = causal_ok & (dates > int(valid_end)) & (end_dates <= int(test_end))
    if test_start is not None:
        test_eligible_mask &= dates >= int(test_start)
    test_evaluable_mask = test_eligible_mask & has_label

    return {
        "train": train_mask,
        "valid": valid_mask,
        "test_eligible": test_eligible_mask,
        "test_evaluable": test_evaluable_mask,
    }


# ---------------------------------------------------------------------------
# 4. Simple Factor Canonical Predictions
# ---------------------------------------------------------------------------
def build_simple_factor_predictions(
    panel: PreparedBaselinePanel,
    row_mask: np.ndarray,
    *,
    fold_id: str,
    factors: Sequence[str] = SIMPLE_FACTOR_NAMES,
) -> dict[str, pd.DataFrame]:
    """Emit canonical prediction DataFrames for simple causal factors on ``row_mask``."""
    idx = np.flatnonzero(row_mask)
    keys = panel.keys.iloc[idx][list(KEY_COLS)].reset_index(drop=True)
    actuals = panel.actuals.iloc[idx].reset_index(drop=True)
    has_minute = panel.keys.iloc[idx]["has_minute"].to_numpy(dtype=bool)
    sf = panel.simple_factors.iloc[idx].reset_index(drop=True)

    outputs: dict[str, pd.DataFrame] = {}
    for name in factors:
        if name not in sf.columns:
            raise ValueError(f"Unknown simple factor: {name!r}")
        score = sf[name].to_numpy(dtype=np.float64)
        preds: dict[str, np.ndarray] = {}
        if name == "prev_close_flat":
            # Error baseline only: 0.0 predicted log return for all OHLC horizons (no valid RankIC)
            zeros = np.zeros(len(idx), dtype=np.float64)
            for h in range(1, HORIZON + 1):
                for field in PRICE_FIELDS:
                    preds[f"h{h}_pred_{field}_log_relative"] = zeros
        # Pure ranking factors (reversal1/5/20, lowvol20) do NOT fabricate OHLC/quantile/p_up predictions
        outputs[name] = make_canonical_prediction_frame(
            keys,
            actuals=actuals,
            predictions=preds,
            score_primary=score,
            model_name=name,
            track="A_ohlcva",
            fold_id=fold_id,
            seed=SEED_DETERMINISTIC,
            has_minute=has_minute,
        )
    return outputs


# ---------------------------------------------------------------------------
# 5. Strictly Causal Ridge Baseline (Train-Only Impute/Scale, Valid-Only Alpha)
# ---------------------------------------------------------------------------
def _fit_train_imputer_scaler(X_train: np.ndarray, *, clip_val: float = 12.0) -> dict[str, Any]:
    """Fit median imputation + mean/std scaling strictly on training matrix."""
    n_feat = X_train.shape[1]
    medians = np.zeros(n_feat, dtype=np.float64)
    means = np.zeros(n_feat, dtype=np.float64)
    scales = np.ones(n_feat, dtype=np.float64)
    active_mask = np.ones(n_feat, dtype=bool)

    for j in range(n_feat):
        col = X_train[:, j].astype(np.float64)
        fin = np.isfinite(col)
        if not fin.any():
            active_mask[j] = False
            medians[j] = 0.0
            means[j] = 0.0
            scales[j] = 1.0
            continue
        med = float(np.median(col[fin]))
        medians[j] = med
        filled = np.where(fin, col, med)
        mu = float(filled.mean())
        sd = float(filled.std())
        if sd < 1e-8:
            active_mask[j] = False
            means[j] = mu
            scales[j] = 1.0
        else:
            means[j] = mu
            scales[j] = sd

    return {
        "medians": medians,
        "means": means,
        "scales": scales,
        "active_mask": active_mask,
        "clip_val": float(clip_val),
    }


def _apply_imputer_scaler(X: np.ndarray, stats: Mapping[str, Any]) -> np.ndarray:
    active = stats["active_mask"]
    med = stats["medians"][active]
    mu = stats["means"][active]
    sd = stats["scales"][active]
    clip_val = float(stats["clip_val"])

    sub = X[:, active].astype(np.float64, copy=True)
    nan_mask = ~np.isfinite(sub)
    if nan_mask.any():
        row_idx, col_idx = np.where(nan_mask)
        sub[row_idx, col_idx] = med[col_idx]
    sub = (sub - mu) / sd
    np.clip(sub, -clip_val, clip_val, out=sub)
    return sub


def train_and_predict_ridge(
    panel: PreparedBaselinePanel,
    masks: Mapping[str, np.ndarray],
    *,
    fold_id: str,
    alphas: Sequence[float] = RIDGE_ALPHA_GRID,
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
    multi_horizon: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Train Ridge strictly on train fold, pick alpha strictly on validation RankIC, emit valid & test frames."""
    t0 = time.perf_counter()
    X_all = panel.features[panel.feature_names].to_numpy(dtype=np.float32)

    tr_idx = np.flatnonzero(masks["train"])
    va_idx = np.flatnonzero(masks["valid"])
    te_idx = np.flatnonzero(masks["test_eligible"])
    if len(tr_idx) == 0 or len(va_idx) == 0 or len(te_idx) == 0:
        raise ValueError(f"Empty split for Ridge fold={fold_id}: train={len(tr_idx)}, valid={len(va_idx)}, test={len(te_idx)}")

    stats = _fit_train_imputer_scaler(X_all[tr_idx])
    X_tr = _apply_imputer_scaler(X_all[tr_idx], stats)
    X_va = _apply_imputer_scaler(X_all[va_idx], stats)
    X_te = _apply_imputer_scaler(X_all[te_idx], stats)

    y_tr = panel.actuals["h5_actual_close_log_relative"].to_numpy(dtype=np.float64)[tr_idx]
    y_va = panel.actuals["h5_actual_close_log_relative"].to_numpy(dtype=np.float64)[va_idx]
    va_dates = panel.keys["stock_date"].to_numpy(dtype=np.int32)[va_idx]

    # Select alpha strictly on validation daily RankIC (fallback tie-breaker: lower val MSE)
    alpha_audit: list[dict[str, Any]] = []
    best_alpha: float | None = None
    best_key: tuple[float, float] = (-float("inf"), -float("inf"))
    best_model: Ridge | None = None
    best_va_pred: np.ndarray | None = None

    for alpha in alphas:
        model = Ridge(alpha=float(alpha), solver="auto")
        model.fit(X_tr, y_tr)
        va_pred = model.predict(X_va)
        _, ic_sum = daily_spearman_rank_ic(va_dates, va_pred, y_va, min_stocks_per_day=min_stocks_per_day)
        val_ic = ic_sum["mean_rank_ic"]
        val_mse = float(np.mean((va_pred - y_va) ** 2))
        alpha_audit.append(
            {
                "alpha": float(alpha),
                "val_rank_ic": val_ic,
                "val_valid_dates": ic_sum["valid_ic_dates"],
                "val_mse": val_mse,
            }
        )
        rank_score = val_ic if val_ic is not None else -float("inf")
        cand_key = (rank_score, -val_mse)
        if cand_key > best_key:
            best_key = cand_key
            best_alpha = float(alpha)
            best_model = model
            best_va_pred = va_pred

    assert best_model is not None and best_alpha is not None and best_va_pred is not None
    te_pred_h5 = best_model.predict(X_te)

    va_preds: dict[str, np.ndarray] = {"h5_pred_close_log_relative": best_va_pred}
    te_preds: dict[str, np.ndarray] = {"h5_pred_close_log_relative": te_pred_h5}

    if multi_horizon:
        for h in range(1, HORIZON):
            col_y = f"h{h}_actual_close_log_relative"
            yh_tr = panel.actuals[col_y].to_numpy(dtype=np.float64)[tr_idx]
            fin = np.isfinite(yh_tr)
            if fin.sum() >= 50:
                mh_model = Ridge(alpha=best_alpha, solver="auto")
                mh_model.fit(X_tr[fin], yh_tr[fin])
                va_preds[f"h{h}_pred_close_log_relative"] = mh_model.predict(X_va)
                te_preds[f"h{h}_pred_close_log_relative"] = mh_model.predict(X_te)

    valid_frame = make_canonical_prediction_frame(
        panel.keys.iloc[va_idx][list(KEY_COLS)].reset_index(drop=True),
        actuals=panel.actuals.iloc[va_idx].reset_index(drop=True),
        predictions=va_preds,
        score_primary=best_va_pred,
        model_name="ridge",
        track="A_ohlcva",
        fold_id=fold_id,
        seed=SEED_DETERMINISTIC,
        has_minute=panel.keys.iloc[va_idx]["has_minute"].to_numpy(dtype=bool),
    )
    test_frame = make_canonical_prediction_frame(
        panel.keys.iloc[te_idx][list(KEY_COLS)].reset_index(drop=True),
        actuals=panel.actuals.iloc[te_idx].reset_index(drop=True),
        predictions=te_preds,
        score_primary=te_pred_h5,
        model_name="ridge",
        track="A_ohlcva",
        fold_id=fold_id,
        seed=SEED_DETERMINISTIC,
        has_minute=panel.keys.iloc[te_idx]["has_minute"].to_numpy(dtype=bool),
    )

    # Top feature weights for interpretability/audit
    active_names = [n for n, keep in zip(panel.feature_names, stats["active_mask"]) if keep]
    coef_order = np.argsort(np.abs(best_model.coef_))[::-1][:15]
    top_coefs = [{"feature": active_names[i], "coef": float(best_model.coef_[i])} for i in coef_order]

    audit = {
        "model_name": "ridge",
        "fold_id": fold_id,
        "seed": SEED_DETERMINISTIC,
        "train_rows": int(len(tr_idx)),
        "valid_rows": int(len(va_idx)),
        "test_eligible_rows": int(len(te_idx)),
        "active_features": int(stats["active_mask"].sum()),
        "dropped_constant_or_all_nan_features": [
            n for n, keep in zip(panel.feature_names, stats["active_mask"]) if not keep
        ],
        "selected_alpha": best_alpha,
        "selection_rule": "max_validation_daily_rank_ic_tiebreak_min_val_mse",
        "alpha_grid_validation": alpha_audit,
        "top_15_abs_coefs": top_coefs,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    return valid_frame, test_frame, audit


# ---------------------------------------------------------------------------
# 6. Strictly Causal LightGBM Baseline (Multi-Seed 7/19/37 + Ensemble)
# ---------------------------------------------------------------------------
def _make_daily_rank_relevance(dates: np.ndarray, y: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort rows by date and convert continuous returns into per-date integer grades [0..n_bins-1] for LGBMRanker."""
    order = np.argsort(dates, kind="mergesort")
    d_sorted = dates[order]
    y_sorted = y[order]
    _, starts, counts = np.unique(d_sorted, return_index=True, return_counts=True)
    grades = np.zeros(len(y_sorted), dtype=np.int32)
    for st, cnt in zip(starts, counts):
        sl = slice(int(st), int(st + cnt))
        ranks = pd.Series(y_sorted[sl]).rank(method="average", pct=True).to_numpy(dtype=np.float64)
        g = np.floor(ranks * n_bins).astype(np.int32)
        np.clip(g, 0, n_bins - 1, out=g)
        grades[sl] = g
    return order, grades, counts.astype(np.int32)


def _make_val_rank_ic_feval(
    val_dates: np.ndarray,
    val_y: np.ndarray,
    *,
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
) -> Any:
    """Fast deterministic validation daily Spearman RankIC evaluator for LightGBM early stopping."""
    order = np.argsort(val_dates, kind="mergesort")
    d_sorted = val_dates[order]
    y_sorted = val_y[order]
    _, starts, counts = np.unique(d_sorted, return_index=True, return_counts=True)
    # Precompute valid date slices & centered normalized target ranks once
    slices: list[tuple[np.ndarray, np.ndarray]] = []
    for st, cnt in zip(starts, counts):
        if int(cnt) < min_stocks_per_day:
            continue
        idx = order[int(st) : int(st + cnt)]
        yv = val_y[idx]
        fin = np.isfinite(yv)
        if int(fin.sum()) < min_stocks_per_day:
            continue
        idx = idx[fin]
        ry = pd.Series(val_y[idx]).rank(method="average").to_numpy(dtype=np.float64)
        cy = ry - ry.mean()
        ny = float(np.sqrt(np.dot(cy, cy)))
        if ny > 0.0:
            slices.append((idx, cy / ny))

    from scipy.stats import rankdata

    def _feval(_y_true: np.ndarray, y_pred: np.ndarray) -> tuple[str, float, bool]:
        if not slices:
            return "val_daily_rank_ic", 0.0, True
        ics: list[float] = []
        for idx, zy in slices:
            sv = y_pred[idx]
            rs = rankdata(sv, method="average")
            cs = rs - rs.mean()
            ns = float(np.sqrt(np.dot(cs, cs)))
            if ns > 0.0:
                ics.append(float(np.dot(cs, zy) / ns))
        score = float(np.mean(ics)) if ics else -1.0
        return "val_daily_rank_ic", score, True

    return _feval


def _fit_one_lgbm_seed(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    d_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    d_va: np.ndarray,
    X_te: pd.DataFrame,
    *,
    variant: str,
    seed: int,
    n_estimators: int = 600,
    early_stopping_rounds: int = 50,
    n_jobs: int = 4,
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
    X_va_full: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit a single deterministic LightGBM model with validation-only RankIC early stopping."""
    common_params: dict[str, Any] = {
        "n_estimators": int(n_estimators),
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "random_state": int(seed),
        "bagging_seed": int(seed),
        "feature_fraction_seed": int(seed),
        "data_random_seed": int(seed),
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": int(n_jobs),
        "verbosity": -1,
    }
    callbacks = [lgb.early_stopping(stopping_rounds=int(early_stopping_rounds), first_metric_only=True, verbose=False)]
    va_pred_in = X_va_full if X_va_full is not None else X_va
    rank_ic_feval = _make_val_rank_ic_feval(d_va, y_va, min_stocks_per_day=min_stocks_per_day)

    if variant in ("lgbm_reg", "lgbm_huber"):
        objective = "regression" if variant == "lgbm_reg" else "huber"
        extra_params: dict[str, Any] = {"metric": "None"}
        if objective == "huber":
            # Train-only scale so Huber genuinely clips extreme return outliers instead of degenerating to L2
            extra_params["alpha"] = max(1e-3, float(np.quantile(np.abs(y_tr), 0.75)))
        model = lgb.LGBMRegressor(objective=objective, **common_params, **extra_params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric=rank_ic_feval,
            callbacks=callbacks,
        )
        va_pred = model.predict(va_pred_in).astype(np.float64)
        te_pred = model.predict(X_te).astype(np.float64)
        best_iter = int(getattr(model, "best_iteration_", None) or n_estimators)
        used_params = {**common_params, **extra_params}
    elif variant == "lgbm_ranker":
        tr_ord, tr_rel, tr_grp = _make_daily_rank_relevance(d_tr, y_tr, n_bins=10)
        va_ord, va_rel, va_grp = _make_daily_rank_relevance(d_va, y_va, n_bins=10)
        rank_ic_va_ord = _make_val_rank_ic_feval(d_va[va_ord], y_va[va_ord], min_stocks_per_day=min_stocks_per_day)
        model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="None",
            label_gain=list(range(10)),
            **common_params,
        )
        model.fit(
            X_tr.iloc[tr_ord],
            tr_rel,
            group=tr_grp,
            eval_set=[(X_va.iloc[va_ord], va_rel)],
            eval_group=[va_grp],
            eval_metric=rank_ic_va_ord,
            callbacks=callbacks,
        )
        va_pred = model.predict(va_pred_in).astype(np.float64)
        te_pred = model.predict(X_te).astype(np.float64)
        best_iter = int(getattr(model, "best_iteration_", None) or n_estimators)
        used_params = {**common_params, "metric": "None"}
    else:
        raise ValueError(f"Unsupported LightGBM variant: {variant!r}")

    return va_pred, te_pred, {
        "variant": variant,
        "seed": int(seed),
        "best_iteration": best_iter,
        "params": {k: v for k, v in used_params.items() if k != "verbosity"},
    }


def train_and_predict_lgbm(
    panel: PreparedBaselinePanel,
    masks: Mapping[str, np.ndarray],
    *,
    fold_id: str,
    variants: Sequence[str] = ("lgbm_reg", "lgbm_huber", "lgbm_ranker"),
    seeds: Sequence[int] = TRAIN_SEEDS,
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
    n_estimators: int = 600,
    early_stopping_rounds: int = 50,
    n_jobs: int = 4,
    multi_horizon_for_regression: bool = True,
) -> dict[str, Any]:
    """Train LightGBM variants across fixed seeds (7, 19, 37) + 3-seed equal-weight ensemble.

    Variant selection (``selected_variant``) is performed STRICTLY on validation 3-seed
    ensemble daily RankIC — NEVER on test! Returns canonical DataFrames for every variant
    (each individual seed + 3-seed ensemble) plus the locked validation winner.
    """
    t0 = time.perf_counter()
    X_all_df = panel.features[panel.feature_names]

    tr_idx = np.flatnonzero(masks["train"])
    va_idx = np.flatnonzero(masks["valid"])
    te_idx = np.flatnonzero(masks["test_eligible"])
    if len(tr_idx) == 0 or len(va_idx) == 0 or len(te_idx) == 0:
        raise ValueError(f"Empty split for LightGBM fold={fold_id}: train={len(tr_idx)}, valid={len(va_idx)}, test={len(te_idx)}")

    X_tr = X_all_df.iloc[tr_idx].reset_index(drop=True)
    X_va = X_all_df.iloc[va_idx].reset_index(drop=True)
    X_te = X_all_df.iloc[te_idx].reset_index(drop=True)
    y_tr = panel.actuals["h5_actual_close_log_relative"].to_numpy(dtype=np.float64)[tr_idx]
    y_va = panel.actuals["h5_actual_close_log_relative"].to_numpy(dtype=np.float64)[va_idx]
    d_tr = panel.keys["stock_date"].to_numpy(dtype=np.int32)[tr_idx]
    d_va = panel.keys["stock_date"].to_numpy(dtype=np.int32)[va_idx]

    va_keys = panel.keys.iloc[va_idx][list(KEY_COLS)].reset_index(drop=True)
    va_actuals = panel.actuals.iloc[va_idx].reset_index(drop=True)
    va_hm = panel.keys.iloc[va_idx]["has_minute"].to_numpy(dtype=bool)

    te_keys = panel.keys.iloc[te_idx][list(KEY_COLS)].reset_index(drop=True)
    te_actuals = panel.actuals.iloc[te_idx].reset_index(drop=True)
    te_hm = panel.keys.iloc[te_idx]["has_minute"].to_numpy(dtype=bool)

    variant_results: dict[str, Any] = {}
    val_selection_table: list[dict[str, Any]] = []
    best_variant: str | None = None
    best_val_ic: float = -float("inf")

    for variant in variants:
        vt0 = time.perf_counter()
        seed_va_preds: dict[int, np.ndarray] = {}
        seed_te_preds: dict[int, np.ndarray] = {}
        seed_va_frames: dict[int, pd.DataFrame] = {}
        seed_te_frames: dict[int, pd.DataFrame] = {}
        seed_audits: list[dict[str, Any]] = []

        # Optional H1..H4 close forecasts for regression/huber variants
        mh_va_by_seed: dict[int, dict[str, np.ndarray]] = {int(s): {} for s in seeds}
        mh_te_by_seed: dict[int, dict[str, np.ndarray]] = {int(s): {} for s in seeds}

        for seed in seeds:
            va_p, te_p, s_audit = _fit_one_lgbm_seed(
                X_tr,
                y_tr,
                d_tr,
                X_va,
                y_va,
                d_va,
                X_te,
                variant=variant,
                seed=int(seed),
                n_estimators=n_estimators,
                early_stopping_rounds=early_stopping_rounds,
                n_jobs=n_jobs,
                min_stocks_per_day=min_stocks_per_day,
            )
            seed_va_preds[int(seed)] = va_p
            seed_te_preds[int(seed)] = te_p

            va_pred_dict: dict[str, np.ndarray] = {}
            te_pred_dict: dict[str, np.ndarray] = {}
            if variant in ("lgbm_reg", "lgbm_huber"):
                va_pred_dict["h5_pred_close_log_relative"] = va_p
                te_pred_dict["h5_pred_close_log_relative"] = te_p
                if multi_horizon_for_regression:
                    for h in range(1, HORIZON):
                        col_y = f"h{h}_actual_close_log_relative"
                        yh_tr = panel.actuals[col_y].to_numpy(dtype=np.float64)[tr_idx]
                        yh_va = panel.actuals[col_y].to_numpy(dtype=np.float64)[va_idx]
                        fin_tr = np.isfinite(yh_tr)
                        fin_va = np.isfinite(yh_va)
                        if fin_tr.sum() >= 100 and fin_va.sum() >= 50:
                            hv_p, ht_p, _ = _fit_one_lgbm_seed(
                                X_tr.iloc[np.flatnonzero(fin_tr)].reset_index(drop=True),
                                yh_tr[fin_tr],
                                d_tr[fin_tr],
                                X_va.iloc[np.flatnonzero(fin_va)].reset_index(drop=True),
                                yh_va[fin_va],
                                d_va[fin_va],
                                X_te,
                                variant=variant,
                                seed=int(seed),
                                n_estimators=n_estimators,
                                early_stopping_rounds=early_stopping_rounds,
                                n_jobs=n_jobs,
                                min_stocks_per_day=min_stocks_per_day,
                                X_va_full=X_va,
                            )
                            va_pred_dict[f"h{h}_pred_close_log_relative"] = hv_p
                            te_pred_dict[f"h{h}_pred_close_log_relative"] = ht_p
                            mh_va_by_seed[int(seed)][f"h{h}_pred_close_log_relative"] = hv_p
                            mh_te_by_seed[int(seed)][f"h{h}_pred_close_log_relative"] = ht_p

            _, va_ic_seed = daily_spearman_rank_ic(d_va, va_p, y_va, min_stocks_per_day=min_stocks_per_day)
            s_audit["val_rank_ic"] = va_ic_seed["mean_rank_ic"]
            s_audit["val_valid_dates"] = va_ic_seed["valid_ic_dates"]
            seed_audits.append(s_audit)

            seed_va_frames[int(seed)] = make_canonical_prediction_frame(
                va_keys,
                actuals=va_actuals,
                predictions=va_pred_dict,
                score_primary=va_p,
                model_name=variant,
                track="A_ohlcva",
                fold_id=fold_id,
                seed=int(seed),
                has_minute=va_hm,
            )
            seed_te_frames[int(seed)] = make_canonical_prediction_frame(
                te_keys,
                actuals=te_actuals,
                predictions=te_pred_dict,
                score_primary=te_p,
                model_name=variant,
                track="A_ohlcva",
                fold_id=fold_id,
                seed=int(seed),
                has_minute=te_hm,
            )

        # 3-seed equal-weight ensemble (seed = SEED_ENSEMBLE = 0)
        ens_va = np.mean([seed_va_preds[int(s)] for s in seeds], axis=0)
        ens_te = np.mean([seed_te_preds[int(s)] for s in seeds], axis=0)
        ens_va_pred_dict: dict[str, np.ndarray] = {}
        ens_te_pred_dict: dict[str, np.ndarray] = {}
        if variant in ("lgbm_reg", "lgbm_huber"):
            ens_va_pred_dict["h5_pred_close_log_relative"] = ens_va
            ens_te_pred_dict["h5_pred_close_log_relative"] = ens_te
            for h in range(1, HORIZON):
                key = f"h{h}_pred_close_log_relative"
                if all(key in mh_va_by_seed[int(s)] for s in seeds):
                    ens_va_pred_dict[key] = np.mean([mh_va_by_seed[int(s)][key] for s in seeds], axis=0)
                    ens_te_pred_dict[key] = np.mean([mh_te_by_seed[int(s)][key] for s in seeds], axis=0)

        ens_va_frame = make_canonical_prediction_frame(
            va_keys,
            actuals=va_actuals,
            predictions=ens_va_pred_dict,
            score_primary=ens_va,
            model_name=variant,
            track="A_ohlcva",
            fold_id=fold_id,
            seed=SEED_ENSEMBLE,
            has_minute=va_hm,
        )
        ens_te_frame = make_canonical_prediction_frame(
            te_keys,
            actuals=te_actuals,
            predictions=ens_te_pred_dict,
            score_primary=ens_te,
            model_name=variant,
            track="A_ohlcva",
            fold_id=fold_id,
            seed=SEED_ENSEMBLE,
            has_minute=te_hm,
        )

        _, va_ic_ens = daily_spearman_rank_ic(d_va, ens_va, y_va, min_stocks_per_day=min_stocks_per_day)
        val_ic_val = va_ic_ens["mean_rank_ic"]
        val_entry = {
            "variant": variant,
            "val_ensemble_rank_ic": val_ic_val,
            "val_valid_dates": va_ic_ens["valid_ic_dates"],
            "seed_val_rank_ics": {str(a["seed"]): a["val_rank_ic"] for a in seed_audits},
            "elapsed_seconds": round(time.perf_counter() - vt0, 3),
        }
        val_selection_table.append(val_entry)

        if val_ic_val is not None and val_ic_val > best_val_ic:
            best_val_ic = val_ic_val
            best_variant = variant

        variant_results[variant] = {
            "seed_valid_frames": seed_va_frames,
            "seed_test_frames": seed_te_frames,
            "ensemble_valid_frame": ens_va_frame,
            "ensemble_test_frame": ens_te_frame,
            "audit": {
                "variant": variant,
                "fold_id": fold_id,
                "seeds": [int(s) for s in seeds],
                "train_rows": int(len(tr_idx)),
                "valid_rows": int(len(va_idx)),
                "test_eligible_rows": int(len(te_idx)),
                "val_ensemble_rank_ic": val_ic_val,
                "seed_audits": seed_audits,
                "elapsed_seconds": round(time.perf_counter() - vt0, 3),
            },
        }

    if best_variant is None:
        best_variant = str(variants[0])

    # Build locked validation-winner alias frame (model_name='lgbm_selected')
    winner = variant_results[best_variant]
    sel_te_frame = winner["ensemble_test_frame"].copy()
    sel_te_frame["model_name"] = "lgbm_selected"
    sel_va_frame = winner["ensemble_valid_frame"].copy()
    sel_va_frame["model_name"] = "lgbm_selected"

    return {
        "selected_variant": best_variant,
        "selection_rule": "max_validation_3seed_ensemble_daily_rank_ic",
        "validation_selection_table": val_selection_table,
        "variants": variant_results,
        "selected_valid_frame": sel_va_frame,
        "selected_test_frame": sel_te_frame,
        "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 7. End-to-End Fold Runner (Writes Manifests + Canonical Prediction Parquets)
# ---------------------------------------------------------------------------
def run_baselines_for_fold(
    panel: PreparedBaselinePanel,
    *,
    fold_id: str,
    train_end: int,
    valid_end: int,
    test_end: int,
    out_dir: Path,
    lookback: int = LOOKBACK_DEFAULT,
    train_start: int | None = None,
    valid_start: int | None = None,
    test_start: int | None = None,
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
    seeds: Sequence[int] = TRAIN_SEEDS,
    lgbm_variants: Sequence[str] = ("lgbm_reg", "lgbm_huber", "lgbm_ranker"),
    lgbm_n_estimators: int = 600,
    lgbm_early_stopping: int = 50,
    lgbm_n_jobs: int = 4,
    multi_horizon: bool = True,
    source_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all Track A baselines (simple factors, Ridge, LightGBM) on one fold and persist Parquets."""
    fold_dir = out_dir / fold_id
    pred_dir = fold_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    masks = compute_fold_masks(
        panel,
        train_end=train_end,
        valid_end=valid_end,
        test_end=test_end,
        lookback=lookback,
        train_start=train_start,
        valid_start=valid_start,
        test_start=test_start,
    )

    split_counts = {
        "fold_id": fold_id,
        "lookback": int(lookback),
        "train_end": int(train_end),
        "valid_end": int(valid_end),
        "test_end": int(test_end),
        "train_rows": int(masks["train"].sum()),
        "valid_rows": int(masks["valid"].sum()),
        "test_eligible_rows": int(masks["test_eligible"].sum()),
        "test_evaluable_rows": int(masks["test_evaluable"].sum()),
        "test_missing_label_rows": int(masks["test_eligible"].sum() - masks["test_evaluable"].sum()),
    }

    written_files: dict[str, str] = {}
    test_summaries: dict[str, Any] = {}
    controls_df = panel.simple_factors[list(KEY_COLS) + ["reversal20", "lowvol20"]]

    # 1. Simple causal factors (valid & test)
    sf_valid = build_simple_factor_predictions(panel, masks["valid"], fold_id=fold_id)
    sf_test = build_simple_factor_predictions(panel, masks["test_eligible"], fold_id=fold_id)
    for name, df in sf_test.items():
        p_test = pred_dir / f"{name}_seed_det_test.parquet"
        written_files[str(p_test.relative_to(out_dir).as_posix())] = write_prediction_parquet(df, p_test)
        p_val = pred_dir / f"{name}_seed_det_valid.parquet"
        written_files[str(p_val.relative_to(out_dir).as_posix())] = write_prediction_parquet(sf_valid[name], p_val)
        ev = evaluate_predictions(df, controls_df=controls_df, min_stocks_per_day=min_stocks_per_day)
        test_summaries[name] = strip_private_frames(ev)

    # 2. Ridge
    ridge_va, ridge_te, ridge_audit = train_and_predict_ridge(
        panel,
        masks,
        fold_id=fold_id,
        min_stocks_per_day=min_stocks_per_day,
        multi_horizon=multi_horizon,
    )
    p_r_va = pred_dir / "ridge_seed_det_valid.parquet"
    p_r_te = pred_dir / "ridge_seed_det_test.parquet"
    written_files[str(p_r_va.relative_to(out_dir).as_posix())] = write_prediction_parquet(ridge_va, p_r_va)
    written_files[str(p_r_te.relative_to(out_dir).as_posix())] = write_prediction_parquet(ridge_te, p_r_te)
    test_summaries["ridge"] = strip_private_frames(
        evaluate_predictions(ridge_te, controls_df=controls_df, min_stocks_per_day=min_stocks_per_day)
    )

    # 3. LightGBM (each variant x seeds 7/19/37 + 3-seed ensemble + validation winner)
    lgbm_res = train_and_predict_lgbm(
        panel,
        masks,
        fold_id=fold_id,
        variants=lgbm_variants,
        seeds=seeds,
        min_stocks_per_day=min_stocks_per_day,
        n_estimators=lgbm_n_estimators,
        early_stopping_rounds=lgbm_early_stopping,
        n_jobs=lgbm_n_jobs,
        multi_horizon_for_regression=multi_horizon,
    )
    lgbm_audit_clean: dict[str, Any] = {
        "selected_variant": lgbm_res["selected_variant"],
        "selection_rule": lgbm_res["selection_rule"],
        "validation_selection_table": lgbm_res["validation_selection_table"],
        "total_elapsed_seconds": lgbm_res["total_elapsed_seconds"],
        "variants": {},
    }
    for vname, vobj in lgbm_res["variants"].items():
        lgbm_audit_clean["variants"][vname] = vobj["audit"]
        for s, sdf in vobj["seed_test_frames"].items():
            ps = pred_dir / f"{vname}_seed{s}_test.parquet"
            written_files[str(ps.relative_to(out_dir).as_posix())] = write_prediction_parquet(sdf, ps)
            pvs = pred_dir / f"{vname}_seed{s}_valid.parquet"
            written_files[str(pvs.relative_to(out_dir).as_posix())] = write_prediction_parquet(
                vobj["seed_valid_frames"][s], pvs
            )
            test_summaries[f"{vname}_seed{s}"] = strip_private_frames(
                evaluate_predictions(sdf, controls_df=controls_df, min_stocks_per_day=min_stocks_per_day)
            )
        p_ens_te = pred_dir / f"{vname}_ensemble_test.parquet"
        p_ens_va = pred_dir / f"{vname}_ensemble_valid.parquet"
        written_files[str(p_ens_te.relative_to(out_dir).as_posix())] = write_prediction_parquet(
            vobj["ensemble_test_frame"], p_ens_te
        )
        written_files[str(p_ens_va.relative_to(out_dir).as_posix())] = write_prediction_parquet(
            vobj["ensemble_valid_frame"], p_ens_va
        )
        test_summaries[f"{vname}_ensemble"] = strip_private_frames(
            evaluate_predictions(vobj["ensemble_test_frame"], controls_df=controls_df, min_stocks_per_day=min_stocks_per_day)
        )

    # Persist validation-selected LightGBM ensemble under canonical name lgbm_selected
    p_sel_te = pred_dir / "lgbm_selected_ensemble_test.parquet"
    p_sel_va = pred_dir / "lgbm_selected_ensemble_valid.parquet"
    written_files[str(p_sel_te.relative_to(out_dir).as_posix())] = write_prediction_parquet(
        lgbm_res["selected_test_frame"], p_sel_te
    )
    written_files[str(p_sel_va.relative_to(out_dir).as_posix())] = write_prediction_parquet(
        lgbm_res["selected_valid_frame"], p_sel_va
    )
    test_summaries["lgbm_selected"] = strip_private_frames(
        evaluate_predictions(lgbm_res["selected_test_frame"], controls_df=controls_df, min_stocks_per_day=min_stocks_per_day)
    )

    fold_report = {
        "fold_id": fold_id,
        "source_meta": dict(source_meta) if source_meta else {},
        "feature_manifest": panel.feature_manifest,
        "splits": split_counts,
        "ridge_audit": ridge_audit,
        "lgbm_audit": lgbm_audit_clean,
        "test_metrics": test_summaries,
        "artifacts_sha256": written_files,
    }
    write_json(fold_dir / "baselines_fold_report.json", fold_report)
    write_json(fold_dir / "feature_input_manifest.json", panel.feature_manifest)
    return fold_report
