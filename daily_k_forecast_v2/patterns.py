"""TA-Lib reference scores and causal price-position context."""

from __future__ import annotations

import numpy as np
import pandas as pd


# Fixed library schema. Scores retain direction and confirmation magnitude.
TALIB_NAMES = [
    "CDL2CROWS", "CDL3BLACKCROWS", "CDL3INSIDE", "CDL3LINESTRIKE", "CDL3OUTSIDE",
    "CDL3STARSINSOUTH", "CDL3WHITESOLDIERS", "CDLABANDONEDBABY", "CDLADVANCEBLOCK",
    "CDLBELTHOLD", "CDLBREAKAWAY", "CDLCLOSINGMARUBOZU", "CDLCONCEALBABYSWALL",
    "CDLCOUNTERATTACK", "CDLDARKCLOUDCOVER", "CDLDOJI", "CDLDOJISTAR", "CDLDRAGONFLYDOJI",
    "CDLENGULFING", "CDLEVENINGDOJISTAR", "CDLEVENINGSTAR", "CDLGAPSIDESIDEWHITE",
    "CDLGRAVESTONEDOJI", "CDLHAMMER", "CDLHANGINGMAN", "CDLHARAMI", "CDLHARAMICROSS",
    "CDLHIGHWAVE", "CDLHIKKAKE", "CDLHIKKAKEMOD", "CDLHOMINGPIGEON", "CDLIDENTICAL3CROWS",
    "CDLINNECK", "CDLINVERTEDHAMMER", "CDLKICKING", "CDLKICKINGBYLENGTH", "CDLLADDERBOTTOM",
    "CDLLONGLEGGEDDOJI", "CDLLONGLINE", "CDLMARUBOZU", "CDLMATCHINGLOW", "CDLMATHOLD",
    "CDLMORNINGDOJISTAR", "CDLMORNINGSTAR", "CDLONNECK", "CDLPIERCING", "CDLRICKSHAWMAN",
    "CDLRISEFALL3METHODS", "CDLSEPARATINGLINES", "CDLSHOOTINGSTAR", "CDLSHORTLINE",
    "CDLSPINNINGTOP", "CDLSTALLEDPATTERN", "CDLSTICKSANDWICH", "CDLTAKURI", "CDLTASUKIGAP",
    "CDLTHRUSTING", "CDLTRISTAR", "CDLUNIQUE3RIVER", "CDLUPSIDEGAP2CROWS", "CDLXSIDEGAP3METHODS",
]

# Exactly 42 continuous channels.  All are computed from the current or earlier
# bars only; rolling references use shift(1) where a baseline is intended.
_CONTEXT_NAMES = [
    "body_pct", "range_pct", "body_range_ratio", "upper_shadow_ratio", "lower_shadow_ratio",
    "close_location", "gap_pct", "return_1", "return_2", "return_3", "return_5", "return_10",
    "return_20", "range_ratio_5", "range_ratio_20", "body_ratio_5", "body_ratio_20",
    "volume_ratio_5", "volume_ratio_20", "volume_percentile_20", "volume_percentile_60",
    "close_position_20", "close_position_60", "close_position_120", "distance_high_20",
    "distance_low_20", "distance_high_60", "distance_low_60", "distance_high_120",
    "distance_low_120", "ma_gap_5", "ma_gap_20", "ma_gap_60", "trend_slope_5",
    "trend_slope_20", "trend_slope_60", "atr_pct_14", "atr_pct_20", "consecutive_up_3",
    "consecutive_down_3", "inside_bar", "outside_bar",
]


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    out = a / b.replace(0.0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def _rolling_position(close: pd.Series, low: pd.Series, high: pd.Series, window: int) -> pd.Series:
    hi = high.shift(1).rolling(window, min_periods=max(5, window // 2)).max()
    lo = low.shift(1).rolling(window, min_periods=max(5, window // 2)).min()
    return _safe_div(close - lo, hi - lo)


def _talib_channels(frame: pd.DataFrame) -> pd.DataFrame:
    import talib
    from talib import abstract

    ohlc = [frame[name].to_numpy(dtype=np.float64) for name in ("open", "high", "low", "close")]
    result = {}
    for name in TALIB_NAMES:
        values = getattr(talib, name)(*ohlc).astype(np.float32) / 100.0
        values[:abstract.Function(name).lookback] = np.nan
        result[f"pattern_{name.lower()}"] = values
    return pd.DataFrame(result, index=frame.index)


def _context_channels(frame: pd.DataFrame) -> pd.DataFrame:
    op = pd.to_numeric(frame["open"], errors="coerce")
    hi = pd.to_numeric(frame["high"], errors="coerce")
    lo = pd.to_numeric(frame["low"], errors="coerce")
    cl = pd.to_numeric(frame["close"], errors="coerce")
    vol = pd.to_numeric(frame["volume"], errors="coerce").clip(lower=0.0)
    prev = cl.shift(1)
    candle_range = (hi - lo).clip(lower=0.0)
    body = cl - op
    abs_body = body.abs()
    upper = hi - pd.concat([op, cl], axis=1).max(axis=1)
    lower = pd.concat([op, cl], axis=1).min(axis=1) - lo
    log_return = np.log(cl / prev)
    true_range = pd.concat([hi - lo, (hi - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
    atr14 = true_range.rolling(14, min_periods=5).mean()
    atr20 = true_range.rolling(20, min_periods=8).mean()
    range_pct = _safe_div(candle_range, prev)
    body_pct = _safe_div(body, prev)
    range_mean5 = range_pct.shift(1).rolling(5, min_periods=3).mean()
    range_mean20 = range_pct.shift(1).rolling(20, min_periods=5).mean()
    body_mean5 = body_pct.abs().shift(1).rolling(5, min_periods=3).mean()
    body_mean20 = body_pct.abs().shift(1).rolling(20, min_periods=5).mean()
    vol_mean5 = vol.shift(1).rolling(5, min_periods=3).mean()
    vol_mean20 = vol.shift(1).rolling(20, min_periods=5).mean()
    vol_rank20 = vol.rolling(20, min_periods=5).rank(pct=True)
    vol_rank60 = vol.rolling(60, min_periods=10).rank(pct=True)
    trend5 = np.log(cl / cl.shift(5)) / 5.0
    trend20 = np.log(cl / cl.shift(20)) / 20.0
    trend60 = np.log(cl / cl.shift(60)) / 60.0
    up = (log_return > 0).astype(float)
    down = (log_return < 0).astype(float)
    result = {
        "body_pct": body_pct,
        "range_pct": range_pct,
        "body_range_ratio": _safe_div(abs_body, candle_range),
        "upper_shadow_ratio": _safe_div(upper, candle_range),
        "lower_shadow_ratio": _safe_div(lower, candle_range),
        "close_location": _safe_div(cl - lo, candle_range),
        "gap_pct": _safe_div(op - prev, prev),
        "return_1": log_return,
        "return_2": np.log(cl / cl.shift(2)),
        "return_3": np.log(cl / cl.shift(3)),
        "return_5": np.log(cl / cl.shift(5)),
        "return_10": np.log(cl / cl.shift(10)),
        "return_20": np.log(cl / cl.shift(20)),
        "range_ratio_5": _safe_div(range_pct, range_mean5),
        "range_ratio_20": _safe_div(range_pct, range_mean20),
        "body_ratio_5": _safe_div(body_pct.abs(), body_mean5),
        "body_ratio_20": _safe_div(body_pct.abs(), body_mean20),
        "volume_ratio_5": _safe_div(vol, vol_mean5),
        "volume_ratio_20": _safe_div(vol, vol_mean20),
        "volume_percentile_20": vol_rank20,
        "volume_percentile_60": vol_rank60,
        "close_position_20": _rolling_position(cl, lo, hi, 20),
        "close_position_60": _rolling_position(cl, lo, hi, 60),
        "close_position_120": _rolling_position(cl, lo, hi, 120),
        "distance_high_20": _safe_div(cl, hi.shift(1).rolling(20, min_periods=5).max()) - 1.0,
        "distance_low_20": _safe_div(cl, lo.shift(1).rolling(20, min_periods=5).min()) - 1.0,
        "distance_high_60": _safe_div(cl, hi.shift(1).rolling(60, min_periods=10).max()) - 1.0,
        "distance_low_60": _safe_div(cl, lo.shift(1).rolling(60, min_periods=10).min()) - 1.0,
        "distance_high_120": _safe_div(cl, hi.shift(1).rolling(120, min_periods=20).max()) - 1.0,
        "distance_low_120": _safe_div(cl, lo.shift(1).rolling(120, min_periods=20).min()) - 1.0,
        "ma_gap_5": _safe_div(cl, cl.rolling(5, min_periods=3).mean()) - 1.0,
        "ma_gap_20": _safe_div(cl, cl.rolling(20, min_periods=5).mean()) - 1.0,
        "ma_gap_60": _safe_div(cl, cl.rolling(60, min_periods=10).mean()) - 1.0,
        "trend_slope_5": trend5,
        "trend_slope_20": trend20,
        "trend_slope_60": trend60,
        "atr_pct_14": _safe_div(atr14, prev),
        "atr_pct_20": _safe_div(atr20, prev),
        "consecutive_up_3": up.rolling(3, min_periods=3).sum(),
        "consecutive_down_3": down.rolling(3, min_periods=3).sum(),
        "inside_bar": ((hi < hi.shift(1)) & (lo > lo.shift(1))).astype(float),
        "outside_bar": ((hi > hi.shift(1)) & (lo < lo.shift(1))).astype(float),
    }
    return pd.DataFrame(result, index=frame.index)[_CONTEXT_NAMES]


def build_103_channel_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return exactly 103 causal pattern/context channels for one stock."""
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")
    data = frame.reset_index(drop=True).copy()
    return pd.concat([_talib_channels(data), _context_channels(data)], axis=1).astype(np.float32)

