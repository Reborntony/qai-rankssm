"""Multi-horizon causal target construction for up to five new candles."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

HORIZON = 5
HORIZON_TARGET_COLUMNS = [
    "target_open_gap",
    "target_upper_excursion",
    "target_lower_excursion",
    "target_close_return",
    "target_delta_log_volume",
]


def _date_rank(market_dates: Sequence[object]) -> pd.Series:
    dates = pd.DatetimeIndex(pd.to_datetime(market_dates)).normalize().unique().sort_values()
    return pd.Series(np.arange(len(dates), dtype=np.int64), index=dates)


def build_multi_horizon_targets(
    frame: pd.DataFrame,
    market_dates: Sequence[object] | None = None,
    horizon: int = HORIZON,
    volume_window: int = 20,
) -> tuple[pd.DataFrame, list[str]]:
    """Build direct targets ``[row, horizon, target]`` flattened into named columns.

    The function accepts one stock or a frame containing multiple stock codes.  Each
    horizon is shifted directly from the observed future candle, rather than feeding
    the model's own forecast back into the next step.
    """
    if horizon < 1 or horizon > HORIZON:
        raise ValueError(f"horizon must be in [1, {HORIZON}]")
    required = {"stock_date", "open", "high", "low", "close", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing target columns: {sorted(missing)}")
    data = frame.copy().reset_index(drop=True)
    data["stock_date"] = pd.to_datetime(data["stock_date"]).dt.normalize()
    if "stock_code" not in data:
        data["stock_code"] = "_single_stock"
    data = data.sort_values(["stock_code", "stock_date"], kind="stable").reset_index(drop=True)
    if data.duplicated(["stock_code", "stock_date"]).any():
        raise ValueError("Duplicate stock/session in target data")
    if market_dates is None:
        market_dates = data["stock_date"].drop_duplicates().sort_values().tolist()
    ranks = _date_rank(market_dates)
    data["_market_rank"] = data["stock_date"].map(ranks)
    group = data.groupby("stock_code", sort=False)
    baseline = np.log1p(data["volume"].clip(lower=0.0)).groupby(data["stock_code"]).transform(
        lambda s: s.rolling(volume_window, min_periods=volume_window).median()
    )
    data["_volume_baseline_log"] = baseline
    output_columns: list[str] = []
    for step in range(1, horizon + 1):
        suffix = f"_h{step}"
        future_date = group["stock_date"].shift(-step)
        future_rank = future_date.map(ranks)
        current_rank = data["_market_rank"]
        current_valid = data["volume"].gt(0)
        if "trading_valid" in data:
            current_valid &= data["trading_valid"].eq(True)
        if "price_comparable" in data:
            current_valid &= data["price_comparable"].eq(True)
        consecutive = future_rank.eq(current_rank + step) & current_valid
        valid_by_code = current_valid.groupby(data["stock_code"], sort=False)
        for offset in range(1, step + 1):
            consecutive &= valid_by_code.shift(-offset, fill_value=False)
        future_open = group["open"].shift(-step)
        future_high = group["high"].shift(-step)
        future_low = group["low"].shift(-step)
        future_close = group["close"].shift(-step)
        future_volume = group["volume"].shift(-step)
        current_close = data["close"]
        target_open_gap = np.log(future_open / current_close)
        target_close_return = np.log(future_close / current_close)
        target_upper = np.log(future_high / pd.concat([future_open, future_close], axis=1).max(axis=1))
        target_lower = np.log(pd.concat([future_open, future_close], axis=1).min(axis=1) / future_low)
        target_volume = np.log1p(future_volume.clip(lower=0.0)) - data["_volume_baseline_log"]
        values = {
            f"target_open_gap{suffix}": target_open_gap,
            f"target_upper_excursion{suffix}": target_upper,
            f"target_lower_excursion{suffix}": target_lower,
            f"target_close_return{suffix}": target_close_return,
            f"target_delta_log_volume{suffix}": target_volume,
        }
        for name, value in values.items():
            data[name] = value.where(consecutive)
            output_columns.append(name)
    data = data.drop(columns=["_market_rank", "_volume_baseline_log"])
    return data, output_columns
