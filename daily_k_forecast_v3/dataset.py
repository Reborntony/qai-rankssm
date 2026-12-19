"""Strictly causal daily panel builder, missing-tolerant sidecar loader, and date-grouped samplers for XTAI-FM V3."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, Sampler

from daily_k_forecast_v2.catalog import ACTIVE_IDS, LEGACY_IDS, attachment_patterns
from daily_k_forecast_v2.metrics import ohlc_components
from daily_k_forecast_v2.multifrequency import (
    CONTRACT as MF_CONTRACT,
    FREQUENCIES as MF_FREQUENCIES,
    align_intraday,
    feature_names as mf_feature_names,
    intraday_eligible,
)
from daily_k_forecast_v2.patterns import _context_channels, _talib_channels
from daily_k_forecast_v2.targets import HORIZON_TARGET_COLUMNS, build_multi_horizon_targets
from daily_k_forecast_v2.tokenize import COARSE_SIZE, FINE_SIZE, encode_bins, fit_edges

from .config import (
    ACTUAL_COLS,
    HORIZON,
    KEY_COLS,
    LOOKBACK_DEFAULT,
    PRICE_FIELDS,
    WORKTREE_ROOT,
    assert_not_in_main_repo,
    normalize_stock_code,
    normalize_stock_date,
    sha256_json,
)

BASE_NAMES: tuple[str, ...] = ("log_open", "log_high", "log_low", "log_close", "log_volume", "log_amount")
TOKEN_NAMES: tuple[str, ...] = (
    *BASE_NAMES,
    "body_range_ratio",
    "upper_shadow_ratio",
    "lower_shadow_ratio",
    "close_position_20",
    "close_position_60",
    "volume_ratio_20",
)
INTRADAY_FREQUENCIES: tuple[str, ...] = ("15m", "30m", "60m", "120m")
A_SHARE_PREFIXES: tuple[str, ...] = ("00", "30", "60", "68")


@dataclass
class PanelV3:
    """Strictly causal daily feature panel and multi-horizon exchange-calendar targets."""

    rows: pd.DataFrame
    x: np.ndarray
    target: np.ndarray
    names: list[str]
    context_end: int
    calendar: pd.DatetimeIndex
    realized_vol_20: np.ndarray
    audit: dict[str, Any] = field(default_factory=dict)


@dataclass
class SplitBundle:
    """Chronological splits distinguishing as-of-t eligible universe vs label-evaluable subset."""

    train_indices: np.ndarray
    valid_indices: np.ndarray
    test_indices: np.ndarray
    train_asof_indices: np.ndarray
    valid_asof_indices: np.ndarray
    test_asof_indices: np.ndarray
    audit: dict[str, Any] = field(default_factory=dict)


@dataclass
class StandardizerV3:
    """Train-only standardization, quantile bin edges, and target scaling parameters."""

    feature_names: list[str]
    continuous_indices: list[int]
    mean: np.ndarray
    scale: np.ndarray
    token_indices: list[int]
    token_edges: np.ndarray
    target_scale: np.ndarray
    fit_row_count: int
    fit_max_date_int: int
    resid_scale_h5: float | None = None

    def transform_features(self, values: np.ndarray) -> np.ndarray:
        """Standardize continuous columns with clipping to [-12, 12], preserving NaNs."""
        out = np.asarray(values, dtype=np.float32).copy()
        with np.errstate(invalid="ignore", divide="ignore"):
            out = (out - self.mean) / self.scale
        out = np.clip(out, -12.0, 12.0)
        out[~np.isfinite(values)] = np.nan
        return out.astype(np.float32, copy=False)

    def transform_tokens(self, values: np.ndarray) -> np.ndarray:
        if not self.token_indices:
            return np.empty((len(values), 0), dtype=np.uint8)
        token_values = np.asarray(values[:, self.token_indices], dtype=np.float32)
        return encode_bins(token_values, self.token_edges)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "continuous_indices": [int(i) for i in self.continuous_indices],
            "mean": [float(v) for v in self.mean.tolist()],
            "scale": [float(v) for v in self.scale.tolist()],
            "token_indices": [int(i) for i in self.token_indices],
            "token_edges": self.token_edges.tolist(),
            "target_scale": self.target_scale.tolist(),
            "fit_row_count": int(self.fit_row_count),
            "fit_max_date_int": int(self.fit_max_date_int),
            "resid_scale_h5": None if self.resid_scale_h5 is None else float(self.resid_scale_h5),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StandardizerV3":
        return cls(
            feature_names=list(payload["feature_names"]),
            continuous_indices=[int(i) for i in payload["continuous_indices"]],
            mean=np.asarray(payload["mean"], dtype=np.float32),
            scale=np.asarray(payload["scale"], dtype=np.float32),
            token_indices=[int(i) for i in payload["token_indices"]],
            token_edges=np.asarray(payload["token_edges"], dtype=np.float32),
            target_scale=np.asarray(payload["target_scale"], dtype=np.float32),
            fit_row_count=int(payload["fit_row_count"]),
            fit_max_date_int=int(payload["fit_max_date_int"]),
            resid_scale_h5=(
                None if payload.get("resid_scale_h5") is None else float(payload["resid_scale_h5"])
            ),
        )


def _to_date_int(value: str | int | np.datetime64 | pd.Timestamp) -> int:
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return int(pd.Timestamp(value).strftime("%Y%m%d"))
    cleaned = str(value).strip().replace("-", "")[:8]
    return int(cleaned)


def _to_timestamp(value: str | int | np.datetime64 | pd.Timestamp) -> pd.Timestamp:
    d_int = _to_date_int(value)
    return pd.to_datetime(str(d_int), format="%Y%m%d")


def load_raw_daily_frame(
    source: Path | str | pd.DataFrame,
    *,
    start_date: str | int | None = None,
    end_date: str | int | None = None,
    stock_codes: Sequence[str] | None = None,
    universe_as_of: str | int | None = None,
    max_stocks: int | None = None,
    universe_seed: int = 83,
    a_share_only: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a raw daily bar table (Parquet or DataFrame) with strictly causal as-of universe selection."""
    load_audit: dict[str, Any] = {
        "source": str(source) if not isinstance(source, pd.DataFrame) else "<in_memory_dataframe>",
        "start_date": None if start_date is None else _to_date_int(start_date),
        "end_date": None if end_date is None else _to_date_int(end_date),
        "universe_as_of": None if universe_as_of is None else _to_date_int(universe_as_of),
        "max_stocks": max_stocks,
        "universe_seed": int(universe_seed),
        "a_share_only": bool(a_share_only),
    }

    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        path = Path(source)
        pf = pq.ParquetFile(path)
        schema_names = set(pf.schema_arrow.names)
        code_col = "code" if "code" in schema_names else "stock_code"
        date_col = "date" if "date" in schema_names else "stock_date"
        date_field = pf.schema_arrow.field(date_col)
        date_is_string = str(date_field.type) in ("string", "large_string")

        filters: list[tuple[str, str, Any]] = []
        if start_date is not None:
            d_start = _to_date_int(start_date)
            filters.append((date_col, ">=", str(d_start) if date_is_string else d_start))
        if end_date is not None:
            d_end = _to_date_int(end_date)
            filters.append((date_col, "<=", str(d_end) if date_is_string else d_end))

        # Causal as-of stock selection BEFORE reading all feature columns on huge archives
        selected_codes: list[str] | None = None
        if stock_codes is not None:
            selected_codes = sorted({str(c).strip().zfill(6) for c in stock_codes})
        elif universe_as_of is not None or max_stocks is not None:
            index_tbl = pq.read_table(path, columns=[code_col, date_col], filters=filters or None).to_pandas()
            index_tbl["_code"] = normalize_stock_code(index_tbl[code_col])
            index_tbl["_date_int"] = normalize_stock_date(index_tbl[date_col])
            if universe_as_of is not None:
                cutoff_int = _to_date_int(universe_as_of)
                elig_idx = index_tbl[index_tbl["_date_int"] <= cutoff_int]
            else:
                elig_idx = index_tbl
            codes_pool = sorted(elig_idx["_code"].unique().tolist())
            if a_share_only:
                codes_pool = [c for c in codes_pool if c.startswith(A_SHARE_PREFIXES)]
            load_audit["asof_eligible_stock_pool_size"] = len(codes_pool)
            if max_stocks is not None and 0 < max_stocks < len(codes_pool):
                rng = np.random.default_rng(universe_seed)
                chosen = rng.choice(np.asarray(codes_pool, dtype=object), size=max_stocks, replace=False)
                selected_codes = sorted(str(c) for c in chosen.tolist())
            else:
                selected_codes = codes_pool

        if selected_codes is not None:
            filters.append((code_col, "in", selected_codes))

        want_cols = [
            c
            for c in (
                code_col,
                date_col,
                *PRICE_FIELDS,
                "physical_volume",
                "volume",
                "amount",
                "factor",
                "price_comparable",
                "trading_valid",
            )
            if c in schema_names
        ]
        # Preserve deduplicated order
        want_cols = list(dict.fromkeys(want_cols))
        df = pq.read_table(path, columns=want_cols, filters=filters or None).to_pandas()

    # Apply same filters for in-memory DataFrame inputs
    rename_map: dict[str, str] = {}
    if "code" in df.columns and "stock_code" not in df.columns:
        rename_map["code"] = "stock_code"
    if "date" in df.columns and "stock_date" not in df.columns:
        rename_map["date"] = "stock_date"
    if "physical_volume" in df.columns and "volume" not in df.columns:
        rename_map["physical_volume"] = "volume"
    if rename_map:
        df = df.rename(columns=rename_map)

    required = {"stock_code", "stock_date", *PRICE_FIELDS, "volume", "amount"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required daily columns: {sorted(missing)}")

    df["stock_code"] = normalize_stock_code(df["stock_code"])
    df["stock_date_int"] = normalize_stock_date(df["stock_date"])
    df["stock_date"] = pd.to_datetime(df["stock_date_int"].astype(str), format="%Y%m%d")

    if isinstance(source, pd.DataFrame):
        if start_date is not None:
            df = df[df["stock_date_int"] >= _to_date_int(start_date)]
        if end_date is not None:
            df = df[df["stock_date_int"] <= _to_date_int(end_date)]
        if stock_codes is not None:
            keep = {str(c).strip().zfill(6) for c in stock_codes}
            df = df[df["stock_code"].isin(keep)]
        elif universe_as_of is not None or max_stocks is not None:
            elig_idx = df[df["stock_date_int"] <= _to_date_int(universe_as_of)] if universe_as_of is not None else df
            codes_pool = sorted(elig_idx["stock_code"].unique().tolist())
            if a_share_only:
                codes_pool = [c for c in codes_pool if c.startswith(A_SHARE_PREFIXES)]
            load_audit["asof_eligible_stock_pool_size"] = len(codes_pool)
            if max_stocks is not None and 0 < max_stocks < len(codes_pool):
                rng = np.random.default_rng(universe_seed)
                chosen = rng.choice(np.asarray(codes_pool, dtype=object), size=max_stocks, replace=False)
                df = df[df["stock_code"].isin(set(chosen.tolist()))]
            else:
                df = df[df["stock_code"].isin(set(codes_pool))]

    load_audit["loaded_rows"] = int(len(df))
    load_audit["loaded_stocks"] = int(df["stock_code"].nunique()) if len(df) else 0
    return df.reset_index(drop=True), load_audit


def validate_and_clean_daily_frame(
    raw: pd.DataFrame,
    *,
    check_unit_anomalies: bool = True,
    max_implied_price_ratio: float = 20.0,
    drop_unit_anomalies: bool = True,
) -> tuple[pd.DataFrame, pd.DatetimeIndex, dict[str, Any]]:
    """Validate uniqueness, OHLC/volume/amount sanity, and unit consistency on raw daily bars.

    Raises ``ValueError`` on duplicate ``(stock_code, stock_date)`` keys.
    Returns ``(clean_df, exchange_calendar, audit_dict)``.
    """
    df = raw.copy()
    rename_map: dict[str, str] = {}
    if "code" in df.columns and "stock_code" not in df.columns:
        rename_map["code"] = "stock_code"
    if "date" in df.columns and "stock_date" not in df.columns:
        rename_map["date"] = "stock_date"
    if "physical_volume" in df.columns and "volume" not in df.columns:
        rename_map["physical_volume"] = "volume"
    if rename_map:
        df = df.rename(columns=rename_map)

    df["stock_code"] = normalize_stock_code(df["stock_code"])
    if "stock_date_int" not in df.columns:
        df["stock_date_int"] = normalize_stock_date(df["stock_date"])
    df["stock_date"] = pd.to_datetime(df["stock_date_int"].astype(str), format="%Y%m%d")

    dup_mask = df.duplicated(["stock_code", "stock_date_int"])
    if dup_mask.any():
        dup_n = int(dup_mask.sum())
        examples = df.loc[dup_mask, ["stock_code", "stock_date_int"]].head(5).to_dict("records")
        raise ValueError(f"Duplicate (stock_code, stock_date) rows in daily input: {dup_n} (e.g. {examples})")

    # Build full exchange calendar BEFORE dropping individual stock anomalies
    calendar = pd.DatetimeIndex(sorted(df["stock_date"].unique()))

    # Derive price_comparable / trading_valid if source came from full archive with `factor`
    if "price_comparable" not in df.columns:
        if "factor" in df.columns:
            fac = pd.to_numeric(df["factor"], errors="coerce").to_numpy(dtype=np.float64)
            df["price_comparable"] = np.isfinite(fac) & (fac > 0.0)
        else:
            df["price_comparable"] = True
    if "trading_valid" not in df.columns:
        vol_num = pd.to_numeric(df["volume"], errors="coerce")
        amt_num = pd.to_numeric(df["amount"], errors="coerce")
        df["trading_valid"] = vol_num.gt(0) & amt_num.gt(0)

    price = df[list(PRICE_FIELDS)].to_numpy(dtype=np.float64)
    vol = pd.to_numeric(df["volume"], errors="coerce").to_numpy(dtype=np.float64)
    amt = pd.to_numeric(df["amount"], errors="coerce").to_numpy(dtype=np.float64)
    pc = df["price_comparable"].eq(True).to_numpy()
    tv = df["trading_valid"].eq(True).to_numpy()

    ohlc_ok = (
        np.isfinite(price).all(axis=1)
        & (price > 0.0).all(axis=1)
        & (price[:, 1] >= price[:, [0, 2, 3]].max(axis=1))
        & (price[:, 2] <= price[:, [0, 1, 3]].min(axis=1))
    )
    vol_ok = np.isfinite(vol) & (vol > 0.0)
    amt_ok = np.isfinite(amt) & (amt >= 0.0)

    unit_anomaly = np.zeros(len(df), dtype=bool)
    if check_unit_anomalies:
        # Positive volume with zero cash amount indicates corrupted volume/amount record
        zero_amt_anom = vol_ok & (amt == 0.0)
        unit_anomaly |= zero_amt_anom
        if "factor" in df.columns:
            fac = pd.to_numeric(df["factor"], errors="coerce").to_numpy(dtype=np.float64)
            checkable = ohlc_ok & vol_ok & (amt > 0.0) & np.isfinite(fac) & (fac > 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                raw_close = price[:, 3] * fac
                vwap = amt / vol
                ratio = vwap / raw_close
            ratio_anom = checkable & (
                (~np.isfinite(ratio))
                | (ratio > max_implied_price_ratio)
                | (ratio < (1.0 / max_implied_price_ratio))
            )
            unit_anomaly |= ratio_anom

    valid = ohlc_ok & vol_ok & amt_ok & pc & tv
    if drop_unit_anomalies:
        valid = valid & (~unit_anomaly)

    clean = df.loc[valid].sort_values(["stock_code", "stock_date_int"], kind="mergesort").reset_index(drop=True)
    audit = {
        "raw_rows": int(len(df)),
        "kept_rows": int(len(clean)),
        "dropped_rows": int(len(df) - len(clean)),
        "invalid_ohlc_rows": int((~ohlc_ok).sum()),
        "invalid_volume_rows": int((~vol_ok).sum()),
        "invalid_amount_rows": int((~amt_ok).sum()),
        "not_price_comparable_rows": int((~pc).sum()),
        "not_trading_valid_rows": int((~tv).sum()),
        "unit_anomaly_rows": int(unit_anomaly.sum()),
        "calendar_days": int(len(calendar)),
        "stocks_kept": int(clean["stock_code"].nunique()) if len(clean) else 0,
    }
    return clean, calendar, audit


def prepare_panel_v3(
    source: Path | str | pd.DataFrame,
    *,
    horizon: int = HORIZON,
    start_date: str | int | None = None,
    end_date: str | int | None = None,
    stock_codes: Sequence[str] | None = None,
    universe_as_of: str | int | None = None,
    max_stocks: int | None = None,
    universe_seed: int = 83,
    a_share_only: bool = True,
    legacy_catalog: bool = False,
    check_unit_anomalies: bool = True,
    drop_unit_anomalies: bool = True,
    calendar_override: pd.DatetimeIndex | None = None,
) -> PanelV3:
    """Build strictly causal V3 daily feature panel with segment splitting at trading halts.

    Matches V2 feature geometry (6 base + 42 context + 103 attachment patterns = 151 daily features)
    while additionally preserving exact exchange-calendar label realization dates, realized 20-day
    volatility, and full row-drop reconciliation audit.
    """
    raw, load_audit = load_raw_daily_frame(
        source,
        start_date=start_date,
        end_date=end_date,
        stock_codes=stock_codes,
        universe_as_of=universe_as_of,
        max_stocks=max_stocks,
        universe_seed=universe_seed,
        a_share_only=a_share_only,
    )
    clean, calendar, clean_audit = validate_and_clean_daily_frame(
        raw,
        check_unit_anomalies=check_unit_anomalies,
        drop_unit_anomalies=drop_unit_anomalies,
    )
    if calendar_override is not None:
        calendar = pd.DatetimeIndex(sorted(pd.to_datetime(calendar_override).normalize().unique()))

    if clean.empty:
        raise ValueError("No valid trading bars remain after daily cleaning")

    labeled, target_cols = build_multi_horizon_targets(clean, calendar, horizon=horizon)
    labeled["stock_date_int"] = normalize_stock_date(labeled["stock_date"])
    labeled["session"] = calendar.get_indexer(labeled["stock_date"])

    # Split at ANY exchange-calendar gap so neither features nor rolling windows ever cross halts
    boundaries = (
        labeled["session"].diff().ne(1) | labeled["stock_code"].ne(labeled["stock_code"].shift())
    ).cumsum()
    labeled["segment_id"] = boundaries.astype(np.int64)
    labeled["segment_age"] = labeled.groupby(boundaries, sort=False).cumcount().astype(np.int64)

    pattern_ids = LEGACY_IDS if legacy_catalog else ACTIVE_IDS
    active_pattern_cols = [f"attachment_{index:03d}" for index in pattern_ids]

    n_rows = len(labeled)
    blocks: list[np.ndarray] = []
    vol20_blocks: list[np.ndarray] = []
    feature_names_out: list[str] | None = None
    n_segments = 0

    for _, bars in labeled.groupby(boundaries, sort=False):
        n_segments += 1
        previous = bars["close"].shift(1)
        base = {f"log_{key}": np.log(bars[key] / previous) for key in PRICE_FIELDS}
        for key in ("volume", "amount"):
            logged = np.log1p(bars[key])
            base[f"log_{key}"] = logged - logged.shift(1).rolling(20, min_periods=5).median()
        context = _context_channels(bars)
        patterns = attachment_patterns(bars, _talib_channels(bars))
        block_df = pd.concat((pd.DataFrame(base, index=bars.index), context, patterns[active_pattern_cols]), axis=1)
        if feature_names_out is None:
            feature_names_out = block_df.columns.to_list()
        blocks.append(block_df.to_numpy(dtype=np.float32))
        log_ret_1 = np.log(bars["close"] / previous)
        vol20_blocks.append(log_ret_1.rolling(20, min_periods=20).std(ddof=1).to_numpy(dtype=np.float32))

    assert feature_names_out is not None
    x = np.vstack(blocks).astype(np.float32, copy=False)
    x[~np.isfinite(x)] = np.nan
    realized_vol_20 = np.concatenate(vol20_blocks).astype(np.float32, copy=False)
    realized_vol_20[~np.isfinite(realized_vol_20)] = np.nan

    target = labeled[target_cols].to_numpy(dtype=np.float32).reshape(n_rows, horizon, 5)
    target[~np.isfinite(target)] = np.nan

    cal_arr = calendar.to_numpy()
    cal_int = np.asarray([int(pd.Timestamp(d).strftime("%Y%m%d")) for d in calendar], dtype=np.int32)
    sess = labeled["session"].to_numpy(dtype=np.int64)
    in_cal = (sess >= 0) & ((sess + horizon) < len(calendar))
    clipped = np.clip(sess + horizon, 0, len(calendar) - 1)
    label_end_date = np.where(in_cal, cal_arr[clipped], np.datetime64("NaT"))
    label_end_date_int = np.where(in_cal, cal_int[clipped], np.int32(0)).astype(np.int32)

    all_target_valid = np.isfinite(target).all(axis=(1, 2))
    h5_label_valid = np.isfinite(target[:, horizon - 1, 3])

    rows = labeled[
        ["stock_code", "stock_date", "stock_date_int", "session", "segment_id", "segment_age", *PRICE_FIELDS, "volume", "amount"]
    ].copy()
    rows["label_end_date"] = pd.to_datetime(label_end_date)
    rows["label_end_date_int"] = label_end_date_int
    rows["all_target_valid"] = all_target_valid
    rows["h5_label_valid"] = h5_label_valid
    rows = rows.reset_index(drop=True)

    halt_gaps = int((labeled.groupby("stock_code", sort=False)["session"].diff() > 1).sum())
    audit = {
        **load_audit,
        **clean_audit,
        "horizon": int(horizon),
        "n_daily_features": int(len(feature_names_out)),
        "n_segments": int(n_segments),
        "halt_gap_count": halt_gaps,
        "date_first": int(rows["stock_date_int"].min()),
        "date_last": int(rows["stock_date_int"].max()),
        "all_target_valid_rows": int(all_target_valid.sum()),
        "h5_label_valid_rows": int(h5_label_valid.sum()),
    }
    return PanelV3(
        rows=rows,
        x=x,
        target=target,
        names=feature_names_out,
        context_end=len(feature_names_out) - len(pattern_ids),
        calendar=calendar,
        realized_vol_20=realized_vol_20,
        audit=audit,
    )


def validate_intraday_frame_v3(
    frame: pd.DataFrame,
    session_date: str,
    expected_daily_ohlcva: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray | None, str]:
    """Validate one stock-day 1-minute frame against daily OHLCVA (rejects wrong dates, dupes, mismatches)."""
    return align_intraday(frame, session_date, np.asarray(expected_daily_ohlcva, dtype=np.float64))


def load_minute_sidecar_v3(
    sidecar_source: Path | str | pd.DataFrame | None,
    rows: pd.DataFrame,
    frequencies: Sequence[str] = INTRADAY_FREQUENCIES,
    *,
    strict_contract: bool = True,
    allowed_stock_codes: set[str] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Left-join minute sidecar on exact (stock_code, stock_date) with strict missing tolerance.

    Never copies or broadcasts 96-stock minute features to uncovered stocks. Uncovered rows receive
    all-NaN feature values and ``has_minute = False``.
    """
    n_rows = len(rows)
    freq_list = tuple(frequencies)
    if sidecar_source is None:
        empty = {
            freq: np.full((n_rows, len(mf_feature_names(freq))), np.nan, dtype=np.float32)
            for freq in freq_list
        }
        has_minute = np.zeros(n_rows, dtype=bool)
        return empty, has_minute, {"sidecar_present": False, "matched_rows": 0, "total_rows": n_rows}

    all_names = [col for freq in freq_list for col in mf_feature_names(freq)]
    if isinstance(sidecar_source, pd.DataFrame):
        sidecar = sidecar_source.copy()
    else:
        path = Path(sidecar_source)
        read_cols = [*KEY_COLS, "contract", *all_names] if strict_contract else [*KEY_COLS, *all_names]
        sidecar = pd.read_parquet(path, columns=read_cols)

    if strict_contract:
        if "contract" not in sidecar.columns or sidecar.empty or not sidecar["contract"].eq(MF_CONTRACT).all():
            raise ValueError(f"Expected aligned {MF_CONTRACT} multi-frequency sidecar")

    sidecar["stock_code"] = normalize_stock_code(sidecar["stock_code"])
    sidecar["stock_date_int"] = normalize_stock_date(sidecar["stock_date"])

    if sidecar.duplicated(["stock_code", "stock_date_int"]).any():
        dup_n = int(sidecar.duplicated(["stock_code", "stock_date_int"]).sum())
        raise ValueError(f"Duplicate (stock_code, stock_date) rows in minute sidecar: {dup_n}")

    if allowed_stock_codes is not None:
        norm_allowed = {str(c).strip().zfill(6) for c in allowed_stock_codes}
        sidecar = sidecar[sidecar["stock_code"].isin(norm_allowed)]

    left_keys = pd.DataFrame(
        {
            "stock_code": normalize_stock_code(rows["stock_code"]),
            "stock_date_int": normalize_stock_date(
                rows["stock_date_int"] if "stock_date_int" in rows.columns else rows["stock_date"]
            ),
        }
    )
    merged = left_keys.merge(
        sidecar[["stock_code", "stock_date_int", *all_names]],
        on=["stock_code", "stock_date_int"],
        how="left",
        validate="one_to_one",
    )

    side_features: dict[str, np.ndarray] = {}
    intraday_finite_masks: list[np.ndarray] = []
    for freq in freq_list:
        cols = mf_feature_names(freq)
        arr = merged[cols].to_numpy(dtype=np.float32)
        arr[~np.isfinite(arr)] = np.nan
        side_features[freq] = arr
        if freq in INTRADAY_FREQUENCIES:
            intraday_finite_masks.append(np.isfinite(arr).all(axis=1))

    if intraday_finite_masks:
        has_minute = np.logical_and.reduce(intraday_finite_masks)
    else:
        has_minute = np.zeros(n_rows, dtype=bool)

    audit = {
        "sidecar_present": True,
        "sidecar_rows": int(len(sidecar)),
        "sidecar_stocks": int(sidecar["stock_code"].nunique()) if len(sidecar) else 0,
        "panel_rows": int(n_rows),
        "has_minute_rows": int(has_minute.sum()),
        "has_minute_rate": float(has_minute.mean()) if n_rows else 0.0,
        "frequencies": list(freq_list),
    }
    return side_features, has_minute, audit


def split_windows_v3(
    panel: PanelV3,
    *,
    lookback: int = LOOKBACK_DEFAULT,
    train_end: str | int,
    valid_end: str | int,
    test_end: str | int | None = None,
    side_features: Mapping[str, np.ndarray] | None = None,
    min_intraday_days: int = 0,
    allow_empty_splits: bool = False,
) -> SplitBundle:
    """Create strict chronological splits separating as-of-t eligibility from future label availability.

    Boundary isolation uses exchange-calendar label realization date ``label_end_date`` (t + H):
      - train: ``label_end_date <= train_end``
      - valid: ``origin_date > train_end`` AND ``label_end_date <= valid_end``
      - test:  ``origin_date > valid_end`` AND (``label_end_date <= test_end`` if specified else in calendar)

    Future suspension or delisting after ``t`` NEVER removes an origin from ``*_asof_indices``.
    """
    train_end_int = _to_date_int(train_end)
    valid_end_int = _to_date_int(valid_end)
    test_end_int = None if test_end is None else _to_date_int(test_end)
    if not train_end_int < valid_end_int:
        raise ValueError(f"train_end ({train_end_int}) must be strictly before valid_end ({valid_end_int})")
    if test_end_int is not None and not valid_end_int < test_end_int:
        raise ValueError(f"valid_end ({valid_end_int}) must be strictly before test_end ({test_end_int})")
    if not 0 <= min_intraday_days <= lookback:
        raise ValueError(f"min_intraday_days ({min_intraday_days}) must be in [0, {lookback}]")

    origin_int = panel.rows["stock_date_int"].to_numpy(dtype=np.int32)
    end_int = panel.rows["label_end_date_int"].to_numpy(dtype=np.int32)
    in_cal = end_int > 0

    # Strictly as-of-t eligibility: ONLY depends on <= t continuous daily bar history
    asof_eligible = panel.rows["segment_age"].to_numpy(dtype=np.int64) >= (lookback - 1)
    # Label-evaluable subset: all multi-horizon targets finite (matches V2 52,103 reconciliation)
    label_evaluable = asof_eligible & panel.rows["all_target_valid"].to_numpy(dtype=bool)

    train_time = in_cal & (end_int <= train_end_int)
    valid_time = in_cal & (origin_int > train_end_int) & (end_int <= valid_end_int)
    if test_end_int is not None:
        test_time = in_cal & (origin_int > valid_end_int) & (end_int <= test_end_int)
    else:
        test_time = in_cal & (origin_int > valid_end_int)

    pre_filter_asof = [
        np.flatnonzero(asof_eligible & train_time),
        np.flatnonzero(asof_eligible & valid_time),
        np.flatnonzero(asof_eligible & test_time),
    ]
    pre_filter_eval = [
        np.flatnonzero(label_evaluable & train_time),
        np.flatnonzero(label_evaluable & valid_time),
        np.flatnonzero(label_evaluable & test_time),
    ]

    if min_intraday_days > 0:
        if side_features is None or not all(f in side_features for f in INTRADAY_FREQUENCIES):
            raise ValueError("min_intraday_days > 0 requires aligned 15m/30m/60m/120m side_features")
        cohort = intraday_eligible(dict(side_features), lookback, min_intraday_days)
        asof_splits = [idx[cohort[idx]] for idx in pre_filter_asof]
        eval_splits = [idx[cohort[idx]] for idx in pre_filter_eval]
    else:
        asof_splits = pre_filter_asof
        eval_splits = pre_filter_eval

    if not allow_empty_splits and not all(len(s) > 0 for s in eval_splits):
        raise ValueError(
            f"Empty chronological split: eval={[len(s) for s in eval_splits]}, "
            f"asof={[len(s) for s in asof_splits]}"
        )

    def _span(indices: np.ndarray) -> dict[str, Any]:
        if len(indices) == 0:
            return {"rows": 0, "stocks": 0, "days": 0, "first_origin": None, "last_origin": None, "max_label_end": None}
        sub = panel.rows.iloc[indices]
        return {
            "rows": int(len(indices)),
            "stocks": int(sub["stock_code"].nunique()),
            "days": int(sub["stock_date_int"].nunique()),
            "first_origin": int(sub["stock_date_int"].min()),
            "last_origin": int(sub["stock_date_int"].max()),
            "max_label_end": int(sub["label_end_date_int"].max()),
        }

    audit = {
        "lookback": int(lookback),
        "train_end": train_end_int,
        "valid_end": valid_end_int,
        "test_end": test_end_int,
        "min_intraday_days": int(min_intraday_days),
        "pre_filter_label_evaluable_counts": [int(len(s)) for s in pre_filter_eval],
        "pre_filter_asof_eligible_counts": [int(len(s)) for s in pre_filter_asof],
        "post_filter_label_evaluable_counts": [int(len(s)) for s in eval_splits],
        "post_filter_asof_eligible_counts": [int(len(s)) for s in asof_splits],
        "future_unavailable_label_rows": {
            "train": int(len(asof_splits[0]) - len(eval_splits[0])),
            "valid": int(len(asof_splits[1]) - len(eval_splits[1])),
            "test": int(len(asof_splits[2]) - len(eval_splits[2])),
        },
        "splits_label_evaluable": {
            "train": _span(eval_splits[0]),
            "valid": _span(eval_splits[1]),
            "test": _span(eval_splits[2]),
        },
        "splits_asof_eligible": {
            "train": _span(asof_splits[0]),
            "valid": _span(asof_splits[1]),
            "test": _span(asof_splits[2]),
        },
    }

    return SplitBundle(
        train_indices=eval_splits[0],
        valid_indices=eval_splits[1],
        test_indices=eval_splits[2],
        train_asof_indices=asof_splits[0],
        valid_asof_indices=asof_splits[1],
        test_asof_indices=asof_splits[2],
        audit=audit,
    )


def compute_fit_rows_mask(n_panel_rows: int, train_indices: np.ndarray, lookback: int) -> np.ndarray:
    """Compute boolean mask of rows belonging exclusively to training input windows [idx - lookback + 1, idx]."""
    points = np.zeros(n_panel_rows + 1, dtype=np.int32)
    idx = np.asarray(train_indices, dtype=np.int64)
    if len(idx) == 0:
        return np.zeros(n_panel_rows, dtype=bool)
    starts = idx - lookback + 1
    if (starts < 0).any():
        raise ValueError("Training window start index became negative; check segment_age >= lookback - 1")
    np.add.at(points, starts, 1)
    np.add.at(points, idx + 1, -1)
    return points[:-1].cumsum() > 0


def assemble_feature_matrix(
    panel: PanelV3,
    *,
    feature_mode: str = "patterns",
    frequencies: Sequence[str] = (),
    side_features: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, list[str], int, int, dict[str, int]]:
    """Assemble daily + optional frequency sidecar feature matrix in canonical column order."""
    n_base = len(BASE_NAMES)
    n_cont = panel.context_end if feature_mode != "raw" else n_base
    n_daily = len(panel.names) if feature_mode == "patterns" else n_cont
    names = list(panel.names[:n_daily])
    values = panel.x[:, :n_daily]

    frequency_sizes: dict[str, int] = {}
    if frequencies:
        if side_features is None:
            raise ValueError("frequencies requested but side_features is None")
        extra_blocks = []
        for freq in frequencies:
            arr = side_features[freq]
            extra_blocks.append(arr)
            f_names = mf_feature_names(freq)
            frequency_sizes[freq] = len(f_names)
            names.extend(f_names)
        values = np.column_stack((values, *extra_blocks)).astype(np.float32, copy=False)

    return values, names, n_cont, n_daily, frequency_sizes


def fit_transforms_train_only(
    panel: PanelV3,
    values: np.ndarray,
    names: Sequence[str],
    *,
    n_cont: int,
    n_daily: int,
    train_indices: np.ndarray,
    lookback: int,
    use_tokens: bool = True,
    train_resid_h5: np.ndarray | None = None,
) -> StandardizerV3:
    """Fit standardization, quantile token bin edges, and target scales strictly on training rows."""
    fit_rows = compute_fit_rows_mask(len(panel.rows), train_indices, lookback)
    if not fit_rows.any():
        raise ValueError("fit_rows mask is empty; cannot fit train-only transforms")

    continuous_indices = [*range(n_cont), *range(n_daily, len(names))]
    mean = np.zeros(len(names), dtype=np.float32)
    scale = np.ones(len(names), dtype=np.float32)
    for col_idx in continuous_indices:
        col_vals = values[fit_rows, col_idx]
        col_vals = col_vals[np.isfinite(col_vals)]
        if len(col_vals) > 0:
            mean[col_idx] = float(col_vals.mean())
            scale[col_idx] = float(max(col_vals.std(), 1e-5))

    token_indices = [names.index(name) for name in TOKEN_NAMES if name in names] if use_tokens else []
    if token_indices:
        token_values = values[fit_rows][:, token_indices]
        edges = fit_edges(token_values)
    else:
        edges = np.empty((0, FINE_SIZE - 1), dtype=np.float32)

    train_targets = panel.target[train_indices]
    target_scale = np.maximum(np.nanquantile(np.abs(train_targets), 0.75, axis=0), 0.001).astype(np.float32)

    resid_scale_h5: float | None = None
    if train_resid_h5 is not None:
        valid_r = train_resid_h5[np.isfinite(train_resid_h5)]
        if len(valid_r) == 0:
            raise ValueError("No finite residual targets in train_indices")
        resid_scale_h5 = float(max(float(np.quantile(np.abs(valid_r), 0.75)), 0.001))

    fit_max_date_int = int(panel.rows.loc[fit_rows, "stock_date_int"].max())
    return StandardizerV3(
        feature_names=list(names),
        continuous_indices=continuous_indices,
        mean=mean,
        scale=scale,
        token_indices=token_indices,
        token_edges=edges,
        target_scale=target_scale,
        fit_row_count=int(fit_rows.sum()),
        fit_max_date_int=fit_max_date_int,
        resid_scale_h5=resid_scale_h5,
    )


class CandleWindowsV3(Dataset):
    """Windowed dataset yielding inputs, tokens, scaled targets, full H5 return, base prediction, and date_id."""

    def __init__(
        self,
        x: torch.Tensor,
        tokens: torch.Tensor,
        target_scaled: torch.Tensor,
        full_close_h5: torch.Tensor,
        base_pred_h5: torch.Tensor,
        date_ids: np.ndarray,
        indices: np.ndarray,
        lookback: int,
    ) -> None:
        self.x = x
        self.tokens = tokens
        self.target_scaled = target_scaled
        self.full_close_h5 = full_close_h5
        self.base_pred_h5 = base_pred_h5
        self.date_ids = np.asarray(date_ids, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.lookback = int(lookback)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, ...]:
        row = int(self.indices[position])
        window = slice(row - self.lookback + 1, row + 1)
        return (
            self.x[window],
            self.tokens[window],
            self.target_scaled[row],
            self.full_close_h5[row],
            self.base_pred_h5[row],
            torch.tensor(self.date_ids[row], dtype=torch.long),
            torch.tensor(row, dtype=torch.long),
        )


class DateBatchSampler(Sampler[list[int]]):
    """Yields batches grouped strictly by complete trading dates (a trading date is NEVER split)."""

    def __init__(
        self,
        dataset_date_ids: np.ndarray,
        *,
        max_batch_size: int = 256,
        shuffle_dates: bool = True,
        shuffle_within_date: bool = False,
        seed: int = 7,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        self.date_ids = np.asarray(dataset_date_ids, dtype=np.int64)
        self.max_batch_size = int(max_batch_size)
        self.shuffle_dates = bool(shuffle_dates)
        self.shuffle_within_date = bool(shuffle_within_date)
        self.seed = int(seed)
        self._epoch = 0

        # Group dataset positions [0..N-1] by trading date
        order = np.argsort(self.date_ids, kind="mergesort")
        sorted_dates = self.date_ids[order]
        unique_dates, starts = np.unique(sorted_dates, return_index=True)
        splits = np.split(order, starts[1:])
        self.unique_dates: list[int] = [int(d) for d in unique_dates.tolist()]
        self.date_groups: list[list[int]] = [grp.tolist() for grp in splits]
        self._batches_cache = self._build_batches(epoch=0)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _build_batches(self, epoch: int) -> list[list[int]]:
        if not self.date_groups:
            return []
        rng = np.random.default_rng(self.seed + epoch * 10007)
        group_order = np.arange(len(self.date_groups))
        if self.shuffle_dates:
            rng.shuffle(group_order)

        batches: list[list[int]] = []
        current: list[int] = []
        for grp_idx in group_order:
            grp = list(self.date_groups[int(grp_idx)])
            if self.shuffle_within_date and len(grp) > 1:
                rng.shuffle(grp)
            # Never split a single trading date across batches
            if current and (len(current) + len(grp) > self.max_batch_size):
                batches.append(current)
                current = grp
            else:
                current.extend(grp)
        if current:
            batches.append(current)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        batches = self._build_batches(self._epoch)
        self._epoch += 1
        return iter(batches)

    def __len__(self) -> int:
        return len(self._batches_cache)


class RandomWindowSampler(Sampler[list[int]]):
    """Control batch sampler yielding standard shuffled random-window mini-batches."""

    def __init__(
        self,
        n_samples: int,
        *,
        batch_size: int = 256,
        shuffle: bool = True,
        seed: int = 7,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.n_samples = int(n_samples)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        order = np.arange(self.n_samples, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch * 10007)
            rng.shuffle(order)
        self._epoch += 1
        batches = [order[i : i + self.batch_size].tolist() for i in range(0, self.n_samples, self.batch_size)]
        return iter(batches)

    def __len__(self) -> int:
        return (self.n_samples + self.batch_size - 1) // self.batch_size if self.n_samples > 0 else 0


def build_actuals_dict(panel: PanelV3, indices: np.ndarray, *, horizon: int = HORIZON) -> dict[str, np.ndarray]:
    """Extract canonical ``ACTUAL_COLS`` from ``panel.target[indices]`` preserving NaNs cleanly."""
    idx = np.asarray(indices, dtype=np.int64)
    tgt = panel.target[idx]  # [N, H, 5]
    out: dict[str, np.ndarray] = {}
    for step in range(horizon):
        step_vals = tgt[:, step, :]
        valid_ohlc = np.isfinite(step_vals[:, :4]).all(axis=1)
        comps = np.full((len(idx), 4), np.nan, dtype=np.float64)
        if valid_ohlc.any():
            comps[valid_ohlc] = ohlc_components(step_vals[valid_ohlc].astype(np.float64))
        for j, field_name in enumerate(PRICE_FIELDS):
            out[f"h{step + 1}_actual_{field_name}_log_relative"] = comps[:, j]
    return out


def panel_cache_path(cache_key: Mapping[str, Any]) -> Path:
    """Return a deterministic worktree-only cache path for prepared panels."""
    digest = sha256_json(dict(cache_key))[:16]
    return assert_not_in_main_repo(WORKTREE_ROOT / "tmp" / "daily_k_forecast_v3" / "_panel_cache" / f"panel_{digest}.npz")
