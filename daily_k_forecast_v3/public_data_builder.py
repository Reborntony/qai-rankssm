"""Offline public A-share OHLCVA converter, validator, and synthetic CI panel generator.

Enables external reviewers and zero-data GitHub CI runs to reproduce the full XTAI-FM V3
pipeline using standard public A-share exports (AkShare, Baostock, Tushare, or canonical
CSV/Parquet files) or a deterministic synthetic multi-stock panel—without requiring access
to internal ``local_disk/`` archives or any live network calls.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import (
    PRICE_FIELDS,
    WORKTREE_ROOT,
    assert_not_in_main_repo,
    normalize_stock_date,
    sha256_file,
    write_json,
)

# Exact daily panel schema expected by daily_k_forecast_v3.dataset.build_daily_panel
PUBLIC_PANEL_COLUMNS: tuple[str, ...] = (
    "code",
    "date",
    "open",
    "high",
    "low",
    "close",
    "physical_volume",
    "amount",
    "price_comparable",
    "trading_valid",
)

A_SHARE_PREFIXES: tuple[str, ...] = ("00", "30", "60", "68")
CODE_DIGITS_RE = re.compile(r"(\d{6})")

# Column aliases across AkShare, Baostock, Tushare, and canonical English exports
SCHEMA_ALIASES: dict[str, dict[str, str]] = {
    "akshare": {
        "股票代码": "code",
        "代码": "code",
        "日期": "date",
        "开盘": "open",
        "开盘价": "open",
        "最高": "high",
        "最高价": "high",
        "最低": "low",
        "最低价": "low",
        "收盘": "close",
        "收盘价": "close",
        "成交量": "volume",
        "成交量（手）": "volume",
        "成交额": "amount",
        "成交额（元）": "amount",
        "复权因子": "factor",
    },
    "baostock": {
        "code": "code",
        "date": "date",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
        "amount": "amount",
        "tradestatus": "tradestatus",
        "factor": "factor",
    },
    "tushare": {
        "ts_code": "code",
        "trade_date": "date",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "vol": "volume",
        "amount": "amount",
        "adj_factor": "factor",
    },
    "canonical": {
        "stock_code": "code",
        "code": "code",
        "symbol": "code",
        "stock_date": "date",
        "date": "date",
        "trade_date": "date",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "physical_volume": "volume",
        "volume": "volume",
        "amount": "amount",
        "factor": "factor",
        "price_factor": "factor",
        "price_comparable": "price_comparable",
        "trading_valid": "trading_valid",
    },
}


def extract_six_digit_code(values: pd.Series | Sequence[Any]) -> pd.Series:
    """Normalize codes like 'sh.600000', '000001.SZ', 'SZ000001', or 1 to 6-digit strings."""
    series = pd.Series(values)

    def _clean(val: Any) -> str:
        text = str(val).strip()
        if text.endswith(".0"):
            text = text[:-2]
        m = CODE_DIGITS_RE.search(text)
        if m:
            return m.group(1)
        digits = re.sub(r"\D", "", text)
        if not digits:
            raise ValueError(f"Cannot extract 6-digit A-share code from {val!r}")
        return digits.zfill(6)[-6:]

    return series.map(_clean).astype("object")


def detect_public_schema(columns: Sequence[str]) -> str:
    """Detect whether an input table matches AkShare, Tushare, Baostock, or canonical schema."""
    col_set = set(columns)
    if {"日期", "开盘", "收盘"}.issubset(col_set) or {"日期", "开盘价", "收盘价"}.issubset(col_set):
        return "akshare"
    if {"ts_code", "trade_date", "vol"}.issubset(col_set):
        return "tushare"
    if {"date", "code", "tradestatus"}.issubset(col_set):
        return "baostock"
    return "canonical"


def _infer_code_from_filename(path: Path) -> str | None:
    m = CODE_DIGITS_RE.search(path.stem)
    return m.group(1) if m else None


def _read_single_table(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(path)
    if suf == ".csv":
        for enc in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                return pd.read_csv(path, encoding=enc)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Unable to decode CSV with utf-8/gb18030: {path}")
    raise ValueError(f"Unsupported input file format {path.suffix!r}; expected .csv or .parquet")


def convert_public_daily_frame(
    df: pd.DataFrame,
    *,
    schema: str = "auto",
    volume_unit: str = "auto",
    amount_unit: str = "auto",
    a_share_only: bool = True,
    deduplicate: str = "error",
    max_date: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert a public A-share OHLCVA DataFrame into the canonical V3 daily panel schema.

    Parameters
    ----------
    schema:
        One of ``'auto'``, ``'akshare'``, ``'baostock'``, ``'tushare'``, ``'canonical'``.
    volume_unit:
        ``'shares'``, ``'lots'`` (multiplies by 100), or ``'auto'`` (uses schema default + VWAP audit).
    amount_unit:
        ``'cny'``, ``'thousand_cny'`` (multiplies by 1000, Tushare default), or ``'auto'``.
    a_share_only:
        Keep only A-share main/ChiNext/STAR prefixes (``00``, ``30``, ``60``, ``68``).
    deduplicate:
        ``'error'`` (default, strict) or ``'last'`` (explicitly audited drop of duplicates).
    max_date:
        Optional YYYYMMDD upper cutoff (e.g. ``20260924`` to enforce sealed holdout).
    """
    if schema not in ("auto", "akshare", "baostock", "tushare", "canonical"):
        raise ValueError(f"Unsupported schema: {schema!r}")
    if volume_unit not in ("auto", "shares", "lots"):
        raise ValueError(f"Unsupported volume_unit: {volume_unit!r}")
    if amount_unit not in ("auto", "cny", "thousand_cny"):
        raise ValueError(f"Unsupported amount_unit: {amount_unit!r}")
    if deduplicate not in ("error", "last"):
        raise ValueError(f"Unsupported deduplicate mode: {deduplicate!r}")

    detected_schema = detect_public_schema(df.columns) if schema == "auto" else schema
    rename_map: dict[str, str] = {}
    for col in df.columns:
        if col in SCHEMA_ALIASES[detected_schema]:
            rename_map[col] = SCHEMA_ALIASES[detected_schema][col]
        elif col in SCHEMA_ALIASES["canonical"]:
            rename_map[col] = SCHEMA_ALIASES["canonical"][col]

    work = df.rename(columns=rename_map).copy()
    if work.columns.duplicated().any():
        work = work.loc[:, ~work.columns.duplicated(keep="first")].copy()

    required = {"code", "date", *PRICE_FIELDS, "volume", "amount"}
    missing = required - set(work.columns)
    if missing:
        raise ValueError(f"Input missing required columns after {detected_schema} mapping: {sorted(missing)}")

    raw_rows = int(len(work))
    work["code"] = extract_six_digit_code(work["code"])
    date_int = normalize_stock_date(work["date"])
    work["date"] = date_int.astype(str)
    work["_date_int"] = date_int

    # Optional Baostock tradestatus filter (tradestatus == 1 means trading; 0 means halted)
    halted_status_rows = 0
    if "tradestatus" in work.columns:
        ts_num = pd.to_numeric(work["tradestatus"], errors="coerce")
        halted_mask = ts_num.eq(0)
        halted_status_rows = int(halted_mask.sum())
        work = work.loc[~halted_mask].copy()

    if max_date is not None:
        work = work.loc[work["_date_int"] <= int(max_date)].copy()

    non_a_share_rows = 0
    if a_share_only:
        is_a = work["code"].str.startswith(A_SHARE_PREFIXES)
        non_a_share_rows = int((~is_a).sum())
        work = work.loc[is_a].copy()

    for col in (*PRICE_FIELDS, "volume", "amount"):
        work[col] = pd.to_numeric(work[col], errors="coerce").astype(np.float64)

    # Resolve amount and volume unit scaling
    amt_scale = 1.0
    if amount_unit == "thousand_cny" or (amount_unit == "auto" and detected_schema == "tushare"):
        amt_scale = 1000.0
    work["amount"] = work["amount"] * amt_scale

    vol_scale = 1.0
    vol_scale_reason = "explicit_or_canonical_shares"
    if volume_unit == "lots":
        vol_scale = 100.0
        vol_scale_reason = "explicit_lots_x100"
    elif volume_unit == "auto":
        if detected_schema in ("tushare", "akshare"):
            # Verify via implied VWAP before blindly multiplying, in case an AkShare export is already in shares
            pos = (work["volume"] > 0) & (work["amount"] > 0) & (work["close"] > 0)
            if pos.any():
                med_ratio = float(np.median((work.loc[pos, "amount"] / work.loc[pos, "volume"]) / work.loc[pos, "close"]))
                if 40.0 <= med_ratio <= 250.0:
                    vol_scale = 100.0
                    vol_scale_reason = f"auto_vwap_confirmed_lots_x100 (raw_med_ratio={med_ratio:.2f})"
                else:
                    vol_scale = 1.0
                    vol_scale_reason = f"auto_vwap_confirmed_shares_x1 (raw_med_ratio={med_ratio:.2f})"
            else:
                vol_scale = 100.0
                vol_scale_reason = f"schema_default_{detected_schema}_lots_x100"
        else:
            pos = (work["volume"] > 0) & (work["amount"] > 0) & (work["close"] > 0)
            if pos.any():
                med_ratio = float(np.median((work.loc[pos, "amount"] / work.loc[pos, "volume"]) / work.loc[pos, "close"]))
                if 50.0 <= med_ratio <= 200.0:
                    vol_scale = 100.0
                    vol_scale_reason = f"auto_vwap_detected_lots_x100 (raw_med_ratio={med_ratio:.2f})"
                else:
                    vol_scale_reason = f"auto_vwap_confirmed_shares_x1 (raw_med_ratio={med_ratio:.2f})"

    work["physical_volume"] = work["volume"] * vol_scale

    # Duplicate handling
    dup_mask = work.duplicated(["code", "date"], keep=False)
    duplicate_rows = int(work.duplicated(["code", "date"]).sum())
    if duplicate_rows > 0:
        if deduplicate == "error":
            raise ValueError(f"Duplicate (code, date) keys detected: {duplicate_rows}")
        work = work.drop_duplicates(["code", "date"], keep="last").copy()

    # Row quality flags
    price = work[list(PRICE_FIELDS)].to_numpy(dtype=np.float64)
    finite_pos = np.isfinite(price).all(axis=1) & (price > 0).all(axis=1)
    ohlc_ok = (
        finite_pos
        & (price[:, 1] >= price[:, [0, 2, 3]].max(axis=1) - 1e-12)
        & (price[:, 2] <= price[:, [0, 1, 3]].min(axis=1) + 1e-12)
    )
    vol_ok = np.isfinite(work["physical_volume"].to_numpy()) & (work["physical_volume"].to_numpy() > 0)
    amt_ok = np.isfinite(work["amount"].to_numpy()) & (work["amount"].to_numpy() > 0)
    valid_bar = ohlc_ok & vol_ok & amt_ok

    if "price_comparable" in work.columns:
        work["price_comparable"] = work["price_comparable"].astype(bool) & valid_bar
    else:
        work["price_comparable"] = valid_bar

    if "trading_valid" in work.columns:
        work["trading_valid"] = work["trading_valid"].astype(bool) & valid_bar
    else:
        work["trading_valid"] = valid_bar

    invalid_dropped = int((~valid_bar).sum())
    work = work.loc[valid_bar].sort_values(["code", "date"], kind="stable").reset_index(drop=True)

    out = work[list(PUBLIC_PANEL_COLUMNS)].copy()
    for c in (*PRICE_FIELDS, "physical_volume", "amount"):
        out[c] = out[c].astype(np.float64)
    out["price_comparable"] = out["price_comparable"].astype(bool)
    out["trading_valid"] = out["trading_valid"].astype(bool)

    validation = validate_public_panel(out)
    audit = {
        "detected_schema": detected_schema,
        "input_rows": raw_rows,
        "halted_tradestatus_dropped": halted_status_rows,
        "non_a_share_dropped": non_a_share_rows,
        "duplicate_keys_dropped": duplicate_rows,
        "invalid_ohlc_or_vol_dropped": invalid_dropped,
        "amount_scale_applied": amt_scale,
        "volume_scale_applied": vol_scale,
        "volume_scale_reason": vol_scale_reason,
        "max_date_filter": max_date,
        "output_validation": validation,
    }
    return out, audit


def convert_public_daily_bars(
    source: Path | str,
    out_parquet: Path | str,
    *,
    schema: str = "auto",
    volume_unit: str = "auto",
    amount_unit: str = "auto",
    a_share_only: bool = True,
    deduplicate: str = "error",
    max_date: int | None = None,
) -> dict[str, Any]:
    """Convert a public CSV/Parquet file or directory of per-stock files into canonical V3 Parquet."""
    src = Path(source)
    out_path = assert_not_in_main_repo(out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    source_files: list[str] = []
    if src.is_file():
        df_one = _read_single_table(src)
        if not any(c in df_one.columns for c in ("code", "stock_code", "ts_code", "股票代码", "代码", "symbol")):
            inferred = _infer_code_from_filename(src)
            if inferred is not None:
                df_one["code"] = inferred
        frames.append(df_one)
        source_files.append(str(src.resolve()))
    elif src.is_dir():
        files = sorted([p for p in src.iterdir() if p.is_file() and p.suffix.lower() in (".csv", ".parquet")])
        if not files:
            raise FileNotFoundError(f"No .csv or .parquet files found in {src}")
        for fp in files:
            df_one = _read_single_table(fp)
            if not any(c in df_one.columns for c in ("code", "stock_code", "ts_code", "股票代码", "代码", "symbol")):
                inferred = _infer_code_from_filename(fp)
                if inferred is not None:
                    df_one["code"] = inferred
            frames.append(df_one)
            source_files.append(str(fp.resolve()))
    else:
        raise FileNotFoundError(f"Source path does not exist: {src}")

    combined = pd.concat(frames, ignore_index=True)
    panel, audit = convert_public_daily_frame(
        combined,
        schema=schema,
        volume_unit=volume_unit,
        amount_unit=amount_unit,
        a_share_only=a_share_only,
        deduplicate=deduplicate,
        max_date=max_date,
    )

    staging = out_path.with_suffix(out_path.suffix + ".partial")
    panel.to_parquet(staging, index=False)
    staging.replace(out_path)
    out_sha = sha256_file(out_path)

    full_audit = {
        "source": str(src.resolve()),
        "source_file_count": len(source_files),
        "output_parquet": str(out_path.resolve()),
        "output_sha256": out_sha,
        **audit,
    }
    audit_path = out_path.with_suffix(".audit.json")
    write_json(audit_path, full_audit)
    return full_audit


def validate_public_panel(panel_or_path: pd.DataFrame | Path | str) -> dict[str, Any]:
    """Validate that a Parquet/DataFrame conforms strictly to the V3 daily panel contract."""
    if isinstance(panel_or_path, pd.DataFrame):
        df = panel_or_path
    else:
        df = pd.read_parquet(panel_or_path)

    missing = [c for c in PUBLIC_PANEL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Panel missing required columns: {missing}")

    if df.empty:
        raise ValueError("Panel is empty")

    dup_n = int(df.duplicated(["code", "date"]).sum())
    if dup_n > 0:
        raise ValueError(f"Duplicate (code, date) keys in panel: {dup_n}")

    codes = df["code"].astype(str)
    bad_codes = int((~codes.str.fullmatch(r"\d{6}")).sum())
    if bad_codes > 0:
        raise ValueError(f"Non-6-digit stock codes found: {bad_codes}")

    dates = normalize_stock_date(df["date"])
    if int(dates.min()) < 19900101 or int(dates.max()) > 20991231:
        raise ValueError(f"Dates out of valid YYYYMMDD bounds: [{int(dates.min())}, {int(dates.max())}]")

    price = df[list(PRICE_FIELDS)].to_numpy(dtype=np.float64)
    if not np.isfinite(price).all() or not (price > 0).all():
        raise ValueError("Non-finite or non-positive OHLC prices in panel")
    if (price[:, 1] < price[:, [0, 2, 3]].max(axis=1) - 1e-12).any():
        raise ValueError("OHLC high < max(open, low, close) violation detected")
    if (price[:, 2] > price[:, [0, 1, 3]].min(axis=1) + 1e-12).any():
        raise ValueError("OHLC low > min(open, high, close) violation detected")

    vol = df["physical_volume"].to_numpy(dtype=np.float64)
    amt = df["amount"].to_numpy(dtype=np.float64)
    if not (np.isfinite(vol).all() and (vol > 0).all()):
        raise ValueError("Non-finite or non-positive physical_volume in panel")
    if not (np.isfinite(amt).all() and (amt >= 0).all()):
        raise ValueError("Non-finite or negative amount in panel")

    # Implied VWAP ratio check (note: adjusted close may drift modestly from raw VWAP, flag only gross 50x unit errors)
    vwap_over_close = (amt / vol) / price[:, 3]
    q05, q50, q95 = [float(x) for x in np.quantile(vwap_over_close, [0.05, 0.50, 0.95])]
    unit_warning = None
    if q50 > 25.0 or q50 < 0.04:
        unit_warning = f"Suspicious median (amount/physical_volume)/close = {q50:.4f}; verify shares vs lots / CNY vs thousand-CNY."

    calendar = np.sort(dates.unique())
    dt_cal = pd.to_datetime(calendar.astype(str), format="%Y%m%d")
    weekend_days = int(((dt_cal.weekday == 5) | (dt_cal.weekday == 6)).sum())

    return {
        "valid": True,
        "rows": int(len(df)),
        "stocks": int(codes.nunique()),
        "sessions": int(len(calendar)),
        "date_first": int(calendar[0]),
        "date_last": int(calendar[-1]),
        "weekend_sessions": weekend_days,
        "duplicate_keys": dup_n,
        "vwap_over_close_q05_q50_q95": [round(q05, 6), round(q50, 6), round(q95, 6)],
        "unit_warning": unit_warning,
    }


def generate_synthetic_panel(
    out_parquet: Path | str | None = None,
    *,
    n_stocks: int = 48,
    n_sessions: int = 320,
    start_date: str = "2024-01-02",
    seed: int = 42,
    inject_halts: bool = True,
    halt_prob: float = 0.002,
    signal_strength: float = 0.15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate a deterministic, zero-network synthetic A-share daily OHLCVA panel for CI & smoke tests.

    Produces valid business-day calendars, realistic A-share board prefixes (00/30/60/68),
    factor + mild short-horizon mean-reversion price paths, consistent OHLC & VWAP/amount
    units (shares & CNY), and optional stock trading halts.
    """
    if n_stocks < 4 or n_sessions < 40:
        raise ValueError("Require n_stocks >= 4 and n_sessions >= 40")
    rng = np.random.default_rng(int(seed))

    # Business-day trading calendar (Mon-Fri only)
    cal = pd.bdate_range(start=start_date, periods=n_sessions, freq="B")
    date_strs = cal.strftime("%Y%m%d").tolist()

    # Balanced A-share prefixes (00, 30, 60, 68)
    prefixes = ("00", "30", "60", "68")
    codes = [f"{prefixes[i % 4]}{1000 + i:04d}" for i in range(n_stocks)]

    # Common market factor + per-stock idiosyncratic dynamics with mild 20-day mean reversion
    mkt_ret = rng.normal(0.0002, 0.011, size=n_sessions)
    mkt_vol_regime = np.clip(1.0 + 0.35 * np.sin(np.linspace(0.0, 6.0 * np.pi, n_sessions)), 0.5, 1.8)
    betas = rng.uniform(0.7, 1.35, size=n_stocks)
    base_prices = rng.uniform(6.0, 65.0, size=n_stocks)
    base_adv_shares = rng.lognormal(mean=14.8, sigma=0.7, size=n_stocks)

    records: list[dict[str, Any]] = []
    halt_events = 0
    halted_rows_skipped = 0

    for s_idx, code in enumerate(codes):
        price = float(base_prices[s_idx])
        log_prices = [np.log(price)]
        halt_remaining = 0

        for t in range(n_sessions):
            # Optional realistic 2-4 day trading halts (never on first 35 or last 10 sessions for smoke stability)
            if inject_halts and halt_remaining == 0 and 35 <= t < n_sessions - 10:
                if rng.random() < halt_prob:
                    halt_remaining = int(rng.integers(2, 5))
                    halt_events += 1
            if halt_remaining > 0:
                halt_remaining -= 1
                halted_rows_skipped += 1
                # Keep stale log_price while halted
                log_prices.append(log_prices[-1])
                continue

            # Mild causal 20-day reversal component so cross-sectional ranking has non-trivial signal
            rev_component = 0.0
            if len(log_prices) >= 21:
                past20 = log_prices[-1] - log_prices[-21]
                rev_component = -signal_strength * 0.015 * np.tanh(past20 * 5.0)

            idio = rng.normal(0.0, 0.018 * mkt_vol_regime[t])
            daily_ret = float(np.clip(betas[s_idx] * mkt_ret[t] + rev_component + idio, -0.095, 0.095))
            open_gap = float(np.clip(rng.normal(0.0, 0.006 * mkt_vol_regime[t]), -0.05, 0.05))

            prev_close = price
            open_p = max(0.5, prev_close * np.exp(open_gap))
            close_p = max(0.5, prev_close * np.exp(daily_ret))
            spread_up = float(abs(rng.normal(0.0, 0.010 * mkt_vol_regime[t])))
            spread_dn = float(abs(rng.normal(0.0, 0.010 * mkt_vol_regime[t])))
            high_p = max(open_p, close_p) * np.exp(spread_up)
            low_p = max(0.4, min(open_p, close_p) * np.exp(-spread_dn))

            # Round to 0.01 CNY ticks while preserving OHLC inequalities
            open_p = round(open_p, 2)
            close_p = round(close_p, 2)
            high_p = round(max(high_p, open_p, close_p), 2)
            low_p = round(min(low_p, open_p, close_p), 2)
            low_p = max(0.01, low_p)

            vol_mult = float(np.exp(rng.normal(0.0, 0.35) + 4.0 * abs(daily_ret)))
            phys_vol = float(max(100.0, round(base_adv_shares[s_idx] * vol_mult / 100.0) * 100.0))
            vwap = float(np.clip(0.25 * (open_p + high_p + low_p + close_p), low_p, high_p))
            amount = round(phys_vol * vwap, 2)

            records.append(
                {
                    "code": code,
                    "date": date_strs[t],
                    "open": open_p,
                    "high": high_p,
                    "low": low_p,
                    "close": close_p,
                    "physical_volume": phys_vol,
                    "amount": amount,
                    "price_comparable": True,
                    "trading_valid": True,
                }
            )
            price = close_p
            log_prices.append(np.log(price))

    panel = pd.DataFrame(records, columns=list(PUBLIC_PANEL_COLUMNS))
    validation = validate_public_panel(panel)

    meta: dict[str, Any] = {
        "generator": "daily_k_forecast_v3.public_data_builder.generate_synthetic_panel",
        "seed": int(seed),
        "n_stocks": int(n_stocks),
        "n_sessions": int(n_sessions),
        "start_date": start_date,
        "inject_halts": bool(inject_halts),
        "halt_events": int(halt_events),
        "halted_rows_skipped": int(halted_rows_skipped),
        "signal_strength": float(signal_strength),
        "validation": validation,
    }

    if out_parquet is not None:
        out_path = assert_not_in_main_repo(out_parquet)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        staging = out_path.with_suffix(out_path.suffix + ".partial")
        panel.to_parquet(staging, index=False)
        staging.replace(out_path)
        meta["output_parquet"] = str(out_path.resolve())
        meta["output_sha256"] = sha256_file(out_path)
        write_json(out_path.with_suffix(".audit.json"), meta)

    return panel, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Public A-share OHLCVA converter, validator, and synthetic panel builder.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_conv = sub.add_parser("convert", help="Convert public CSV/Parquet A-share bars to canonical V3 panel Parquet.")
    p_conv.add_argument("--source", type=Path, required=True, help="Input CSV/Parquet file or directory of per-stock files.")
    p_conv.add_argument("--out", type=Path, required=True, help="Output canonical Parquet path (must be outside main repo).")
    p_conv.add_argument("--schema", default="auto", choices=("auto", "akshare", "baostock", "tushare", "canonical"))
    p_conv.add_argument("--volume-unit", default="auto", choices=("auto", "shares", "lots"))
    p_conv.add_argument("--amount-unit", default="auto", choices=("auto", "cny", "thousand_cny"))
    p_conv.add_argument("--keep-non-a-share", action="store_true")
    p_conv.add_argument("--deduplicate", default="error", choices=("error", "last"))
    p_conv.add_argument("--max-date", type=int, default=None, help="Optional YYYYMMDD upper cutoff.")

    p_syn = sub.add_parser("synthetic", help="Generate deterministic synthetic A-share panel Parquet for CI smoke tests.")
    p_syn.add_argument("--out", type=Path, required=True)
    p_syn.add_argument("--n-stocks", type=int, default=48)
    p_syn.add_argument("--n-sessions", type=int, default=320)
    p_syn.add_argument("--start-date", default="2024-01-02")
    p_syn.add_argument("--seed", type=int, default=42)
    p_syn.add_argument("--no-halts", action="store_true")

    p_val = sub.add_parser("validate", help="Validate an existing V3 panel Parquet against the canonical contract.")
    p_val.add_argument("--panel", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "convert":
        result = convert_public_daily_bars(
            args.source,
            args.out,
            schema=args.schema,
            volume_unit=args.volume_unit,
            amount_unit=args.amount_unit,
            a_share_only=not args.keep_non_a_share,
            deduplicate=args.deduplicate,
            max_date=args.max_date,
        )
    elif args.command == "synthetic":
        _, result = generate_synthetic_panel(
            args.out,
            n_stocks=args.n_stocks,
            n_sessions=args.n_sessions,
            start_date=args.start_date,
            seed=args.seed,
            inject_halts=not args.no_halts,
        )
    else:
        result = validate_public_panel(args.panel)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
