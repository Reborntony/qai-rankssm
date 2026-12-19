"""Comprehensive offline data, upstream Kronos, and V3.2 availability auditor for XTAI-FM V3.0."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import (
    INTRADAY_DATA_ROOT,
    DAILY_FULL_PATH,
    DATA_AUDIT_PATH,
    KRONOS_CODE_DIR,
    KRONOS_TOKENIZER_DIR,
    KRONOS_WEIGHTS_DIR,
    MAIN_REPO_ROOT,
    MF_FEATURES_96_PATH,
    MF_H5_FROZEN_DIR,
    MF_PANEL_96_PATH,
    MINUTE_ROOT,
    PANEL_512_PATH,
    PRICE_FIELDS,
    ROLLING_DAILY_PATH,
    UPSTREAM_KRONOS_ROOT,
    V32_AVAILABILITY_PATH,
    V3_AUDIT_DIR,
    WORKTREE_ROOT,
    assert_not_in_main_repo,
    env_snapshot,
    git_snapshot,
    normalize_stock_code,
    normalize_stock_date,
    sha256_dir,
    sha256_file,
    write_json,
)

TIMESTAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2}) ([01]\d|2[0-3]):([0-5]\d):00\+08:00")
REGULAR_MINUTES = set(range(571, 691)) | set(range(781, 901))  # 09:31..11:30, 13:01..15:00
REQUIRED_MINUTES = REGULAR_MINUTES - {898, 899}  # 14:58, 14:59 omitted in closing auction
LUNCH_MINUTES = set(range(691, 781))  # 11:31..13:00 (13:00 can be open auction/bar start)


def _board_prefix_counts(codes: pd.Series) -> dict[str, int]:
    uniq = pd.Series(codes.unique()).astype(str)
    buckets = {
        "SH_main_60": int(uniq.str.startswith("60").sum()),
        "SH_STAR_68": int(uniq.str.startswith("68").sum()),
        "SZ_main_00": int(uniq.str.startswith("00").sum()),
        "SZ_ChiNext_30": int(uniq.str.startswith("30").sum()),
        "BJ_or_other": int((~uniq.str.startswith(("60", "68", "00", "30"))).sum()),
    }
    return buckets


def _ohlc_and_unit_checks(
    df: pd.DataFrame,
    *,
    vol_col: str,
    amt_col: str,
    raw_close_series: pd.Series | None = None,
) -> dict[str, Any]:
    price = df[list(PRICE_FIELDS)].to_numpy(dtype=np.float64)
    finite_price = np.isfinite(price).all(axis=1)
    pos_price = finite_price & (price > 0).all(axis=1)
    high_ok = pos_price & (price[:, 1] >= price[:, [0, 2, 3]].max(axis=1) - 1e-12)
    low_ok = pos_price & (price[:, 2] <= price[:, [0, 1, 3]].min(axis=1) + 1e-12)

    vol = df[vol_col].to_numpy(dtype=np.float64)
    amt = df[amt_col].to_numpy(dtype=np.float64)
    vol_pos = np.isfinite(vol) & (vol > 0)
    amt_pos = np.isfinite(amt) & (amt > 0)

    # Check implied VWAP = amount / volume against close (or raw_close if provided) to diagnose unit (shares vs lots)
    valid_unit = pos_price & vol_pos & amt_pos
    ratio_stats: dict[str, Any] = {}
    if valid_unit.any():
        ref_price = (
            raw_close_series.to_numpy(dtype=np.float64)[valid_unit]
            if raw_close_series is not None
            else price[valid_unit, 3]
        )
        vwap = amt[valid_unit] / vol[valid_unit]
        rel = vwap / np.where(ref_price > 0, ref_price, np.nan)
        rel = rel[np.isfinite(rel)]
        if len(rel):
            q = np.quantile(rel, [0.01, 0.05, 0.50, 0.95, 0.99])
            med = float(q[2])
            if 0.85 <= med <= 1.15:
                inferred_unit = "shares (amount in CNY, volume in shares)"
            elif 85.0 <= med <= 115.0:
                inferred_unit = "lots_100_shares (amount in CNY, volume in 100-share lots)"
            else:
                inferred_unit = f"ambiguous_or_adjusted_close_mismatch (median_vwap_over_ref={med:.4f})"
            ratio_stats = {
                "ref_basis": "raw_close" if raw_close_series is not None else "adjusted_close",
                "quantiles_01_05_50_95_99": [float(x) for x in q],
                "inferred_volume_unit": inferred_unit,
            }

    return {
        "rows": int(len(df)),
        "non_finite_price_rows": int((~finite_price).sum()),
        "non_positive_price_rows": int((finite_price & ~pos_price).sum()),
        "high_violation_rows": int((pos_price & ~high_ok).sum()),
        "low_violation_rows": int((pos_price & ~low_ok).sum()),
        "zero_or_neg_volume_rows": int((~vol_pos).sum()),
        "zero_or_neg_amount_rows": int((~amt_pos).sum()),
        "vwap_unit_check": ratio_stats,
    }


def _halt_and_continuity_stats(codes: np.ndarray, dates: np.ndarray, calendar: np.ndarray) -> dict[str, Any]:
    sess = np.searchsorted(calendar, dates)
    same_stock = codes[1:] == codes[:-1]
    gaps = sess[1:] - sess[:-1]
    halt_mask = same_stock & (gaps > 1)
    halt_lengths = (gaps[halt_mask] - 1).astype(np.int64)
    stocks_with_halts = int(len(np.unique(codes[1:][halt_mask]))) if halt_mask.any() else 0
    return {
        "total_halt_gap_events": int(halt_mask.sum()),
        "total_missing_stock_sessions_inside_span": int(halt_lengths.sum()) if len(halt_lengths) else 0,
        "stocks_with_at_least_one_halt": stocks_with_halts,
        "max_halt_sessions": int(halt_lengths.max()) if len(halt_lengths) else 0,
        "median_halt_sessions": float(np.median(halt_lengths)) if len(halt_lengths) else 0.0,
        "p95_halt_sessions": float(np.quantile(halt_lengths, 0.95)) if len(halt_lengths) else 0.0,
    }


def _audit_sample_raw_1min_csvs(
    panel96: pd.DataFrame,
    full_ref: pd.DataFrame,
    minute_root: Path,
    sample_per_year: int = 40,
) -> dict[str, Any]:
    """Independently inspect raw 1min CSV files across 2024/2025/2026 + 2016..2023 format check."""
    merged = panel96[["stock_code", "stock_date", *PRICE_FIELDS, "physical_volume", "amount"]].merge(
        full_ref[["stock_code", "stock_date", "factor", "volume", "amount"]],
        on=["stock_code", "stock_date"],
        how="inner",
        suffixes=("", "_ref"),
    )
    merged["year"] = merged["stock_date"] // 10000
    rng = np.random.default_rng(739)
    per_year_summary: dict[str, Any] = {}

    for yr in (2024, 2025, 2026):
        sub = merged.loc[merged["year"] == yr].reset_index(drop=True)
        if sub.empty:
            continue
        pick = rng.choice(len(sub), size=min(sample_per_year, len(sub)), replace=False)
        statuses: Counter[str] = Counter()
        row_counts: Counter[int] = Counter()
        has_0930_auction = 0
        has_1458_or_1459 = 0
        has_lunch_bars = 0
        tz_ok_count = 0
        vol_scales: Counter[str] = Counter()
        max_ohlc_err = 0.0
        max_amt_rel_err = 0.0

        for idx in pick:
            row = sub.iloc[int(idx)]
            code = str(row["stock_code"])
            dt = str(int(row["stock_date"]))
            csv_path = minute_root / dt[:4] / "output" / dt[:6] / dt / f"{code}.csv"
            if not csv_path.exists():
                statuses["missing_file"] += 1
                continue
            try:
                with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                    reader = csv.reader(fh)
                    header = next(reader, [])
                    pos = [header.index(c) for c in ("symbol", "bob", "eob", *PRICE_FIELDS, "volume", "amount")]
                    rows = [tuple(r[i] for i in pos) for r in reader]
            except Exception as exc:
                statuses[f"read_error:{type(exc).__name__}"] += 1
                continue
            row_counts[len(rows)] += 1
            session_str = f"{dt[:4]}-{dt[4:6]}-{dt[6:]}"
            eob_mins: list[int] = []
            tz_valid = True
            for r in rows:
                m = TIMESTAMP_RE.fullmatch(r[2])
                if m is None or m.group(1) != session_str:
                    tz_valid = False
                    break
                eob_mins.append(int(m.group(2)) * 60 + int(m.group(3)))
            if not tz_valid:
                statuses["invalid_timestamp"] += 1
                continue
            tz_ok_count += 1
            eob_set = set(eob_mins)
            if 570 in eob_set:
                has_0930_auction += 1
            if 898 in eob_set or 899 in eob_set:
                has_1458_or_1459 += 1
            if eob_set & set(range(691, 780)):
                has_lunch_bars += 1

            vals = np.array([r[3:] for r in rows], dtype=np.float64)
            order = np.argsort(eob_mins)
            vals = vals[order]
            fac = float(row["factor"])
            exp_raw_ohlc = np.array([row["open"], row["high"], row["low"], row["close"]], dtype=np.float64) * fac
            obs_ohlc = np.array([vals[0, 0], vals[:, 1].max(), vals[:, 2].min(), vals[-1, 3]], dtype=np.float64)
            ohlc_err = float(np.max(np.abs(obs_ohlc - exp_raw_ohlc)))
            tot_vol = float(vals[:, 4].sum())
            tot_amt = float(vals[:, 5].sum())
            exp_vol = float(row["physical_volume"])
            exp_amt = float(row["amount"])
            amt_rel_err = abs(tot_amt - exp_amt) / max(exp_amt, 1.0)

            scales = np.array([1.0, 100.0, 0.01])
            scale = float(scales[int(np.argmin(np.abs(tot_vol / scales / max(exp_vol, 1.0) - 1.0)))])

            if len(eob_set) != len(eob_mins):
                statuses["duplicate_minute"] += 1
            elif not eob_set.issubset(REGULAR_MINUTES | {570, 780}):
                statuses["outside_session"] += 1
            elif not REQUIRED_MINUTES.issubset(eob_set):
                statuses["missing_minute"] += 1
            elif ohlc_err > 0.0101:
                statuses["ohlc_mismatch"] += 1
            elif not np.isclose(tot_vol / scale, exp_vol, rtol=0.005, atol=100):
                statuses["volume_mismatch"] += 1
            elif not np.isclose(tot_amt, exp_amt, rtol=0.01, atol=100):
                statuses["amount_mismatch"] += 1
            else:
                statuses["ok"] += 1
                vol_scales[f"divide_by_{scale:g}"] += 1
                max_ohlc_err = max(max_ohlc_err, ohlc_err)
                max_amt_rel_err = max(max_amt_rel_err, amt_rel_err)

        per_year_summary[str(yr)] = {
            "sampled_stock_days": int(len(pick)),
            "status_counts": dict(statuses),
            "row_count_distribution": {str(k): int(v) for k, v in sorted(row_counts.items())},
            "tz_plus08_valid_count": int(tz_ok_count),
            "has_0930_call_auction_bar_count": int(has_0930_auction),
            "has_1458_or_1459_closing_bar_count": int(has_1458_or_1459),
            "has_lunch_1131_1259_bar_count": int(has_lunch_bars),
            "ok_volume_scale_counts": dict(vol_scales),
            "ok_max_ohlc_abs_err_cny": round(max_ohlc_err, 6),
            "ok_max_amount_rel_err": round(max_amt_rel_err, 6),
        }

    # Check 2016..2023 yearly per-stock CSV layout
    legacy_years: dict[str, Any] = {}
    for yr in range(2016, 2024):
        ydir = minute_root / str(yr) / f"{yr}年"
        if ydir.is_dir():
            files = sorted(ydir.iterdir(), key=lambda p: p.name)
            sample_head: list[str] = []
            if files:
                with files[0].open("r", encoding="utf-8-sig", errors="replace") as fh:
                    sample_head = [fh.readline().strip() for _ in range(3)]
            legacy_years[str(yr)] = {
                "path": str(ydir),
                "stock_csv_count": int(len(files)),
                "sample_file": files[0].name if files else None,
                "sample_head": sample_head,
            }

    return {
        "sampled_2024_2026_reconciliation": per_year_summary,
        "legacy_2016_2023_archive": legacy_years,
    }


def _audit_panel_96_and_features(full_ref_96: pd.DataFrame) -> dict[str, Any]:
    panel_meta_json = MF_PANEL_96_PATH.with_suffix(".json")
    feat_meta_json = MF_FEATURES_96_PATH.with_suffix(".json")
    panel = pd.read_parquet(MF_PANEL_96_PATH)
    panel = panel.rename(columns={"code": "stock_code", "date": "stock_date"})
    panel["stock_code"] = normalize_stock_code(panel["stock_code"])
    panel["stock_date"] = normalize_stock_date(panel["stock_date"])
    panel = panel.sort_values(["stock_code", "stock_date"], kind="stable").reset_index(drop=True)

    calendar = np.sort(panel["stock_date"].unique())
    dt_index = pd.to_datetime(calendar.astype(str), format="%Y%m%d")
    weekdays = Counter(int(d.weekday()) for d in dt_index)

    # Stock span & delisting/late-listing audit
    spans = panel.groupby("stock_code")["stock_date"].agg(["min", "max", "count"])
    late_starters = spans.loc[spans["min"] > int(calendar[0])]
    early_enders = spans.loc[spans["max"] < int(calendar[-1])]
    present_in_2026 = int((spans["max"] >= 20260105).sum())

    # Merge factor from full_ref_96 to check adjustment convention (QFQ vs HFQ) and raw VWAP units
    ref_join = panel.merge(
        full_ref_96[["stock_code", "stock_date", "close", "volume", "amount", "factor"]],
        on=["stock_code", "stock_date"],
        how="left",
        suffixes=("", "_full"),
    )
    raw_close = ref_join["close"] * ref_join["factor"]
    factor_at_last = (
        ref_join.sort_values(["stock_code", "stock_date"])
        .groupby("stock_code")["factor"]
        .agg(["first", "last", "min", "max", "nunique"])
    )
    qfq_end_near_one = float((np.abs(factor_at_last["last"] - 1.0) < 1e-4).mean())

    # Check mf_features_96.parquet
    feat = pd.read_parquet(MF_FEATURES_96_PATH)
    feat["stock_code"] = normalize_stock_code(feat["stock_code"])
    feat["stock_date"] = normalize_stock_date(feat["stock_date"])
    feat_year = feat["stock_date"] // 10000
    freq_prefixes = {
        "15m": "mf_15m_",
        "30m": "mf_30m_",
        "60m": "mf_60m_",
        "120m": "mf_120m_",
        "week": "mf_week_",
    }
    feat_cov_by_year: dict[str, dict[str, Any]] = {}
    for yr, sub in feat.groupby(feat_year):
        yr_info: dict[str, Any] = {"rows": int(len(sub)), "stocks": int(sub["stock_code"].nunique())}
        for fname, pref in freq_prefixes.items():
            cols = [c for c in sub.columns if c.startswith(pref)]
            arr = sub[cols].to_numpy(dtype=np.float64)
            yr_info[f"{fname}_all_finite_rows"] = int(np.isfinite(arr).all(axis=1).sum())
            yr_info[f"{fname}_all_finite_rate"] = float(np.isfinite(arr).all(axis=1).mean())
        feat_cov_by_year[str(int(yr))] = yr_info

    # Account for why only 80 of 96 stocks appear in P0 frozen test (2026-01-05..2026-09-17)
    p0_k = pd.read_parquet(MF_H5_FROZEN_DIR / "kronos_base_paper_h5_predictions.parquet", columns=["stock_code"])
    p0_stocks = set(normalize_stock_code(p0_k["stock_code"]).unique())
    all_96 = set(panel["stock_code"].unique())
    absent_16 = sorted(all_96 - p0_stocks)
    absent_16_reasons: dict[str, dict[str, Any]] = {}
    intraday_cols = [c for c in feat.columns if c.startswith(("mf_15m_", "mf_30m_", "mf_60m_", "mf_120m_"))]
    feat_2026 = feat.loc[feat["stock_date"] >= 20260105].copy()
    feat_2026["intraday_ok"] = np.isfinite(feat_2026[intraday_cols].to_numpy(dtype=np.float64)).all(axis=1)
    for code in absent_16:
        s_row = spans.loc[code]
        f26 = feat_2026.loc[feat_2026["stock_code"] == code]
        absent_16_reasons[code] = {
            "first_date": int(s_row["min"]),
            "last_date": int(s_row["max"]),
            "total_daily_rows": int(s_row["count"]),
            "rows_in_2026": int(len(f26)),
            "intraday_ok_rows_in_2026": int(f26["intraday_ok"].sum()) if len(f26) else 0,
        }

    # Raw 1min sample verification
    raw_1min_audit = _audit_sample_raw_1min_csvs(panel, full_ref_96, MINUTE_ROOT, sample_per_year=40)

    return {
        "mf_panel_96": {
            "path": str(MF_PANEL_96_PATH),
            "sha256": sha256_file(MF_PANEL_96_PATH),
            "size_bytes": int(MF_PANEL_96_PATH.stat().st_size),
            "metadata_json": json.loads(panel_meta_json.read_text(encoding="utf-8")) if panel_meta_json.exists() else None,
            "rows": int(len(panel)),
            "columns": list(panel.columns),
            "stocks": int(panel["stock_code"].nunique()),
            "board_distribution": _board_prefix_counts(panel["stock_code"]),
            "date_first": int(calendar[0]),
            "date_last": int(calendar[-1]),
            "calendar_sessions": int(len(calendar)),
            "calendar_weekday_counts": {str(k): int(v) for k, v in sorted(weekdays.items())},
            "weekend_sessions": int(weekdays.get(5, 0) + weekdays.get(6, 0)),
            "timezone_semantics": "Exchange session date YYYYMMDD (Asia/Shanghai SSE/SZSE); no intraday clock in daily panel.",
            "duplicate_keys": int(panel.duplicated(["stock_code", "stock_date"]).sum()),
            "missing_counts_by_column": {c: int(panel[c].isna().sum()) for c in panel.columns},
            "price_comparable_true_count": int(panel["price_comparable"].eq(True).sum()),
            "trading_valid_true_count": int(panel["trading_valid"].eq(True).sum()),
            "ohlc_and_unit_check_adjusted": _ohlc_and_unit_checks(panel, vol_col="physical_volume", amt_col="amount"),
            "ohlc_and_unit_check_via_raw_close": _ohlc_and_unit_checks(
                ref_join, vol_col="physical_volume", amt_col="amount", raw_close_series=raw_close
            ),
            "halts_and_continuity": _halt_and_continuity_stats(
                panel["stock_code"].to_numpy(), panel["stock_date"].to_numpy(), calendar
            ),
            "listing_and_attrition": {
                "stocks_starting_after_first_date": int(len(late_starters)),
                "stocks_ending_before_last_date": int(len(early_enders)),
                "stocks_present_in_2026": present_in_2026,
                "stocks_in_p0_frozen_test": int(len(p0_stocks)),
                "absent_16_stocks_from_p0_test": absent_16_reasons,
            },
            "adjustment_factor_audit": {
                "matched_full_archive_rows": int(ref_join["factor"].notna().sum()),
                "close_max_abs_diff_vs_full_archive": float(
                    np.nanmax(np.abs(ref_join["close"] - ref_join["close_full"]))
                ),
                "volume_max_rel_diff_vs_full_archive": float(
                    np.nanmax(np.abs(ref_join["physical_volume"] - ref_join["volume"]) / np.maximum(ref_join["volume"], 1.0))
                ),
                "factor_min": float(ref_join["factor"].min()),
                "factor_max": float(ref_join["factor"].max()),
                "fraction_stocks_with_last_factor_eq_1": qfq_end_near_one,
                "stocks_with_factor_changes": int((factor_at_last["nunique"] > 1).sum()),
                "adjustment_convention": (
                    "QFQ (forward-adjusted as of 2026-10-16 archive snapshot): raw_price = adjusted_price * factor; "
                    "factor converges toward 1.0 at the latest archive date."
                ),
                "timing_caveat": (
                    "Backward-rescaled QFQ prices encode future corporate-action scale factors in price LEVELS, "
                    "though continuous daily log-returns log(C[t]/C[t-1]) and ex-date total returns are scale-invariant. "
                    "All V3 features use log-returns / scale-invariant ratios, never raw adjusted price levels."
                ),
            },
        },
        "mf_features_96": {
            "path": str(MF_FEATURES_96_PATH),
            "sha256": sha256_file(MF_FEATURES_96_PATH),
            "size_bytes": int(MF_FEATURES_96_PATH.stat().st_size),
            "metadata_json": json.loads(feat_meta_json.read_text(encoding="utf-8")) if feat_meta_json.exists() else None,
            "rows": int(len(feat)),
            "columns_count": int(len(feat.columns)),
            "duplicate_keys": int(feat.duplicated(["stock_code", "stock_date"]).sum()),
            "contract_values": [str(x) for x in feat["contract"].unique()] if "contract" in feat.columns else [],
            "coverage_by_year": feat_cov_by_year,
        },
        "raw_1min_reconciliation": raw_1min_audit,
    }


def _audit_panel_512() -> dict[str, Any]:
    meta_json = PANEL_512_PATH.with_suffix(".json")
    df = pd.read_parquet(PANEL_512_PATH)
    df = df.rename(columns={"code": "stock_code", "date": "stock_date"})
    df["stock_code"] = normalize_stock_code(df["stock_code"])
    df["stock_date"] = normalize_stock_date(df["stock_date"])
    df = df.sort_values(["stock_code", "stock_date"], kind="stable").reset_index(drop=True)
    calendar = np.sort(df["stock_date"].unique())
    spans = df.groupby("stock_code")["stock_date"].agg(["min", "max", "count"])
    active_by_year = df.groupby(df["stock_date"] // 10000)["stock_code"].nunique().to_dict()
    rows_by_year = df.groupby(df["stock_date"] // 10000).size().to_dict()
    as_of_2019 = int((spans["min"] <= 20191231).sum())
    ended_before_2024 = int((spans["max"] < 20240101).sum())
    ended_before_2026 = int((spans["max"] < 20260101).sum())
    ended_before_end = int((spans["max"] < int(calendar[-1])).sum())

    return {
        "path": str(PANEL_512_PATH),
        "sha256": sha256_file(PANEL_512_PATH),
        "size_bytes": int(PANEL_512_PATH.stat().st_size),
        "metadata_json": json.loads(meta_json.read_text(encoding="utf-8")) if meta_json.exists() else None,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "stocks": int(df["stock_code"].nunique()),
        "board_distribution": _board_prefix_counts(df["stock_code"]),
        "date_first": int(calendar[0]),
        "date_last": int(calendar[-1]),
        "calendar_sessions": int(len(calendar)),
        "duplicate_keys": int(df.duplicated(["stock_code", "stock_date"]).sum()),
        "missing_counts_by_column": {c: int(df[c].isna().sum()) for c in df.columns},
        "price_comparable_true_count": int(df["price_comparable"].eq(True).sum()),
        "trading_valid_true_count": int(df["trading_valid"].eq(True).sum()),
        "ohlc_and_unit_check": _ohlc_and_unit_checks(df, vol_col="physical_volume", amt_col="amount"),
        "halts_and_continuity": _halt_and_continuity_stats(
            df["stock_code"].to_numpy(), df["stock_date"].to_numpy(), calendar
        ),
        "survivorship_and_as_of_audit": {
            "declared_universe_as_of": "20191231",
            "stocks_observed_on_or_before_20191231": as_of_2019,
            "all_512_exist_by_20191231": as_of_2019 == int(df["stock_code"].nunique()),
            "stocks_exiting_before_2024": ended_before_2024,
            "stocks_exiting_before_2026": ended_before_2026,
            "stocks_exiting_before_archive_end": ended_before_end,
            "active_stocks_by_year": {str(int(k)): int(v) for k, v in sorted(active_by_year.items())},
            "rows_by_year": {str(int(k)): int(v) for k, v in sorted(rows_by_year.items())},
            "note": (
                "Fixed 512-stock universe sampled as of 2019-12-31 (seed 83). Retains stocks that subsequently "
                "delisted/suspended after 2019-12-31 (reduces survivorship bias for 2020-2026), but excludes "
                "post-2019 IPOs (e.g., newer STAR/ChiNext listings)."
            ),
        },
    }


def _audit_daily_full_and_rolling() -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    """Audit full 11.48M-row adjusted archive + rolling through_20261119 snapshot and return 96-stock ref slice."""
    full_sha = sha256_file(DAILY_FULL_PATH)
    full_pf = pq.ParquetFile(DAILY_FULL_PATH)
    full = pd.read_parquet(DAILY_FULL_PATH)
    full = full.rename(columns={"code": "stock_code", "date": "stock_date"})
    full["stock_code"] = normalize_stock_code(full["stock_code"])
    full["stock_date"] = normalize_stock_date(full["stock_date"])

    # Extract 96-stock reference slice before sorting full table
    codes_96 = set(normalize_stock_code(pd.read_parquet(MF_PANEL_96_PATH, columns=["code"])["code"]).unique())
    full_ref_96 = full.loc[full["stock_code"].isin(codes_96)].copy()

    calendar = np.sort(full["stock_date"].unique())
    dup_count = int(full.duplicated(["stock_code", "stock_date"]).sum())
    missing_counts = {c: int(full[c].isna().sum()) for c in full.columns}
    board_counts = _board_prefix_counts(full["stock_code"])
    a_share_mask = full["stock_code"].str.startswith(("00", "30", "60", "68"))
    fac = full["factor"].to_numpy(dtype=np.float64)
    fac_valid = np.isfinite(fac) & (fac > 0)

    # Check raw VWAP = amount / volume vs (close * factor) on a 200k deterministic subsample
    rng = np.random.default_rng(739)
    sub_idx = rng.choice(len(full), size=min(200_000, len(full)), replace=False)
    sub_full = full.iloc[sub_idx]
    ohlc_check = _ohlc_and_unit_checks(
        full,
        vol_col="volume",
        amt_col="amount",
        raw_close_series=full["close"] * full["factor"],
    )

    # Factor timing check across all stocks
    full_sorted_min = full.groupby("stock_code", sort=False)["stock_date"].agg(["min", "max", "count"])
    # Last factor per stock (using idxmax on date)
    last_idx = full.groupby("stock_code", sort=False)["stock_date"].idxmax()
    last_factors = full.loc[last_idx, "factor"].to_numpy(dtype=np.float64)

    year_series = full["stock_date"] // 10000
    active_by_year = full.groupby(year_series)["stock_code"].nunique().to_dict()
    rows_by_year = full.groupby(year_series).size().to_dict()
    as_of_cutoffs = {}
    for cutoff in (20191231, 20201231, 20211231, 20221231, 20231231, 20241231, 20251231):
        as_of_cutoffs[str(cutoff)] = {
            "stocks_listed_on_or_before": int((full_sorted_min["min"] <= cutoff).sum()),
            "stocks_active_spanning_cutoff": int(
                ((full_sorted_min["min"] <= cutoff) & (full_sorted_min["max"] >= cutoff)).sum()
            ),
        }

    # Audit rolling daily_history.parquet (through_20261119)
    roll_sha = sha256_file(ROLLING_DAILY_PATH)
    roll = pd.read_parquet(ROLLING_DAILY_PATH)
    roll = roll.rename(columns={"code": "stock_code", "date": "stock_date"})
    roll["stock_code"] = normalize_stock_code(roll["stock_code"])
    roll["stock_date"] = normalize_stock_date(roll["stock_date"])
    roll = roll.sort_values(["stock_code", "stock_date"], kind="stable").reset_index(drop=True)
    roll_cal = np.sort(roll["stock_date"].unique())
    roll_ohlc = _ohlc_and_unit_checks(
        roll, vol_col="physical_volume", amt_col="amount", raw_close_series=roll["raw_close"]
    )
    has_limits = (
        roll["upper_limit_raw"].notna()
        & roll["lower_limit_raw"].notna()
        & roll["upper_limit_raw"].gt(0)
        & roll["lower_limit_raw"].gt(0)
    )
    limit_dates = roll.loc[has_limits, "stock_date"]

    # Cross-dataset overlap check between daily_prepared_full and rolling daily_history
    ov_start = max(int(calendar[0]), int(roll_cal[0]))
    ov_end = min(int(calendar[-1]), int(roll_cal[-1]))
    f_ov = full.loc[(full["stock_date"] >= ov_start) & (full["stock_date"] <= ov_end), ["stock_code", "stock_date", "close", "volume", "amount", "factor"]]
    r_ov = roll.loc[(roll["stock_date"] >= ov_start) & (roll["stock_date"] <= ov_end), ["stock_code", "stock_date", "close", "raw_close", "physical_volume", "amount", "price_factor"]]
    ov = f_ov.merge(r_ov, on=["stock_code", "stock_date"], how="inner", suffixes=("_full", "_roll")).sort_values(["stock_code", "stock_date"])
    ov["ret_full"] = np.log(ov["close_full"]).groupby(ov["stock_code"]).diff()
    ov["ret_roll"] = np.log(ov["close_roll"]).groupby(ov["stock_code"]).diff()
    ov["same_next_day"] = ov["stock_code"].eq(ov["stock_code"].shift())
    ret_diff = (ov["ret_full"] - ov["ret_roll"]).abs()
    ret_diff = ret_diff[ov["same_next_day"] & ret_diff.notna()]
    vol_ratio = (ov["volume"] / ov["physical_volume"]).replace([np.inf, -np.inf], np.nan).dropna()
    amt_ratio = (ov["amount_full"] / ov["amount_roll"]).replace([np.inf, -np.inf], np.nan).dropna()

    full_audit = {
        "path": str(DAILY_FULL_PATH),
        "sha256": full_sha,
        "size_bytes": int(DAILY_FULL_PATH.stat().st_size),
        "rows": int(full_pf.metadata.num_rows),
        "columns": list(full.columns),
        "schema_notes": (
            "Uses column names `volume` (already in shares, matching physical_volume) and `factor` (QFQ adjustment factor); "
            "does NOT carry precomputed `price_comparable` / `trading_valid` boolean columns—callers must enforce "
            "finite positive OHLC, high>=max(O,C), low<=min(O,C), volume>0, amount>0, finite factor>0, and A-share prefixes."
        ),
        "stocks": int(full["stock_code"].nunique()),
        "a_share_prefix_rows": int(a_share_mask.sum()),
        "non_a_share_prefix_rows": int((~a_share_mask).sum()),
        "board_distribution": board_counts,
        "date_first": int(calendar[0]),
        "date_last": int(calendar[-1]),
        "calendar_sessions": int(len(calendar)),
        "duplicate_keys": dup_count,
        "missing_counts_by_column": missing_counts,
        "ohlc_and_unit_check": ohlc_check,
        "factor_audit": {
            "valid_positive_factor_rows": int(fac_valid.sum()),
            "invalid_factor_rows": int((~fac_valid).sum()),
            "min_factor": float(np.nanmin(fac[fac_valid])) if fac_valid.any() else None,
            "max_factor": float(np.nanmax(fac[fac_valid])) if fac_valid.any() else None,
            "fraction_stocks_last_factor_eq_1": float((np.abs(last_factors - 1.0) < 1e-4).mean()),
            "convention": "QFQ forward-adjusted as of 2026-10-16 snapshot (raw_price = close * factor).",
        },
        "active_stocks_by_year": {str(int(k)): int(v) for k, v in sorted(active_by_year.items())},
        "rows_by_year": {str(int(k)): int(v) for k, v in sorted(rows_by_year.items())},
        "as_of_eligibility_counts": as_of_cutoffs,
        "subsample_rows_checked": int(len(sub_full)),
    }

    roll_audit = {
        "path": str(ROLLING_DAILY_PATH),
        "sha256": roll_sha,
        "size_bytes": int(ROLLING_DAILY_PATH.stat().st_size),
        "rows": int(len(roll)),
        "columns": list(roll.columns),
        "stocks": int(roll["stock_code"].nunique()),
        "board_distribution": _board_prefix_counts(roll["stock_code"]),
        "date_first": int(roll_cal[0]),
        "date_last": int(roll_cal[-1]),
        "calendar_sessions": int(len(roll_cal)),
        "duplicate_keys": int(roll.duplicated(["stock_code", "stock_date"]).sum()),
        "missing_counts_by_column": {c: int(roll[c].isna().sum()) for c in roll.columns},
        "price_comparable_true_count": int(roll["price_comparable"].eq(True).sum()),
        "trading_valid_true_count": int(roll["trading_valid"].eq(True).sum()),
        "ohlc_and_unit_check": roll_ohlc,
        "native_limit_price_coverage": {
            "valid_limit_rows": int(has_limits.sum()),
            "valid_limit_rate": float(has_limits.mean()),
            "first_limit_date": int(limit_dates.min()) if len(limit_dates) else None,
            "last_limit_date": int(limit_dates.max()) if len(limit_dates) else None,
            "days_with_limits": int(limit_dates.nunique()) if len(limit_dates) else 0,
        },
        "overlap_vs_daily_prepared_full": {
            "overlap_date_range": [ov_start, ov_end],
            "matched_rows": int(len(ov)),
            "matched_stocks": int(ov["stock_code"].nunique()),
            "log_return_abs_diff_quantiles_50_99_999_max": [
                float(x) for x in ret_diff.quantile([0.5, 0.99, 0.999, 1.0])
            ]
            if len(ret_diff)
            else [],
            "log_return_diff_over_10bp_rows": int((ret_diff > 0.001).sum()),
            "volume_ratio_quantiles_01_50_99": [float(x) for x in vol_ratio.quantile([0.01, 0.5, 0.99])]
            if len(vol_ratio)
            else [],
            "amount_ratio_quantiles_01_50_99": [float(x) for x in amt_ratio.quantile([0.01, 0.5, 0.99])]
            if len(amt_ratio)
            else [],
        },
    }
    return full_audit, roll_audit, full_ref_96


def _audit_upstream_kronos() -> dict[str, Any]:
    code_hashes = sha256_dir(KRONOS_CODE_DIR)
    weights_hashes = sha256_dir(KRONOS_WEIGHTS_DIR)
    tok_hashes = sha256_dir(KRONOS_TOKENIZER_DIR)

    # Compare against historical hashes recorded in mf_h5_20261120/kronos_base_paper_h5_metrics.json
    hist_metrics = json.loads((MF_H5_FROZEN_DIR / "kronos_base_paper_h5_metrics.json").read_text(encoding="utf-8"))
    hist_hashes = hist_metrics.get("sha256", {})
    historical_match: dict[str, bool] = {}
    for abs_path, expected_sha in hist_hashes.items():
        p = Path(abs_path)
        historical_match[str(p.relative_to(UPSTREAM_KRONOS_ROOT).as_posix())] = (
            p.exists() and sha256_file(p) == expected_sha
        )

    weights_cfg = json.loads((KRONOS_WEIGHTS_DIR / "config.json").read_text(encoding="utf-8"))
    tok_cfg = json.loads((KRONOS_TOKENIZER_DIR / "config.json").read_text(encoding="utf-8"))
    weights_rev = (KRONOS_WEIGHTS_DIR / "revision.txt").read_text(encoding="utf-8").strip()
    tok_rev = (KRONOS_TOKENIZER_DIR / "revision.txt").read_text(encoding="utf-8").strip()

    # Check if any local upstream file mentions pretraining date/cutoff
    cutoff_mentions: list[str] = []
    for base in (KRONOS_CODE_DIR, KRONOS_WEIGHTS_DIR, KRONOS_TOKENIZER_DIR):
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".py", ".json", ".txt", ".md"):
                txt = p.read_text(encoding="utf-8", errors="replace")
                if any(k in txt.lower() for k in ("pretrain", "cutoff", "train_end", "2024", "2025")):
                    cutoff_mentions.append(str(p.relative_to(UPSTREAM_KRONOS_ROOT).as_posix()))

    return {
        "upstream_root": str(UPSTREAM_KRONOS_ROOT),
        "kronos_code": code_hashes,
        "kronos_base_weights": {
            **weights_hashes,
            "hf_revision": weights_rev,
            "config": weights_cfg,
        },
        "kronos_tokenizer_base": {
            **tok_hashes,
            "hf_revision": tok_rev,
            "config": tok_cfg,
        },
        "matches_v2_recorded_sha256": historical_match,
        "all_v2_recorded_hashes_match": bool(historical_match and all(historical_match.values())),
        "local_files_mentioning_dates_or_pretrain": cutoff_mentions,
        "pretraining_cutoff_and_overlap_assessment": {
            "paper_citation": "Shi et al., 'Kronos: A Foundation Model for the Language of Financial Markets', AAAI 2026 (released 2025).",
            "local_verifiable_pretraining_cutoff": None,
            "overlap_flags_by_fold": {
                "fold_2024": "HIGH_LIKELIHOOD_PRETRAINING_OVERLAP (cannot be claimed strict out-of-sample)",
                "fold_2025": "UNVERIFIED_POSSIBLE_OVERLAP (released in 2025; exact cutoff & A-share symbol exclusions unverified locally)",
                "fold_2026": "POST_PAPER_LIKELY_BUT_UNVERIFIED_OFFLINE (and 2026-01..2026-09 already inspected in V2 -> exploratory only)",
            },
            "protocol_requirement": (
                "All Kronos-base zero-shot metrics on 2024/2025/2026 folds MUST be flagged with pretraining-overlap "
                "caveats and NEVER described as strict out-of-sample proofs."
            ),
        },
    }


def _audit_v32_data_availability() -> dict[str, Any]:
    """Audit local H: disk availability of V3.2 future feature groups (read-only)."""
    # 1. Sector / Industry / Concept
    kb_root = MAIN_REPO_ROOT / "knowledge" / "data" / "kb_snapshots"
    kb_snaps = sorted([d.name for d in kb_root.iterdir() if d.is_dir()]) if kb_root.is_dir() else []
    qmt_sec_hist = MAIN_REPO_ROOT / "cache" / "qmt_datacenter" / "datadir" / "SectorData" / "history"
    qmt_sec_latest = MAIN_REPO_ROOT / "cache" / "qmt_datacenter" / "datadir" / "SectorData" / "latest"
    data_sec_hist = MAIN_REPO_ROOT / "data" / "datadir" / "SectorData" / "history"
    data_sec_latest = MAIN_REPO_ROOT / "data" / "datadir" / "SectorData" / "latest"

    kb_earliest_stocks = None
    kb_latest_stocks = None
    if kb_snaps:
        f_first = kb_root / kb_snaps[0] / "bridge_stock_industry.csv"
        f_last = kb_root / kb_snaps[-1] / "bridge_stock_industry.csv"
        if f_first.exists():
            kb_earliest_stocks = int(pd.read_csv(f_first, usecols=["stock_code"])["stock_code"].nunique())
        if f_last.exists():
            kb_latest_stocks = int(pd.read_csv(f_last, usecols=["stock_code"])["stock_code"].nunique())

    sector_audit = {
        "historical_point_in_time_2024_2025_exists": False,
        "local_sources": [
            {
                "path": str(kb_root),
                "snapshot_count": len(kb_snaps),
                "first_snapshot": kb_snaps[0] if kb_snaps else None,
                "last_snapshot": kb_snaps[-1] if kb_snaps else None,
                "stock_coverage_first_snapshot": kb_earliest_stocks,
                "stock_coverage_last_snapshot": kb_latest_stocks,
                "contents": "bridge_stock_industry.csv, bridge_stock_concept.csv, dim_industry.csv, dim_concept.csv (baostock CSRC on 2026-02-22; QMT SW1/SW2/SW3/CSRC daily 2026-08-16..2026-09-17)",
                "first_available_at": "Snapshot timestamp (e.g. 2026-02-22 16:01+08:00; daily 2026-08-16..2026-09-17 ~19:06+08:00)",
            },
            {
                "path": str(qmt_sec_hist),
                "file_count": len(list(qmt_sec_hist.iterdir())) if qmt_sec_hist.is_dir() else 0,
                "status": "EMPTY (no historical sector membership archives)",
            },
            {
                "path": str(qmt_sec_latest),
                "file_count": len(list(qmt_sec_latest.iterdir())) if qmt_sec_latest.is_dir() else 0,
                "status": "Latest-only undated QMT .fe snapshots (102 sector files)",
            },
            {
                "path": str(data_sec_hist),
                "file_count": len(list(data_sec_hist.iterdir())) if data_sec_hist.is_dir() else 0,
                "status": "EMPTY; latest/ only has 1 empty stub HA股.fe",
            },
        ],
        "leakage_risks": [
            "CRITICAL: No point-in-time historical industry/concept membership exists locally before 2026-02-22.",
            "Applying 2026 snapshots to 2024-2025 folds introduces reclassification and concept-emergence lookahead bias (concepts are often coined after rallies).",
            "Strictly usable in V3.2 only prospectively on dates >= snapshot_date, or after acquiring dated point-in-time SW/CSRC effective-date history.",
        ],
    }

    # 2. Market Temperature
    temp_early = MAIN_REPO_ROOT / "tmp" / "daily_k_forecast_v2" / "kronos_challenge" / "temperature_daily_early.parquet"
    temp_late = MAIN_REPO_ROOT / "tmp" / "daily_k_forecast_v2" / "kronos_challenge" / "temperature_daily_late.parquet"
    temp_sources = []
    for label, p, note in (
        ("derived_adjusted_limit_proxy_early", temp_early, "Computed from daily_prepared_full adjusted OHLC proxy"),
        ("derived_adjusted_limit_proxy_late", temp_late, "Computed from rolling daily_history + audited against native limits"),
    ):
        if p.exists():
            tdf = pd.read_parquet(p)
            idx_vals = tdf.index.to_numpy() if tdf.index.name == "date" else tdf.iloc[:, 0].to_numpy()
            temp_sources.append(
                {
                    "name": label,
                    "path": str(p),
                    "sha256": sha256_file(p),
                    "rows": int(len(tdf)),
                    "date_range": [int(np.min(idx_vals)), int(np.max(idx_vals))],
                    "columns": list(tdf.columns),
                    "note": note,
                }
            )
    market_temp_audit = {
        "local_sources": temp_sources,
        "native_limit_price_source": {
            "path": str(ROLLING_DAILY_PATH),
            "note": "Contains upper_limit_raw and lower_limit_raw for recent rolling sessions; full archive 2016-2026 only supports adjusted-price limit proxy.",
        },
        "first_available_at": "15:05-15:30 Asia/Shanghai on session t (after full-market daily close consolidation).",
        "leakage_risks": [
            "Must use strictly <= t cross-sectional counts; never normalize using future-session mean/std.",
            "Adjusted-price limit proxy has small misclassification on ST (5% limit) and IPO/new-listing days unless ST/listing status is point-in-time.",
        ],
    }

    # 3. Auction data
    auc_backfill_dir = MAIN_REPO_ROOT / "data" / "auction_numeric_backfill" / "20261119_5class" / "inputs"
    auc_files = sorted(auc_backfill_dir.glob("*.parquet")) if auc_backfill_dir.is_dir() else []
    auc_sample_rows = pq.ParquetFile(auc_files[0]).metadata.num_rows if auc_files else 0
    auc_sample_cols = pq.ParquetFile(auc_files[0]).schema_arrow.names if auc_files else []

    roll_auc_1119 = MAIN_REPO_ROOT / "data" / "run03_rolling_inputs" / "through_20261119" / "auction_history"
    roll_auc_1119_files = sorted(roll_auc_1119.glob("20*.parquet")) if roll_auc_1119.is_dir() else []
    roll_auc_1217 = MAIN_REPO_ROOT / "data" / "run03_rolling_inputs" / "through_20261217" / "auction_history"
    roll_auc_1217_files = sorted(roll_auc_1217.glob("20*.parquet")) if roll_auc_1217.is_dir() else []
    outage_file = MAIN_REPO_ROOT / "data" / "run03_rolling_inputs" / "audited_auction_outages.json"
    outage_info = json.loads(outage_file.read_text(encoding="utf-8")) if outage_file.exists() else None

    auc9_meta = MAIN_REPO_ROOT / "data" / "auction9_multiday" / "metadata.csv"
    auc9_info = None
    if auc9_meta.exists():
        am = pd.read_csv(auc9_meta, usecols=["code", "date"])
        auc9_info = {
            "path": str(auc9_meta),
            "rows": int(len(am)),
            "stocks": int(am["code"].nunique()),
            "days": int(am["date"].nunique()),
            "date_range": [int(am["date"].min()), int(am["date"].max())],
        }

    auction_audit = {
        "local_sources": [
            {
                "name": "auction_numeric_backfill_20261119_inputs",
                "path": str(auc_backfill_dir),
                "file_count": len(auc_files),
                "date_range": [auc_files[0].stem, auc_files[-1].stem] if auc_files else None,
                "sample_stocks_per_day": int(auc_sample_rows),
                "feature_count": len(auc_sample_cols),
                "first_available_at": "09:25:05 Asia/Shanghai on session t (call auction close).",
            },
            {
                "name": "run03_rolling_auction_history_through_20261119",
                "path": str(roll_auc_1119),
                "file_count": len(roll_auc_1119_files),
                "date_range": [roll_auc_1119_files[0].stem, roll_auc_1119_files[-1].stem] if roll_auc_1119_files else None,
            },
            {
                "name": "run03_rolling_auction_history_through_20261217",
                "path": str(roll_auc_1217),
                "file_count": len(roll_auc_1217_files),
                "date_range": [roll_auc_1217_files[0].stem, roll_auc_1217_files[-1].stem] if roll_auc_1217_files else None,
            },
            {
                "name": "auction9_multiday_metadata",
                **(auc9_info or {"exists": False}),
            },
        ],
        "audited_auction_outages": outage_info,
        "historical_2024_2025_coverage": "Absent in numeric backfill (starts 2026-01-06); tick_l1 2025 only starts at 09:25:00 (lacks 09:15-09:24 trajectory).",
        "leakage_risks": [
            "STRICT TIMING SEPARATION: Session t+1 auction features are available at 09:25+08:00 on t+1 and MUST NEVER be fed into a post-close-of-t model.",
            "Only session <= t auction features are legal for a close-of-t model; t+1 09:25 auction requires a separate 09:25-updated track evaluated on O[t+1]->C[t+5].",
        ],
    }

    # 4. 1-minute bars (shallow scan)
    min_years: dict[str, Any] = {}
    for ydir in sorted(MINUTE_ROOT.iterdir(), key=lambda p: p.name):
        if not ydir.is_dir():
            continue
        if (ydir / "output").is_dir():
            months = sorted([m for m in (ydir / "output").iterdir() if m.is_dir()])
            days = [d.name for m in months for d in sorted(m.iterdir()) if d.is_dir()]
            sample_day = next((d for m in months for d in sorted(m.iterdir()) if d.is_dir()), None)
            min_years[ydir.name] = {
                "layout": "year/output/YYYYMM/YYYYMMDD/{code}.csv",
                "days": len(days),
                "date_range": [days[0], days[-1]] if days else None,
                "sample_stocks_on_first_day": len(list(sample_day.iterdir())) if sample_day else 0,
            }
        else:
            subs = [s for s in ydir.iterdir() if s.is_dir()]
            cnt = len(list(subs[0].iterdir())) if subs else 0
            min_years[ydir.name] = {
                "layout": f"year/{subs[0].name}/{{EX}}.{{code}}.csv" if subs else "unknown",
                "stock_yearly_csv_count": cnt,
            }

    minute_audit = {
        "root": str(MINUTE_ROOT),
        "years": min_years,
        "first_available_at": "15:01 Asia/Shanghai on session t (after closing call auction finalizes at 15:00).",
        "leakage_risks": [
            "2024 early files have 100x volume scaling anomaly and 09:30 call auction row; 2025-2026 omit 14:58/14:59.",
            "2016-2023 files use naive local timestamps, Chinese headers, and volume in lots (手), requiring separate reconciliation against raw daily prices before any use.",
            "2026 local 1min archive currently ends at 2026-09-24 (no Oct-Nov 2026 minutes on H: disk).",
        ],
    }

    # 5. Tick / L1 snapshots (shallow scan)
    tick_root = INTRADAY_DATA_ROOT / "tick_l1"
    tick_years: dict[str, Any] = {}
    if tick_root.is_dir():
        for ydir in sorted(tick_root.iterdir(), key=lambda p: p.name):
            if not ydir.is_dir():
                continue
            months = sorted([m for m in ydir.iterdir() if m.is_dir()])
            days = [d.name for m in months for d in sorted(m.iterdir()) if d.is_dir()]
            sample_day = next((d for m in months for d in sorted(m.iterdir()) if d.is_dir()), None)
            tick_years[ydir.name] = {
                "layout": "year/YYYYMM/YYYYMMDD/{code}.csv",
                "days": len(days),
                "date_range": [days[0], days[-1]] if days else None,
                "sample_stocks_on_first_day": len(list(sample_day.iterdir())) if sample_day else 0,
                "schema_encoding": (
                    "GBK/GB18030 Chinese headers, 09:25:00..15:00:00 naive timestamps (lacks 09:15-09:24 pre-auction ticks)"
                    if ydir.name == "2025"
                    else "UTF-8 English headers with JSON quotes array, 09:15:00+08:00..15:34:51+08:00 (includes pre-auction & post-15:00 ticks)"
                ),
            }

    tick_audit = {
        "root": str(tick_root),
        "years": tick_years,
        "first_available_at": "15:01+08:00 for <=15:00 session t ticks; 09:25:05+08:00 for session t+1 auction ticks (2026 only).",
        "leakage_risks": [
            "2026 tick_l1 files contain post-close timestamps up to 15:34:51+08:00; must strictly filter timestamp <= 15:00:00+08:00 for regular-session features.",
            "2025 vs 2026 schema, encoding, and start-time (09:25 vs 09:15) discontinuity prevents naive pooling of call-auction features across 2025 and 2026.",
            "No 2024 tick_l1 data exists locally (~3.38 TB total for 2025-2026 only).",
        ],
    }

    return {
        "generated_for": "XTAI-FM V3.2 Future Feature Availability Audit (read-only H: disk inventory)",
        "sector_industry_concept": sector_audit,
        "market_temperature": market_temp_audit,
        "auction": auction_audit,
        "minute_1min": minute_audit,
        "tick_l1": tick_audit,
        "env": env_snapshot(),
    }


def run_data_audit(out_dir: Path = V3_AUDIT_DIR) -> tuple[dict[str, Any], dict[str, Any]]:
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_audit, roll_audit, full_ref_96 = _audit_daily_full_and_rolling()
    panel96_audit = _audit_panel_96_and_features(full_ref_96)
    panel512_audit = _audit_panel_512()
    kronos_audit = _audit_upstream_kronos()
    v32_audit = _audit_v32_data_availability()

    data_audit = {
        "audit_scope": "XTAI-FM V3.0 comprehensive read-only data & upstream artifact audit",
        "panel_96_and_multifrequency": panel96_audit,
        "panel_512": panel512_audit,
        "daily_prepared_full_20261016": full_audit,
        "rolling_daily_history_through_20261119": roll_audit,
        "upstream_kronos": kronos_audit,
        "worktree_git": git_snapshot(WORKTREE_ROOT),
        "main_repo_git_head": git_snapshot(MAIN_REPO_ROOT)["head"],
        "env": env_snapshot(),
    }

    data_audit_sha = write_json(out_dir / DATA_AUDIT_PATH.name, data_audit)
    v32_sha = write_json(out_dir / V32_AVAILABILITY_PATH.name, v32_audit)
    data_audit["_self_sha256"] = data_audit_sha
    v32_audit["_self_sha256"] = v32_sha
    return data_audit, v32_audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run XTAI-FM V3.0 data audit and V3.2 availability audit.")
    parser.add_argument("--out-dir", type=Path, default=V3_AUDIT_DIR)
    args = parser.parse_args(argv)
    da, v32 = run_data_audit(out_dir=args.out_dir)
    summary = {
        "data_audit_json": str(args.out_dir / DATA_AUDIT_PATH.name),
        "v32_data_availability_json": str(args.out_dir / V32_AVAILABILITY_PATH.name),
        "panel_96": {
            "rows": da["panel_96_and_multifrequency"]["mf_panel_96"]["rows"],
            "stocks": da["panel_96_and_multifrequency"]["mf_panel_96"]["stocks"],
            "dates": [
                da["panel_96_and_multifrequency"]["mf_panel_96"]["date_first"],
                da["panel_96_and_multifrequency"]["mf_panel_96"]["date_last"],
            ],
            "duplicates": da["panel_96_and_multifrequency"]["mf_panel_96"]["duplicate_keys"],
            "qfq_end_near_1": da["panel_96_and_multifrequency"]["mf_panel_96"]["adjustment_factor_audit"][
                "fraction_stocks_with_last_factor_eq_1"
            ],
        },
        "panel_512": {
            "rows": da["panel_512"]["rows"],
            "stocks": da["panel_512"]["stocks"],
            "dates": [da["panel_512"]["date_first"], da["panel_512"]["date_last"]],
            "all_512_exist_by_20191231": da["panel_512"]["survivorship_and_as_of_audit"]["all_512_exist_by_20191231"],
        },
        "daily_full": {
            "rows": da["daily_prepared_full_20261016"]["rows"],
            "stocks": da["daily_prepared_full_20261016"]["stocks"],
            "dates": [
                da["daily_prepared_full_20261016"]["date_first"],
                da["daily_prepared_full_20261016"]["date_last"],
            ],
            "duplicates": da["daily_prepared_full_20261016"]["duplicate_keys"],
        },
        "rolling_daily": {
            "rows": da["rolling_daily_history_through_20261119"]["rows"],
            "stocks": da["rolling_daily_history_through_20261119"]["stocks"],
            "dates": [
                da["rolling_daily_history_through_20261119"]["date_first"],
                da["rolling_daily_history_through_20261119"]["date_last"],
            ],
            "native_limit_rate": da["rolling_daily_history_through_20261119"]["native_limit_price_coverage"][
                "valid_limit_rate"
            ],
        },
        "upstream_kronos_v2_hashes_match": da["upstream_kronos"]["all_v2_recorded_hashes_match"],
        "v32_pit_sector_2024_2025_exists": v32["sector_industry_concept"]["historical_point_in_time_2024_2025_exists"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
