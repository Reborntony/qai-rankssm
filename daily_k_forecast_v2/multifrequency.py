"""Build close-aligned higher and lower frequency inputs for the daily model."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

FREQUENCIES = ("15m", "30m", "60m", "120m", "week")
KEYS = ["stock_code", "stock_date"]
OHLC = ["open", "high", "low", "close"]
FIELDS = [*OHLC, "volume", "amount"]
SLOT_FIELDS = (*OHLC, "volume_share", "amount_share")
WEEK_FIELDS = (
    "open_vs_prev_close", "high_vs_prev_close", "low_vs_prev_close", "close_vs_prev_close",
    "close_vs_4w", "prior_4w_volatility", "position_13w", "volume_pace_4w", "amount_pace_4w", "sessions_seen",
)
STARTS = (570, 780)
REGULAR_MINUTES = np.concatenate([np.arange(start + 1, start + 121) for start in STARTS])
REQUIRED_MINUTES = np.setdiff1d(REGULAR_MINUTES, [898, 899])  # closing auction may omit 14:58/14:59
CONTRACT = "daily_multifrequency_v1"
TIMESTAMP = re.compile(r"(\d{4}-\d{2}-\d{2}) ([01]\d|2[0-3]):([0-5]\d):00\+08:00")


def feature_names(frequency: str) -> List[str]:
    if frequency == "week":
        return [f"mf_week_{field}" for field in WEEK_FIELDS]
    width = int(frequency[:-1])
    return [f"mf_{frequency}_{slot:02d}_{field}" for slot in range(1, 240 // width + 1) for field in SLOT_FIELDS]


def read_features(path: Path, rows: pd.DataFrame, frequencies: Sequence[str]) -> np.ndarray:
    names = [name for frequency in frequencies for name in feature_names(frequency)]
    sidecar = pd.read_parquet(path, columns=[*KEYS, "contract", *names])
    if sidecar.empty or not sidecar["contract"].eq(CONTRACT).all():
        raise ValueError(f"Expected an aligned {CONTRACT} feature file")
    return rows[KEYS].merge(sidecar[[*KEYS, *names]], on=KEYS, how="left", validate="one_to_one")[names].to_numpy(
        dtype=np.float32
    )


def intraday_eligible(features: Dict[str, np.ndarray], lookback: int, minimum_days: int) -> np.ndarray:
    """Return row coverage; callers additionally require a complete, gap-free daily window."""
    complete = np.logical_and.reduce([np.isfinite(features[name]).all(1) for name in FREQUENCIES[:-1]])
    counts = np.r_[0, complete.cumsum()]
    ends = np.arange(1, len(counts))
    return complete & ((counts[ends] - counts[np.maximum(0, ends - lookback)]) >= minimum_days)


def weekly_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Monday-to-Friday week-to-date bars and strictly earlier weekly references."""
    bars = daily.sort_values(KEYS).copy()
    bars["week"] = bars["stock_date"].dt.to_period("W-FRI")
    keys = ["stock_code", "week"]
    group = bars.groupby(keys, sort=False)
    state = bars[[*KEYS, "week", "close"]].assign(
        open=group["open"].transform("first"), high=group["high"].cummax(), low=group["low"].cummin(),
        volume=group["volume"].cumsum(), amount=group["amount"].cumsum(), days=group.cumcount() + 1,
    )
    completed = group.agg(close=("close", "last"), high=("high", "max"), low=("low", "min"),
                          volume=("volume", "sum"), amount=("amount", "sum"), days=("close", "size"))
    # Reindex each stock to consecutive week IDs so a missing week does not masquerade as its predecessor.
    references = []
    for code, weeks in completed.groupby(level=0, sort=False):
        weeks = weeks.droplevel(0)
        full = weeks.reindex(pd.period_range(weeks.index[0], weeks.index[-1], freq="W-FRI", name="week"))
        prior = full.shift(1)
        references.append(pd.DataFrame({
            "stock_code": code, "week": full.index, "previous_close": prior["close"],
            "close_4w": full["close"].shift(4),
            "volatility": np.log(prior["close"] / prior["close"].shift(1)).rolling(4, min_periods=3).std(),
            "high_13w": prior["high"].rolling(13, min_periods=8).max(),
            "low_13w": prior["low"].rolling(13, min_periods=8).min(),
            "volume_pace": (prior["volume"] / prior["days"]).rolling(4, min_periods=3).median(),
            "amount_pace": (prior["amount"] / prior["days"]).rolling(4, min_periods=3).median(),
        }))
    state = state.merge(pd.concat(references, ignore_index=True), on=keys, how="left", validate="many_to_one")
    width = (state["high_13w"] - state["low_13w"]).replace(0, np.nan)
    values = [*(np.log(state[name] / state["previous_close"]) for name in OHLC),
              np.log(state["close"] / state["close_4w"]), state["volatility"],
              (state["close"] - state["low_13w"]) / width,
              np.log((state["volume"] / state["days"]) / state["volume_pace"]),
              np.log((state["amount"] / state["days"]) / state["amount_pace"]), state["days"]]
    return pd.concat([state[KEYS], pd.DataFrame(dict(zip(feature_names("week"), values)))], axis=1)


def _minute_of_day(stamp: str, date: str) -> int:
    match = TIMESTAMP.fullmatch(stamp)
    if match is None or match[1] != date:
        raise ValueError("Expected a Shanghai minute timestamp on the specified session")
    return int(match[2]) * 60 + int(match[3])


def align_intraday(frame: pd.DataFrame, date: str, expected: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
    """Check one archive day against raw daily OHLC, share volume and cash amount."""
    return _align_arrays(frame["bob"], frame["eob"], frame[FIELDS].to_numpy(dtype=np.float64), date, expected)


def _align_arrays(bob: Sequence[str], eob: Sequence[str], values: np.ndarray, date: str,
                  expected: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
    try:
        minutes = np.fromiter((_minute_of_day(stamp, date) for stamp in eob), dtype=np.int16)
        starts = np.fromiter((_minute_of_day(stamp, date) for stamp in bob), dtype=np.int16)
    except ValueError:
        return None, "invalid_timestamp"
    if not np.all(starts == minutes - 1):
        return None, "invalid_timestamp"
    if len(np.unique(minutes)) != len(minutes):
        return None, "duplicate_minute"
    if not np.isin(minutes, np.r_[REGULAR_MINUTES, STARTS]).all():
        return None, "outside_session"
    if not np.isin(REQUIRED_MINUTES, minutes).all():
        return None, "missing_minute"
    order = np.argsort(minutes)
    minutes = minutes[order]
    bars = values[order]
    if (not np.isfinite(bars).all() or not (bars[:, :4] > 0).all() or not (bars[:, 4:] >= 0).all()
            or (bars[:, 1] < np.maximum(bars[:, 0], bars[:, 3])).any()
            or (bars[:, 2] > np.minimum(bars[:, 0], bars[:, 3])).any()):
        return None, "invalid_bar"
    total_volume, total_amount = bars[:, 4:].sum(0)
    if not np.isfinite(expected).all() or min(total_volume, total_amount, *expected) <= 0:
        return None, "invalid_daily_reference"
    daily_prices = [bars[0, 0], bars[:, 1].max(), bars[:, 2].min(), bars[-1, 3]]
    if not np.allclose(daily_prices, expected[:4], atol=0.0101, rtol=0):
        return None, "ohlc_mismatch"
    scales = np.array([1.0, 100.0, 0.01])
    ratios = total_volume / scales / expected[4]
    scale = scales[np.argmin(np.abs(ratios - 1.0))]
    if not np.isclose(total_volume / scale, expected[4], rtol=0.005, atol=100):
        return None, "volume_mismatch"
    if not np.isclose(total_amount, expected[5], rtol=0.01, atol=100):
        return None, "amount_mismatch"
    afternoon = minutes >= STARTS[1]
    offset = np.maximum(minutes - np.where(afternoon, STARTS[1], STARTS[0]) - 1, 0)
    parts = []
    for frequency in FREQUENCIES[:-1]:
        width = int(frequency[:-1])
        slots = offset // width + afternoon * (120 // width)
        cuts = np.r_[0, np.flatnonzero(np.diff(slots)) + 1, len(bars)]
        starts = cuts[:-1]
        prices = np.column_stack((bars[starts, 0], np.maximum.reduceat(bars[:, 1], starts),
                                  np.minimum.reduceat(bars[:, 2], starts), bars[cuts[1:] - 1, 3]))
        shares = np.add.reduceat(bars[:, 4:], starts, axis=0) / [total_volume, total_amount]
        parts.append(np.column_stack((np.log(prices / bars[0, 0]), shares)).ravel())
    return np.concatenate(parts).astype(np.float32), f"ok_divide_volume_by_{scale:g}"


def read_archive_day(root: Path, job: Tuple[str, str, tuple]) -> Tuple[Optional[np.ndarray], str]:
    code, date, expected = job
    path = root / date[:4] / "output" / date[:6] / date / f"{code}.csv"
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, [])
            positions = [header.index(name) for name in ["symbol", "bob", "eob", *FIELDS]]
            rows = [tuple(row[index] for index in positions) for row in reader]
        if not rows or any(int(row[0]) != int(code) for row in rows):
            return None, "invalid_symbol"
        values = np.array([row[3:] for row in rows], dtype=np.float64)
    except FileNotFoundError:
        return None, "missing_file"
    except (ValueError, IndexError, csv.Error):
        return None, "invalid_file"
    session_date = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    return _align_arrays([row[1] for row in rows], [row[2] for row in rows], values, session_date, np.asarray(expected))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path, help="Prepared daily panel with adjusted OHLC and physical volume")
    parser.add_argument("--raw-reference", type=Path, required=True, help="Matching daily archive with factor")
    parser.add_argument("--minute-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minute-start", required=True, help="YYYYMMDD")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    audit_path = args.out.with_suffix(".json")
    if args.out.exists() or audit_path.exists():
        raise FileExistsError(args.out)
    if not args.minute_root.is_dir() or args.workers < 1:
        parser.error("Require an existing minute archive and positive worker count")
    columns = ["code", "date", *OHLC, "physical_volume", "amount", "price_comparable", "trading_valid"]
    daily = pd.read_parquet(args.panel, columns=columns).rename(columns={"physical_volume": "volume"})
    daily = daily.loc[daily["price_comparable"].eq(True) & daily["trading_valid"].eq(True)].copy()
    daily["date"] = daily["date"].astype(str)
    daily["stock_date"] = pd.to_datetime(daily["date"], format="%Y%m%d")
    daily["stock_code"] = daily["code"]
    if daily.empty or daily.duplicated(KEYS).any():
        raise ValueError("Daily panel must have unique stock/session rows")
    daily = daily.sort_values(KEYS).reset_index(drop=True)
    codes = daily["code"].unique().tolist()
    ref = pd.read_parquet(args.raw_reference, columns=["code", "date", *FIELDS, "factor"],
                          filters=[("code", "in", codes), ("date", ">=", args.minute_start)])
    eligible = daily.loc[daily["date"].ge(args.minute_start)]
    if eligible.empty:
        raise ValueError("No panel rows in requested minute period")
    audit = eligible.merge(ref, on=["code", "date"], how="left", validate="one_to_one", suffixes=("", "_ref"))
    reference_prices = audit[[f"{name}_ref" for name in OHLC]].to_numpy()
    prices_match = np.isclose(audit[OHLC].to_numpy(), reference_prices, rtol=1e-6, atol=1e-8).all(1)
    size_match = np.isclose(audit[["volume", "amount"]], audit[["volume_ref", "amount_ref"]], rtol=1e-6).all(1)
    factors = audit["factor"].to_numpy()
    prices_match &= size_match & np.isfinite(factors) & (factors > 0)
    expected = np.column_stack((reference_prices * factors[:, None], audit[["volume_ref", "amount_ref"]]))
    minute_names = [name for frequency in FREQUENCIES[:-1] for name in feature_names(frequency)]
    features = np.full((len(daily), len(minute_names)), np.nan, dtype=np.float32)
    jobs = list(zip(audit["code"], audit["date"], map(tuple, expected)))
    by_year: Dict[str, Counter] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(jobs), 2000):
            results = pool.map(partial(read_archive_day, args.minute_root), jobs[start:start + 2000])
            for number, (values, status) in enumerate(results, start=start):
                year = jobs[number][1][:4]
                if not prices_match[number]:
                    status = "daily_reference_mismatch"
                elif values is not None:
                    features[eligible.index[number]] = values
                by_year.setdefault(year, Counter())[status] += 1
            if start % 10000 == 0:
                print(f"Audited {min(len(jobs), start + 2000):,}/{len(jobs):,} stock-sessions", flush=True)
    output = pd.concat([daily[KEYS], pd.DataFrame(features, columns=minute_names)], axis=1)
    output = output.merge(weekly_features(daily), on=KEYS, how="left", validate="one_to_one").assign(contract=CONTRACT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staging = args.out.with_suffix(".partial.parquet")
    output.to_parquet(staging, index=False)
    staging.replace(args.out)
    report = {"contract": CONTRACT, "daily_rows": len(daily), "stocks": len(codes), "minute_start": args.minute_start,
              "minute_sources": str(args.minute_root.resolve()), "minute_audit_by_year": by_year}
    audit_path.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
