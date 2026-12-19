"""Independent P0 frozen reproduction audit for XTAI-FM V3.0.

Recomputes 5-day log returns directly from mf_panel_96.parquet, verifies key uniqueness,
ground-truth identity across all frozen V2/Kronos prediction files, pre/post minute-coverage
window counts (52,103 -> 6,669 train / 6,209 valid / 9,784 test), and daily equal-weight
Spearman RankIC against the task specification anchor table (tolerance <= 0.0001).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_PRIMARY_BLOCK,
    BOOTSTRAP_SEED,
    BOOTSTRAP_SENSITIVITY_BLOCKS,
    HORIZON,
    KEY_COLS,
    MF_FEATURES_96_PATH,
    MF_H5_FROZEN_DIR,
    MF_PANEL_96_PATH,
    P0_ANCHOR_META,
    P0_ANCHOR_RANK_IC,
    P0_ANCHOR_TOLERANCE,
    PRICE_FIELDS,
    V3_AUDIT_DIR,
    assert_not_in_main_repo,
    env_snapshot,
    git_snapshot,
    MAIN_REPO_ROOT,
    normalize_stock_code,
    normalize_stock_date,
    sha256_file,
    WORKTREE_ROOT,
    write_json,
)


def _read_prediction_parquet(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["stock_code"] = normalize_stock_code(df["stock_code"])
    df["stock_date"] = normalize_stock_date(df["stock_date"])
    return df


def _block_bootstrap_ci(
    values: np.ndarray,
    *,
    block: int = BOOTSTRAP_PRIMARY_BLOCK,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < block:
        raise ValueError(f"Series length {n} < block size {block}")
    rng = np.random.default_rng(seed)
    n_blocks = (n + block - 1) // block
    starts = rng.integers(0, n - block + 1, size=(draws, n_blocks))
    indices = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :n]
    means = arr[indices].mean(axis=1)
    return [float(q) for q in np.quantile(means, [0.025, 0.975])]


def _daily_rank_ic_table(
    dates: np.ndarray,
    scores: dict[str, np.ndarray],
    target: np.ndarray,
) -> pd.DataFrame:
    data = pd.DataFrame({name: np.asarray(vals, dtype=np.float64) for name, vals in scores.items()})
    data["__target__"] = np.asarray(target, dtype=np.float64)
    if not np.isfinite(data.to_numpy()).all():
        bad_cols = [c for c in data.columns if not np.isfinite(data[c].to_numpy()).all()]
        raise ValueError(f"Non-finite values in RankIC inputs: {bad_cols}")
    ranks = data.groupby(dates).rank(method="average")
    centered = ranks - ranks.groupby(dates).transform("mean")
    norm = np.sqrt((centered**2).groupby(dates).transform("sum"))
    zero_norm_cols = [c for c in norm.columns if (norm[c] <= 0).any()]
    if zero_norm_cols:
        raise ValueError(f"Zero-variance cross-section detected in columns: {zero_norm_cols}")
    z = centered / norm
    ic = z[list(scores.keys())].mul(z["__target__"], axis=0).groupby(dates).sum()
    ic.index.name = "stock_date"
    return ic


def _daily_partial_rank_corr(
    dates: np.ndarray,
    scores: dict[str, np.ndarray],
    controls: dict[str, np.ndarray],
    target: np.ndarray,
) -> pd.DataFrame:
    panel = pd.DataFrame(
        {
            **{k: np.asarray(v, dtype=np.float64) for k, v in scores.items()},
            **{k: np.asarray(v, dtype=np.float64) for k, v in controls.items()},
            "__target__": np.asarray(target, dtype=np.float64),
            "__date__": dates,
        }
    )
    score_cols = list(scores.keys())
    ctrl_cols = list(controls.keys())
    records: list[dict[str, Any]] = []
    for dt, cross in panel.groupby("__date__", sort=True):
        ranks = cross.drop(columns="__date__").rank(method="average")
        x_ctrl = np.column_stack([np.ones(len(ranks)), ranks[ctrl_cols].to_numpy(dtype=np.float64)])
        mat = ranks.to_numpy(dtype=np.float64)
        coef, *_ = np.linalg.lstsq(x_ctrl, mat, rcond=None)
        resid = pd.DataFrame(mat - x_ctrl @ coef, columns=ranks.columns)
        corr_to_target = resid[score_cols + ["__target__"]].corr()["__target__"].drop("__target__")
        records.append({"stock_date": int(dt), **{c: float(corr_to_target[c]) for c in score_cols}})
    return pd.DataFrame(records).set_index("stock_date")


def _verify_window_coverage_reconciliation(
    panel_path: Path,
    features_path: Path,
    metrics_meta: dict[str, Any],
) -> dict[str, Any]:
    """Independently reconstruct daily eligibility, chronological split, and minute-filtered window counts."""
    lookback = int(metrics_meta["lookback"])
    horizon = int(metrics_meta["horizon"])
    train_end = str(metrics_meta["train_cutoff"])
    valid_end = str(metrics_meta["validation_cutoff"])
    test_end = metrics_meta.get("test_cutoff")
    min_intraday_days = int(metrics_meta["min_intraday_days"])

    cols = ["code", "date", *PRICE_FIELDS, "physical_volume", "amount", "price_comparable", "trading_valid"]
    raw = pd.read_parquet(panel_path, columns=cols).rename(
        columns={"code": "stock_code", "date": "stock_date", "physical_volume": "volume"}
    )
    raw["stock_code"] = normalize_stock_code(raw["stock_code"])
    raw["stock_date_int"] = normalize_stock_date(raw["stock_date"])
    raw["stock_date_dt"] = pd.to_datetime(raw["stock_date_int"].astype(str), format="%Y%m%d")
    calendar = pd.DatetimeIndex(sorted(raw["stock_date_dt"].unique()))
    if raw.duplicated(["stock_code", "stock_date_int"]).any():
        raise ValueError("Duplicate (stock_code, stock_date) in mf_panel_96.parquet")

    price = raw[list(PRICE_FIELDS)].to_numpy(dtype=np.float64)
    valid = (
        np.isfinite(price).all(axis=1)
        & (price > 0).all(axis=1)
        & (price[:, 1] >= price[:, [0, 2, 3]].max(axis=1))
        & (price[:, 2] <= price[:, [0, 1, 3]].min(axis=1))
        & np.isfinite(raw["volume"])
        & raw["volume"].gt(0)
        & np.isfinite(raw["amount"])
        & raw["amount"].ge(0)
        & raw["price_comparable"].eq(True)
        & raw["trading_valid"].eq(True)
    )
    df = raw.loc[valid].sort_values(["stock_code", "stock_date_dt"], kind="stable").reset_index(drop=True)
    df["session"] = calendar.get_indexer(df["stock_date_dt"])
    boundaries = (df["session"].diff().ne(1) | df["stock_code"].ne(df["stock_code"].shift())).cumsum()
    df["segment_age"] = df.groupby(boundaries).cumcount()

    # Reconstruct exact consecutive-session target validity (matching targets.py)
    vol_baseline = np.log1p(df["volume"].clip(lower=0.0)).groupby(df["stock_code"], sort=False).transform(
        lambda s: s.rolling(20, min_periods=20).median()
    )
    target_valid = np.isfinite(vol_baseline.to_numpy(dtype=np.float64))
    grp = df.groupby("stock_code", sort=False)
    for step in range(1, horizon + 1):
        fut_sess = grp["session"].shift(-step)
        fut_open = grp["open"].shift(-step)
        fut_high = grp["high"].shift(-step)
        fut_low = grp["low"].shift(-step)
        fut_close = grp["close"].shift(-step)
        fut_vol = grp["volume"].shift(-step)
        step_ok = (
            fut_sess.eq(df["session"] + step)
            & np.isfinite(fut_open)
            & np.isfinite(fut_high)
            & np.isfinite(fut_low)
            & np.isfinite(fut_close)
            & np.isfinite(fut_vol)
            & (fut_open > 0)
            & (fut_high > 0)
            & (fut_low > 0)
            & (fut_close > 0)
        )
        # Note: since all rows in df already passed trading_valid & price_comparable & volume>0,
        # fut_sess == session + step guarantees all intermediate sessions 1..step exist in df!
        target_valid &= step_ok.to_numpy(dtype=bool)

    eligible = (df["segment_age"].to_numpy() >= lookback - 1) & target_valid
    dates_np = df["stock_date_dt"].to_numpy()
    end_idx = np.minimum(df["session"].to_numpy() + horizon, len(calendar) - 1)
    end_date = calendar.to_numpy()[end_idx]

    train_cut = np.datetime64(train_end)
    valid_cut = np.datetime64(valid_end)
    train_mask = eligible & (end_date <= train_cut)
    valid_mask = eligible & (dates_np > train_cut) & (end_date <= valid_cut)
    test_mask = eligible & (dates_np > valid_cut)
    if test_end is not None:
        test_mask &= end_date <= np.datetime64(test_end)

    pre_counts = [int(train_mask.sum()), int(valid_mask.sum()), int(test_mask.sum())]

    # Now load mf_features_96.parquet intraday columns and reproduce intraday_eligible
    mf_sidecar = pd.read_parquet(features_path)
    mf_sidecar["stock_code"] = normalize_stock_code(mf_sidecar["stock_code"])
    mf_sidecar["stock_date_int"] = normalize_stock_date(mf_sidecar["stock_date"])
    intraday_cols = [c for c in mf_sidecar.columns if c.startswith(("mf_15m_", "mf_30m_", "mf_60m_", "mf_120m_"))]
    merged = df[["stock_code", "stock_date_int"]].merge(
        mf_sidecar[["stock_code", "stock_date_int", *intraday_cols]],
        on=["stock_code", "stock_date_int"],
        how="left",
        validate="one_to_one",
    )
    complete = np.isfinite(merged[intraday_cols].to_numpy(dtype=np.float32)).all(axis=1)
    counts = np.r_[0, complete.cumsum()]
    ends = np.arange(1, len(counts))
    # Match multifrequency.intraday_eligible exact window check (note: on gap-free daily windows
    # where segment_age >= lookback-1, ends-lookback stays within the same stock & contiguous segment).
    cohort = complete & ((counts[ends] - counts[np.maximum(0, ends - lookback)]) >= min_intraday_days)

    post_train = np.flatnonzero(train_mask & cohort)
    post_valid = np.flatnonzero(valid_mask & cohort)
    post_test = np.flatnonzero(test_mask & cohort)
    post_counts = [int(len(post_train)), int(len(post_valid)), int(len(post_test))]

    expected_pre = [int(x) for x in metrics_meta["before_coverage_filter"]]
    expected_post = [
        int(metrics_meta["train"]["rows"]),
        int(metrics_meta["validation"]["rows"]),
        int(metrics_meta["test"]["rows"]),
    ]
    return {
        "panel_raw_rows": int(len(raw)),
        "panel_valid_daily_rows": int(len(df)),
        "panel_stocks": int(df["stock_code"].nunique()),
        "panel_calendar_days": int(len(calendar)),
        "lookback": lookback,
        "horizon": horizon,
        "min_intraday_days": min_intraday_days,
        "train_cutoff": train_end,
        "validation_cutoff": valid_end,
        "test_cutoff": test_end,
        "recomputed_before_coverage_filter": pre_counts,
        "expected_before_coverage_filter": expected_pre,
        "before_coverage_exact_match": pre_counts == expected_pre,
        "recomputed_after_coverage_filter": post_counts,
        "expected_after_coverage_filter": expected_post,
        "after_coverage_exact_match": post_counts == expected_post,
        "recomputed_test_date_range": [
            int(df.iloc[post_test]["stock_date_int"].min()),
            int(df.iloc[post_test]["stock_date_int"].max()),
        ],
        "recomputed_test_days": int(df.iloc[post_test]["stock_date_int"].nunique()),
        "recomputed_test_stocks": int(df.iloc[post_test]["stock_code"].nunique()),
        "retained_train_ratio": float(post_counts[0] / pre_counts[0]),
        "dropped_train_windows_by_minute_filter": int(pre_counts[0] - post_counts[0]),
        "dropped_valid_windows_by_minute_filter": int(pre_counts[1] - post_counts[1]),
        "dropped_test_windows_by_minute_filter": int(pre_counts[2] - post_counts[2]),
        "post_test_keys": df.iloc[post_test][["stock_code", "stock_date_int"]].rename(
            columns={"stock_date_int": "stock_date"}
        ),
    }


def run_p0_repro(
    *,
    frozen_dir: Path = MF_H5_FROZEN_DIR,
    panel_path: Path = MF_PANEL_96_PATH,
    features_path: Path = MF_FEATURES_96_PATH,
    out_dir: Path = V3_AUDIT_DIR,
    tolerance: float = P0_ANCHOR_TOLERANCE,
) -> dict[str, Any]:
    """Execute full independent P0 reproduction and write audited JSON + CSVs."""
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kronos_path = frozen_dir / "kronos_base_paper_h5_predictions.parquet"
    daily_path = frozen_dir / "ssm_full_predictions.parquet"
    mf_path = frozen_dir / "ssm_multifrequency_predictions.parquet"
    metrics_path = frozen_dir / "metrics.json"
    kronos_metrics_path = frozen_dir / "kronos_base_paper_h5_metrics.json"

    input_hashes: dict[str, str] = {}
    for p in (
        kronos_path,
        daily_path,
        mf_path,
        metrics_path,
        kronos_metrics_path,
        panel_path,
        features_path,
    ):
        input_hashes[str(p.resolve())] = sha256_file(p)

    metrics_meta = json.loads(metrics_path.read_text(encoding="utf-8"))
    k_df = _read_prediction_parquet(kronos_path)
    d_df = _read_prediction_parquet(daily_path)
    m_df = _read_prediction_parquet(mf_path)

    # 1. Key uniqueness and exact key alignment across all 3 models
    key_checks: dict[str, Any] = {}
    for name, df in (("Kronos", k_df), ("daily_ssm", d_df), ("mf_ssm", m_df)):
        dup_count = int(df.duplicated(list(KEY_COLS)).sum())
        key_checks[name] = {
            "rows": int(len(df)),
            "duplicate_keys": dup_count,
            "unique_days": int(df["stock_date"].nunique()),
            "unique_stocks": int(df["stock_code"].nunique()),
            "start_date": int(df["stock_date"].min()),
            "end_date": int(df["stock_date"].max()),
        }
        if dup_count > 0:
            raise AssertionError(f"Duplicate keys found in {name}: {dup_count}")

    # Align daily and mf onto Kronos canonical key order
    key_index = pd.MultiIndex.from_frame(k_df[list(KEY_COLS)])
    d_aligned = d_df.set_index(list(KEY_COLS)).reindex(key_index).reset_index()
    m_aligned = m_df.set_index(list(KEY_COLS)).reindex(key_index).reset_index()
    if d_aligned["h5_actual_close_log_relative"].isna().any() or m_aligned["h5_actual_close_log_relative"].isna().any():
        raise AssertionError("Key mismatch between Kronos, daily_ssm, and mf_ssm prediction files!")
    if not (len(k_df) == len(d_df) == len(m_df)):
        raise AssertionError(f"Row count mismatch: {len(k_df)}, {len(d_df)}, {len(m_df)}")

    # 2. Label identity across all 3 models and all 5 horizons x 4 OHLC channels
    label_mismatches: list[dict[str, Any]] = []
    for step in range(1, HORIZON + 1):
        for field in PRICE_FIELDS:
            col = f"h{step}_actual_{field}_log_relative"
            for name, other in (("daily_ssm", d_aligned), ("mf_ssm", m_aligned)):
                a = k_df[col].to_numpy(dtype=np.float64)
                b = other[col].to_numpy(dtype=np.float64)
                if not np.array_equal(a, b):
                    bad = np.flatnonzero(~np.isclose(a, b, rtol=0, atol=0))
                    first_idx = int(bad[0]) if len(bad) else -1
                    label_mismatches.append(
                        {
                            "model": name,
                            "column": col,
                            "mismatch_count": int(len(bad)),
                            "max_abs_diff": float(np.max(np.abs(a - b))),
                            "first_key": (
                                str(k_df.loc[first_idx, "stock_code"]),
                                int(k_df.loc[first_idx, "stock_date"]),
                            )
                            if first_idx >= 0
                            else None,
                        }
                    )
    if label_mismatches:
        raise AssertionError(f"Actual label mismatch across models: {label_mismatches[:5]}")

    # 3. Forensic check: did V2 Kronos copy quantile columns from ssm_full?
    kronos_copied_quantiles: dict[str, bool] = {}
    for step in range(1, HORIZON + 1):
        for qcol in (f"h{step}_close_q10_log_relative", f"h{step}_close_q90_log_relative"):
            if qcol in k_df.columns and qcol in d_aligned.columns:
                kronos_copied_quantiles[qcol] = bool(
                    np.array_equal(
                        k_df[qcol].to_numpy(dtype=np.float64),
                        d_aligned[qcol].to_numpy(dtype=np.float64),
                    )
                )

    # 4. Independently recompute 5-day log return and causal factors directly from mf_panel_96.parquet
    bars = pd.read_parquet(panel_path).sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    bars = bars.rename(columns={"code": "stock_code", "date": "stock_date"})
    bars["stock_code"] = normalize_stock_code(bars["stock_code"])
    bars["stock_date"] = normalize_stock_date(bars["stock_date"])
    if bars.duplicated(list(KEY_COLS)).any():
        raise AssertionError("Duplicate keys in mf_panel_96.parquet")

    cal_dates = np.sort(bars["stock_date"].unique())
    date_to_sess = {int(d): i for i, d in enumerate(cal_dates)}
    bars["session"] = bars["stock_date"].map(date_to_sess).astype(np.int32)

    grp = bars.groupby("stock_code", sort=False)
    log_close = np.log(bars["close"].to_numpy(dtype=np.float64))
    bars["log_close"] = log_close
    bars["r1"] = bars.groupby("stock_code", sort=False)["log_close"].diff(1)
    bars["r5"] = bars.groupby("stock_code", sort=False)["log_close"].diff(5)
    bars["r20"] = bars.groupby("stock_code", sort=False)["log_close"].diff(20)
    bars["vol20"] = bars.groupby("stock_code", sort=False)["r1"].transform(lambda s: s.rolling(20).std(ddof=1))

    # Recompute h1..h5 close and h1 open directly from raw panel + verify calendar step == +h
    bars["h1_open_recomp"] = np.log(grp["open"].shift(-1) / bars["close"])
    bars["h1_sess_gap"] = grp["session"].shift(-1) - bars["session"]
    for step in range(1, HORIZON + 1):
        bars[f"h{step}_close_recomp"] = np.log(grp["close"].shift(-step) / bars["close"])
        bars[f"h{step}_sess_gap"] = grp["session"].shift(-step) - bars["session"]

    joined = k_df[list(KEY_COLS)].merge(bars, on=list(KEY_COLS), how="left", validate="one_to_one")
    recomp_checks: dict[str, Any] = {}
    for step in range(1, HORIZON + 1):
        pred_truth = k_df[f"h{step}_actual_close_log_relative"].to_numpy(dtype=np.float64)
        recomp = joined[f"h{step}_close_recomp"].to_numpy(dtype=np.float64)
        sess_gap = joined[f"h{step}_sess_gap"].to_numpy()
        abs_diff = np.abs(recomp - pred_truth)
        max_diff = float(np.nanmax(abs_diff))
        bad_mask = (~np.isfinite(recomp)) | (abs_diff > 1e-6) | (sess_gap != step)
        first_bad = None
        if bad_mask.any():
            bi = int(np.flatnonzero(bad_mask)[0])
            first_bad = {
                "stock_code": str(k_df.loc[bi, "stock_code"]),
                "stock_date": int(k_df.loc[bi, "stock_date"]),
                "stored": float(pred_truth[bi]),
                "recomputed": float(recomp[bi]) if np.isfinite(recomp[bi]) else None,
                "sess_gap": int(sess_gap[bi]) if np.isfinite(sess_gap[bi]) else None,
            }
        recomp_checks[f"h{step}_close"] = {
            "max_abs_diff": max_diff,
            "all_consecutive_exchange_sessions": bool((sess_gap == step).all()),
            "mismatch_count": int(bad_mask.sum()),
            "first_mismatch": first_bad,
        }
        if bad_mask.any():
            raise AssertionError(f"Recomputed label mismatch at h{step}: {first_bad}")

    h1_open_diff = np.abs(
        joined["h1_open_recomp"].to_numpy(dtype=np.float64)
        - k_df["h1_actual_open_log_relative"].to_numpy(dtype=np.float64)
    )
    recomp_checks["h1_open"] = {
        "max_abs_diff": float(np.nanmax(h1_open_diff)),
        "all_consecutive_exchange_sessions": bool((joined["h1_sess_gap"].to_numpy() == 1).all()),
    }
    if float(np.nanmax(h1_open_diff)) > 1e-6:
        raise AssertionError(f"Recomputed h1_open mismatch: max_diff={np.nanmax(h1_open_diff)}")

    # 5. Independently verify pre-filter 52,103 -> post-filter 6,669 / 6,209 / 9,784 & test key set identity
    coverage_check = _verify_window_coverage_reconciliation(panel_path, features_path, metrics_meta)
    recomp_test_keys = coverage_check.pop("post_test_keys")
    k_keys_set = set(map(tuple, k_df[list(KEY_COLS)].to_numpy()))
    r_keys_set = set(map(tuple, recomp_test_keys[list(KEY_COLS)].to_numpy()))
    coverage_check["test_keys_exact_match_with_frozen_parquet"] = bool(k_keys_set == r_keys_set)
    coverage_check["test_keys_only_in_frozen"] = int(len(k_keys_set - r_keys_set))
    coverage_check["test_keys_only_in_recomputed"] = int(len(r_keys_set - k_keys_set))
    if not (
        coverage_check["before_coverage_exact_match"]
        and coverage_check["after_coverage_exact_match"]
        and coverage_check["test_keys_exact_match_with_frozen_parquet"]
    ):
        raise AssertionError(f"Window coverage reconciliation failed: {coverage_check}")

    # 6. Compute daily equal-weight Spearman RankIC for H5 (close and from_next_open) + H1..H4
    dates = k_df["stock_date"].to_numpy(dtype=np.int32)
    h5_close_actual = k_df["h5_actual_close_log_relative"].to_numpy(dtype=np.float64)
    h5_from_open_actual = h5_close_actual - k_df["h1_actual_open_log_relative"].to_numpy(dtype=np.float64)

    h5_scores = {
        "Kronos": k_df["h5_pred_close_log_relative"].to_numpy(dtype=np.float64),
        "daily_reg": d_aligned["h5_pred_close_log_relative"].to_numpy(dtype=np.float64),
        "mf_reg": m_aligned["h5_pred_close_log_relative"].to_numpy(dtype=np.float64),
        "daily_dir": d_aligned["h5_p_up"].to_numpy(dtype=np.float64),
        "mf_dir": m_aligned["h5_p_up"].to_numpy(dtype=np.float64),
        "reversal1": -joined["r1"].to_numpy(dtype=np.float64),
        "reversal5": -joined["r5"].to_numpy(dtype=np.float64),
        "reversal20": -joined["r20"].to_numpy(dtype=np.float64),
        "lowvol20": -joined["vol20"].to_numpy(dtype=np.float64),
    }

    ic_close = _daily_rank_ic_table(dates, h5_scores, h5_close_actual)
    ic_from_open = _daily_rank_ic_table(dates, h5_scores, h5_from_open_actual)

    # Save daily and monthly CSVs
    daily_csv = pd.concat({"close": ic_close, "from_next_open": ic_from_open}, axis=1)
    daily_csv_path = out_dir / "p0_daily_rank_ic.csv"
    daily_csv.to_csv(daily_csv_path)

    monthly_close = ic_close.groupby(ic_close.index // 100).mean()
    monthly_close.index.name = "month"
    monthly_from_open = ic_from_open.groupby(ic_from_open.index // 100).mean()
    monthly_from_open.index.name = "month"
    monthly_csv = pd.concat({"close": monthly_close, "from_next_open": monthly_from_open}, axis=1)
    monthly_csv_path = out_dir / "p0_monthly_rank_ic.csv"
    monthly_csv.to_csv(monthly_csv_path)

    # Partial rank correlations controlling for reversal20 and lowvol20
    partial_scores = {k: h5_scores[k] for k in ("Kronos", "daily_reg", "mf_reg", "daily_dir", "mf_dir")}
    controls = {"reversal20": h5_scores["reversal20"], "lowvol20": h5_scores["lowvol20"]}
    partial_close = _daily_partial_rank_corr(dates, partial_scores, controls, h5_close_actual)
    partial_open = _daily_partial_rank_corr(dates, partial_scores, controls, h5_from_open_actual)
    partial_close_path = out_dir / "p0_partial_close.csv"
    partial_open_path = out_dir / "p0_partial_from_next_open.csv"
    partial_close.to_csv(partial_close_path)
    partial_open.to_csv(partial_open_path)

    # H1..H5 summary across the 5 neural/Kronos heads
    by_horizon: dict[str, Any] = {}
    for step in range(1, HORIZON + 1):
        y_c = k_df[f"h{step}_actual_close_log_relative"].to_numpy(dtype=np.float64)
        y_o = y_c - k_df["h1_actual_open_log_relative"].to_numpy(dtype=np.float64)
        step_scores = {
            "Kronos": k_df[f"h{step}_pred_close_log_relative"].to_numpy(dtype=np.float64),
            "daily_reg": d_aligned[f"h{step}_pred_close_log_relative"].to_numpy(dtype=np.float64),
            "mf_reg": m_aligned[f"h{step}_pred_close_log_relative"].to_numpy(dtype=np.float64),
            "daily_dir": d_aligned[f"h{step}_p_up"].to_numpy(dtype=np.float64),
            "mf_dir": m_aligned[f"h{step}_p_up"].to_numpy(dtype=np.float64),
        }
        ic_c_h = _daily_rank_ic_table(dates, step_scores, y_c)
        ic_o_h = _daily_rank_ic_table(dates, step_scores, y_o)
        by_horizon[f"h{step}"] = {
            "close": {col: float(ic_c_h[col].mean()) for col in step_scores},
            "from_next_open": {col: float(ic_o_h[col].mean()) for col in step_scores},
        }

    # Anchor tolerance check against task specification table
    anchor_checks: dict[str, Any] = {}
    anchor_failures: list[dict[str, Any]] = []
    for model_key, targets in P0_ANCHOR_RANK_IC.items():
        actual_close = float(ic_close[model_key].mean())
        actual_open = float(ic_from_open[model_key].mean())
        diff_close = abs(actual_close - targets["close"])
        diff_open = abs(actual_open - targets["from_next_open"])
        ok_close = diff_close <= tolerance
        ok_open = diff_open <= tolerance
        anchor_checks[model_key] = {
            "close": {
                "recomputed": actual_close,
                "anchor": targets["close"],
                "abs_diff": diff_close,
                "pass": ok_close,
            },
            "from_next_open": {
                "recomputed": actual_open,
                "anchor": targets["from_next_open"],
                "abs_diff": diff_open,
                "pass": ok_open,
            },
        }
        if not ok_close:
            anchor_failures.append({"model": model_key, "target": "close", "diff": diff_close})
        if not ok_open:
            anchor_failures.append({"model": model_key, "target": "from_next_open", "diff": diff_open})

    meta_check = {
        "start_date": int(k_df["stock_date"].min()),
        "end_date": int(k_df["stock_date"].max()),
        "days": int(k_df["stock_date"].nunique()),
        "stocks": int(k_df["stock_code"].nunique()),
        "rows": int(len(k_df)),
        "pre_filter_train": int(coverage_check["recomputed_before_coverage_filter"][0]),
        "post_filter_train": int(coverage_check["recomputed_after_coverage_filter"][0]),
        "post_filter_valid": int(coverage_check["recomputed_after_coverage_filter"][1]),
    }
    meta_exact_match = meta_check == P0_ANCHOR_META

    # Paired bootstrap contrasts on H5 close
    contrasts = [
        ("mf_reg", "Kronos"),
        ("mf_reg", "daily_reg"),
        ("mf_reg", "reversal20"),
        ("mf_reg", "lowvol20"),
        ("daily_reg", "Kronos"),
        ("mf_dir", "daily_dir"),
        ("mf_dir", "Kronos"),
        ("mf_dir", "reversal20"),
    ]
    paired_contrasts: dict[str, Any] = {}
    for a_name, b_name in contrasts:
        diff_c = (ic_close[a_name] - ic_close[b_name]).to_numpy(dtype=np.float64)
        diff_o = (ic_from_open[a_name] - ic_from_open[b_name]).to_numpy(dtype=np.float64)
        blocks = (BOOTSTRAP_PRIMARY_BLOCK, *BOOTSTRAP_SENSITIVITY_BLOCKS)
        paired_contrasts[f"{a_name}_minus_{b_name}"] = {
            "close": {
                "mean_diff": float(diff_c.mean()),
                "ci95_by_block": {str(b): _block_bootstrap_ci(diff_c, block=b) for b in blocks},
            },
            "from_next_open": {
                "mean_diff": float(diff_o.mean()),
                "ci95_by_block": {str(b): _block_bootstrap_ci(diff_o, block=b) for b in blocks},
            },
        }

    p0_passed = bool(
        meta_exact_match
        and len(anchor_failures) == 0
        and len(label_mismatches) == 0
        and coverage_check["before_coverage_exact_match"]
        and coverage_check["after_coverage_exact_match"]
        and coverage_check["test_keys_exact_match_with_frozen_parquet"]
    )

    payload: dict[str, Any] = {
        "status": "PASS" if p0_passed else "FAIL",
        "tolerance": tolerance,
        "meta_exact_match": meta_exact_match,
        "meta": meta_check,
        "expected_meta": P0_ANCHOR_META,
        "key_checks": key_checks,
        "label_identity_all_20_channels_pass": len(label_mismatches) == 0,
        "kronos_v2_copied_quantiles_from_ssm_full": kronos_copied_quantiles,
        "recomputed_from_mf_panel_96": recomp_checks,
        "coverage_reconciliation": coverage_check,
        "h5_daily_rank_ic": {
            "close": {col: float(ic_close[col].mean()) for col in h5_scores},
            "from_next_open": {col: float(ic_from_open[col].mean()) for col in h5_scores},
        },
        "anchor_checks": anchor_checks,
        "anchor_failures": anchor_failures,
        "by_horizon_rank_ic": by_horizon,
        "paired_bootstrap_contrasts": paired_contrasts,
        "partial_rank_corr_given_rev20_lowvol20": {
            "close": {
                c: {
                    "mean": float(partial_close[c].mean()),
                    "ci95_block10": _block_bootstrap_ci(partial_close[c].to_numpy(), block=BOOTSTRAP_PRIMARY_BLOCK),
                }
                for c in partial_close.columns
            },
            "from_next_open": {
                c: {
                    "mean": float(partial_open[c].mean()),
                    "ci95_block10": _block_bootstrap_ci(partial_open[c].to_numpy(), block=BOOTSTRAP_PRIMARY_BLOCK),
                }
                for c in partial_open.columns
            },
        },
        "daily_stock_count_stats": {
            "min": int(k_df.groupby("stock_date").size().min()),
            "median": float(k_df.groupby("stock_date").size().median()),
            "max": int(k_df.groupby("stock_date").size().max()),
            "days_below_30": int((k_df.groupby("stock_date").size() < 30).sum()),
        },
        "outputs": {
            "daily_rank_ic_csv": str(daily_csv_path),
            "daily_rank_ic_csv_sha256": sha256_file(daily_csv_path),
            "monthly_rank_ic_csv": str(monthly_csv_path),
            "monthly_rank_ic_csv_sha256": sha256_file(monthly_csv_path),
            "partial_close_csv": str(partial_close_path),
            "partial_close_csv_sha256": sha256_file(partial_close_path),
            "partial_from_next_open_csv": str(partial_open_path),
            "partial_from_next_open_csv_sha256": sha256_file(partial_open_path),
        },
        "input_sha256": input_hashes,
        "worktree_git": git_snapshot(WORKTREE_ROOT),
        "main_repo_git_head": git_snapshot(MAIN_REPO_ROOT)["head"],
        "env": env_snapshot(),
    }

    report_path = out_dir / "p0_repro.json"
    write_json(report_path, payload)
    if not p0_passed:
        raise RuntimeError(f"P0 frozen reproduction FAILED: meta={meta_exact_match}, failures={anchor_failures}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run independent P0 frozen reproduction for XTAI-FM V3.0.")
    parser.add_argument("--out-dir", type=Path, default=V3_AUDIT_DIR)
    parser.add_argument("--tolerance", type=float, default=P0_ANCHOR_TOLERANCE)
    args = parser.parse_args(argv)
    result = run_p0_repro(out_dir=args.out_dir, tolerance=args.tolerance)
    summary = {
        "status": result["status"],
        "meta": result["meta"],
        "before_coverage_filter": result["coverage_reconciliation"]["recomputed_before_coverage_filter"],
        "after_coverage_filter": result["coverage_reconciliation"]["recomputed_after_coverage_filter"],
        "h5_close_rank_ic": {k: round(v, 6) for k, v in result["h5_daily_rank_ic"]["close"].items()},
        "h5_from_next_open_rank_ic": {k: round(v, 6) for k, v in result["h5_daily_rank_ic"]["from_next_open"].items()},
        "max_anchor_diff": max(
            max(v["close"]["abs_diff"], v["from_next_open"]["abs_diff"])
            for v in result["anchor_checks"].values()
        ),
        "kronos_v2_copied_quantiles_all_true": all(result["kronos_v2_copied_quantiles_from_ssm_full"].values()),
        "p0_repro_json": str(args.out_dir / "p0_repro.json"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
