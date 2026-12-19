"""Freeze XTAI-FM V3.0/V3.1 evaluation protocol and audit 3-fold chronological splits across universes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import (
    BASE_COMMIT_EXPECTED,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_PRIMARY_BLOCK,
    BOOTSTRAP_SEED,
    BOOTSTRAP_SENSITIVITY_BLOCKS,
    DAILY_FULL_PATH,
    EXPECTED_BRANCH,
    HORIZON,
    LOOKBACK_DEFAULT,
    MAIN_REPO_ROOT,
    MF_FEATURES_96_PATH,
    MF_PANEL_96_PATH,
    MIN_STOCKS_PER_DAY,
    PANEL_512_PATH,
    PRICE_FIELDS,
    PROTOCOL_PATH,
    SPLIT_AUDIT_PATH,
    TRAIN_SEEDS,
    V3_AUDIT_DIR,
    WORKTREE_ROOT,
    assert_not_in_main_repo,
    env_snapshot,
    git_snapshot,
    normalize_stock_code,
    normalize_stock_date,
    sha256_file,
    sha256_json,
    verify_tmp_gitignored,
    write_json,
)

# Frozen 3 expanding chronological folds across 2024, 2025, 2026.
# Note: fold_2026 test_end is strictly frozen at 2026-09-24 (last H5 origin 2026-09-17),
# matching the already-inspected V2 2026 jan_sep cohort and leaving post-2026-09-24 untouched.
FROZEN_FOLDS: tuple[dict[str, Any], ...] = (
    {
        "fold_id": "fold_2024",
        "test_year": 2024,
        "train_end": 20230630,
        "valid_end": 20231231,
        "test_end": 20241231,
        "train_end_str": "2023-06-30",
        "valid_end_str": "2023-12-31",
        "test_end_str": "2024-12-31",
        "validation_min_months": 6,
        "kronos_pretraining_overlap_flag": "HIGH_LIKELIHOOD_PRETRAINING_OVERLAP",
        "exploratory_only": True,
    },
    {
        "fold_id": "fold_2025",
        "test_year": 2025,
        "train_end": 20240630,
        "valid_end": 20241231,
        "test_end": 20251231,
        "train_end_str": "2024-06-30",
        "valid_end_str": "2024-12-31",
        "test_end_str": "2025-12-31",
        "validation_min_months": 6,
        "kronos_pretraining_overlap_flag": "UNVERIFIED_POSSIBLE_OVERLAP",
        "exploratory_only": True,
    },
    {
        "fold_id": "fold_2026",
        "test_year": 2026,
        "train_end": 20250630,
        "valid_end": 20251231,
        "test_end": 20260924,
        "train_end_str": "2025-06-30",
        "valid_end_str": "2025-12-31",
        "test_end_str": "2026-09-24",
        "validation_min_months": 6,
        "kronos_pretraining_overlap_flag": "POST_PAPER_LIKELY_BUT_UNVERIFIED_OFFLINE_AND_EXPLORATORY_INSPECTED",
        "exploratory_only": True,
    },
)


def _load_valid_daily_table(path: Path, *, is_full_archive: bool) -> tuple[pd.DataFrame, np.ndarray]:
    """Load strictly causal daily bars (no future-tradable filter) and unified exchange calendar."""
    if is_full_archive:
        cols = ["code", "date", *PRICE_FIELDS, "volume", "amount", "factor"]
        raw = pq.read_table(path, columns=cols, filters=[("date", "<=", "20260924")]).to_pandas()
        raw = raw.rename(columns={"code": "stock_code", "date": "stock_date"})
        raw["stock_code"] = normalize_stock_code(raw["stock_code"])
        raw["stock_date"] = normalize_stock_date(raw["stock_date"])
        calendar = np.sort(raw["stock_date"].unique())
        price = raw[list(PRICE_FIELDS)].to_numpy(dtype=np.float64)
        valid = (
            raw["stock_code"].str.startswith(("00", "30", "60", "68")).to_numpy()
            & np.isfinite(price).all(axis=1)
            & (price > 0).all(axis=1)
            & (price[:, 1] >= price[:, [0, 2, 3]].max(axis=1))
            & (price[:, 2] <= price[:, [0, 1, 3]].min(axis=1))
            & np.isfinite(raw["volume"].to_numpy(dtype=np.float64))
            & (raw["volume"].to_numpy(dtype=np.float64) > 0)
            & np.isfinite(raw["amount"].to_numpy(dtype=np.float64))
            & (raw["amount"].to_numpy(dtype=np.float64) > 0)
            & np.isfinite(raw["factor"].to_numpy(dtype=np.float64))
            & (raw["factor"].to_numpy(dtype=np.float64) > 0)
        )
    else:
        cols = ["code", "date", *PRICE_FIELDS, "physical_volume", "amount", "price_comparable", "trading_valid"]
        raw = pd.read_parquet(path, columns=cols).rename(
            columns={"code": "stock_code", "date": "stock_date", "physical_volume": "volume"}
        )
        raw["stock_code"] = normalize_stock_code(raw["stock_code"])
        raw["stock_date"] = normalize_stock_date(raw["stock_date"])
        raw = raw.loc[raw["stock_date"] <= 20260924].copy()
        calendar = np.sort(raw["stock_date"].unique())
        price = raw[list(PRICE_FIELDS)].to_numpy(dtype=np.float64)
        valid = (
            np.isfinite(price).all(axis=1)
            & (price > 0).all(axis=1)
            & (price[:, 1] >= price[:, [0, 2, 3]].max(axis=1))
            & (price[:, 2] <= price[:, [0, 1, 3]].min(axis=1))
            & np.isfinite(raw["volume"].to_numpy(dtype=np.float64))
            & (raw["volume"].to_numpy(dtype=np.float64) > 0)
            & np.isfinite(raw["amount"].to_numpy(dtype=np.float64))
            & (raw["amount"].to_numpy(dtype=np.float64) >= 0)
            & raw["price_comparable"].eq(True).to_numpy()
            & raw["trading_valid"].eq(True).to_numpy()
        )

    df = raw.loc[valid, ["stock_code", "stock_date", "volume"]].sort_values(
        ["stock_code", "stock_date"], kind="stable"
    ).reset_index(drop=True)
    if df.duplicated(["stock_code", "stock_date"]).any():
        raise ValueError(f"Duplicate keys found in {path}")
    return df, calendar


def _audit_universe_splits(
    universe_name: str,
    path: Path,
    *,
    is_full_archive: bool,
    folds: tuple[dict[str, Any], ...] = FROZEN_FOLDS,
    lookback: int = LOOKBACK_DEFAULT,
    horizon: int = HORIZON,
    minute_features_path: Path | None = None,
) -> dict[str, Any]:
    """Compute exact as-of-t eligible vs label-evaluable counts and verify strict boundary isolation."""
    df, calendar = _load_valid_daily_table(path, is_full_archive=is_full_archive)
    codes = df["stock_code"].to_numpy()
    dates = df["stock_date"].to_numpy(dtype=np.int32)
    sess = np.searchsorted(calendar, dates).astype(np.int32)
    n = len(df)

    # Contiguous gap-free segment age (breaks on any trading halt or stock change)
    same_seg = np.empty(n, dtype=bool)
    same_seg[0] = False
    same_seg[1:] = (codes[1:] == codes[:-1]) & ((sess[1:] - sess[:-1]) == 1)
    idx_arr = np.arange(n, dtype=np.int32)
    seg_start = np.maximum.accumulate(np.where(same_seg, 0, idx_arr))
    seg_age = idx_arr - seg_start

    # Strictly causal as-of-t eligibility: lookback-1 consecutive prior valid bars (NO future info!)
    # Note: volume median baseline for target_delta_log_volume uses 20 prior bars; lookback=32 >= 20.
    as_of_eligible = seg_age >= (lookback - 1)

    # Label-evaluable: t+horizon exists on same stock AND seg_age[i+horizon] >= seg_age[i] + horizon
    # (which is equivalent to all intermediate sessions t+1..t+horizon existing and being valid without halts!)
    label_evaluable = np.zeros(n, dtype=bool)
    label_end_date = np.full(n, 99999999, dtype=np.int32)
    if n > horizon:
        same_future_seg = (
            (codes[:-horizon] == codes[horizon:])
            & ((sess[horizon:] - sess[:-horizon]) == horizon)
            & ((seg_age[horizon:] - seg_age[:-horizon]) == horizon)
        )
        label_evaluable[:-horizon] = same_future_seg
        # Calendar realization date of t+horizon (defined for any origin with session+horizon < len(calendar))
        valid_cal = (sess + horizon) < len(calendar)
        label_end_date[valid_cal] = calendar[sess[valid_cal] + horizon]

    # Optional minute-presence check (only for 96-stock panel where sidecar exists)
    has_minute_day = np.zeros(n, dtype=bool)
    has_minute_24_in_32 = np.zeros(n, dtype=bool)
    if minute_features_path is not None and minute_features_path.exists():
        mf = pd.read_parquet(minute_features_path)
        mf["stock_code"] = normalize_stock_code(mf["stock_code"])
        mf["stock_date"] = normalize_stock_date(mf["stock_date"])
        intra_cols = [c for c in mf.columns if c.startswith(("mf_15m_", "mf_30m_", "mf_60m_", "mf_120m_"))]
        mf_ok = pd.DataFrame(
            {
                "stock_code": mf["stock_code"],
                "stock_date": mf["stock_date"],
                "intra_ok": np.isfinite(mf[intra_cols].to_numpy(dtype=np.float32)).all(axis=1),
            }
        )
        joined_mf = df[["stock_code", "stock_date"]].merge(
            mf_ok, on=["stock_code", "stock_date"], how="left", validate="one_to_one"
        )
        has_minute_day = joined_mf["intra_ok"].fillna(False).to_numpy(dtype=bool)
        csum = np.r_[0, has_minute_day.cumsum()]
        ends = np.arange(1, n + 1)
        has_minute_24_in_32 = has_minute_day & ((csum[ends] - csum[np.maximum(0, ends - lookback)]) >= 24)

    def _split_stats(as_of_mask: np.ndarray, eval_mask: np.ndarray) -> dict[str, Any]:
        eval_idx = np.flatnonzero(eval_mask)
        asof_idx = np.flatnonzero(as_of_mask)
        if len(eval_idx) == 0:
            return {
                "as_of_t_eligible_rows": int(len(asof_idx)),
                "label_evaluable_rows": 0,
                "missing_future_label_rows": int(len(asof_idx)),
                "missing_future_label_rate": 1.0 if len(asof_idx) else 0.0,
                "stocks": 0,
                "days": 0,
                "first_origin": None,
                "last_origin": None,
                "min_label_end_date": None,
                "max_label_end_date": None,
                "min_stocks_per_day": 0,
                "median_stocks_per_day": 0.0,
                "days_below_min_stocks_30": 0,
            }
        e_dates = dates[eval_idx]
        e_codes = codes[eval_idx]
        e_ends = label_end_date[eval_idx]
        uniq_d, counts_d = np.unique(e_dates, return_counts=True)
        out = {
            "as_of_t_eligible_rows": int(len(asof_idx)),
            "label_evaluable_rows": int(len(eval_idx)),
            "missing_future_label_rows": int(len(asof_idx) - len(eval_idx)),
            "missing_future_label_rate": float((len(asof_idx) - len(eval_idx)) / max(1, len(asof_idx))),
            "stocks": int(len(np.unique(e_codes))),
            "days": int(len(uniq_d)),
            "first_origin": int(e_dates.min()),
            "last_origin": int(e_dates.max()),
            "min_label_end_date": int(e_ends.min()),
            "max_label_end_date": int(e_ends.max()),
            "min_stocks_per_day": int(counts_d.min()),
            "median_stocks_per_day": float(np.median(counts_d)),
            "max_stocks_per_day": int(counts_d.max()),
            "days_below_min_stocks_30": int((counts_d < MIN_STOCKS_PER_DAY).sum()),
        }
        if minute_features_path is not None:
            out["label_evaluable_with_origin_minute_rows"] = int(has_minute_day[eval_idx].sum())
            out["label_evaluable_with_v2_24of32_minute_rows"] = int(has_minute_24_in_32[eval_idx].sum())
        return out

    fold_reports: dict[str, Any] = {}
    for f in folds:
        fid = f["fold_id"]
        tr_end = int(f["train_end"])
        va_end = int(f["valid_end"])
        te_end = int(f["test_end"])

        # Strict calendar-realization isolation boundaries:
        #   train: label_end_date <= train_end
        #   valid: origin > train_end AND label_end_date <= valid_end
        #   test : origin > valid_end AND label_end_date <= test_end
        # Note: as_of_t_eligible uses the same origin/calendar window (without requiring future stock survival!)
        # For train/valid/test as-of-t universe, origins are those whose calendar t+H falls in the split window.
        train_asof = as_of_eligible & (label_end_date <= tr_end)
        valid_asof = as_of_eligible & (dates > tr_end) & (label_end_date <= va_end)
        test_asof = as_of_eligible & (dates > va_end) & (label_end_date <= te_end)

        train_eval = train_asof & label_evaluable
        valid_eval = valid_asof & label_evaluable
        test_eval = test_asof & label_evaluable

        # Also count origins dropped specifically in the embargo gap (origin <= cutoff < label_end_date)
        embargo_train_valid = int((as_of_eligible & label_evaluable & (dates <= tr_end) & (label_end_date > tr_end)).sum())
        embargo_valid_test = int((as_of_eligible & label_evaluable & (dates <= va_end) & (label_end_date > va_end)).sum())

        tr_stats = _split_stats(train_asof, train_eval)
        va_stats = _split_stats(valid_asof, valid_eval)
        te_stats = _split_stats(test_asof, test_eval)

        # Boundary isolation assertions
        isolation_checks = {
            "train_valid_row_overlap": int((train_eval & valid_eval).sum()),
            "valid_test_row_overlap": int((valid_eval & test_eval).sum()),
            "train_test_row_overlap": int((train_eval & test_eval).sum()),
            "train_end_strictly_before_valid_origin": bool(
                tr_stats["max_label_end_date"] is not None
                and va_stats["first_origin"] is not None
                and tr_stats["max_label_end_date"] < va_stats["first_origin"]
            ),
            "valid_end_strictly_before_test_origin": bool(
                va_stats["max_label_end_date"] is not None
                and te_stats["first_origin"] is not None
                and va_stats["max_label_end_date"] < te_stats["first_origin"]
            ),
            "train_end_le_train_cutoff": bool(
                tr_stats["max_label_end_date"] is None or tr_stats["max_label_end_date"] <= tr_end
            ),
            "valid_end_le_valid_cutoff": bool(
                va_stats["max_label_end_date"] is None or va_stats["max_label_end_date"] <= va_end
            ),
            "test_end_le_test_cutoff": bool(
                te_stats["max_label_end_date"] is None or te_stats["max_label_end_date"] <= te_end
            ),
            "embargo_rows_excluded_train_to_valid": embargo_train_valid,
            "embargo_rows_excluded_valid_to_test": embargo_valid_test,
        }

        fold_reports[fid] = {
            "cutoffs": {
                "train_end": tr_end,
                "valid_end": va_end,
                "test_end": te_end,
            },
            "train": tr_stats,
            "valid": va_stats,
            "test": te_stats,
            "boundary_isolation_checks": isolation_checks,
        }

    return {
        "universe_name": universe_name,
        "source_path": str(path),
        "valid_daily_rows_through_20260924": int(n),
        "unique_stocks": int(len(np.unique(codes))),
        "calendar_sessions_through_20260924": int(len(calendar)),
        "date_first": int(calendar[0]),
        "date_last": int(calendar[-1]),
        "lookback": lookback,
        "horizon": horizon,
        "folds": fold_reports,
    }


def build_and_freeze_protocol(out_dir: Path = V3_AUDIT_DIR) -> tuple[dict[str, Any], dict[str, Any]]:
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    main_git = git_snapshot(MAIN_REPO_ROOT)
    wt_git = git_snapshot(WORKTREE_ROOT)
    gitignore_check = verify_tmp_gitignored(WORKTREE_ROOT)
    env_info = env_snapshot()

    # Audit exact split counts across all three universes
    audit_96 = _audit_universe_splits(
        "panel_96_v2",
        MF_PANEL_96_PATH,
        is_full_archive=False,
        minute_features_path=MF_FEATURES_96_PATH,
    )
    audit_512 = _audit_universe_splits(
        "panel_512_fixed",
        PANEL_512_PATH,
        is_full_archive=False,
    )
    audit_full = _audit_universe_splits(
        "expanded_daily_asof",
        DAILY_FULL_PATH,
        is_full_archive=True,
    )

    # Verify zero overlap & strict boundary isolation across every valid fold
    for uname, uaudit in (("panel_512_fixed", audit_512), ("expanded_daily_asof", audit_full)):
        for fid, frep in uaudit["folds"].items():
            chk = frep["boundary_isolation_checks"]
            if not (
                chk["train_valid_row_overlap"] == 0
                and chk["valid_test_row_overlap"] == 0
                and chk["train_test_row_overlap"] == 0
                and chk["train_end_strictly_before_valid_origin"]
                and chk["valid_end_strictly_before_test_origin"]
                and chk["train_end_le_train_cutoff"]
                and chk["valid_end_le_valid_cutoff"]
                and chk["test_end_le_test_cutoff"]
            ):
                raise AssertionError(f"Boundary isolation check failed for {uname}/{fid}: {chk}")

    # Verify panel_96 fold_2026 matches exact P0 pre/post counts (52103/11000/15668 -> 6669/6209/9784)
    p96_2026 = audit_96["folds"]["fold_2026"]
    assert p96_2026["train"]["label_evaluable_rows"] == 52103
    assert p96_2026["valid"]["label_evaluable_rows"] == 11000
    assert p96_2026["test"]["label_evaluable_rows"] == 15668
    assert p96_2026["train"]["label_evaluable_with_v2_24of32_minute_rows"] == 6669
    assert p96_2026["valid"]["label_evaluable_with_v2_24of32_minute_rows"] == 6209
    assert p96_2026["test"]["label_evaluable_with_v2_24of32_minute_rows"] == 9784

    protocol_core: dict[str, Any] = {
        "protocol_version": "xtai_fm_v3_0_v3_1_frozen_v1",
        "study_nature": "EXPLORATORY_HISTORICAL_RESEARCH_ONLY",
        "prospective_holdout_policy": (
            "All dates <= 2026-09-24 (including 2026 jan_sep) have been inspected and are exploratory only. "
            "Dates > 2026-09-24 (including 2026-09-25..2026-10-16, through_20261119, and through_20261217) are "
            "strictly excluded from this round and NOT activated as an unapproved holdout."
        ),
        "forecast_origin_time": {
            "clock": "Post-close of trading session t, after daily OHLCVA/1min consolidation (<= 15:30 Asia/Shanghai), strictly before open of session t+1.",
            "forbidden_inputs": ["any session > t price/volume/amount/minute/auction/limit/sector data"],
            "calendar_definition": "Unified SSE/SZSE exchange session calendar; t+h is the h-th subsequent exchange session, NOT stock's h-th bar.",
        },
        "target_definitions": {
            "horizon": HORIZON,
            "primary_target": "h5_actual_close_log_relative = log(C[t+5] / C[t])",
            "secondary_open_target": "from_next_open = log(C[t+5] / O[t+1]) = h5_actual_close_log_relative - h1_actual_open_log_relative",
            "intermediate_targets": "h1..h4 cumulative close log-returns log(C[t+h] / C[t])",
            "ohlc_targets": "h{1..5}_actual_{open,high,low,close}_log_relative",
            "consecutive_session_requirement": "Target at horizon h is valid iff sessions t, t+1, ..., t+h are consecutive valid exchange sessions for that stock (no halts).",
        },
        "metrics": {
            "primary_metric": {
                "name": "daily_equal_weight_spearman_rank_ic_h5_close",
                "score_column": "score_primary",
                "score_rule": "T->T+5 close return head (or base_oof + neural_residual for R2/R3); NEVER post-hoc swapped to direction head.",
                "ties": "average_rank",
                "flat_returns": "included in ranking; reported separately for classification",
                "min_stocks_per_day": MIN_STOCKS_PER_DAY,
                "constant_score_day_rule": "Explicitly counted and excluded from daily RankIC mean; NEVER yields fake IC or zero-filled NaN.",
            },
            "secondary_metrics": [
                "from_next_open_rank_ic_same_fixed_score",
                "h1_to_h4_cumulative_close_rank_ic",
                "h5_direction_prob_rank_ic",
                "nonflat_balanced_accuracy_and_flat_count",
                "close_mae_pp_and_rmse_pp",
                "ohlc_path_mae_pp_and_per_window_ohlc_path_rank_ic",
                "close_interval_80_coverage_and_width_pp_genuine_quantiles_only",
                "monthly_yearly_per_fold_per_seed_breakdowns",
                "daily_partial_rank_corr_controlling_reversal20_and_lowvol20",
            ],
            "coverage_accounting": [
                "as_of_t_eligible_rows (strictly <= t admission, no future tradability filter)",
                "label_evaluable_rows (subset with valid consecutive t+1..t+5 labels)",
                "common_key_intersection_rows (exact matched keys across compared models)",
                "missing_prediction_rows, missing_label_rows, constant_score_days, days_below_min_stocks_30",
            ],
        },
        "tracks": {
            "A_ohlcva": {
                "description": "Same-source daily OHLCV + amount only (strictly causal derived features, max lookback <= 60 bars for daily indicators / 32-bar window; Kronos validation may test 32 vs 120 raw OHLCVA bars on matched valid keys).",
                "models": [
                    "prev_close_flat (error baseline only, no valid RankIC)",
                    "reversal1",
                    "reversal5",
                    "reversal20",
                    "lowvol20",
                    "ridge_daily",
                    "lightgbm_daily",
                    "v3_ssm_b0_filtered (panel_96 control)",
                    "v3_ssm_b1_daily (V3.0 coverage-restored)",
                    "v3_r0_daily_datebatch",
                    "v3_r0_daily_random_sampler_control",
                    "v3_r1_rank",
                    "v3_r2_resid",
                    "v3_r3_rank_resid",
                    "kronos_base_zeroshot_32d_5s",
                    "kronos_base_zeroshot_val_selected",
                    "kronos_base_supervised_adapted (if feasible; else audited gap report)",
                ],
            },
            "B_extra": {
                "description": "Daily OHLCVA + aligned intraday minute/weekly features (panel_96 only where verified minute sidecar exists; NEVER copied to other stocks).",
                "models": [
                    "v2_ssm_multifrequency_frozen",
                    "v3_ssm_b2_minute_missing_tolerant",
                    "v3_ssm_b3_minute_mask_only",
                ],
            },
        },
        "universes": {
            "panel_96_v2": {
                "path": str(MF_PANEL_96_PATH),
                "sha256": sha256_file(MF_PANEL_96_PATH),
                "minute_features_path": str(MF_FEATURES_96_PATH),
                "minute_features_sha256": sha256_file(MF_FEATURES_96_PATH),
                "as_of_definition": "96 stocks sampled as of 2023-12-29 (seed 83)",
                "applicable_folds": ["fold_2026"],
                "role": "Controlled V3.0 P1 coverage-restoration & minute ablation (B0/B1/B2/B3) and P0 anchor reconciliation.",
                "fold_2024_2025_exclusion_reason": "Starts 2023-01-03 and membership selected as of 2023-12-29; cannot serve as an as-of universe for 2024 or long-history 2025 folds.",
            },
            "panel_512_fixed": {
                "path": str(PANEL_512_PATH),
                "sha256": sha256_file(PANEL_512_PATH),
                "as_of_definition": "512 stocks sampled as of 2019-12-31 (seed 83), retaining post-2019 delistings/attrition",
                "applicable_folds": ["fold_2024", "fold_2025", "fold_2026"],
                "role": "Primary reproducible 3-fold expanding-window benchmark for V3.0 P1/P2 baselines, Kronos comparison, and V3.1 R0-R3 2x2 ablation.",
            },
            "expanded_daily_asof": {
                "path": str(DAILY_FULL_PATH),
                "sha256": sha256_file(DAILY_FULL_PATH),
                "as_of_definition": "All valid A-share stocks (prefixes 00/30/60/68) strictly observable on or before session t (no future survival filter; truncated at 2026-09-24).",
                "applicable_folds": ["fold_2024", "fold_2025", "fold_2026"],
                "role": "Large-scale daily coverage validation across 2024/2025/2026 folds (Track A daily only; never mixes 96-stock minute sidecar).",
            },
        },
        "folds": list(FROZEN_FOLDS),
        "seeds_and_ensemble": {
            "train_seeds": list(TRAIN_SEEDS),
            "primary_score_aggregation": "Equal-weight arithmetic mean of per-seed score_primary across seeds [7, 19, 37], with all individual seeds reported separately.",
            "post_hoc_best_seed_forbidden_as_primary": True,
        },
        "training_budgets_and_selection": {
            "lookback_default": LOOKBACK_DEFAULT,
            "ssm_width": 32,
            "b0_vs_b1_budget_accounting": "Report BOTH equal-epochs (4 epochs, matching V2) AND equal-update-steps so extra optimizer steps are separated from sample-coverage gains.",
            "r0_to_r3_controlled_invariants": [
                "Locked V3.0 daily SSM backbone (width=32, causal conv dilations 1/2/4, GatedStateSpaceScan)",
                "Unified DateBatchSampler (strictly per trading date) across R0/R1/R2/R3, plus R0_random_sampler control",
                "Unified OOF warmup exclusion across R0/R1/R2/R3",
                "Identical seeds [7, 19, 37], epochs, optimizer (AdamW), and validation-only checkpoint selection",
            ],
            "oof_residual_rule": {
                "base_features": "Strictly <= t causal factors (reversal 1/5/20, momentum, volatility, volume/amount activity)",
                "oof_boundary": "For every OOF training block starting at date d_start, base Ridge fits ONLY on earlier rows with label_end_date < d_start.",
                "valid_base_fit_boundary": "label_end_date <= train_end",
                "test_base_fit_boundary": "label_end_date <= valid_end (or train_end, explicitly audited in split_audit.json; strictly pre-test)",
                "target_and_unscaling": "y_resid = y_true - y_base_oof; inference full_pred = y_base + pred_resid; direction target ALWAYS full y_true > 0; quantiles restored to full return space.",
            },
            "validation_only_selection": {
                "ridge": "Select alpha strictly on validation H5 close RankIC (fallback: validation MSE).",
                "lightgbm": "Early stopping & model variant selection strictly on validation fold.",
                "neural_ssm": "Best-epoch checkpoint selected strictly on validation fold.",
                "kronos_base": "Compare (lookback in {32, 120}) x (samples in {5, 30}) on identical common validation keys; lock winner before evaluating test.",
            },
        },
        "statistical_inference": {
            "paired_bootstrap": {
                "unit": "Complete daily cross-section differences on common keys",
                "method": "Contiguous moving date-block percentile bootstrap",
                "primary_block_days": BOOTSTRAP_PRIMARY_BLOCK,
                "sensitivity_block_days": list(BOOTSTRAP_SENSITIVITY_BLOCKS),
                "draws": BOOTSTRAP_DRAWS,
                "seed": BOOTSTRAP_SEED,
                "per_fold_strict": "Computed strictly within each fold; NEVER concatenate non-contiguous years into a single block stream.",
            },
            "primary_confirmatory_contrasts": {
                "v3_0_p1": ["B1 - B0", "B2 - B1", "B2 - B3"],
                "v3_1_primary": "R3 - R0",
                "v3_1_secondary_family_holm_bonferroni": [
                    "R1 - R0",
                    "R2 - R0",
                    "R3 - base_oof_ridge",
                    "R3 - reversal20",
                    "R3 - best_val_tabular",
                    "R3 - best_val_kronos_base",
                ],
                "multiple_testing_correction": "Holm-Bonferroni (family-wise alpha = 0.05) for pre-registered secondary contrast family.",
            },
        },
        "stopping_conditions": [
            "Halt before training if P0 frozen reproduction deviates by > 0.0001 on any anchor cell.",
            "Halt before final sign-off if any anti-leakage test (including Reverse-RED negative controls) fails.",
            "Stop after V3.0 + V3.1 + V3.2 availability report in isolated worktree; await independent review.",
            "Never activate post-2026-09-24 holdout, never push/merge/deploy, never write to local_data.",
        ],
        "workspace_integrity_baseline": {
            "expected_base_commit": BASE_COMMIT_EXPECTED,
            "expected_branch": EXPECTED_BRANCH,
            "worktree_git_initial": wt_git,
            "main_repo_git_initial": main_git,
            "tmp_gitignore_check": gitignore_check,
            "env": env_info,
        },
    }

    protocol_hash = sha256_json(protocol_core)
    protocol_payload = {
        "protocol_sha256": protocol_hash,
        **protocol_core,
    }

    split_audit_payload = {
        "protocol_sha256": protocol_hash,
        "universes": {
            "panel_96_v2": audit_96,
            "panel_512_fixed": audit_512,
            "expanded_daily_asof": audit_full,
        },
        "p0_96_reconciliation_verified": True,
        "all_boundary_isolation_checks_passed": True,
        "main_repo_git_snapshot_initial": main_git,
        "worktree_git_snapshot_initial": wt_git,
    }

    proto_file_sha = write_json(out_dir / PROTOCOL_PATH.name, protocol_payload)
    split_file_sha = write_json(out_dir / SPLIT_AUDIT_PATH.name, split_audit_payload)
    protocol_payload["_file_sha256"] = proto_file_sha
    split_audit_payload["_file_sha256"] = split_file_sha
    return protocol_payload, split_audit_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate frozen XTAI-FM V3 protocol.json and split_audit.json.")
    parser.add_argument("--out-dir", type=Path, default=V3_AUDIT_DIR)
    args = parser.parse_args(argv)
    proto, split = build_and_freeze_protocol(out_dir=args.out_dir)

    brief: dict[str, Any] = {
        "protocol_json": str(args.out_dir / PROTOCOL_PATH.name),
        "split_audit_json": str(args.out_dir / SPLIT_AUDIT_PATH.name),
        "protocol_sha256": proto["protocol_sha256"],
        "main_repo_initial_status_sha256": proto["workspace_integrity_baseline"]["main_repo_git_initial"]["status_sha256"],
        "main_repo_initial_status_lines": proto["workspace_integrity_baseline"]["main_repo_git_initial"]["status_line_count"],
        "universes_summary": {},
    }
    for uname, udata in split["universes"].items():
        brief["universes_summary"][uname] = {
            "unique_stocks": udata["unique_stocks"],
            "dates": [udata["date_first"], udata["date_last"]],
            "folds": {
                fid: {
                    "train_eval": f["train"]["label_evaluable_rows"],
                    "valid_eval": f["valid"]["label_evaluable_rows"],
                    "test_eval": f["test"]["label_evaluable_rows"],
                    "test_asof_missing_label": f["test"]["missing_future_label_rows"],
                    "test_stocks": f["test"]["stocks"],
                    "test_days": f["test"]["days"],
                    "test_min_stocks_per_day": f["test"]["min_stocks_per_day"],
                }
                for fid, f in udata["folds"].items()
            },
        }
    print(json.dumps(brief, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
