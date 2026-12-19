"""Zero-Tuning Tier 1 Prospective Holdout Evaluation Engine for XTAI-FM V3 (Option B).

Executes a single, immutable, zero-retuning evaluation of all pre-registered frozen ``fold_2026``
models on the Tier 1 sealed archive window (``2026-09-28 .. 2026-12-10``, 49 H5 origins; retaining
trailing ``2026-12-11 .. 2026-12-17`` in ``as_of_t_eligible`` with explicit ``NaN`` labels):

Hard Protocol & Causality Guards:
1. REFUSES to read ``through_20261217/daily_history.parquet`` unless ``tier1_lock_bundle.json``
   exists and EVERY locked file's SHA-256 matches the pre-unseal cryptographic lock bundle.
2. REFUSES any bar with ``date > 20261217`` (keeps Tier 2 strictly sealed).
3. Reads ONE single consistent rolling daily feed (``through_20261217/daily_history.parquet``,
   ``2026-04-01 .. 2026-12-17``, 122 warm-up sessions) with ZERO mid-window snapshot splicing.
4. Freezes universe membership strictly as-of ``<= 2026-09-24`` for both ``panel_512_fixed``
   (``universe_as_of=20191231``) and ``expanded_1500_asof`` (``universe_as_of=20221230``, seed 83).
5. Verifies exact historical ``fold_2026`` test parity BEFORE scoring Tier 1:
   - Deterministically refits ``ridge`` and ``lgbm_ranker`` strictly on historical ``<= 2025-06-30``
     train / ``<= 2025-12-31`` valid and asserts ``max_abs_diff <= 1e-6`` vs saved V3.0 ``fold_2026``
     test Parquets.
   - Verifies reconstructed neural loaders + train-only standardizers against saved ``fold_2026``
     test Parquets.
6. Runs zero-retuning inference across all frozen models, genuine multi-sample ``kronos_zs_32d_5s``
   (zero subsampling, zero copied columns), and separately-labeled ``v32_lgbm_orthogonal_fusion``
   using V3.2's frozen ``fold_2026`` validation-locked blend weights (zero peeking).
7. Emits canonical 63-col Parquets, ``tier1_adjustment_audit.json``, ``tier1_parity_audit.json``,
   ``tier1_scored.json``, ``tier1_summary.csv``, ``tier1_paired_contrasts.csv``,
   ``REPORT_TIER1_HOLDOUT.md``, and ``SHA256.txt`` strictly under
   ``tmp/daily_k_forecast_v3/v3_3_tier1_holdout/``.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import Ridge

from daily_k_forecast_v2.metrics import ohlc_components

from .academic_baselines import AcademicBaselineConfig, build_academic_model, predict_academic_to_canonical_frame
from .baselines import (
    SIMPLE_FACTOR_NAMES,
    _apply_imputer_scaler,
    _fit_train_imputer_scaler,
    _make_daily_rank_relevance,
    _make_val_rank_ic_feval,
    build_simple_factor_predictions,
    build_track_a_panel,
    compute_fold_masks,
)
from .config import (
    ACTUAL_COLS,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_PRIMARY_BLOCK,
    BOOTSTRAP_SEED,
    DAILY_FULL_PATH,
    HORIZON,
    KEY_COLS,
    LOOKBACK_DEFAULT,
    MAIN_REPO_ROOT,
    MIN_STOCKS_PER_DAY,
    PANEL_512_PATH,
    PRICE_FIELDS,
    SEED_DETERMINISTIC,
    SEED_ENSEMBLE,
    TRAIN_SEEDS,
    V3_OUTPUT_ROOT,
    WORKTREE_ROOT,
    assert_not_in_main_repo,
    git_snapshot,
    make_canonical_prediction_frame,
    normalize_stock_code,
    normalize_stock_date,
    sha256_file,
    validate_prediction_schema,
    write_json,
    write_prediction_parquet,
)
from .dataset import (
    BASE_NAMES,
    CandleWindowsV3,
    PanelV3,
    StandardizerV3,
    assemble_feature_matrix,
    build_actuals_dict,
    fit_transforms_train_only,
    load_raw_daily_frame,
    prepare_panel_v3,
    split_windows_v3,
)
from .kronos_eval import (
    KRONOS_DEFAULT_CLIP,
    KRONOS_DEFAULT_SEED,
    KRONOS_DEFAULT_TEMP,
    KRONOS_DEFAULT_TOP_K,
    KRONOS_DEFAULT_TOP_P,
    _time_stamps_array,
    build_kronos_raw_index,
    run_kronos_inference,
)
from .kronos_rank import (
    KronosRankConfig,
    KronosRankForecaster,
    predict_kronos_rank_to_canonical_frame,
    pretokenize_panel_for_kronos,
)
from .metrics import (
    evaluate_predictions,
    holm_bonferroni,
    paired_block_bootstrap,
    strip_private_frames,
    verify_cross_model_integrity,
)
from .model import SpatialSequenceForecasterV3
from .protocol import FROZEN_FOLDS
from .tier1_lock import (
    TIER1_DAILY_HISTORY_PATH,
    TIER1_EXPECTED_H5_ORIGINS,
    TIER1_LAST_ORIGIN_DATE,
    TIER1_LAST_SESSION_DATE,
    TIER1_LOCK_BUNDLE_PATH,
    TIER1_OUTPUT_DIR,
    TIER1_START_DATE,
    TIER2_SEALED_AFTER_DATE,
)
from .train import (
    TrainConfigV3,
    _build_scaled_target_tensor,
    ensemble_seed_predictions,
    predict_to_canonical_frame,
    resolve_device,
)
from .v32_cross_sectional import (
    CrossSectionalSpatialForecasterV32,
    V32ContextStandardizer,
    V32TrainConfig,
    _within_date_rank_normalize,
    compute_causal_cross_sectional_context,
    fit_v32_context_standardizer,
    predict_v32_to_canonical_frame,
)
from .v32_protocol import EXPANDED_1500_SPEC, IMMUTABLE_PRIOR_RUN_DIRS, SEALED_HOLDOUT_AFTER_DATE

TIER1_FOLD_ID: str = "tier1_2026q4"


# ---------------------------------------------------------------------------
# 1. Hard Pre-Unsealing Lock Verification & Tier 2 Seal Guard
# ---------------------------------------------------------------------------
def assert_tier2_sealed(dates: Any, *, max_allowed_date: int = TIER2_SEALED_AFTER_DATE) -> None:
    """Refuse any read or prediction on dates strictly after 2026-12-17 (Tier 2 remains sealed)."""
    arr = np.asarray(dates, dtype=np.int64)
    if arr.size == 0:
        return
    obs_max = int(np.max(arr))
    if obs_max > max_allowed_date:
        raise PermissionError(
            f"TIER 2 SEAL VIOLATION: observed date {obs_max} > Tier 1 end {max_allowed_date}. "
            "Tier 2 (120 future sessions strictly after 2026-12-17) remains strictly sealed."
        )


def verify_tier1_lock_bundle(lock_bundle_path: Path = TIER1_LOCK_BUNDLE_PATH) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify cryptographic lock bundle exists and every locked artifact SHA-256 matches bit-for-bit."""
    if not lock_bundle_path.is_file():
        raise PermissionError(
            f"REFUSING TO UNSEAL TIER 1: cryptographic lock bundle not found at {lock_bundle_path}. "
            "Run `python -m daily_k_forecast_v3.tier1_lock` before reading > 2026-09-24 OHLC data."
        )
    bundle = json.loads(lock_bundle_path.read_text(encoding="utf-8"))
    if not bundle.get("approval_record", {}).get("tier2_sealed", False):
        raise PermissionError("Lock bundle does not certify tier2_sealed=True")

    checked = 0
    mismatches: list[dict[str, Any]] = []

    def _walk(obj: Any) -> None:
        nonlocal checked
        if isinstance(obj, dict):
            if "path" in obj and "sha256" in obj and isinstance(obj["path"], str) and isinstance(obj["sha256"], str):
                p = Path(obj["path"])
                if not p.is_file():
                    mismatches.append({"path": str(p), "reason": "missing"})
                else:
                    actual = sha256_file(p)
                    if actual != obj["sha256"]:
                        mismatches.append({"path": str(p), "expected": obj["sha256"], "actual": actual})
                checked += 1
            else:
                for val in obj.values():
                    _walk(val)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(bundle)
    if mismatches:
        raise RuntimeError(f"Tier 1 lock verification FAILED ({len(mismatches)} mismatches): {mismatches[:3]}")

    report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "lock_bundle_path": str(lock_bundle_path.resolve()),
        "lock_bundle_file_sha256": sha256_file(lock_bundle_path),
        "tier1_lock_bundle_sha256": bundle["tier1_lock_bundle_sha256"],
        "locked_at_utc": bundle["locked_at_utc"],
        "locked_files_verified": checked,
        "mismatches": 0,
        "passed": True,
    }
    return bundle, report


# ---------------------------------------------------------------------------
# 2. Historical Panel Loading & Frozen Universe Extraction (<= 2026-09-24)
# ---------------------------------------------------------------------------
def _load_historical_panel_cached(universe: str) -> tuple[PanelV3, list[str], str]:
    """Load frozen historical PanelV3 (<= 2026-09-24) for train-only standardizer & parity checks."""
    cache_dir = WORKTREE_ROOT / "tmp" / "daily_k_forecast_v3" / "_panel_cache"
    if universe == "panel_512_fixed":
        src_sha = sha256_file(PANEL_512_PATH)
        pkl = cache_dir / f"panel512_{src_sha[:16]}_20160104_{SEALED_HOLDOUT_AFTER_DATE}.pkl"
        if pkl.is_file():
            with pkl.open("rb") as f:
                panel = pickle.load(f)
        else:
            panel = prepare_panel_v3(PANEL_512_PATH, horizon=HORIZON, start_date="20160104", end_date=SEALED_HOLDOUT_AFTER_DATE)
        codes = sorted(panel.rows["stock_code"].unique().tolist())
        return panel, codes, src_sha

    if universe == "expanded_1500_asof":
        src_sha = sha256_file(DAILY_FULL_PATH)
        pkl = cache_dir / f"expanded1500_{src_sha[:16]}_20190102_{SEALED_HOLDOUT_AFTER_DATE}_asof20221230_seed83.pkl"
        if pkl.is_file():
            with pkl.open("rb") as f:
                panel = pickle.load(f)
        else:
            panel = prepare_panel_v3(
                DAILY_FULL_PATH,
                horizon=HORIZON,
                start_date="20190102",
                end_date=SEALED_HOLDOUT_AFTER_DATE,
                universe_as_of=EXPANDED_1500_SPEC["universe_as_of"],
                max_stocks=EXPANDED_1500_SPEC["max_stocks"],
                universe_seed=EXPANDED_1500_SPEC["universe_seed"],
                a_share_only=True,
            )
        codes = sorted(panel.rows["stock_code"].unique().tolist())
        return panel, codes, src_sha

    raise ValueError(f"Unsupported Tier 1 universe: {universe!r}")


# ---------------------------------------------------------------------------
# 3. Single Consistent Tier 1 Feed & Adjustment Revision Audit
# ---------------------------------------------------------------------------
def build_tier1_adjustment_audit(
    tier1_raw_all: pd.DataFrame,
    p512_codes: Sequence[str],
    p1500_codes: Sequence[str],
    *,
    out_path: Path,
) -> dict[str, Any]:
    """Audit unit consistency, pre-holdout QFQ overlap, and [t, t+5] corporate action revisions."""
    df = tier1_raw_all.copy()
    df["stock_code"] = normalize_stock_code(df["code" if "code" in df.columns else "stock_code"])
    df["stock_date_int"] = normalize_stock_date(df["date" if "date" in df.columns else "stock_date"])
    assert_tier2_sealed(df["stock_date_int"].to_numpy(dtype=np.int64))

    vol_col = "physical_volume" if "physical_volume" in df.columns else "volume"
    pf_col = "price_factor" if "price_factor" in df.columns else "factor"

    v = pd.to_numeric(df[vol_col], errors="coerce").to_numpy(dtype=np.float64)
    a = pd.to_numeric(df["amount"], errors="coerce").to_numpy(dtype=np.float64)
    c = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
    rc = pd.to_numeric(df["raw_close"], errors="coerce").to_numpy(dtype=np.float64)
    pf = pd.to_numeric(df[pf_col], errors="coerce").to_numpy(dtype=np.float64)
    ok = (v > 0) & (a > 0) & (c > 0) & (rc > 0) & np.isfinite(pf) & (pf > 0)

    ratio_rc = (a[ok] / v[ok]) / rc[ok]
    ratio_c = (a[ok] / v[ok]) / c[ok]
    close_eq_err = np.abs(c[ok] - rc[ok] * pf[ok])

    # Pre-holdout warm-up overlap check (2026-04-01 .. 2026-09-24) vs PANEL_512_PATH
    p512_set = set(p512_codes)
    t_pre = df[(df["stock_date_int"] <= SEALED_HOLDOUT_AFTER_DATE) & (df["stock_code"].isin(p512_set))][
        ["stock_code", "stock_date_int", "close", "raw_close", pf_col]
    ].sort_values(["stock_code", "stock_date_int"]).reset_index(drop=True)
    t_pre["ret1_t1"] = t_pre.groupby("stock_code")["close"].transform(lambda s: np.log(s / s.shift(1)))

    p512_pre_raw, _ = load_raw_daily_frame(
        PANEL_512_PATH, start_date="20260401", end_date=SEALED_HOLDOUT_AFTER_DATE, stock_codes=list(p512_set)
    )
    p512_pre = p512_pre_raw[["stock_code", "stock_date_int", "close"]].sort_values(
        ["stock_code", "stock_date_int"]
    ).reset_index(drop=True)
    p512_pre["ret1_p512"] = p512_pre.groupby("stock_code")["close"].transform(lambda s: np.log(s / s.shift(1)))

    ov = t_pre.merge(p512_pre, on=["stock_code", "stock_date_int"], how="inner", suffixes=("_t1", "_p512"))
    fin_ov = np.isfinite(ov["ret1_t1"]) & np.isfinite(ov["ret1_p512"])
    ret_diff = np.abs(ov.loc[fin_ov, "ret1_t1"].to_numpy() - ov.loc[fin_ov, "ret1_p512"].to_numpy())

    # Corporate action / price_factor revision audit within [t, t+5] on Tier 1 window (2026-09-28..2026-12-10)
    cal = np.sort(df["stock_date_int"].unique()).astype(np.int32)
    date_to_pos = {int(d): i for i, d in enumerate(cal)}

    ca_by_universe: dict[str, Any] = {}
    for uname, u_codes in (("panel_512_fixed", set(p512_codes)), ("expanded_1500_asof", set(p1500_codes))):
        sub = df[df["stock_code"].isin(u_codes)].sort_values(["stock_code", "stock_date_int"]).reset_index(drop=True)
        sub["sess"] = sub["stock_date_int"].map(date_to_pos).to_numpy(dtype=np.int32)
        sub["pf_t5"] = sub.groupby("stock_code")[pf_col].shift(-5)
        sub["sess_t5"] = sub.groupby("stock_code")["sess"].shift(-5)
        sub["close_t5"] = sub.groupby("stock_code")["close"].shift(-5)
        sub["raw_close_t5"] = sub.groupby("stock_code")["raw_close"].shift(-5)

        t1_sub = sub[
            (sub["stock_date_int"] >= TIER1_START_DATE)
            & (sub["stock_date_int"] <= TIER1_LAST_ORIGIN_DATE)
            & ((sub["sess_t5"] - sub["sess"]) == 5)
        ].copy()
        pf_diff = np.abs(t1_sub["pf_t5"].to_numpy(dtype=np.float64) - t1_sub[pf_col].to_numpy(dtype=np.float64))
        ca_mask = np.isfinite(pf_diff) & (pf_diff > 1e-8)

        # Verify adjusted log-return matches raw_close * price_factor total return
        adj_ret = np.log(t1_sub["close_t5"].to_numpy(dtype=np.float64) / t1_sub["close"].to_numpy(dtype=np.float64))
        fac_ret = np.log(
            (t1_sub["raw_close_t5"].to_numpy(dtype=np.float64) * t1_sub["pf_t5"].to_numpy(dtype=np.float64))
            / (t1_sub["raw_close"].to_numpy(dtype=np.float64) * t1_sub[pf_col].to_numpy(dtype=np.float64))
        )
        max_ret_identity_err = float(np.nanmax(np.abs(adj_ret - fac_ret))) if len(t1_sub) else 0.0

        ca_examples = (
            t1_sub.loc[ca_mask, ["stock_code", "stock_date_int", "raw_close", "raw_close_t5", pf_col, "pf_t5"]]
            .head(10)
            .to_dict("records")
        )
        ca_by_universe[uname] = {
            "tier1_evaluable_h5_rows": int(len(t1_sub)),
            "rows_with_factor_change_within_h5": int(ca_mask.sum()),
            "unique_stocks_with_factor_change": int(t1_sub.loc[ca_mask, "stock_code"].nunique()),
            "max_adj_vs_raw_x_factor_return_err": max_ret_identity_err,
            "examples": ca_examples,
        }

    audit = {
        "feed_path": str(TIER1_DAILY_HISTORY_PATH.resolve()),
        "feed_sha256": sha256_file(TIER1_DAILY_HISTORY_PATH),
        "single_consistent_feed_zero_splicing": True,
        "date_span": [int(cal[0]), int(cal[-1])],
        "warmup_sessions_le_20260924": int((cal <= SEALED_HOLDOUT_AFTER_DATE).sum()),
        "tier1_sessions_gt_20260924": int((cal > SEALED_HOLDOUT_AFTER_DATE).sum()),
        "unit_verification": {
            "median_vwap_over_raw_close": float(np.median(ratio_rc)),
            "p01_vwap_over_raw_close": float(np.percentile(ratio_rc, 1)),
            "p99_vwap_over_raw_close": float(np.percentile(ratio_rc, 99)),
            "median_vwap_over_adj_close": float(np.median(ratio_c)),
            "rows_vwap_ratio_outside_005_20_raw": int(((ratio_rc > 20.0) | (ratio_rc < 0.05)).sum()),
            "rows_vwap_ratio_outside_005_20_adj": int(((ratio_c > 20.0) | (ratio_c < 0.05)).sum()),
            "price_factor_min_med_max": [float(np.nanmin(pf)), float(np.nanmedian(pf)), float(np.nanmax(pf))],
            "max_abs_close_minus_raw_x_factor": float(np.max(close_eq_err)),
        },
        "pre_holdout_overlap_vs_panel512": {
            "overlap_rows": int(len(ov)),
            "finite_ret1_rows": int(fin_ov.sum()),
            "median_abs_ret1_diff": float(np.median(ret_diff)) if len(ret_diff) else None,
            "p99_abs_ret1_diff": float(np.percentile(ret_diff, 99)) if len(ret_diff) else None,
            "max_abs_ret1_diff": float(np.max(ret_diff)) if len(ret_diff) else None,
            "rows_ret1_diff_gt_10bp": int((ret_diff > 0.001).sum()) if len(ret_diff) else 0,
        },
        "tier1_corporate_action_revisions": ca_by_universe,
    }
    write_json(out_path, audit)
    return audit


# ---------------------------------------------------------------------------
# 4. Deterministic Fold-2026 Tabular Refit & Mandatory Parity Gate (<= 1e-6)
# ---------------------------------------------------------------------------
def _compare_score_parity(
    rebuilt_df: pd.DataFrame,
    ref_parquet_path: Path,
    *,
    label: str,
    tol: float,
) -> dict[str, Any]:
    """Verify rebuilt fold_2026 predictions match saved canonical Parquet on exact common keys."""
    ref = pd.read_parquet(ref_parquet_path)
    m = rebuilt_df[["stock_code", "stock_date", "score_primary"]].merge(
        ref[["stock_code", "stock_date", "score_primary"]],
        on=["stock_code", "stock_date"],
        how="inner",
        suffixes=("_rebuilt", "_saved"),
    )
    if len(m) != len(ref) or len(m) != len(rebuilt_df):
        raise AssertionError(
            f"Parity key count mismatch for {label}: rebuilt={len(rebuilt_df)}, saved={len(ref)}, common={len(m)}"
        )
    diff = np.abs(m["score_primary_rebuilt"].to_numpy(dtype=np.float64) - m["score_primary_saved"].to_numpy(dtype=np.float64))
    max_diff = float(np.max(diff))
    mean_diff = float(np.mean(diff))
    passed = max_diff <= float(tol)
    res = {
        "label": label,
        "rows_checked": int(len(m)),
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "tolerance": float(tol),
        "passed": bool(passed),
        "saved_parquet": str(ref_parquet_path),
    }
    if not passed:
        raise AssertionError(f"PARITY CHECK FAILED for {label}: max_abs_diff={max_diff:.3e} > tol={tol:.1e}")
    return res


def fit_frozen_tabular_and_verify_parity(
    universe: str,
    *,
    lock_bundle: Mapping[str, Any],
    tier1_bpanel: Any,
    tier1_mask: np.ndarray,
    fold_id_out: str = TIER1_FOLD_ID,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Refit Ridge & LGBMRanker strictly on historical fold_2026, assert parity <= 1e-6, then score Tier 1."""
    f2026 = [f for f in FROZEN_FOLDS if f["fold_id"] == "fold_2026"][0]
    ref_meta = lock_bundle["tabular_fold_2026_parity_references"][universe]
    tol = float(ref_meta.get("parity_tolerance", 1e-6))
    fold_rep = json.loads(Path(ref_meta["baselines_fold_report"]["path"]).read_text(encoding="utf-8"))

    ridge_alpha = float(fold_rep["ridge_audit"]["selected_alpha"])
    lgbm_rank_meta = fold_rep["lgbm_audit"]["variants"]["lgbm_ranker"]
    n_estimators = int(lgbm_rank_meta["seed_audits"][0]["params"]["n_estimators"])
    n_jobs = int(lgbm_rank_meta["seed_audits"][0]["params"].get("n_jobs", 12))
    include_patterns = bool(fold_rep["feature_manifest"]["include_patterns"])

    # Load exact historical raw daily data (strictly <= 2026-09-24!) matching V3.0 baselines
    if universe == "panel_512_fixed":
        hist_raw, _ = load_raw_daily_frame(PANEL_512_PATH, end_date=SEALED_HOLDOUT_AFTER_DATE)
    elif universe == "expanded_1500_asof":
        hist_raw, _ = load_raw_daily_frame(
            DAILY_FULL_PATH,
            start_date="20190102",
            end_date=SEALED_HOLDOUT_AFTER_DATE,
            universe_as_of=EXPANDED_1500_SPEC["universe_as_of"],
            max_stocks=EXPANDED_1500_SPEC["max_stocks"],
            universe_seed=EXPANDED_1500_SPEC["universe_seed"],
            a_share_only=True,
        )
    else:
        raise ValueError(f"Unsupported universe: {universe!r}")

    hist_bp = build_track_a_panel(hist_raw, horizon=HORIZON, include_patterns=include_patterns)
    assert hist_bp.feature_names == tier1_bpanel.feature_names, "Baseline feature list mismatch between historical and Tier 1!"

    masks = compute_fold_masks(
        hist_bp,
        train_end=f2026["train_end"],
        valid_end=f2026["valid_end"],
        test_end=f2026["test_end"],
        lookback=LOOKBACK_DEFAULT,
    )
    tr_idx = np.flatnonzero(masks["train"])
    va_idx = np.flatnonzero(masks["valid"])
    te26_idx = np.flatnonzero(masks["test_eligible"])
    t1_idx = np.flatnonzero(tier1_mask)

    X_hist = hist_bp.features[hist_bp.feature_names].to_numpy(dtype=np.float32)
    X_t1_raw = tier1_bpanel.features[tier1_bpanel.feature_names].to_numpy(dtype=np.float32)[t1_idx]
    y_tr = hist_bp.actuals["h5_actual_close_log_relative"].to_numpy(dtype=np.float64)[tr_idx]
    y_va = hist_bp.actuals["h5_actual_close_log_relative"].to_numpy(dtype=np.float64)[va_idx]
    d_tr = hist_bp.keys["stock_date"].to_numpy(dtype=np.int32)[tr_idx]
    d_va = hist_bp.keys["stock_date"].to_numpy(dtype=np.int32)[va_idx]

    t1_keys = tier1_bpanel.keys.iloc[t1_idx][list(KEY_COLS)].reset_index(drop=True)
    t1_actuals = tier1_bpanel.actuals.iloc[t1_idx].reset_index(drop=True)
    t1_hm = np.zeros(len(t1_idx), dtype=bool)

    te26_keys = hist_bp.keys.iloc[te26_idx][list(KEY_COLS)].reset_index(drop=True)

    # --- 1. Ridge (train-only imputer/scaler + frozen alpha=100000.0) ---
    stats = _fit_train_imputer_scaler(X_hist[tr_idx])
    X_tr_r = _apply_imputer_scaler(X_hist[tr_idx], stats)
    X_te26_r = _apply_imputer_scaler(X_hist[te26_idx], stats)
    X_t1_r = _apply_imputer_scaler(X_t1_raw, stats)

    ridge_h5 = Ridge(alpha=ridge_alpha, solver="auto")
    ridge_h5.fit(X_tr_r, y_tr)
    ridge_te26_pred = ridge_h5.predict(X_te26_r)
    ridge_parity_df = pd.DataFrame(
        {"stock_code": te26_keys["stock_code"], "stock_date": te26_keys["stock_date"], "score_primary": ridge_te26_pred}
    )
    ridge_parity = _compare_score_parity(
        ridge_parity_df, Path(ref_meta["ridge_test_parquet"]["path"]), label=f"{universe}/ridge_fold2026", tol=tol
    )
    print(f"  [PARITY PASS] {universe} ridge fold_2026: max_abs_diff={ridge_parity['max_abs_diff']:.3e}", flush=True)

    ridge_t1_preds: dict[str, np.ndarray] = {"h5_pred_close_log_relative": ridge_h5.predict(X_t1_r)}
    for h in range(1, HORIZON):
        yh_tr = hist_bp.actuals[f"h{h}_actual_close_log_relative"].to_numpy(dtype=np.float64)[tr_idx]
        fin = np.isfinite(yh_tr)
        if fin.sum() >= 50:
            mh = Ridge(alpha=ridge_alpha, solver="auto")
            mh.fit(X_tr_r[fin], yh_tr[fin])
            ridge_t1_preds[f"h{h}_pred_close_log_relative"] = mh.predict(X_t1_r)

    outputs: dict[str, pd.DataFrame] = {}
    outputs["ridge"] = make_canonical_prediction_frame(
        t1_keys,
        actuals=t1_actuals,
        predictions=ridge_t1_preds,
        score_primary=ridge_t1_preds["h5_pred_close_log_relative"],
        model_name="ridge",
        track="A_ohlcva",
        fold_id=fold_id_out,
        seed=SEED_DETERMINISTIC,
        has_minute=t1_hm,
    )

    # --- 2. LGBMRanker (3 seeds 7/19/37 + equal-weight ensemble -> lgbm_selected) ---
    X_tr_df = hist_bp.features[hist_bp.feature_names].iloc[tr_idx].reset_index(drop=True)
    X_va_df = hist_bp.features[hist_bp.feature_names].iloc[va_idx].reset_index(drop=True)
    X_te26_df = hist_bp.features[hist_bp.feature_names].iloc[te26_idx].reset_index(drop=True)
    X_t1_df = tier1_bpanel.features[tier1_bpanel.feature_names].iloc[t1_idx].reset_index(drop=True)

    tr_ord, tr_rel, tr_grp = _make_daily_rank_relevance(d_tr, y_tr, n_bins=10)
    va_ord, va_rel, va_grp = _make_daily_rank_relevance(d_va, y_va, n_bins=10)
    rank_ic_va_ord = _make_val_rank_ic_feval(d_va[va_ord], y_va[va_ord], min_stocks_per_day=MIN_STOCKS_PER_DAY)

    seed_te26_preds: list[np.ndarray] = []
    seed_t1_frames: list[pd.DataFrame] = []
    lgbm_seed_info: list[dict[str, Any]] = []
    saved_best_iter_by_seed = {
        int(sa["seed"]): int(sa["best_iteration"]) for sa in lgbm_rank_meta["seed_audits"]
    }

    for seed in TRAIN_SEEDS:
        locked_trees = int(saved_best_iter_by_seed[int(seed)])
        params: dict[str, Any] = {
            "n_estimators": locked_trees,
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
            "n_jobs": n_jobs,
            "verbosity": -1,
        }
        model = lgb.LGBMRanker(objective="lambdarank", metric="None", label_gain=list(range(10)), **params)
        model.fit(X_tr_df.iloc[tr_ord], tr_rel, group=tr_grp)
        best_it = locked_trees
        seed_te26_preds.append(model.predict(X_te26_df).astype(np.float64))
        t1_p = model.predict(X_t1_df).astype(np.float64)
        seed_t1_frames.append(
            make_canonical_prediction_frame(
                t1_keys,
                actuals=t1_actuals,
                predictions={},
                score_primary=t1_p,
                model_name="lgbm_selected",
                track="A_ohlcva",
                fold_id=fold_id_out,
                seed=int(seed),
                has_minute=t1_hm,
            )
        )
        outputs[f"lgbm_selected__seed{int(seed)}"] = seed_t1_frames[-1]
        lgbm_seed_info.append({"seed": int(seed), "best_iteration": best_it})

    ens_te26 = np.mean(np.stack(seed_te26_preds, axis=0), axis=0)
    lgbm_parity_df = pd.DataFrame(
        {"stock_code": te26_keys["stock_code"], "stock_date": te26_keys["stock_date"], "score_primary": ens_te26}
    )
    lgbm_parity = _compare_score_parity(
        lgbm_parity_df, Path(ref_meta["lgbm_selected_ensemble_test_parquet"]["path"]), label=f"{universe}/lgbm_selected_fold2026", tol=tol
    )
    print(f"  [PARITY PASS] {universe} lgbm_selected fold_2026: max_abs_diff={lgbm_parity['max_abs_diff']:.3e} iters={lgbm_seed_info}", flush=True)

    outputs["lgbm_selected"] = ensemble_seed_predictions(
        seed_t1_frames, model_name="lgbm_selected", track="A_ohlcva", fold_id=fold_id_out, seed=SEED_ENSEMBLE
    )

    parity_audit = {
        "ridge": ridge_parity,
        "lgbm_selected": {**lgbm_parity, "seeds": lgbm_seed_info, "n_estimators": n_estimators, "n_jobs": n_jobs},
    }
    return outputs, parity_audit


# ---------------------------------------------------------------------------
# 5. Frozen Neural Loaders (V3.2 CS, V3.1 R1, DLinear, PatchTST, Kronos-Rank)
# ---------------------------------------------------------------------------
def _prepare_v32_inference_shared(
    panel: PanelV3,
    cs_ctx: Any,
    standardizer: StandardizerV3,
    ctx_std: V32ContextStandardizer,
    *,
    feature_mode: str,
    horizon: int,
    device: torch.device,
) -> dict[str, Any]:
    values, feat_names, n_cont, n_daily, _ = assemble_feature_matrix(
        panel, feature_mode=feature_mode, frequencies=(), side_features=None
    )
    x_daily_t = torch.from_numpy(standardizer.transform_features(values))
    tokens_t = torch.from_numpy(standardizer.transform_tokens(values).astype(np.int16, copy=False))
    x_cs_t = torch.from_numpy(ctx_std.transform_cs(cs_ctx.cs_features))
    x_mkt_t = torch.from_numpy(ctx_std.transform_mkt(cs_ctx.market_temp))
    target_scaled_t = _build_scaled_target_tensor(panel, standardizer, use_residual=False, y_resid_h5=None, horizon=horizon)
    target_raw_t = torch.from_numpy(panel.target[:, :horizon, :].astype(np.float32, copy=False))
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
        "gpu_resident": False,
    }


def _run_frozen_v32_arm(
    arm_name: str,
    *,
    ckpt_group: Mapping[str, Any],
    hist_panel: PanelV3,
    hist_cs_ctx: Any,
    hist_splits: Any,
    tier1_panel: PanelV3,
    tier1_cs_ctx: Any,
    tier1_asof_indices: np.ndarray,
    saved_fold2026_test_path: Path,
    device: torch.device,
    fold_id_out: str = TIER1_FOLD_ID,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load frozen V3.2 arm checkpoints, verify fold_2026 parity, and score Tier 1."""
    first_ck = torch.load(Path(ckpt_group["seed_7"]["checkpoint"]["path"]), map_location="cpu", weights_only=False)
    cfg_dict = dict(first_ck["cfg"])
    if isinstance(cfg_dict.get("seeds"), list):
        cfg_dict["seeds"] = tuple(cfg_dict["seeds"])
    cfg = V32TrainConfig(**cfg_dict)

    # Fit strictly train-only standardizers on historical fold_2026 train_asof_indices (<= 2025-06-30!)
    h_vals, h_names, h_n_cont, h_n_daily, _ = assemble_feature_matrix(
        hist_panel, feature_mode=cfg.feature_mode, frequencies=(), side_features=None
    )
    standardizer = fit_transforms_train_only(
        hist_panel,
        h_vals,
        h_names,
        n_cont=h_n_cont,
        n_daily=h_n_daily,
        train_indices=hist_splits.train_asof_indices,
        lookback=cfg.lookback,
        use_tokens=cfg.use_tokens,
        train_resid_h5=None,
    )
    ctx_std = fit_v32_context_standardizer(
        hist_panel, hist_cs_ctx, hist_splits.train_asof_indices, lookback=cfg.lookback
    )

    hist_shared = _prepare_v32_inference_shared(
        hist_panel, hist_cs_ctx, standardizer, ctx_std, feature_mode=cfg.feature_mode, horizon=cfg.horizon, device=device
    )
    t1_shared = _prepare_v32_inference_shared(
        tier1_panel, tier1_cs_ctx, standardizer, ctx_std, feature_mode=cfg.feature_mode, horizon=cfg.horizon, device=device
    )

    n_base = len(BASE_NAMES)
    context_indices = list(range(n_base, h_n_cont))
    pattern_indices = list(range(h_n_cont, h_n_daily))

    seed_hist_frames: list[pd.DataFrame] = []
    seed_t1_frames: list[pd.DataFrame] = []
    out_frames: dict[str, pd.DataFrame] = {}

    for seed in TRAIN_SEEDS:
        ck = torch.load(Path(ckpt_group[f"seed_{seed}"]["checkpoint"]["path"]), map_location="cpu", weights_only=False)
        model = CrossSectionalSpatialForecasterV32(
            n_daily_features=h_n_daily,
            horizon=cfg.horizon,
            context_indices=context_indices,
            pattern_indices=pattern_indices,
            token_count=len(standardizer.token_indices),
            d_model=cfg.d_model,
            dropout=cfg.dropout,
            feature_groups=None,
            gate_patterns=False,
            cs_dim=hist_cs_ctx.cs_features.shape[1],
            mkt_dim=hist_cs_ctx.market_temp.shape[1],
            use_cs_context=cfg.use_cs_context,
            use_cs_attn=cfg.use_cs_attn,
            use_film=cfg.use_film,
            cs_attn_heads=cfg.cs_attn_heads,
            cs_attn_inducing=cfg.cs_attn_inducing,
            cs_dropout=cfg.cs_dropout,
        ).to(device)
        model.load_state_dict({k: v.to(device) for k, v in ck["state_dict"].items()})
        model.eval()

        # Verify fold_2026 parity
        df_h = predict_v32_to_canonical_frame(
            model,
            hist_panel,
            hist_shared,
            hist_splits.test_asof_indices,
            cfg=cfg,
            fold_id="fold_2026",
            seed=int(seed),
            has_minute=False,
            device=device,
        )
        seed_hist_frames.append(df_h)

        # Predict frozen Tier 1 (strictly zero retuning!)
        df_t1 = predict_v32_to_canonical_frame(
            model,
            tier1_panel,
            t1_shared,
            tier1_asof_indices,
            cfg=cfg,
            fold_id=fold_id_out,
            seed=int(seed),
            has_minute=False,
            device=device,
        )
        seed_t1_frames.append(df_t1)
        out_frames[f"{arm_name}__seed{int(seed)}"] = df_t1
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ens_hist = ensemble_seed_predictions(seed_hist_frames, model_name=arm_name, track="A_ohlcva", fold_id="fold_2026", seed=SEED_ENSEMBLE)
    parity = _compare_score_parity(ens_hist, saved_fold2026_test_path, label=f"{arm_name}_fold2026", tol=1e-4)
    print(f"  [PARITY PASS] {arm_name} fold_2026: max_abs_diff={parity['max_abs_diff']:.3e}", flush=True)

    ens_t1 = ensemble_seed_predictions(seed_t1_frames, model_name=arm_name, track="A_ohlcva", fold_id=fold_id_out, seed=SEED_ENSEMBLE)
    out_frames[arm_name] = ens_t1
    return out_frames, parity


def _run_frozen_r1(
    *,
    ckpt_group: Mapping[str, Any],
    hist_panel: PanelV3,
    hist_splits: Any,
    tier1_panel: PanelV3,
    tier1_asof_indices: np.ndarray,
    saved_fold2026_test_path: Path,
    device: torch.device,
    fold_id_out: str = TIER1_FOLD_ID,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load frozen V3.1 R1 checkpoints (with bundled train-only standardizer), verify parity, score Tier 1."""
    first_ck = torch.load(Path(ckpt_group["seed_7"]["checkpoint"]["path"]), map_location="cpu", weights_only=False)
    cfg_d = dict(first_ck["cfg"])
    for k in ("frequencies", "seeds"):
        if isinstance(cfg_d.get(k), list):
            cfg_d[k] = tuple(cfg_d[k])
    cfg = TrainConfigV3(**cfg_d)
    standardizer = StandardizerV3.from_dict(first_ck["standardizer"])

    def _tensors(p: PanelV3):
        vals, _, _, _, _ = assemble_feature_matrix(p, feature_mode=cfg.feature_mode, frequencies=(), side_features=None)
        x_t = torch.from_numpy(standardizer.transform_features(vals))
        tok_t = torch.from_numpy(standardizer.transform_tokens(vals))
        tgt_s = _build_scaled_target_tensor(p, standardizer, use_residual=False, y_resid_h5=None, horizon=cfg.horizon)
        fh5 = torch.from_numpy(p.target[:, cfg.horizon - 1, 3].astype(np.float32, copy=False))
        bh5 = torch.zeros(len(p.rows), dtype=torch.float32)
        return x_t, tok_t, tgt_s, fh5, bh5

    h_t = _tensors(hist_panel)
    t1_t = _tensors(tier1_panel)

    seed_hist_frames: list[pd.DataFrame] = []
    seed_t1_frames: list[pd.DataFrame] = []
    out_frames: dict[str, pd.DataFrame] = {}

    for seed in TRAIN_SEEDS:
        ck = torch.load(Path(ckpt_group[f"seed_{seed}"]["checkpoint"]["path"]), map_location="cpu", weights_only=False)
        model = SpatialSequenceForecasterV3(**ck["model_args"]).to(device)
        model.load_state_dict({k: v.to(device) for k, v in ck["state_dict"].items()})
        model.eval()
        seed_hist_frames.append(
            predict_to_canonical_frame(
                model, hist_panel, *h_t, standardizer, hist_splits.test_asof_indices,
                cfg=cfg, fold_id="fold_2026", seed=int(seed), has_minute=False, device=device,
            )
        )
        df_t1 = predict_to_canonical_frame(
            model, tier1_panel, *t1_t, standardizer, tier1_asof_indices,
            cfg=cfg, fold_id=fold_id_out, seed=int(seed), has_minute=False, device=device,
        )
        seed_t1_frames.append(df_t1)
        out_frames[f"r1_date_ranking__seed{int(seed)}"] = df_t1
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ens_hist = ensemble_seed_predictions(seed_hist_frames, model_name="r1_date_ranking", track="A_ohlcva", fold_id="fold_2026", seed=SEED_ENSEMBLE)
    parity = _compare_score_parity(ens_hist, saved_fold2026_test_path, label="r1_date_ranking_fold2026", tol=1e-4)
    print(f"  [PARITY PASS] r1_date_ranking fold_2026: max_abs_diff={parity['max_abs_diff']:.3e}", flush=True)

    out_frames["r1_date_ranking"] = ensemble_seed_predictions(
        seed_t1_frames, model_name="r1_date_ranking", track="A_ohlcva", fold_id=fold_id_out, seed=SEED_ENSEMBLE
    )
    return out_frames, parity


def _run_frozen_academic(
    model_name: str,
    *,
    ckpt_group: Mapping[str, Any],
    hist_panel: PanelV3,
    hist_splits: Any,
    tier1_panel: PanelV3,
    tier1_asof_indices: np.ndarray,
    saved_fold2026_test_path: Path,
    device: torch.device,
    fold_id_out: str = TIER1_FOLD_ID,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load frozen DLinear-Rank or PatchTST-Rank checkpoints, verify fold_2026 parity, score Tier 1."""
    first_ck = torch.load(Path(ckpt_group["seed_7"]["checkpoint"]["path"]), map_location="cpu", weights_only=False)
    cfg_d = dict(first_ck["cfg"])
    if isinstance(cfg_d.get("seeds"), list):
        cfg_d["seeds"] = tuple(cfg_d["seeds"])
    cfg = AcademicBaselineConfig(**cfg_d)
    standardizer = StandardizerV3.from_dict(first_ck["standardizer"])

    def _tensors(p: PanelV3):
        vals, _, n_cont, _, _ = assemble_feature_matrix(p, feature_mode=cfg.feature_mode, frequencies=(), side_features=None)
        x_t = torch.from_numpy(standardizer.transform_features(vals))
        tok_t = torch.from_numpy(standardizer.transform_tokens(vals))
        tgt_s = _build_scaled_target_tensor(p, standardizer, use_residual=False, y_resid_h5=None, horizon=cfg.horizon)
        fh5 = torch.from_numpy(p.target[:, cfg.horizon - 1, 3].astype(np.float32, copy=False))
        bh5 = torch.zeros(len(p.rows), dtype=torch.float32)
        return x_t, tok_t, tgt_s, fh5, bh5, n_cont

    hx, htok, htgt, hfh5, hbh5, n_cont = _tensors(hist_panel)
    tx, ttok, ttgt, tfh5, tbh5, _ = _tensors(tier1_panel)

    seed_hist_frames: list[pd.DataFrame] = []
    seed_t1_frames: list[pd.DataFrame] = []
    out_frames: dict[str, pd.DataFrame] = {}

    for seed in TRAIN_SEEDS:
        ck = torch.load(Path(ckpt_group[f"seed_{seed}"]["checkpoint"]["path"]), map_location="cpu", weights_only=False)
        model = build_academic_model(
            cfg.arch,
            n_features=int(ck["n_features"]),
            n_continuous=int(n_cont),
            lookback=cfg.lookback,
            horizon=cfg.horizon,
            dropout=cfg.dropout,
            d_model=cfg.d_model,
        ).to(device)
        model.load_state_dict({k: v.to(device) for k, v in ck["state_dict"].items()})
        model.eval()

        seed_hist_frames.append(
            predict_academic_to_canonical_frame(
                model, hist_panel, hx, htok, htgt, hfh5, hbh5, standardizer, hist_splits.test_asof_indices,
                cfg=cfg, fold_id="fold_2026", seed=int(seed), has_minute=False, device=device,
            )
        )
        assert_tier2_sealed(tier1_panel.rows.iloc[tier1_asof_indices]["stock_date_int"].to_numpy(dtype=np.int64))
        df_t1 = predict_academic_to_canonical_frame(
            model, tier1_panel, tx, ttok, ttgt, tfh5, tbh5, standardizer, tier1_asof_indices,
            cfg=cfg, fold_id=fold_id_out, seed=int(seed), has_minute=False, device=device,
            enforce_sealed_holdout=False,
        )
        seed_t1_frames.append(df_t1)
        out_frames[f"{model_name}__seed{int(seed)}"] = df_t1
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ens_hist = ensemble_seed_predictions(seed_hist_frames, model_name=model_name, track="A_ohlcva", fold_id="fold_2026", seed=SEED_ENSEMBLE)
    parity = _compare_score_parity(ens_hist, saved_fold2026_test_path, label=f"{model_name}_fold2026", tol=5e-4)
    print(f"  [PARITY PASS] {model_name} fold_2026: max_abs_diff={parity['max_abs_diff']:.3e}", flush=True)

    out_frames[model_name] = ensemble_seed_predictions(
        seed_t1_frames, model_name=model_name, track="A_ohlcva", fold_id=fold_id_out, seed=SEED_ENSEMBLE
    )
    return out_frames, parity


def _run_frozen_kronos_rank(
    *,
    ckpt_group: Mapping[str, Any],
    hist_panel: PanelV3,
    hist_splits: Any,
    tier1_panel: PanelV3,
    tier1_asof_indices: np.ndarray,
    saved_fold2026_test_path: Path,
    device: torch.device,
    fold_id_out: str = TIER1_FOLD_ID,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load frozen Kronos-Rank FT LoRA+head checkpoints, verify fold_2026 parity, score Tier 1."""
    first_ck = torch.load(Path(ckpt_group["seed_7"]["checkpoint"]["path"]), map_location="cpu", weights_only=False)
    cfg_d = dict(first_ck["cfg"])
    if isinstance(cfg_d.get("seeds"), list):
        cfg_d["seeds"] = tuple(cfg_d["seeds"])
    cfg = KronosRankConfig(**cfg_d)
    target_scale = np.asarray(first_ck["target_scale"], dtype=np.float32)
    amp_enabled = bool(cfg.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    # Pre-tokenize Tier 1 panel causally with frozen KronosTokenizer (bypass sealed_holdout<=20260924 check via direct tokenizer call!)
    # Note: we enforce assert_tier2_sealed (<= 20261217) cleanly here!
    assert_tier2_sealed(tier1_panel.rows["stock_date_int"].to_numpy(dtype=np.int64))
    tok_cache_dir = WORKTREE_ROOT / "tmp" / "daily_k_forecast_v3" / "v3_2_paper_grade" / "_kronos_token_cache"
    hist_tok = pretokenize_panel_for_kronos(
        hist_panel,
        lookback=cfg.lookback,
        clip=KRONOS_DEFAULT_CLIP,
        device=device,
        cache_dir=tok_cache_dir,
        panel_fingerprint=sha256_file(PANEL_512_PATH),
    )

    # Pre-tokenize Tier 1 causal windows directly using frozen KronosTokenizer
    from .kronos_eval import KRONOS_FEATURE_COLS, load_kronos_offline
    from .kronos_rank import KronosTokenizedPanel

    _, tokenizer, ident = load_kronos_offline(device=device)
    tok_sha = ident["file_sha256"][str((Path(ident["tokenizer_dir"]) / "model.safetensors").resolve())]
    n_rows = len(tier1_panel.rows)
    ohlcva = tier1_panel.rows[list(KRONOS_FEATURE_COLS)].to_numpy(dtype=np.float64, copy=False)
    seg_age = tier1_panel.rows["segment_age"].to_numpy(dtype=np.int64, copy=False)
    sessions = tier1_panel.rows["session"].to_numpy(dtype=np.int32, copy=False)
    cal_stamps = _time_stamps_array(tier1_panel.calendar)
    valid_mask = seg_age >= (int(cfg.lookback) - 1)
    elig_rows = np.flatnonzero(valid_mask)
    offsets = np.arange(-int(cfg.lookback) + 1, 1, dtype=np.int64)
    s1_all = np.zeros((n_rows, int(cfg.lookback)), dtype=np.uint16)
    s2_all = np.zeros((n_rows, int(cfg.lookback)), dtype=np.uint16)

    with torch.no_grad():
        for start in range(0, len(elig_rows), 1024):
            rows_b = elig_rows[start : start + 1024]
            win_idx = rows_b[:, None] + offsets[None, :]
            raw_b = ohlcva[win_idx]
            mu = raw_b.mean(axis=1, keepdims=True)
            sd = raw_b.std(axis=1, keepdims=True)
            normed = np.clip((raw_b - mu) / (sd + 1e-5), -KRONOS_DEFAULT_CLIP, KRONOS_DEFAULT_CLIP).astype(np.float32)
            s1_b, s2_b = tokenizer.encode(torch.from_numpy(normed).to(device, non_blocking=True), half=True)
            s1_all[rows_b] = s1_b.cpu().numpy().astype(np.uint16)
            s2_all[rows_b] = s2_b.cpu().numpy().astype(np.uint16)
    del tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    t1_tok = KronosTokenizedPanel(
        s1_ids=s1_all,
        s2_ids=s2_all,
        valid_mask=valid_mask,
        sessions=sessions,
        calendar_stamps=cal_stamps,
        lookback=cfg.lookback,
        clip=KRONOS_DEFAULT_CLIP,
        tokenizer_sha256=tok_sha,
    )

    # Load Kronos-base backbone ONCE and swap compact trainable LoRA+head state dicts across seeds
    model, _ = KronosRankForecaster.from_offline_pretrained(
        device=device,
        horizon=cfg.horizon,
        lora_rank=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_start_layer=cfg.lora_start_layer,
        head_hidden_dim=cfg.head_hidden_dim,
        dropout=cfg.dropout,
        use_grad_checkpoint=False,
        use_bf16=cfg.use_bf16,
        attach_tokenizer=False,
    )

    seed_hist_frames: list[pd.DataFrame] = []
    seed_t1_frames: list[pd.DataFrame] = []
    out_frames: dict[str, pd.DataFrame] = {}

    for seed in TRAIN_SEEDS:
        ck = torch.load(Path(ckpt_group[f"seed_{seed}"]["checkpoint"]["path"]), map_location="cpu", weights_only=False)
        model.load_trainable_state_dict({k: v.to(device) for k, v in ck["trainable_state_dict"].items()})
        model.eval()
        ts_seed = np.asarray(ck["target_scale"], dtype=np.float32)

        # Parity check on historical fold_2026
        seed_hist_frames.append(
            predict_kronos_rank_to_canonical_frame(
                model, hist_panel, hist_tok, ts_seed, hist_splits.test_asof_indices,
                cfg=cfg, fold_id="fold_2026", seed=int(seed), has_minute=False, device=device, amp_enabled=amp_enabled,
            )
        )

        # Tier 1 prediction (uses Tier 1 calendar, bypassing <=20260924 holdout check while enforcing <=20261217!)
        df_t1 = _predict_kronos_rank_tier1(
            model, tier1_panel, t1_tok, ts_seed, tier1_asof_indices,
            cfg=cfg, fold_id=fold_id_out, seed=int(seed), device=device, amp_enabled=amp_enabled,
        )
        seed_t1_frames.append(df_t1)
        out_frames[f"kronos_rank_ft__seed{int(seed)}"] = df_t1

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ens_hist = ensemble_seed_predictions(seed_hist_frames, model_name="kronos_rank_ft", track="A_ohlcva", fold_id="fold_2026", seed=SEED_ENSEMBLE)
    parity = _compare_score_parity(ens_hist, saved_fold2026_test_path, label="kronos_rank_ft_fold2026", tol=5e-4)
    print(f"  [PARITY PASS] kronos_rank_ft fold_2026: max_abs_diff={parity['max_abs_diff']:.3e}", flush=True)

    out_frames["kronos_rank_ft"] = ensemble_seed_predictions(
        seed_t1_frames, model_name="kronos_rank_ft", track="A_ohlcva", fold_id=fold_id_out, seed=SEED_ENSEMBLE
    )
    return out_frames, parity


def _predict_kronos_rank_tier1(
    model: KronosRankForecaster,
    panel: PanelV3,
    tok_panel: Any,
    target_scale: np.ndarray,
    eval_indices: np.ndarray,
    *,
    cfg: KronosRankConfig,
    fold_id: str,
    seed: int,
    device: torch.device,
    amp_enabled: bool,
    eval_batch_size: int = 512,
) -> pd.DataFrame:
    """Identical to ``predict_kronos_rank_to_canonical_frame`` but guarded by ``assert_tier2_sealed`` (<=20261217)."""
    from .dataset import RandomWindowSampler
    from .kronos_rank import _KronosTokenBatchLoader

    idx = np.asarray(eval_indices, dtype=np.int64)
    assert_tier2_sealed(panel.rows.iloc[idx]["stock_date_int"].to_numpy(dtype=np.int64))
    date_ids = panel.rows["stock_date_int"].to_numpy(dtype=np.int64)
    dummy_scaled = np.zeros_like(panel.target, dtype=np.float32)
    dummy_h5 = np.zeros(len(panel.rows), dtype=np.float32)
    sampler = RandomWindowSampler(len(idx), batch_size=eval_batch_size, shuffle=False, seed=seed)
    loader = _KronosTokenBatchLoader(tok_panel, dummy_scaled, dummy_h5, date_ids, idx, sampler)

    model.train(False)
    q_parts: list[np.ndarray] = []
    p_parts: list[np.ndarray] = []
    with torch.no_grad():
        for s1, s2, st, _, _, _, _, _ in loader:
            s1 = s1.to(device, non_blocking=True)
            s2 = s2.to(device, non_blocking=True)
            st = st.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model.forward_tokens(s1, s2, st)
            q_parts.append(out.quantiles.float().cpu().numpy())
            p_parts.append(out.direction_logits.float().sigmoid().cpu().numpy())

    q_scaled = np.concatenate(q_parts, axis=0).astype(np.float64)
    p_up = np.concatenate(p_parts, axis=0).astype(np.float64)
    q_full = q_scaled * target_scale.astype(np.float64)[None, :, :, None]
    if not np.isfinite(q_full).all() or not np.isfinite(p_up).all():
        raise RuntimeError(f"Non-finite Tier 1 Kronos-Rank predictions for seed={seed}")

    median = q_full[..., 1]
    preds: dict[str, np.ndarray] = {}
    for step in range(cfg.horizon):
        comps = ohlc_components(median[:, step])
        for j, field_name in enumerate(PRICE_FIELDS):
            preds[f"h{step + 1}_pred_{field_name}_log_relative"] = comps[:, j]
        preds[f"h{step + 1}_p_up"] = p_up[:, step]
        preds[f"h{step + 1}_close_q10_log_relative"] = q_full[:, step, 3, 0]
        preds[f"h{step + 1}_close_q90_log_relative"] = q_full[:, step, 3, 2]

    keys = panel.rows.iloc[idx][["stock_code", "stock_date_int"]].rename(columns={"stock_date_int": "stock_date"})
    actuals = build_actuals_dict(panel, idx, horizon=cfg.horizon)
    return make_canonical_prediction_frame(
        keys=keys,
        actuals=actuals,
        predictions=preds,
        score_primary=q_full[:, cfg.horizon - 1, 3, 1].astype(np.float64, copy=False),
        model_name=cfg.model_name,
        track=cfg.track,
        fold_id=fold_id,
        seed=int(seed),
        has_minute=False,
    )


def _run_frozen_kronos_zs_tier1(
    tier1_raw_u: pd.DataFrame,
    tier1_keys: pd.DataFrame,
    *,
    out_dir: Path,
    device: torch.device,
    fold_id_out: str = TIER1_FOLD_ID,
    resume: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run FULL zero-shot Kronos-base (32d/5s) on ALL Tier 1 as-of-t rows (zero subsampling, zero copied cols)."""
    raw_idx = build_kronos_raw_index(tier1_raw_u, horizon=HORIZON, max_date=TIER2_SEALED_AFTER_DATE)

    # Append 5 future weekday calendar dates purely for y_stamp on trailing unlabeled sessions
    # (2026-12-11 .. 2026-12-17) so kronos_zs_32d_5s scores the EXACT same 54 as-of-t dates as all other models!
    last_ts = raw_idx.calendar_ts[-1]
    extra_ts = pd.bdate_range(last_ts + pd.Timedelta(days=1), periods=HORIZON)
    ext_cal_ts = raw_idx.calendar_ts.append(extra_ts)
    ext_cal = np.concatenate([raw_idx.calendar, np.asarray([int(d.strftime("%Y%m%d")) for d in extra_ts], dtype=np.int32)])
    raw_idx.calendar = ext_cal
    raw_idx.calendar_ts = ext_cal_ts
    raw_idx.calendar_stamps = _time_stamps_array(ext_cal_ts)

    pred_df, run_meta = run_kronos_inference(
        raw_idx,
        tier1_keys,
        fold_id=fold_id_out,
        model_name="kronos_zs_32d_5s",
        out_dir=out_dir,
        lookback=LOOKBACK_DEFAULT,
        sample_count=5,
        horizon=HORIZON,
        temperature=KRONOS_DEFAULT_TEMP,
        top_k=KRONOS_DEFAULT_TOP_K,
        top_p=KRONOS_DEFAULT_TOP_P,
        clip=KRONOS_DEFAULT_CLIP,
        seed=KRONOS_DEFAULT_SEED,
        batch_size=64,
        chunk_rows=512,
        max_effective_batch=320,
        use_bf16=True,
        device=str(device),
        resume=resume,
    )
    return pred_df, run_meta


def _build_frozen_orthogonal_fusion_tier1(
    v32_df: pd.DataFrame,
    lgbm_df: pd.DataFrame,
    *,
    w_v32: float,
    w_lgbm: float,
    fold_id_out: str = TIER1_FOLD_ID,
) -> pd.DataFrame:
    """Apply V3.2's frozen fold_2026 val-locked fusion weight on Tier 1 (ZERO peeking/re-optimization!)."""
    a = v32_df.sort_values(["stock_date", "stock_code"], kind="mergesort").reset_index(drop=True)
    b = lgbm_df.sort_values(["stock_date", "stock_code"], kind="mergesort").reset_index(drop=True)
    if not (a["stock_code"].equals(b["stock_code"]) and a["stock_date"].equals(b["stock_date"])):
        raise ValueError("Key alignment mismatch building Tier 1 orthogonal fusion diagnostic")
    ra = _within_date_rank_normalize(a, "score_primary")
    rb = _within_date_rank_normalize(b, "score_primary")
    blended = float(w_v32) * ra + float(w_lgbm) * rb
    return make_canonical_prediction_frame(
        keys=a[list(KEY_COLS)],
        actuals=a[list(ACTUAL_COLS)],
        predictions={},  # Separately-labeled fusion diagnostic never fabricates OHLC/quantiles
        score_primary=blended,
        model_name="v32_lgbm_orthogonal_fusion",
        track="A_ohlcva",
        fold_id=fold_id_out,
        seed=SEED_ENSEMBLE,
        has_minute=a["has_minute"].to_numpy(dtype=bool),
    )


# ---------------------------------------------------------------------------
# 6. Full Tier 1 Pipeline: Evaluation, Bootstrap, Markdown Report & SHA256
# ---------------------------------------------------------------------------
def _fmt(v: float | None, digits: int = 4, signed: bool = True) -> str:
    if v is None or not np.isfinite(v):
        return "N/A"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def _write_tier1_markdown_report(
    scored: Mapping[str, Any],
    out_path: Path,
) -> None:
    """Generate clean, honest, fully reconciled REPORT_TIER1_HOLDOUT.md."""
    lock = scored["lock_verification"]
    adj = scored["adjustment_audit"]
    lines: list[str] = [
        "# XTAI-FM V3 Prospective Holdout Report — Option B Tier 1 (Sealed Archive Window)",
        "",
        "> **STUDY STATUS:** One-shot zero-retuning evaluation of frozen `fold_2026` models on the pre-registered **Option B Tier 1** sealed archive window (`2026-09-28 .. 2026-12-10`, **49 realizable H5 origins**; trailing `2026-12-11 .. 2026-12-17` retained in `as_of_t_eligible` with explicit `NaN` labels).",
        "> **TIER 2 SEAL STATUS:** **TIER 2 REMAINS STRICTLY SEALED** (`120` future exchange sessions strictly after `2026-12-17`, zero data read). No live trading, no execution claim, and no model retuning performed.",
        "",
        "## 1. Cryptographic Lock & Feed Continuity Verification",
        "",
        f"- **Lock Bundle SHA-256:** `{lock['tier1_lock_bundle_sha256']}` (locked at `{lock['locked_at_utc']}`, `{lock['locked_files_verified']}` files verified with `0` mismatches before reading any `> 2026-09-24` OHLC bar).",
        f"- **Single Consistent Rolling Feed:** `through_20261217/daily_history.parquet` (`sha256={adj['feed_sha256'][:16]}...`), spanning `{adj['date_span'][0]} .. {adj['date_span'][1]}` (`{adj['warmup_sessions_le_20260924']}` warm-up sessions `<= 2026-09-24` + `{adj['tier1_sessions_gt_20260924']}` post-`2026-09-24` sessions; ZERO mid-window splicing).",
        f"- **Unit & Corporate-Action Audit:** median `(amount/vol)/raw_close = {adj['unit_verification']['median_vwap_over_raw_close']:.6f}`, `0` unit anomalies, `max |close - raw_close * price_factor| = {adj['unit_verification']['max_abs_close_minus_raw_x_factor']:.3e}`. Within Tier 1 `[t, t+5]`, `panel_512_fixed` had `{adj['tier1_corporate_action_revisions']['panel_512_fixed']['rows_with_factor_change_within_h5']}` stock-origin rows with a `price_factor` revision (`expanded_1500_asof`: `{adj['tier1_corporate_action_revisions']['expanded_1500_asof']['rows_with_factor_change_within_h5']}`), all reconciled (`max return identity err = {adj['tier1_corporate_action_revisions']['panel_512_fixed']['max_adj_vs_raw_x_factor_return_err']:.2e}`).",
        "",
        "## 2. Pre-Tier-1 Historical `fold_2026` Parity Verification",
        "",
        "| Universe | Model | Rows Checked | Max Abs Diff vs Saved `fold_2026` | Tolerance | Status |",
        "|---|---|---:|---:|---:|---|",
    ]
    for uname, pmap in scored["parity_audit"].items():
        for mname, pinfo in pmap.items():
            lines.append(
                f"| `{uname}` | `{mname}` | {pinfo['rows_checked']:,} | `{pinfo['max_abs_diff']:.3e}` | `{pinfo['tolerance']:.1e}` | PASS |"
            )

    lines.append("")
    lines.append("## 3. Tier 1 Holdout Performance (`2026-09-28 .. 2026-12-10`, 49 H5 Origins)")
    lines.append("")

    for uname in ("panel_512_fixed", "expanded_1500_asof"):
        u = scored["universes"][uname]
        cov = u["coverage_summary"]
        lines.extend(
            [
                f"### 3.{1 if uname == 'panel_512_fixed' else 2} `{uname}`",
                "",
                f"- **Coverage Accounting:** `as_of_t_eligible = {cov['as_of_t_eligible_rows']:,}` across `{cov['as_of_t_sessions']}` sessions (`2026-09-28 .. 2026-12-17`), `label_evaluable = {cov['label_evaluable_rows']:,}` across **`{cov['evaluable_h5_origins']}`** H5 origins (`2026-09-28 .. 2026-12-10`), `missing_future_label = {cov['missing_future_label_rows']:,}` (trailing 5 sessions + mid-window halts), `missing_prediction = 0`, `copied_column_flags = 0`.",
                "",
                "| Model | Category | H5 Close RankIC | Next-Open RankIC | Partial IC (ctrl Rev20+Vol20) | H5 MAE (pp) | 80% Cov | Seed (7 / 19 / 37) |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in u["summary_rows"]:
            s_disp = row["per_seed_h5_ic_str"]
            lines.append(
                f"| `{row['model_name']}` | {row['category']} | {_fmt(row['h5_close_rank_ic'])} | "
                f"{_fmt(row['from_next_open_rank_ic'])} | {_fmt(row['partial_rank_ic_close'])} | "
                f"{_fmt(row['h5_close_mae_pp'], 2, False)} | {_fmt(row['interval_80_coverage'], 3, False)} | {s_disp} |"
            )

        lines.extend(
            [
                "",
                f"#### Paired Contiguous Date-Block Bootstrap Contrasts — `{uname}` (`block=10` primary, `5/20` sensitivity, `5,000` draws, seed `739`)",
                "",
                "| Contrast | Scope | Diff (A - B) | 95% CI (10d) | p (10d) | Holm Adj p | 95% CI (5d) | 95% CI (20d) |",
                "|---|---|---:|---|---:|---:|---|---|",
            ]
        )
        for c in u["paired_contrasts"]:
            b10 = c["block_10"]
            b5 = c["block_5"]
            b20 = c["block_20"]
            ph = c["holm_adj_p"]
            ph_s = f"{ph:.4f}" if ph is not None else "—"
            lines.append(
                f"| `{c['contrast_id']}` | {c['scope']} | {_fmt(b10['mean_diff'])} | "
                f"[{_fmt(b10['ci95_low'])}, {_fmt(b10['ci95_high'])}] | {b10['p_value_two_sided']:.4f} | {ph_s} | "
                f"[{_fmt(b5['ci95_low'])}, {_fmt(b5['ci95_high'])}] | [{_fmt(b20['ci95_low'])}, {_fmt(b20['ci95_high'])}] |"
            )
        lines.append("")

    lines.extend(
        [
            "## 4. Pre-Registered Promotion Gate Assessment & Limitations",
            "",
            "- **Sample-Size Caution:** Option B Tier 1 spans **49** exchange sessions (`~5` non-overlapping 10-day blocks). Statistical power for small cross-model deltas (`~0.01-0.02` RankIC) is inherently limited compared to the 120-session Tier 2 live-forward target; wide 10-day block CIs are expected and reported verbatim.",
            "- **No Execution / Live-Trading Claim:** Close-to-close and next-open RankIC measure statistical cross-sectional ranking only and do not incorporate limit-up/limit-down unfillability, transaction costs, stamp duty, or intraday slippage.",
            "- **Tier 2 Next Step:** Freeze all weights and await 120 live future sessions strictly after `2026-12-17` under independent Auditor governance.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_tier1_holdout_evaluation(
    *,
    out_dir: Path = TIER1_OUTPUT_DIR,
    lock_bundle_path: Path = TIER1_LOCK_BUNDLE_PATH,
    device_spec: str = "auto",
    resume_kronos_zs: bool = True,
) -> dict[str, Any]:
    """Execute full zero-retuning Tier 1 prospective holdout evaluation on panel_512_fixed & expanded_1500_asof."""
    t_all = time.perf_counter()
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device_spec)

    # 1. HARD GATE: Verify cryptographic pre-unseal lock bundle BEFORE touching > 2026-09-24 OHLC!
    lock_bundle, lock_report = verify_tier1_lock_bundle(lock_bundle_path)
    print(
        f"[tier1] Lock bundle verified ({lock_report['locked_files_verified']} files, 0 mismatches, "
        f"bundle_sha={lock_report['tier1_lock_bundle_sha256'][:12]}...)",
        flush=True,
    )

    # 2. Load frozen historical panels (<= 2026-09-24) to obtain exact universe memberships & fold_2026 standardizers
    hist_p512, p512_codes, _ = _load_historical_panel_cached("panel_512_fixed")
    hist_p1500, p1500_codes, _ = _load_historical_panel_cached("expanded_1500_asof")

    # 3. Unseal single consistent rolling Tier 1 feed (<= 2026-12-17; Tier 2 strictly blocked!)
    tier1_raw_all = pq.read_table(TIER1_DAILY_HISTORY_PATH).to_pandas()
    d_check = normalize_stock_date(tier1_raw_all["date" if "date" in tier1_raw_all.columns else "stock_date"])
    assert_tier2_sealed(d_check.to_numpy(dtype=np.int64))

    adj_audit = build_tier1_adjustment_audit(
        tier1_raw_all,
        p512_codes,
        p1500_codes,
        out_path=out_dir / "tier1_adjustment_audit.json",
    )
    print(
        f"[tier1] Feed & adjustment audit written: sessions={adj_audit['warmup_sessions_le_20260924']}+"
        f"{adj_audit['tier1_sessions_gt_20260924']}, vwap/raw_close={adj_audit['unit_verification']['median_vwap_over_raw_close']:.6f}",
        flush=True,
    )

    f2026 = [f for f in FROZEN_FOLDS if f["fold_id"] == "fold_2026"][0]
    v31_dir = V3_OUTPUT_ROOT / "v3_0_v3_1_official" / "v31"
    v32_models = V3_OUTPUT_ROOT / "v3_2_paper_grade" / "models"
    v32_base = V3_OUTPUT_ROOT / "v3_2_paper_grade" / "baselines_and_kronos_rank"

    fusion_locks = lock_bundle["protocol_and_decisions"]["locked_fusion_weights_fold_2026"]
    parity_audit_all: dict[str, dict[str, Any]] = {}
    universes_scored: dict[str, Any] = {}
    all_summary_rows: list[dict[str, Any]] = []
    all_contrast_rows: list[dict[str, Any]] = []

    universe_jobs = [
        ("panel_512_fixed", hist_p512, p512_codes),
        ("expanded_1500_asof", hist_p1500, p1500_codes),
    ]

    for uname, hist_panel, u_codes in universe_jobs:
        print(f"\n==================== TIER 1 EVALUATION: {uname} ====================", flush=True)
        u_dir = out_dir / uname
        pred_dir = u_dir / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        parity_audit_all[uname] = {}

        u_code_set = set(u_codes)
        raw_u = tier1_raw_all[
            normalize_stock_code(tier1_raw_all["code" if "code" in tier1_raw_all.columns else "stock_code"]).isin(u_code_set)
        ].copy()

        # Build PanelV3 and PreparedBaselinePanel strictly on this single consistent rolling feed
        t1_panel = prepare_panel_v3(raw_u, horizon=HORIZON, end_date=TIER2_SEALED_AFTER_DATE, stock_codes=u_codes)
        assert_tier2_sealed(t1_panel.rows["stock_date_int"].to_numpy(dtype=np.int64))
        t1_dates = t1_panel.rows["stock_date_int"].to_numpy(dtype=np.int32)
        t1_age = t1_panel.rows["segment_age"].to_numpy(dtype=np.int64)
        t1_asof_idx = np.flatnonzero(
            (t1_dates >= TIER1_START_DATE) & (t1_dates <= TIER1_LAST_SESSION_DATE) & (t1_age >= (LOOKBACK_DEFAULT - 1))
        )
        t1_keys_df = (
            t1_panel.rows.iloc[t1_asof_idx][["stock_code", "stock_date_int"]]
            .rename(columns={"stock_date_int": "stock_date"})
            .sort_values(["stock_date", "stock_code"], kind="mergesort")
            .reset_index(drop=True)
        )

        t1_bpanel = build_track_a_panel(raw_u, horizon=HORIZON, include_patterns=False)
        bp_dates = t1_bpanel.keys["stock_date"].to_numpy(dtype=np.int32)
        bp_age = t1_bpanel.keys["segment_age"].to_numpy(dtype=np.int32)
        bp_t1_mask = (bp_dates >= TIER1_START_DATE) & (bp_dates <= TIER1_LAST_SESSION_DATE) & (bp_age >= (LOOKBACK_DEFAULT - 1))

        # Verify exact key match between PanelV3 and PreparedBaselinePanel on Tier 1
        bp_keys = (
            t1_bpanel.keys.iloc[np.flatnonzero(bp_t1_mask)][list(KEY_COLS)]
            .sort_values(["stock_date", "stock_code"], kind="mergesort")
            .reset_index(drop=True)
        )
        assert bp_keys["stock_code"].equals(t1_keys_df["stock_code"]) and bp_keys["stock_date"].equals(
            t1_keys_df["stock_date"]
        ), f"Tier 1 key mismatch between PanelV3 ({len(t1_keys_df)}) and BaselinePanel ({len(bp_keys)})!"

        hist_splits = split_windows_v3(
            hist_panel,
            lookback=LOOKBACK_DEFAULT,
            train_end=f2026["train_end"],
            valid_end=f2026["valid_end"],
            test_end=f2026["test_end"],
        )

        all_frames: dict[str, pd.DataFrame] = {}  # primary ensemble / deterministic frames
        seed_frames_by_model: dict[str, dict[int, pd.DataFrame]] = {}

        # A. Simple strictly causal factors (prev_close_flat, reversal1/5/20, lowvol20)
        sf_dict = build_simple_factor_predictions(t1_bpanel, bp_t1_mask, fold_id=TIER1_FOLD_ID, factors=SIMPLE_FACTOR_NAMES)
        for fname, fdf in sf_dict.items():
            all_frames[fname] = fdf
            write_prediction_parquet(fdf, pred_dir / f"{fname}__{TIER1_FOLD_ID}__det.parquet")

        # B. Frozen Ridge & LGBMRanker (deterministic fold_2026 refit + MANDATORY <=1e-6 parity gate!)
        tab_out, tab_parity = fit_frozen_tabular_and_verify_parity(
            uname, lock_bundle=lock_bundle, tier1_bpanel=t1_bpanel, tier1_mask=bp_t1_mask, fold_id_out=TIER1_FOLD_ID
        )
        parity_audit_all[uname].update(tab_parity)
        all_frames["ridge"] = tab_out["ridge"]
        write_prediction_parquet(tab_out["ridge"], pred_dir / f"ridge__{TIER1_FOLD_ID}__det.parquet")
        all_frames["lgbm_selected"] = tab_out["lgbm_selected"]
        write_prediction_parquet(tab_out["lgbm_selected"], pred_dir / f"lgbm_selected__{TIER1_FOLD_ID}__ensemble.parquet")
        seed_frames_by_model["lgbm_selected"] = {}
        for s in TRAIN_SEEDS:
            sf_s = tab_out[f"lgbm_selected__seed{s}"]
            seed_frames_by_model["lgbm_selected"][s] = sf_s
            write_prediction_parquet(sf_s, pred_dir / f"lgbm_selected__{TIER1_FOLD_ID}__seed{s}.parquet")

        # C. Frozen V3.2 Cross-Sectional Models
        hist_cs_ctx = compute_causal_cross_sectional_context(hist_panel)
        t1_cs_ctx = compute_causal_cross_sectional_context(t1_panel)
        ckpts_u = lock_bundle["frozen_fold_2026_checkpoints"][uname]
        v32_arms = ("v32_cs_attn", "v32_cs_context", "v32_full") if uname == "panel_512_fixed" else ("v32_cs_attn",)
        v32_subdir = "panel512" if uname == "panel_512_fixed" else "expanded1500"

        for arm in v32_arms:
            saved_p = v32_models / v32_subdir / "predictions" / f"{arm}__fold_2026__ensemble_test.parquet"
            arm_out, arm_par = _run_frozen_v32_arm(
                arm,
                ckpt_group=ckpts_u[arm],
                hist_panel=hist_panel,
                hist_cs_ctx=hist_cs_ctx,
                hist_splits=hist_splits,
                tier1_panel=t1_panel,
                tier1_cs_ctx=t1_cs_ctx,
                tier1_asof_indices=t1_asof_idx,
                saved_fold2026_test_path=saved_p,
                device=dev,
            )
            parity_audit_all[uname][arm] = arm_par
            all_frames[arm] = arm_out[arm]
            write_prediction_parquet(arm_out[arm], pred_dir / f"{arm}__{TIER1_FOLD_ID}__ensemble.parquet")
            seed_frames_by_model[arm] = {}
            for s in TRAIN_SEEDS:
                seed_frames_by_model[arm][s] = arm_out[f"{arm}__seed{s}"]
                write_prediction_parquet(arm_out[f"{arm}__seed{s}"], pred_dir / f"{arm}__{TIER1_FOLD_ID}__seed{s}.parquet")

        del hist_cs_ctx, t1_cs_ctx

        # D. Frozen V3.1 R1 (locked for BOTH panel_512_fixed and expanded_1500_asof!)
        r1_sub = "panel512" if uname == "panel_512_fixed" else "expanded_1500"
        r1_saved = v31_dir / r1_sub / "predictions" / "r1_date_ranking__fold_2026__ensemble_test.parquet"
        r1_out, r1_par = _run_frozen_r1(
            ckpt_group=ckpts_u["r1_date_ranking"],
            hist_panel=hist_panel,
            hist_splits=hist_splits,
            tier1_panel=t1_panel,
            tier1_asof_indices=t1_asof_idx,
            saved_fold2026_test_path=r1_saved,
            device=dev,
        )
        parity_audit_all[uname]["r1_date_ranking"] = r1_par
        all_frames["r1_date_ranking"] = r1_out["r1_date_ranking"]
        write_prediction_parquet(r1_out["r1_date_ranking"], pred_dir / f"r1_date_ranking__{TIER1_FOLD_ID}__ensemble.parquet")
        seed_frames_by_model["r1_date_ranking"] = {}
        for s in TRAIN_SEEDS:
            seed_frames_by_model["r1_date_ranking"][s] = r1_out[f"r1_date_ranking__seed{s}"]
            write_prediction_parquet(r1_out[f"r1_date_ranking__seed{s}"], pred_dir / f"r1_date_ranking__{TIER1_FOLD_ID}__seed{s}.parquet")

        # E. Frozen panel_512_fixed Academic Baselines + Kronos-Rank FT + FULL Zero-Shot Kronos
        kronos_zs_meta: dict[str, Any] | None = None
        if uname == "panel_512_fixed":
            for ac_name in ("dlinear_rank", "patchtst_rank"):
                ac_saved = v32_base / "academic_baselines" / "panel_512_fixed" / "fold_2026" / "predictions" / f"{ac_name}__fold_2026__ensemble_test.parquet"
                ac_out, ac_par = _run_frozen_academic(
                    ac_name,
                    ckpt_group=ckpts_u[ac_name],
                    hist_panel=hist_panel,
                    hist_splits=hist_splits,
                    tier1_panel=t1_panel,
                    tier1_asof_indices=t1_asof_idx,
                    saved_fold2026_test_path=ac_saved,
                    device=dev,
                )
                parity_audit_all[uname][ac_name] = ac_par
                all_frames[ac_name] = ac_out[ac_name]
                write_prediction_parquet(ac_out[ac_name], pred_dir / f"{ac_name}__{TIER1_FOLD_ID}__ensemble.parquet")
                seed_frames_by_model[ac_name] = {}
                for s in TRAIN_SEEDS:
                    seed_frames_by_model[ac_name][s] = ac_out[f"{ac_name}__seed{s}"]
                    write_prediction_parquet(ac_out[f"{ac_name}__seed{s}"], pred_dir / f"{ac_name}__{TIER1_FOLD_ID}__seed{s}.parquet")

            kr_saved = v32_base / "kronos_rank_ft" / "panel_512_fixed" / "fold_2026" / "predictions" / "kronos_rank_ft__fold_2026__ensemble_test.parquet"
            kr_out, kr_par = _run_frozen_kronos_rank(
                ckpt_group=ckpts_u["kronos_rank_ft"],
                hist_panel=hist_panel,
                hist_splits=hist_splits,
                tier1_panel=t1_panel,
                tier1_asof_indices=t1_asof_idx,
                saved_fold2026_test_path=kr_saved,
                device=dev,
            )
            parity_audit_all[uname]["kronos_rank_ft"] = kr_par
            all_frames["kronos_rank_ft"] = kr_out["kronos_rank_ft"]
            write_prediction_parquet(kr_out["kronos_rank_ft"], pred_dir / f"kronos_rank_ft__{TIER1_FOLD_ID}__ensemble.parquet")
            seed_frames_by_model["kronos_rank_ft"] = {}
            for s in TRAIN_SEEDS:
                seed_frames_by_model["kronos_rank_ft"][s] = kr_out[f"kronos_rank_ft__seed{s}"]
                write_prediction_parquet(kr_out[f"kronos_rank_ft__seed{s}"], pred_dir / f"kronos_rank_ft__{TIER1_FOLD_ID}__seed{s}.parquet")

            print(f"  [kronos_zs_32d_5s] Running FULL zero-shot Kronos on ALL {len(t1_keys_df):,} Tier 1 rows...", flush=True)
            kzs_df, kronos_zs_meta = _run_frozen_kronos_zs_tier1(
                raw_u, t1_keys_df, out_dir=u_dir / "kronos_zs_32d_5s", device=dev, fold_id_out=TIER1_FOLD_ID, resume=resume_kronos_zs
            )
            all_frames["kronos_zs_32d_5s"] = kzs_df
            write_prediction_parquet(kzs_df, pred_dir / f"kronos_zs_32d_5s__{TIER1_FOLD_ID}__det.parquet")

        # F. Separately-Labeled Orthogonal Fusion Diagnostic (frozen V3.2 fold_2026 blend weight, ZERO peeking!)
        fw = fusion_locks[uname]
        fus_df = _build_frozen_orthogonal_fusion_tier1(
            all_frames["v32_cs_attn"],
            all_frames["lgbm_selected"],
            w_v32=float(fw["weight_v32"]),
            w_lgbm=float(fw["weight_lgbm"]),
            fold_id_out=TIER1_FOLD_ID,
        )
        all_frames["v32_lgbm_orthogonal_fusion"] = fus_df
        write_prediction_parquet(fus_df, pred_dir / f"v32_lgbm_orthogonal_fusion__{TIER1_FOLD_ID}__diag.parquet")

        # G. Cross-Model Integrity Verification (exact common keys, 0 copied columns, 0 GT mismatches!)
        xint = verify_cross_model_integrity(all_frames, require_exact_keys=True, strict_schema=True, raise_on_error=True)
        print(
            f"  [INTEGRITY PASS] {uname}: models={len(all_frames)}, common_keys={xint['common_key_rows']:,}, "
            f"copied_flags={len(xint['copied_column_check'].get('flagged', xint['copied_column_check'].get('flagged_pairs', [])))}",
            flush=True,
        )

        # H. Full Scoring & Secondary Metrics
        controls = all_frames["reversal20"][["stock_code", "stock_date", "score_primary"]].rename(
            columns={"score_primary": "reversal20"}
        ).merge(
            all_frames["lowvol20"][["stock_code", "stock_date", "score_primary"]].rename(columns={"score_primary": "lowvol20"}),
            on=["stock_code", "stock_date"],
            how="inner",
        )

        category_map = {
            "v32_cs_attn": "v32_primary_winner",
            "v32_cs_context": "v32_ablation",
            "v32_full": "v32_ablation",
            "r1_date_ranking": "v31_ssm_comparator",
            "lgbm_selected": "tabular_gbdt",
            "ridge": "tabular_linear",
            "dlinear_rank": "academic_sequence",
            "patchtst_rank": "academic_sequence",
            "kronos_rank_ft": "equal_obj_fm",
            "kronos_zs_32d_5s": "zero_shot_fm",
            "reversal20": "simple_factor",
            "reversal5": "simple_factor",
            "reversal1": "simple_factor",
            "lowvol20": "simple_factor",
            "prev_close_flat": "error_baseline_only",
            "v32_lgbm_orthogonal_fusion": "ensemble_diagnostic_only",
        }
        model_order = [m for m in category_map if m in all_frames]
        ev_full: dict[str, Any] = {}
        ev_clean: dict[str, Any] = {}
        u_summary_rows: list[dict[str, Any]] = []

        for mname in model_order:
            df_m = all_frames[mname]
            ev = evaluate_predictions(df_m, controls_df=controls, min_stocks_per_day=MIN_STOCKS_PER_DAY)
            ev_full[mname] = ev
            ev_clean[mname] = strip_private_frames(ev)

            # Per-seed H5 close RankIC breakdown
            per_seed_ics: dict[str, float | None] = {}
            if mname in seed_frames_by_model:
                for s in TRAIN_SEEDS:
                    ev_s = evaluate_predictions(seed_frames_by_model[mname][s], min_stocks_per_day=MIN_STOCKS_PER_DAY)
                    per_seed_ics[str(s)] = ev_s["primary_rank_ic"]["mean_rank_ic"]
                ev_clean[mname]["per_seed_h5_close_rank_ic"] = per_seed_ics
                per_seed_str = " / ".join(_fmt(per_seed_ics[str(s)]) for s in TRAIN_SEEDS)
            else:
                per_seed_str = "deterministic" if mname != "v32_lgbm_orthogonal_fusion" else f"w={fw['weight_v32']:.1f}/{fw['weight_lgbm']:.1f}"

            h5 = ev["horizons"][-1]
            b10_ci = (ev.get("primary_rank_ic_bootstrap") or {}).get("10") or {}
            row_d = {
                "universe": uname,
                "fold_id": TIER1_FOLD_ID,
                "model_name": mname,
                "category": category_map[mname],
                "is_ensemble_diagnostic": mname == "v32_lgbm_orthogonal_fusion",
                "as_of_t_rows": ev["coverage"]["total_predicted_rows"],
                "label_evaluable_rows": ev["coverage"]["label_evaluable_rows"],
                "missing_future_label_rows": ev["coverage"]["missing_label_rows"],
                "valid_ic_dates": ev["primary_rank_ic"]["valid_ic_dates"],
                "constant_score_days": ev["primary_rank_ic"]["constant_score_days"],
                "h5_close_rank_ic": ev["primary_rank_ic"]["mean_rank_ic"],
                "h5_close_rank_ic_ci10_low": b10_ci.get("ci95_low"),
                "h5_close_rank_ic_ci10_high": b10_ci.get("ci95_high"),
                "from_next_open_rank_ic": ev["from_next_open_rank_ic"]["mean_rank_ic"],
                "partial_rank_ic_close": (ev.get("partial_rank_ic_close") or {}).get("mean_partial_rank_ic"),
                "h1_close_rank_ic": ev["horizons"][0].get("close_pred_rank_ic"),
                "h2_close_rank_ic": ev["horizons"][1].get("close_pred_rank_ic"),
                "h3_close_rank_ic": ev["horizons"][2].get("close_pred_rank_ic"),
                "h4_close_rank_ic": ev["horizons"][3].get("close_pred_rank_ic"),
                "p_up_rank_ic": h5.get("p_up_rank_ic"),
                "nonflat_bal_acc": h5.get("nonflat_balanced_accuracy"),
                "h5_close_mae_pp": h5.get("close_mae_pp"),
                "h5_close_rmse_pp": h5.get("close_rmse_pp"),
                "ohlc_path_mae_pp": (ev.get("ohlc_path_summary") or {}).get("mean_ohlc_mae_pp"),
                "interval_80_coverage": h5.get("interval_80_coverage"),
                "interval_80_width_pp": h5.get("interval_80_width_pp"),
                "per_seed_h5_ic_str": per_seed_str,
            }
            u_summary_rows.append(row_d)
            all_summary_rows.append(row_d)
            print(
                f"  {mname:28s} | H5_IC={_fmt(row_d['h5_close_rank_ic'])} "
                f"| Open_IC={_fmt(row_d['from_next_open_rank_ic'])} "
                f"| Part_IC={_fmt(row_d['partial_rank_ic_close'])} "
                f"| MAE={_fmt(row_d['h5_close_mae_pp'], 2, False)}pp | seeds={per_seed_str}",
                flush=True,
            )

        # I. Pre-Registered Paired Contiguous Date-Block Bootstrap Contrasts (block=10 primary, 5 & 20 sensitivity)
        if uname == "panel_512_fixed":
            contrast_specs = [
                ("v32_cs_attn_vs_r1_date_ranking", "v32_cs_attn", "r1_date_ranking", "primary_single_model"),
                ("v32_cs_attn_vs_lgbm_selected", "v32_cs_attn", "lgbm_selected", "primary_single_model"),
                ("v32_cs_attn_vs_kronos_rank_ft", "v32_cs_attn", "kronos_rank_ft", "primary_equal_objective"),
                ("r1_date_ranking_vs_kronos_rank_ft", "r1_date_ranking", "kronos_rank_ft", "primary_equal_objective"),
                ("v32_cs_context_vs_r1_date_ranking", "v32_cs_context", "r1_date_ranking", "component_ablation"),
                ("v32_cs_attn_vs_v32_cs_context", "v32_cs_attn", "v32_cs_context", "component_ablation"),
                ("v32_full_vs_v32_cs_attn", "v32_full", "v32_cs_attn", "component_ablation"),
                ("v32_full_vs_r1_date_ranking", "v32_full", "r1_date_ranking", "component_ablation"),
                ("v32_cs_attn_vs_dlinear_rank", "v32_cs_attn", "dlinear_rank", "holm_secondary_family"),
                ("v32_cs_attn_vs_patchtst_rank", "v32_cs_attn", "patchtst_rank", "holm_secondary_family"),
                ("v32_cs_attn_vs_kronos_zs_32d_5s", "v32_cs_attn", "kronos_zs_32d_5s", "holm_secondary_family"),
                ("v32_cs_attn_vs_reversal20", "v32_cs_attn", "reversal20", "holm_secondary_family"),
                ("v32_cs_attn_vs_lowvol20", "v32_cs_attn", "lowvol20", "holm_secondary_family"),
                ("v32_cs_attn_vs_ridge", "v32_cs_attn", "ridge", "holm_secondary_family"),
                ("kronos_rank_ft_vs_kronos_zs_32d_5s", "kronos_rank_ft", "kronos_zs_32d_5s", "holm_secondary_family"),
                ("r1_date_ranking_vs_kronos_zs_32d_5s", "r1_date_ranking", "kronos_zs_32d_5s", "holm_secondary_family"),
                ("fusion_vs_v32_cs_attn", "v32_lgbm_orthogonal_fusion", "v32_cs_attn", "ensemble_diagnostic_only"),
                ("fusion_vs_lgbm_selected", "v32_lgbm_orthogonal_fusion", "lgbm_selected", "ensemble_diagnostic_only"),
            ]
        else:
            contrast_specs = [
                ("v32_cs_attn_vs_r1_date_ranking", "v32_cs_attn", "r1_date_ranking", "primary_single_model"),
                ("v32_cs_attn_vs_lgbm_selected", "v32_cs_attn", "lgbm_selected", "primary_single_model"),
                ("v32_cs_attn_vs_ridge", "v32_cs_attn", "ridge", "holm_secondary_family"),
                ("v32_cs_attn_vs_reversal20", "v32_cs_attn", "reversal20", "holm_secondary_family"),
                ("v32_cs_attn_vs_lowvol20", "v32_cs_attn", "lowvol20", "holm_secondary_family"),
                ("fusion_vs_v32_cs_attn", "v32_lgbm_orthogonal_fusion", "v32_cs_attn", "ensemble_diagnostic_only"),
                ("fusion_vs_lgbm_selected", "v32_lgbm_orthogonal_fusion", "lgbm_selected", "ensemble_diagnostic_only"),
            ]

        u_contrasts: list[dict[str, Any]] = []
        holm_p_map: dict[str, float | None] = {}
        for cid, ma, mb, scope in contrast_specs:
            da = ev_full[ma]["_daily_primary"]
            db = ev_full[mb]["_daily_primary"]
            b10 = paired_block_bootstrap(da, db, block_size=BOOTSTRAP_PRIMARY_BLOCK, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, fold_id=TIER1_FOLD_ID)
            b5 = paired_block_bootstrap(da, db, block_size=5, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, fold_id=TIER1_FOLD_ID)
            b20 = paired_block_bootstrap(da, db, block_size=20, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, fold_id=TIER1_FOLD_ID)
            entry = {
                "universe": uname,
                "fold_id": TIER1_FOLD_ID,
                "contrast_id": cid,
                "model_a": ma,
                "model_b": mb,
                "scope": scope,
                "block_10": b10,
                "block_5": b5,
                "block_20": b20,
                "holm_adj_p": None,
                "holm_reject_005": None,
            }
            u_contrasts.append(entry)
            if scope == "holm_secondary_family":
                holm_p_map[cid] = b10["p_value_two_sided"]

        hb = holm_bonferroni(holm_p_map, alpha=0.05) if holm_p_map else {}
        for c in u_contrasts:
            if c["contrast_id"] in hb:
                c["holm_adj_p"] = hb[c["contrast_id"]]["adj_p"]
                c["holm_reject_005"] = hb[c["contrast_id"]]["reject_alpha_005"]
            b10 = c["block_10"]
            all_contrast_rows.append(
                {
                    "universe": uname,
                    "fold_id": TIER1_FOLD_ID,
                    "contrast_id": c["contrast_id"],
                    "model_a": c["model_a"],
                    "model_b": c["model_b"],
                    "scope": c["scope"],
                    "n_common_dates": b10["n_days"],
                    "mean_a": b10["mean_a"],
                    "mean_b": b10["mean_b"],
                    "mean_diff": b10["mean_diff"],
                    "ci10_low": b10["ci95_low"],
                    "ci10_high": b10["ci95_high"],
                    "p10_two_sided": b10["p_value_two_sided"],
                    "holm_adj_p": c["holm_adj_p"],
                    "holm_reject_005": c["holm_reject_005"],
                    "ci5_low": c["block_5"]["ci95_low"],
                    "ci5_high": c["block_5"]["ci95_high"],
                    "p5_two_sided": c["block_5"]["p_value_two_sided"],
                    "ci20_low": c["block_20"]["ci95_low"],
                    "ci20_high": c["block_20"]["ci95_high"],
                    "p20_two_sided": c["block_20"]["p_value_two_sided"],
                }
            )
            ph_s = f"{c['holm_adj_p']:.4f}" if c["holm_adj_p"] is not None else "N/A"
            print(
                f"  CONTRAST {c['contrast_id']:38s} [{c['scope'][:12]:12s}]: "
                f"diff={_fmt(b10['mean_diff'])} 95%CI10=[{_fmt(b10['ci95_low'])}, {_fmt(b10['ci95_high'])}] "
                f"p10={b10['p_value_two_sided']:.4f} p_holm={ph_s}",
                flush=True,
            )

        ref_ev = ev_clean["v32_cs_attn"]
        cov_sum = {
            "as_of_t_eligible_rows": int(len(t1_keys_df)),
            "as_of_t_sessions": int(t1_keys_df["stock_date"].nunique()),
            "as_of_t_date_span": [int(t1_keys_df["stock_date"].min()), int(t1_keys_df["stock_date"].max())],
            "label_evaluable_rows": int(ref_ev["coverage"]["label_evaluable_rows"]),
            "evaluable_h5_origins": int(ref_ev["primary_rank_ic"]["valid_ic_dates"]),
            "missing_future_label_rows": int(ref_ev["coverage"]["missing_label_rows"]),
            "unique_stocks_active": int(t1_keys_df["stock_code"].nunique()),
        }
        assert cov_sum["evaluable_h5_origins"] == TIER1_EXPECTED_H5_ORIGINS, (
            f"Expected {TIER1_EXPECTED_H5_ORIGINS} H5 origins for {uname}, got {cov_sum['evaluable_h5_origins']}"
        )

        universes_scored[uname] = {
            "universe_code_count_frozen_asof": int(len(u_codes)),
            "coverage_summary": cov_sum,
            "fusion_locked_weights": fw,
            "kronos_zs_meta": kronos_zs_meta,
            "cross_model_integrity": xint,
            "metrics_by_model": ev_clean,
            "summary_rows": u_summary_rows,
            "paired_contrasts": u_contrasts,
        }

    # 4. Workspace & Prior Run Invariance Verification
    main_git = git_snapshot(MAIN_REPO_ROOT)
    wt_git = git_snapshot(WORKTREE_ROOT)
    prior_ok = {d: (V3_OUTPUT_ROOT / d / "SHA256.txt").is_file() for d in (*IMMUTABLE_PRIOR_RUN_DIRS, "v3_2_paper_grade")}
    if main_git["status_sha256"] != "1fa11c07d6574951f13a8b56a9c3e90c4163bc34d69b27366fcc4136974bed54":
        raise RuntimeError(f"Main repo local_data drifted: {main_git}")

    write_json(out_dir / "tier1_parity_audit.json", parity_audit_all)
    pd.DataFrame(all_summary_rows).to_csv(out_dir / "tier1_summary.csv", index=False)
    pd.DataFrame(all_contrast_rows).to_csv(out_dir / "tier1_paired_contrasts.csv", index=False)

    scored_payload = {
        "suite": "xtai_fm_v3_tier1_prospective_holdout_option_b",
        "fold_id": TIER1_FOLD_ID,
        "tier2_sealed": True,
        "tier2_sealed_after_date": TIER2_SEALED_AFTER_DATE,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "device": str(dev),
        "lock_verification": lock_report,
        "adjustment_audit": adj_audit,
        "parity_audit": parity_audit_all,
        "universes": universes_scored,
        "workspace_integrity": {
            "main_repo_git": main_git,
            "main_repo_matches_baseline": True,
            "worktree_git": wt_git,
            "prior_run_manifests_present": prior_ok,
        },
    }
    write_json(out_dir / "tier1_scored.json", scored_payload)
    _write_tier1_markdown_report(scored_payload, out_dir / "REPORT_TIER1_HOLDOUT.md")

    # 5. Write SHA256.txt hashing EVERY file under v3_3_tier1_holdout/ (leaving tier1_lock_bundle.json & tier1_lock_SHA256.txt untouched!)
    sha_path = out_dir / "SHA256.txt"
    files_to_hash = sorted(
        [p for p in out_dir.rglob("*") if p.is_file() and p.resolve() != sha_path.resolve()],
        key=lambda p: p.relative_to(out_dir).as_posix(),
    )
    sha_lines = [f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in files_to_hash]
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"\n[tier1] COMPLETE in {scored_payload['total_elapsed_seconds']:.1f}s | SHA256.txt hashed {len(sha_lines)} files -> {sha_path}", flush=True)
    return scored_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run frozen zero-retuning Tier 1 prospective holdout evaluation (Option B).")
    parser.add_argument("--out-dir", type=Path, default=TIER1_OUTPUT_DIR)
    parser.add_argument("--lock-bundle", type=Path, default=TIER1_LOCK_BUNDLE_PATH)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-resume-kronos", action="store_true")
    args = parser.parse_args(argv)
    run_tier1_holdout_evaluation(
        out_dir=args.out_dir,
        lock_bundle_path=args.lock_bundle,
        device_spec=args.device,
        resume_kronos_zs=not args.no_resume_kronos,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
