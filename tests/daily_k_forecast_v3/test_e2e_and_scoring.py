"""Scoring integrity, shuffle invariance, copied-column rejection, and REAL-DATA end-to-end tests.

Covers Task Section 6 Item 5:
1. Shuffling prediction Parquet rows leaves ALL metrics (primary, from_next_open, H1..H5,
   OHLC path, intervals, breakdowns, partial RankIC, paired bootstrap) invariant.
2. Missing rows, extra rows, corrupted ground truth, and copied/inherited Kronos quantile columns
   are detected and rejected — including a live forensic check on frozen V2 Kronos vs SSM Parquets!
3. Real-data small-sample end-to-end test (subset of REAL mf_panel_96.parquet & mf_features_96.parquet ->
   prepare_panel_v3 -> train R0/R1/R2/R3 + B2/B3 -> write canonical Parquets -> independent rescore
   against raw panel, ZERO mocks!).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from daily_k_forecast_v3.baselines import compute_causal_simple_factors
from daily_k_forecast_v3.config import (
    ACTUAL_COLS,
    KEY_COLS,
    MF_FEATURES_96_PATH,
    MF_H5_FROZEN_DIR,
    MF_PANEL_96_PATH,
    PRED_Q10_COLS,
    PRED_Q90_COLS,
    PRICE_FIELDS,
    make_canonical_prediction_frame,
    normalize_stock_code,
    normalize_stock_date,
    validate_prediction_schema,
    write_prediction_parquet,
)
from daily_k_forecast_v3.dataset import (
    INTRADAY_FREQUENCIES,
    load_minute_sidecar_v3,
    prepare_panel_v3,
    split_windows_v3,
)
from daily_k_forecast_v3.kronos_eval import trajectories_to_canonical_arrays
from daily_k_forecast_v3.metrics import (
    detect_copied_prediction_columns,
    evaluate_model_suite,
    evaluate_predictions,
    paired_contrast_from_frames,
    recompute_actuals_from_raw_panel,
    strip_private_frames,
    verify_cross_model_integrity,
    verify_ground_truth_against_panel,
    verify_shuffle_invariance,
)
from daily_k_forecast_v3.report import generate_final_report, score_prediction_suite
from daily_k_forecast_v3.train import TrainConfigV3, run_v31_ablation_fold, train_single_seed


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_synthetic_panel_and_preds(
    n_days: int = 25,
    n_stocks: int = 35,
    seed: int = 314,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a raw daily panel plus two valid independent canonical prediction DataFrames."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-05", periods=n_days + 6)
    date_ints = np.array([int(d.strftime("%Y%m%d")) for d in dates], dtype=np.int32)

    raw_parts = []
    for s in range(n_stocks):
        code = f"{s + 1:06d}"
        close = 20.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=len(dates))))
        op = close * np.exp(rng.normal(0.0, 0.004, size=len(dates)))
        hi = np.maximum(op, close) * 1.012
        lo = np.minimum(op, close) * 0.988
        vol = rng.uniform(4e5, 2e6, size=len(dates))
        raw_parts.append(
            pd.DataFrame(
                {
                    "code": code,
                    "date": date_ints,
                    "open": op,
                    "high": hi,
                    "low": lo,
                    "close": close,
                    "physical_volume": vol,
                    "amount": vol * close,
                    "price_comparable": True,
                    "trading_valid": True,
                }
            )
        )
    raw_panel = pd.concat(raw_parts, ignore_index=True)
    actuals_all = recompute_actuals_from_raw_panel(raw_panel, horizon=5)

    # Eval dates = first n_days (all have valid h1..h5 actuals)
    eval_dates = set(date_ints[:n_days].tolist())
    sub = actuals_all[actuals_all["stock_date"].isin(eval_dates)].reset_index(drop=True)
    n = len(sub)

    def _build_model_frame(name: str, noise_seed: int) -> pd.DataFrame:
        r = np.random.default_rng(noise_seed)
        preds = {}
        for h in range(1, 6):
            base = sub[f"h{h}_actual_close_log_relative"].to_numpy() * 0.3 + r.normal(0.0, 0.02, size=n)
            preds[f"h{h}_pred_open_log_relative"] = base * 0.4 + r.normal(0.0, 0.005, size=n)
            preds[f"h{h}_pred_high_log_relative"] = np.maximum(preds[f"h{h}_pred_open_log_relative"], base) + np.abs(r.normal(0.01, 0.003, size=n))
            preds[f"h{h}_pred_low_log_relative"] = np.minimum(preds[f"h{h}_pred_open_log_relative"], base) - np.abs(r.normal(0.01, 0.003, size=n))
            preds[f"h{h}_pred_close_log_relative"] = base
            preds[f"h{h}_p_up"] = 1.0 / (1.0 + np.exp(-base * 15.0))
            preds[f"h{h}_close_q10_log_relative"] = base - 0.04
            preds[f"h{h}_close_q90_log_relative"] = base + 0.04
        hm = (r.random(n) < 0.6)
        return make_canonical_prediction_frame(
            keys=sub[list(KEY_COLS)],
            actuals=sub[list(ACTUAL_COLS)],
            predictions=preds,
            score_primary=preds["h5_pred_close_log_relative"],
            model_name=name,
            track="A_ohlcva",
            fold_id="fold_test",
            seed=7,
            has_minute=hm,
        )

    df_a = _build_model_frame("model_ssm", 1001)
    df_b = _build_model_frame("model_kronos", 2002)
    controls_df = sub[list(KEY_COLS)].copy()
    controls_df["reversal20"] = rng.normal(0.0, 0.05, size=n)
    controls_df["lowvol20"] = -np.abs(rng.normal(0.02, 0.005, size=n))
    return raw_panel, df_a, df_b, controls_df


def _assert_nested_metrics_equal(a: object, b: object, atol: float = 1e-12, path: str = "root") -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a.keys()) == set(b.keys()), f"Key mismatch at {path}"
        for k in a:
            _assert_nested_metrics_equal(a[k], b[k], atol=atol, path=f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), f"List len mismatch at {path}"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_nested_metrics_equal(x, y, atol=atol, path=f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert float(a) == pytest.approx(float(b), abs=atol, rel=1e-12), f"Float mismatch at {path}: {a} vs {b}"
    else:
        assert a == b, f"Value mismatch at {path}: {a!r} vs {b!r}"


# ---------------------------------------------------------------------------
# 1. Row-Shuffle Invariance Across ALL Metrics & Paired Contrasts
# ---------------------------------------------------------------------------
def test_shuffling_prediction_parquet_rows_leaves_all_metrics_invariant(tmp_path: Path) -> None:
    """Write canonical Parquets, shuffle rows randomly, and assert EVERY metric & bootstrap CI is invariant."""
    _, df_a, df_b, controls_df = _make_synthetic_panel_and_preds(n_days=20, n_stocks=35, seed=314)
    p_a = tmp_path / "model_a.parquet"
    p_b = tmp_path / "model_b.parquet"
    write_prediction_parquet(df_a, p_a)
    write_prediction_parquet(df_b, p_b)

    read_a = pd.read_parquet(p_a)
    read_b = pd.read_parquet(p_b)
    rng = np.random.default_rng(98765)
    shuf_a = read_a.iloc[rng.permutation(len(read_a))].reset_index(drop=True)
    shuf_b = read_b.iloc[rng.permutation(len(read_b))].reset_index(drop=True)
    shuf_ctrl = controls_df.iloc[rng.permutation(len(controls_df))].reset_index(drop=True)

    # Built-in helper passes
    assert verify_shuffle_invariance(read_a, min_stocks_per_day=30)["passed"] is True

    # Full deep recursive check across EVERY field of evaluate_predictions (including horizons, OHLC path, breakdowns, strata, partial)
    ev_orig = strip_private_frames(evaluate_predictions(read_a, controls_df=controls_df, min_stocks_per_day=30, n_draws=500))
    ev_shuf = strip_private_frames(evaluate_predictions(shuf_a, controls_df=shuf_ctrl, min_stocks_per_day=30, n_draws=500))
    _assert_nested_metrics_equal(ev_orig, ev_shuf, atol=1e-12)

    # Paired bootstrap contrast MUST also be invariant to independent shuffling of both frames
    c_orig = paired_contrast_from_frames(read_a, read_b, min_stocks_per_day=30, n_draws=500, seed=739)
    c_shuf = paired_contrast_from_frames(shuf_a, shuf_b, min_stocks_per_day=30, n_draws=500, seed=739)
    _assert_nested_metrics_equal(c_orig, c_shuf, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Integrity Rejection: Missing Rows, Extra Rows, Corrupted Truth, Copied Quantiles
# ---------------------------------------------------------------------------
def test_missing_extra_corrupted_truth_and_copied_kronos_quantiles_are_rejected() -> None:
    """Every integrity violation MUST be explicitly detected and rejected."""
    raw_panel, df_ssm, df_kronos, _ = _make_synthetic_panel_and_preds(n_days=12, n_stocks=32, seed=415)
    ref_keys = df_ssm[list(KEY_COLS)].copy()

    # Baseline clean check PASSES (GREEN)
    clean_rep = verify_cross_model_integrity(
        {"ssm": df_ssm, "kronos": df_kronos},
        reference_keys=ref_keys,
        raw_panel=raw_panel,
        require_exact_keys=True,
    )
    assert clean_rep["passed"] is True

    # 2a. Missing rows rejected
    df_missing = df_kronos.iloc[3:].reset_index(drop=True)
    with pytest.raises(ValueError, match="missing_rows=3"):
        verify_cross_model_integrity(
            {"ssm": df_ssm, "kronos": df_missing}, reference_keys=ref_keys, require_exact_keys=True
        )

    # 2b. Extra rows rejected
    extra_row = df_kronos.iloc[[0]].copy()
    extra_row["stock_code"] = "999999"
    df_extra = pd.concat([df_kronos, extra_row], ignore_index=True)
    with pytest.raises(ValueError, match="extra_rows=1"):
        verify_cross_model_integrity(
            {"ssm": df_ssm, "kronos": df_extra}, reference_keys=ref_keys, require_exact_keys=True
        )

    # 2c. Corrupted ground truth rejected BOTH cross-model AND against raw_panel
    df_corrupt_gt = df_kronos.copy()
    df_corrupt_gt.loc[5, "h5_actual_close_log_relative"] += 0.02
    with pytest.raises(ValueError, match="Actual mismatch"):
        verify_cross_model_integrity({"ssm": df_ssm, "kronos": df_corrupt_gt})
    with pytest.raises(ValueError, match="Ground-truth verification"):
        verify_ground_truth_against_panel(df_corrupt_gt, raw_panel)

    # NaN corruption in ground truth also rejected against raw_panel
    df_nan_gt = df_kronos.copy()
    df_nan_gt.loc[7, "h5_actual_close_log_relative"] = np.nan
    with pytest.raises(ValueError, match="Ground-truth verification"):
        verify_ground_truth_against_panel(df_nan_gt, raw_panel)

    # 2d. Copied/inherited Kronos quantile columns rejected!
    df_copied_q = df_kronos.copy()
    df_copied_q["h5_close_q10_log_relative"] = df_ssm["h5_close_q10_log_relative"].to_numpy()
    df_copied_q["h5_close_q90_log_relative"] = df_ssm["h5_close_q90_log_relative"].to_numpy()
    with pytest.raises(ValueError, match="copied/inherited"):
        detect_copied_prediction_columns({"ssm": df_ssm, "kronos": df_copied_q})
    with pytest.raises(ValueError, match="Copied prediction column"):
        verify_cross_model_integrity({"ssm": df_ssm, "kronos": df_copied_q})

    # 2e. Genuine Kronos trajectories with sample_count < 5 produce explicit NaN quantiles (NEVER copied!)
    trajs_3 = np.random.default_rng(7).normal(0.0, 0.2, size=(4, 3, 5, 6))
    mu = np.full((4, 6), 10.0)
    sd = np.full((4, 6), 0.5)
    orig_c = np.full(4, 10.0)
    _, _, q10_3, q90_3, st_3 = trajectories_to_canonical_arrays(trajs_3, mu, sd, orig_c)
    assert st_3["quantiles_computed"] == 0
    assert np.isnan(q10_3).all() and np.isnan(q90_3).all()

    trajs_10 = np.random.default_rng(7).normal(0.0, 0.2, size=(4, 10, 5, 6))
    _, p_up_10, q10_10, q90_10, st_10 = trajectories_to_canonical_arrays(trajs_10, mu, sd, orig_c)
    assert st_10["quantiles_computed"] == 1
    assert np.isfinite(q10_10).all() and np.isfinite(q90_10).all() and (q10_10 <= q90_10).all()
    assert ((p_up_10 >= 0.0) & (p_up_10 <= 1.0)).all()


def test_forensic_reverse_red_detects_real_v2_frozen_kronos_copied_quantiles() -> None:
    """Real-world Reverse-RED: detect_copied_prediction_columns MUST catch all 10 V2 Kronos copied quantile cols."""
    k_path = MF_H5_FROZEN_DIR / "kronos_base_paper_h5_predictions.parquet"
    s_path = MF_H5_FROZEN_DIR / "ssm_full_predictions.parquet"
    if not (k_path.is_file() and s_path.is_file()):
        pytest.skip("Optional frozen V2 Parquets not bundled in public release")
    assert k_path.is_file() and s_path.is_file()

    k_df = pd.read_parquet(k_path)
    s_df = pd.read_parquet(s_path)
    rep = detect_copied_prediction_columns({"v2_kronos": k_df, "v2_ssm_full": s_df}, raise_on_error=False)
    assert rep["passed"] is False
    flagged_cols = {item["column"] for item in rep["flagged"]}
    expected_q_cols = set(PRED_Q10_COLS) | set(PRED_Q90_COLS)
    assert expected_q_cols.issubset(flagged_cols), f"Missed copied V2 quantile columns: {expected_q_cols - flagged_cols}"


# ---------------------------------------------------------------------------
# 3. REAL-DATA Small-Sample End-to-End Test (NO Mocks!)
# ---------------------------------------------------------------------------
def test_real_data_small_sample_end_to_end_train_infer_rescore(tmp_path: Path) -> None:
    """Subset of REAL mf_panel_96.parquet & mf_features_96.parquet -> train R0/R1/R2/R3 + B2/B3 -> independent rescore."""
    if not (MF_PANEL_96_PATH.is_file() and MF_FEATURES_96_PATH.is_file()):
        pytest.skip("Optional private 96-stock archive not bundled in public release")

    # Load 36 real stocks (ensuring >= 30 stocks/day in test so MIN_STOCKS_PER_DAY=30 is genuinely exercised!)
    full_raw = pd.read_parquet(MF_PANEL_96_PATH)
    # Pick 36 stocks that have long history from 2023 through 2026 (strictly by earliest appearance <= 20230201)
    early_counts = full_raw[full_raw["date"].astype(str) <= "20230630"].groupby("code").size()
    chosen_codes = sorted(early_counts[early_counts >= 100].index.tolist())[:36]
    assert len(chosen_codes) == 36
    raw_sub = full_raw[full_raw["code"].isin(chosen_codes)].reset_index(drop=True)

    # 1. Build real PanelV3 and load real minute sidecar
    panel = prepare_panel_v3(raw_sub, horizon=5, a_share_only=False)
    side_features, has_minute, side_audit = load_minute_sidecar_v3(
        MF_FEATURES_96_PATH, panel.rows, INTRADAY_FREQUENCIES
    )
    assert side_audit["has_minute_rows"] > 0

    # Use a compact real-date window (2024-06..2026-03) for fast CPU/GPU E2E (~20s) while keeping >= 30 stocks/day
    splits = split_windows_v3(
        panel,
        lookback=32,
        train_end="2025-06-30",
        valid_end="2025-12-31",
        test_end="2026-04-30",
        min_intraday_days=0,
    )
    # Trim train/valid/test to recent real dates inside each split so E2E finishes briskly on CPU without touching GPU
    origin_dates = panel.rows["stock_date_int"].to_numpy(dtype=np.int32)
    tr_recent_dates = np.unique(origin_dates[splits.train_indices])[-70:]
    va_recent_dates = np.unique(origin_dates[splits.valid_indices])[-20:]
    te_recent_dates = np.unique(origin_dates[splits.test_asof_indices])[:20]

    sub_splits = type(splits)(
        train_indices=splits.train_indices[np.isin(origin_dates[splits.train_indices], tr_recent_dates)],
        valid_indices=splits.valid_indices[np.isin(origin_dates[splits.valid_indices], va_recent_dates)],
        test_indices=splits.test_indices[np.isin(origin_dates[splits.test_indices], te_recent_dates)],
        train_asof_indices=splits.train_asof_indices[np.isin(origin_dates[splits.train_asof_indices], tr_recent_dates)],
        valid_asof_indices=splits.valid_asof_indices[np.isin(origin_dates[splits.valid_asof_indices], va_recent_dates)],
        test_asof_indices=splits.test_asof_indices[np.isin(origin_dates[splits.test_asof_indices], te_recent_dates)],
        audit=splits.audit,
    )

    cpu = torch.device("cpu")
    e2e_dir = tmp_path / "real_e2e"

    # 2. Train real R0, R1, R2, R3 (+ oof_base_ridge) via actual run_v31_ablation_fold!
    v31_summary = run_v31_ablation_fold(
        panel,
        splits=sub_splits,
        fold_id="e2e_real_96sub",
        out_dir=e2e_dir,
        has_minute=has_minute,
        seeds=(7,),
        epochs=1,
        batch_size=256,
        lookback=32,
        d_model=16,
        warmup_days=25,
        block_days=15,
        oof_alpha=100.0,
        test_fit_boundary="valid_end",
        include_random_sampler_control=False,
        device=cpu,
        resume=False,
    )

    # Also train real B2 (missing-tolerant minute values) and B3 (mask_only) on same real subset
    b2_meta = train_single_seed(
        panel,
        train_indices=sub_splits.train_indices,
        valid_indices=sub_splits.valid_indices,
        valid_asof_indices=sub_splits.valid_asof_indices,
        test_asof_indices=sub_splits.test_asof_indices,
        cfg=TrainConfigV3(
            arm_name="b2_e2e", track="B_extra", lookback=32, d_model=16, epochs=1, batch_size=256,
            frequencies=INTRADAY_FREQUENCIES, minute_mode="values", sampler_type="random", seeds=(7,),
        ),
        fold_id="e2e_real_96sub",
        seed=7,
        out_dir=e2e_dir,
        side_features=side_features,
        has_minute=has_minute,
        device=cpu,
        resume=False,
    )
    b3_meta = train_single_seed(
        panel,
        train_indices=sub_splits.train_indices,
        valid_indices=sub_splits.valid_indices,
        valid_asof_indices=sub_splits.valid_asof_indices,
        test_asof_indices=sub_splits.test_asof_indices,
        cfg=TrainConfigV3(
            arm_name="b3_e2e", track="B_extra", lookback=32, d_model=16, epochs=1, batch_size=256,
            frequencies=INTRADAY_FREQUENCIES, minute_mode="mask_only", sampler_type="random", seeds=(7,),
        ),
        fold_id="e2e_real_96sub",
        seed=7,
        out_dir=e2e_dir,
        side_features=side_features,
        has_minute=has_minute,
        device=cpu,
        resume=False,
    )

    # 3. Load saved canonical Parquets from disk and independently rescore against raw mf_panel_96 subset!
    model_frames: dict[str, pd.DataFrame] = {
        "oof_base_ridge": pd.read_parquet(v31_summary["oof_base_ridge"]["test_prediction_path"]),
        "b2_e2e": pd.read_parquet(b2_meta["test_prediction_path"]),
        "b3_e2e": pd.read_parquet(b3_meta["test_prediction_path"]),
    }
    for arm_name, arm_res in v31_summary["arms"].items():
        model_frames[arm_name] = pd.read_parquet(arm_res["ensemble_test_path"])

    for mname, mdf in model_frames.items():
        schema_summary = validate_prediction_schema(mdf, strict=True)
        assert schema_summary["rows"] == len(sub_splits.test_asof_indices)
        assert schema_summary["non_null_score_primary"] == len(sub_splits.test_asof_indices)
        # Verify ground truth independently against raw mf_panel_96 subset!
        gt_rep = verify_ground_truth_against_panel(mdf, raw_sub, atol=1e-6, raise_on_error=True)
        assert gt_rep["passed"] is True, f"{mname} failed independent ground-truth verification"

    # Compute independent causal controls on real data
    controls_df = compute_causal_simple_factors(raw_sub)[list(KEY_COLS) + ["reversal20", "lowvol20"]]

    suite_report = evaluate_model_suite(
        model_frames,
        controls_df=controls_df,
        eligible_keys=model_frames["r0_date_supervised"][list(KEY_COLS)],
        raw_panel=raw_sub,
        reference_model="r0_date_supervised",
        contrasts=[("r3_date_ranking_residual", "r0_date_supervised"), ("b2_e2e", "b3_e2e")],
        min_stocks_per_day=25,
        strict_schema=True,
        raise_on_integrity_error=True,
    )
    assert suite_report["integrity"]["passed"] is True
    assert suite_report["integrity"]["copied_column_check"]["passed"] is True
    assert suite_report["common_key_rows"] == len(sub_splits.test_asof_indices)

    for mname in ("r0_date_supervised", "r1_date_ranking", "r2_date_residual", "r3_date_ranking_residual", "b2_e2e", "b3_e2e"):
        mrep = suite_report["models_common_keys"][mname]
        assert mrep["primary_rank_ic"]["has_valid_rank_ic"] is True
        assert np.isfinite(mrep["primary_rank_ic"]["mean_rank_ic"])
        assert mrep["primary_rank_ic"]["valid_ic_dates"] >= 15
        # Verify finite 80% quantiles restored in full return space
        h5_rep = mrep["horizons"][4]
        assert h5_rep["has_quantiles"] is True
        assert h5_rep["quantile_order_valid_rate"] == pytest.approx(1.0)
        assert verify_shuffle_invariance(model_frames[mname], min_stocks_per_day=25)["passed"] is True

    # Verify R3 - R0 paired contrast CI is computed and finite
    r3_r0 = suite_report["paired_contrasts"]["r3_date_ranking_residual__minus__r0_date_supervised"]["close"]["folds"]["e2e_real_96sub"]
    assert np.isfinite(r3_r0["mean_diff"])
    assert len(r3_r0["by_block"]["10"]["ci95"]) == 2


def test_report_pipeline_reconciles_all_metrics_cis_monthly_and_p0(tmp_path: Path) -> None:
    """Verify report.py extracts non-null metrics, CIs, Holm p, monthly rows, P0 table, and main-repo integrity."""
    raw_panel, df_a, df_b, controls_df = _make_synthetic_panel_and_preds(n_days=20, n_stocks=35, seed=519)
    run_dir = tmp_path / "report_check"
    pred_dir = run_dir / "preds"
    p_a = pred_dir / "model_ssm.parquet"
    p_b = pred_dir / "model_kronos.parquet"
    write_prediction_parquet(df_a, p_a)
    write_prediction_parquet(df_b, p_b)

    scored = score_prediction_suite(
        {"model_ssm": p_a, "model_kronos": p_b},
        suite_name="unit_suite",
        universe="synthetic35",
        fold_id="fold_test",
        out_dir=run_dir / "scored",
        raw_panel=raw_panel,
        controls_df=controls_df,
        contrasts=[("model_ssm", "model_kronos")],
        min_stocks_per_day=30,
    )

    # Every extracted summary row MUST carry populated track, partial IC, direction IC, OHLC path IC, and 80% intervals
    assert len(scored["summary_rows"]) >= 2
    common_rows = [r for r in scored["summary_rows"] if r["cohort"] == "common_keys"]
    assert len(common_rows) == 2
    for row in common_rows:
        assert row["track"] is not None, f"Missing track in summary row: {row}"
        assert row["seed"] is not None, f"Missing seed in summary row: {row}"
        assert row["missing_pred_rows"] is not None
        assert row["constant_score_days"] is not None
        assert row["partial_ic_close"] is not None and np.isfinite(row["partial_ic_close"])
        assert row["h1_rank_ic"] is not None and np.isfinite(row["h1_rank_ic"])
        assert row["h5_dir_rank_ic"] is not None and np.isfinite(row["h5_dir_rank_ic"])
        assert row["h5_flat_count"] is not None
        assert row["ohlc_path_rank_ic"] is not None and np.isfinite(row["ohlc_path_rank_ic"])
        assert row["h5_q80_coverage"] is not None and np.isfinite(row["h5_q80_coverage"])
        assert row["h5_q80_width_pp"] is not None and np.isfinite(row["h5_q80_width_pp"])

    # Monthly breakdown MUST be non-empty!
    assert len(scored["monthly_rows"]) >= 2, "monthly_rows is empty!"

    # Contrast rows MUST have populated valid_paired_dates, 10d/5d/20d CIs, and Holm adjusted p!
    assert len(scored["contrast_rows"]) == 2
    for crow in scored["contrast_rows"]:
        assert crow["valid_paired_dates"] == 20
        assert crow["ci95_b10_low"] is not None and crow["ci95_b10_high"] is not None
        assert crow["ci95_b5_low"] is not None and crow["ci95_b5_high"] is not None
        assert crow["ci95_b20_low"] is not None and crow["ci95_b20_high"] is not None
        assert crow["holm_adjusted_p"] is not None and crow["holm_reject_005"] is not None

    # Full REPORT.md + manifest.json + SHA256.txt check against real v3_0_audit dir
    rep = generate_final_report(run_dir, scored_payloads=[scored])
    assert rep["main_repo_unchanged"] in (True, None), f"main_repo_unchanged failed to verify: {rep}"
    md = Path(rep["report_path"]).read_text(encoding="utf-8")
    assert "passed=True" in md
    assert "0.0146 / 0.0146" in md or "| Kronos | 0.0146 / 0.0146" in md
    assert "/None" not in md, "Found None in split_audit table in REPORT.md"
    assert "[N/A, N/A]" not in md.split("## 四、")[1].split("## 五、")[0], "Found [N/A, N/A] in paired contrast table!"

