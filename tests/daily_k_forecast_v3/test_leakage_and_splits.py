"""Anti-leakage and chronological split tests (with RED / GREEN / Reverse-RED controls) for XTAI-FM V3.

Covers Task Section 6 Item 1 & 2 and AGENTS.md Section 8:
1. Perturbing prices, volume/amount, minute features, and auxiliary fields strictly after date t
   leaves inputs at t, train-only standardizers, and frozen model predictions at t bit-identical.
2. Samples whose t+5 target crosses train_end or valid_end cannot enter training/validation.
3. Future suspension or delisting after t does NOT act as an admission criterion at origin t.
4. Reverse-RED negative controls inject deliberate lookahead, boundary crossing, future-admission
   filtering, and full-panel scaling leakage to PROVE our detectors FAIL (RED) under leakage and
   PASS (GREEN) on real V3 code.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import pytest
import torch

from daily_k_forecast_v2.multifrequency import CONTRACT as MF_CONTRACT, feature_names as mf_feature_names
from daily_k_forecast_v3.baselines import (
    build_track_a_panel,
    compute_causal_simple_factors,
    compute_fold_masks,
    _fit_train_imputer_scaler,
)
from daily_k_forecast_v3.dataset import (
    BASE_NAMES,
    INTRADAY_FREQUENCIES,
    PanelV3,
    assemble_feature_matrix,
    fit_transforms_train_only,
    load_minute_sidecar_v3,
    prepare_panel_v3,
    split_windows_v3,
)
from daily_k_forecast_v3.kronos_eval import (
    _extract_batch_tensors,
    build_kronos_raw_index,
    filter_keys_by_kronos_history,
    filter_keys_for_finetune,
)
from daily_k_forecast_v3.model import SpatialSequenceForecasterV3


# ---------------------------------------------------------------------------
# Deterministic Synthetic Panel & Minute Sidecar Fixtures
# ---------------------------------------------------------------------------
def _make_synthetic_daily_panel(
    n_days: int = 130,
    n_stocks: int = 8,
    start: str = "2024-01-02",
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    date_ints = np.array([int(d.strftime("%Y%m%d")) for d in dates], dtype=np.int32)
    frames: list[pd.DataFrame] = []
    for s in range(n_stocks):
        code = f"{s + 1:06d}"
        log_rets = rng.normal(0.0005, 0.018, size=n_days)
        close = 12.0 * np.exp(np.cumsum(log_rets))
        open_px = close * np.exp(rng.normal(0.0, 0.005, size=n_days))
        spread = np.abs(rng.normal(0.012, 0.004, size=n_days)) + 0.002
        high = np.maximum(open_px, close) * (1.0 + spread)
        low = np.minimum(open_px, close) * np.maximum(0.5, 1.0 - spread)
        volume = rng.uniform(5e5, 3e6, size=n_days)
        amount = volume * close * rng.uniform(0.99, 1.01, size=n_days)
        frames.append(
            pd.DataFrame(
                {
                    "code": code,
                    "date": date_ints,
                    "open": open_px,
                    "high": high,
                    "low": low,
                    "close": close,
                    "physical_volume": volume,
                    "amount": amount,
                    "factor": np.ones(n_days, dtype=np.float64),
                    "price_comparable": True,
                    "trading_valid": True,
                    "aux_sector_score": rng.normal(0.0, 1.0, size=n_days),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _make_synthetic_minute_sidecar(daily_df: pd.DataFrame, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    all_cols = [col for freq in INTRADAY_FREQUENCIES for col in mf_feature_names(freq)]
    n = len(daily_df)
    vals = rng.normal(0.0, 0.02, size=(n, len(all_cols))).astype(np.float32)
    # Leave ~25% of rows all-NaN to exercise realistic missingness
    miss = rng.random(n) < 0.25
    vals[miss] = np.nan
    sidecar = pd.DataFrame(
        {
            "stock_code": daily_df["code"].astype(str).str.zfill(6).to_numpy(),
            "stock_date": pd.to_datetime(daily_df["date"].astype(str), format="%Y%m%d"),
            "contract": MF_CONTRACT,
        }
    )
    feat_df = pd.DataFrame(vals, columns=all_cols)
    return pd.concat([sidecar, feat_df], axis=1)


# ---------------------------------------------------------------------------
# Anti-Leakage Detectors (Shared by GREEN and Reverse-RED tests!)
# ---------------------------------------------------------------------------
def _assert_no_future_perturbation_leak(
    base_values: np.ndarray,
    perturbed_values: np.ndarray,
    dates: np.ndarray,
    origin_date: int,
    label: str = "features",
) -> None:
    """Assert that every value on dates <= origin_date is bit-identical after perturbing dates > origin_date."""
    mask = dates <= int(origin_date)
    assert mask.any(), f"No rows <= {origin_date}"
    a = base_values[mask]
    b = perturbed_values[mask]
    if not np.array_equal(a, b, equal_nan=True):
        diff_mask = ~(np.isnan(a) & np.isnan(b)) & (a != b)
        max_diff = float(np.nanmax(np.abs(a - b))) if np.isfinite(a - b).any() else float("inf")
        raise AssertionError(
            f"LOOKAHEAD LEAKAGE detected in {label} on dates <= {origin_date}: "
            f"{int(diff_mask.sum())} mismatched entries (max_abs_diff={max_diff:.3e})"
        )


def _assert_no_split_boundary_leak(
    origin_dates: np.ndarray,
    label_end_dates: np.ndarray,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    test_indices: np.ndarray,
    train_end: int,
    valid_end: int,
) -> None:
    """Assert strict exchange-calendar label-realization isolation across train / valid / test."""
    if len(train_indices) > 0:
        tr_end_max = int(label_end_dates[train_indices].max())
        if tr_end_max > int(train_end):
            raise AssertionError(
                f"TRAIN BOUNDARY LEAK: max train label_end_date={tr_end_max} > train_end={train_end}"
            )
    if len(valid_indices) > 0:
        va_orig_min = int(origin_dates[valid_indices].min())
        va_end_max = int(label_end_dates[valid_indices].max())
        if va_orig_min <= int(train_end):
            raise AssertionError(
                f"VALID START LEAK: min valid origin={va_orig_min} <= train_end={train_end}"
            )
        if va_end_max > int(valid_end):
            raise AssertionError(
                f"VALID BOUNDARY LEAK: max valid label_end_date={va_end_max} > valid_end={valid_end}"
            )
    if len(test_indices) > 0:
        te_orig_min = int(origin_dates[test_indices].min())
        if te_orig_min <= int(valid_end):
            raise AssertionError(
                f"TEST START LEAK: min test origin={te_orig_min} <= valid_end={valid_end}"
            )
    if len(np.intersect1d(train_indices, valid_indices)) > 0:
        raise AssertionError("OVERLAP LEAK: train and valid indices overlap")
    if len(np.intersect1d(valid_indices, test_indices)) > 0:
        raise AssertionError("OVERLAP LEAK: valid and test indices overlap")
    if len(np.intersect1d(train_indices, test_indices)) > 0:
        raise AssertionError("OVERLAP LEAK: train and test indices overlap")


def _assert_asof_admission_invariant_to_future_halt_or_delist(
    keys_before: set[tuple[str, int]],
    keys_after_future_event: set[tuple[str, int]],
    origin_date: int,
) -> None:
    """Assert that future suspension or delisting strictly after origin_date never alters as-of admission at origin_date."""
    at_t_before = {k for k in keys_before if k[1] == int(origin_date)}
    at_t_after = {k for k in keys_after_future_event if k[1] == int(origin_date)}
    if at_t_before != at_t_after:
        dropped = sorted(at_t_before - at_t_after)
        added = sorted(at_t_after - at_t_before)
        raise AssertionError(
            f"FUTURE ADMISSION LEAK at origin {origin_date}: future halt/delist changed as-of eligible set! "
            f"dropped={dropped}, added={added}"
        )


# ---------------------------------------------------------------------------
# 1. Future Perturbation Invariance (GREEN + Reverse-RED)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("minute_mode", ("none", "values", "mask_only"))
def test_future_perturbation_leaves_inputs_and_frozen_model_predictions_bit_identical(minute_mode: str) -> None:
    """Perturb prices, volume/amount, minutes, and auxiliary fields strictly after t -> bit-identical at t."""
    daily_base = _make_synthetic_daily_panel(n_days=120, n_stocks=6, seed=101)
    side_base = _make_synthetic_minute_sidecar(daily_base, seed=202)
    unique_dates = np.sort(daily_base["date"].unique())

    train_end = int(unique_dates[65])
    valid_end = int(unique_dates[85])
    origin_t = int(unique_dates[95])  # Inside test window; perturb strictly > origin_t

    # Perturb prices, volume, amount, auxiliary sector score, and minute features strictly AFTER origin_t
    daily_pert = daily_base.copy()
    fut_mask = daily_pert["date"] > origin_t
    assert fut_mask.any()
    daily_pert.loc[fut_mask, ["open", "high", "low", "close"]] *= 3.75
    daily_pert.loc[fut_mask, "physical_volume"] *= 9.25
    daily_pert.loc[fut_mask, "amount"] *= 34.6875
    daily_pert.loc[fut_mask, "aux_sector_score"] = -999.0

    side_pert = side_base.copy()
    side_fut = side_pert["stock_date"] > pd.Timestamp(str(origin_t))
    mf_cols = [c for freq in INTRADAY_FREQUENCIES for c in mf_feature_names(freq)]
    side_pert.loc[side_fut, mf_cols] = 7.777

    # 1a. V3 daily panel & minute sidecar causality
    panel_base = prepare_panel_v3(daily_base, horizon=5, a_share_only=False)
    panel_pert = prepare_panel_v3(daily_pert, horizon=5, a_share_only=False)
    dates_panel = panel_base.rows["stock_date_int"].to_numpy(dtype=np.int32)
    assert np.array_equal(dates_panel, panel_pert.rows["stock_date_int"].to_numpy(dtype=np.int32))
    _assert_no_future_perturbation_leak(panel_base.x, panel_pert.x, dates_panel, origin_t, "PanelV3.x")
    _assert_no_future_perturbation_leak(
        panel_base.realized_vol_20, panel_pert.realized_vol_20, dates_panel, origin_t, "PanelV3.realized_vol_20"
    )

    sf_base, hm_base, _ = load_minute_sidecar_v3(side_base, panel_base.rows, INTRADAY_FREQUENCIES)
    sf_pert, hm_pert, _ = load_minute_sidecar_v3(side_pert, panel_pert.rows, INTRADAY_FREQUENCIES)
    for freq in INTRADAY_FREQUENCIES:
        _assert_no_future_perturbation_leak(sf_base[freq], sf_pert[freq], dates_panel, origin_t, f"minute_{freq}")
    _assert_no_future_perturbation_leak(hm_base, hm_pert, dates_panel, origin_t, "has_minute")

    # 1b. Train-only standardizer & frozen V3 model predictions at origin_t are bit-identical
    lookback = 24
    splits_base = split_windows_v3(panel_base, lookback=lookback, train_end=train_end, valid_end=valid_end)
    splits_pert = split_windows_v3(panel_pert, lookback=lookback, train_end=train_end, valid_end=valid_end)
    assert np.array_equal(splits_base.train_indices, splits_pert.train_indices)

    freqs = () if minute_mode == "none" else INTRADAY_FREQUENCIES
    vals_b, names, n_cont, n_daily, freq_sizes = assemble_feature_matrix(
        panel_base, frequencies=freqs, side_features=sf_base if freqs else None
    )
    vals_p, _, _, _, _ = assemble_feature_matrix(
        panel_pert, frequencies=freqs, side_features=sf_pert if freqs else None
    )

    std_b = fit_transforms_train_only(
        panel_base, vals_b, names, n_cont=n_cont, n_daily=n_daily, train_indices=splits_base.train_indices, lookback=lookback
    )
    std_p = fit_transforms_train_only(
        panel_pert, vals_p, names, n_cont=n_cont, n_daily=n_daily, train_indices=splits_pert.train_indices, lookback=lookback
    )
    assert np.array_equal(std_b.mean, std_p.mean)
    assert np.array_equal(std_b.scale, std_p.scale)
    assert np.array_equal(std_b.token_edges, std_p.token_edges)
    assert np.array_equal(std_b.target_scale, std_p.target_scale)

    xb_all = std_b.transform_features(vals_b)
    xp_all = std_p.transform_features(vals_p)
    tb_all = std_b.transform_tokens(vals_b)
    tp_all = std_p.transform_tokens(vals_p)
    _assert_no_future_perturbation_leak(xb_all, xp_all, dates_panel, origin_t, "standardized_x")
    _assert_no_future_perturbation_leak(tb_all, tp_all, dates_panel, origin_t, "tokens")

    rows_at_t = np.flatnonzero(dates_panel == origin_t)
    assert len(rows_at_t) == 6
    win_b = torch.from_numpy(np.stack([xb_all[r - lookback + 1 : r + 1] for r in rows_at_t]))
    win_p = torch.from_numpy(np.stack([xp_all[r - lookback + 1 : r + 1] for r in rows_at_t]))
    tok_b = torch.from_numpy(np.stack([tb_all[r - lookback + 1 : r + 1] for r in rows_at_t]))
    tok_p = torch.from_numpy(np.stack([tp_all[r - lookback + 1 : r + 1] for r in rows_at_t]))

    torch.manual_seed(7)
    model = SpatialSequenceForecasterV3(
        n_features=len(names),
        horizon=5,
        context_indices=list(range(len(BASE_NAMES), n_cont)),
        pattern_indices=list(range(n_cont, n_daily)),
        token_count=len(std_b.token_indices),
        d_model=16,
        backbone="ssm",
        dropout=0.0,
        frequency_sizes=freq_sizes if minute_mode != "none" else None,
        minute_mode=minute_mode,  # type: ignore[arg-type]
    ).eval()

    with torch.inference_mode():
        out_b = model(win_b, tok_b)
        out_p = model(win_p, tok_p)

    assert torch.equal(out_b.quantiles, out_p.quantiles), f"Frozen model quantiles changed at t under >t perturbation ({minute_mode})"
    assert torch.equal(out_b.direction_logits, out_p.direction_logits), f"Frozen model logits changed at t ({minute_mode})"


def test_baselines_and_kronos_inputs_are_strictly_causal_under_future_perturbation() -> None:
    """Verify Track A tabular features, simple factors, and Kronos window tensors are bit-identical <= t."""
    daily_base = _make_synthetic_daily_panel(n_days=100, n_stocks=6, seed=303)
    unique_dates = np.sort(daily_base["date"].unique())
    origin_t = int(unique_dates[70])

    daily_pert = daily_base.copy()
    fut = daily_pert["date"] > origin_t
    daily_pert.loc[fut, ["open", "high", "low", "close"]] *= 4.2
    daily_pert.loc[fut, "physical_volume"] *= 0.15
    daily_pert.loc[fut, "amount"] *= 0.63

    # Simple factors
    sf_b = compute_causal_simple_factors(daily_base)
    sf_p = compute_causal_simple_factors(daily_pert)
    d_sf = sf_b["stock_date"].to_numpy(dtype=np.int32)
    for col in ("reversal1", "reversal5", "reversal20", "lowvol20"):
        _assert_no_future_perturbation_leak(sf_b[col].to_numpy(), sf_p[col].to_numpy(), d_sf, origin_t, f"factor_{col}")

    # Full Track A tabular features (including 103 attachment patterns)
    ta_b = build_track_a_panel(daily_base, include_patterns=True)
    ta_p = build_track_a_panel(daily_pert, include_patterns=True)
    d_ta = ta_b.keys["stock_date"].to_numpy(dtype=np.int32)
    _assert_no_future_perturbation_leak(
        ta_b.features[ta_b.feature_names].to_numpy(),
        ta_p.features[ta_p.feature_names].to_numpy(),
        d_ta,
        origin_t,
        "baselines_track_a_features",
    )

    # Kronos window extraction
    kidx_b = build_kronos_raw_index(daily_base)
    kidx_p = build_kronos_raw_index(daily_pert)
    batch_keys = [(f"{s + 1:06d}", origin_t) for s in range(6)]
    xb, xsb, ysb, mub, sdb, ocb = _extract_batch_tensors(kidx_b, batch_keys, lookback=32, horizon=5, clip=5.0)
    xp, xsp, ysp, mup, sdp, ocp = _extract_batch_tensors(kidx_p, batch_keys, lookback=32, horizon=5, clip=5.0)
    assert np.array_equal(xb, xp)
    assert np.array_equal(xsb, xsp)
    assert np.array_equal(ysb, ysp)
    assert np.array_equal(mub, mup)
    assert np.array_equal(sdb, sdp)
    assert np.array_equal(ocb, ocp)


def test_reverse_red_future_perturbation_detector_catches_injected_lookahead() -> None:
    """Reverse-RED: deliberately inject 1-day lookahead into features and PROVE our detector FAILS (RED)."""
    daily_base = _make_synthetic_daily_panel(n_days=90, n_stocks=4, seed=404)
    unique_dates = np.sort(daily_base["date"].unique())
    origin_t = int(unique_dates[60])

    daily_pert = daily_base.copy()
    daily_pert.loc[daily_pert["date"] > origin_t, ["open", "high", "low", "close"]] *= 2.5

    def _leaky_feature_builder(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        sorted_df = df.sort_values(["code", "date"]).reset_index(drop=True)
        # Deliberate bug: shift(-1) peeks at tomorrow's close!
        leaky_feat = np.log(sorted_df.groupby("code")["close"].shift(-1) / sorted_df["close"]).to_numpy(dtype=np.float64)
        return leaky_feat, sorted_df["date"].to_numpy(dtype=np.int32)

    feat_b, dates = _leaky_feature_builder(daily_base)
    feat_p, _ = _leaky_feature_builder(daily_pert)

    # RED: detector MUST raise AssertionError on leaky builder!
    with pytest.raises(AssertionError, match="LOOKAHEAD LEAKAGE"):
        _assert_no_future_perturbation_leak(feat_b, feat_p, dates, origin_t, "injected_leaky_feature")


# ---------------------------------------------------------------------------
# 2. Split Boundary Embargo (t+5 crossing train_end / valid_end) (GREEN + Reverse-RED)
# ---------------------------------------------------------------------------
def test_t_plus_5_crossing_train_or_valid_end_is_strictly_excluded() -> None:
    """Exact embargo check: origins with origin <= cutoff < t+5 CANNOT enter train or valid."""
    daily = _make_synthetic_daily_panel(n_days=130, n_stocks=6, seed=505)
    unique_dates = np.sort(daily["date"].unique())
    train_end_pos = 65
    valid_end_pos = 95
    test_end_pos = 125
    train_end = int(unique_dates[train_end_pos])
    valid_end = int(unique_dates[valid_end_pos])
    test_end = int(unique_dates[test_end_pos])

    # 2a. dataset.split_windows_v3
    panel = prepare_panel_v3(daily, horizon=5, a_share_only=False)
    splits = split_windows_v3(panel, lookback=24, train_end=train_end, valid_end=valid_end, test_end=test_end)
    orig = panel.rows["stock_date_int"].to_numpy(dtype=np.int32)
    lend = panel.rows["label_end_date_int"].to_numpy(dtype=np.int32)

    _assert_no_split_boundary_leak(
        orig, lend, splits.train_indices, splits.valid_indices, splits.test_indices, train_end, valid_end
    )
    # Exact boundary dates: train_end_pos - 5 MUST be the last train origin; -4..0 MUST be embargoed!
    last_allowed_train_origin = int(unique_dates[train_end_pos - 5])
    embargo_train_dates = {int(unique_dates[train_end_pos - k]) for k in range(0, 5)}
    train_origins_set = set(orig[splits.train_indices].tolist())
    valid_origins_set = set(orig[splits.valid_indices].tolist())
    assert max(train_origins_set) == last_allowed_train_origin
    assert embargo_train_dates.isdisjoint(train_origins_set)
    assert embargo_train_dates.isdisjoint(valid_origins_set)

    last_allowed_valid_origin = int(unique_dates[valid_end_pos - 5])
    embargo_valid_dates = {int(unique_dates[valid_end_pos - k]) for k in range(0, 5)}
    test_origins_set = set(orig[splits.test_indices].tolist())
    assert max(valid_origins_set) == last_allowed_valid_origin
    assert embargo_valid_dates.isdisjoint(valid_origins_set)
    assert embargo_valid_dates.isdisjoint(test_origins_set)

    # 2b. baselines.compute_fold_masks
    bpanel = build_track_a_panel(daily, horizon=5, include_patterns=False)
    masks = compute_fold_masks(bpanel, train_end=train_end, valid_end=valid_end, test_end=test_end, lookback=24)
    b_orig = bpanel.keys["stock_date"].to_numpy(dtype=np.int32)
    b_lend = bpanel.keys["label_end_date"].to_numpy(dtype=np.int32)
    _assert_no_split_boundary_leak(
        b_orig,
        b_lend,
        np.flatnonzero(masks["train"]),
        np.flatnonzero(masks["valid"]),
        np.flatnonzero(masks["test_eligible"]),
        train_end,
        valid_end,
    )
    assert embargo_train_dates.isdisjoint(set(b_orig[masks["train"]].tolist()))
    assert embargo_valid_dates.isdisjoint(set(b_orig[masks["valid"]].tolist()))

    # 2c. kronos_eval.filter_keys_for_finetune
    kidx = build_kronos_raw_index(daily, horizon=5)
    all_keys = bpanel.keys[["stock_code", "stock_date"]]
    k_train = filter_keys_for_finetune(kidx, all_keys, lookback=24, horizon=5, max_end_date=train_end)
    assert max(k_train["stock_date"].tolist()) == last_allowed_train_origin
    assert embargo_train_dates.isdisjoint(set(k_train["stock_date"].tolist()))


def test_reverse_red_boundary_detector_catches_naive_origin_only_split() -> None:
    """Reverse-RED: naive split using `origin_date <= train_end` (ignoring t+5) MUST FAIL (RED)."""
    daily = _make_synthetic_daily_panel(n_days=120, n_stocks=4, seed=606)
    unique_dates = np.sort(daily["date"].unique())
    train_end = int(unique_dates[65])
    valid_end = int(unique_dates[90])

    panel = prepare_panel_v3(daily, horizon=5, a_share_only=False)
    orig = panel.rows["stock_date_int"].to_numpy(dtype=np.int32)
    lend = panel.rows["label_end_date_int"].to_numpy(dtype=np.int32)
    elig = (panel.rows["segment_age"].to_numpy() >= 23) & panel.rows["all_target_valid"].to_numpy()

    # Deliberately leaky naive split: cuts on origin_date instead of label_end_date!
    leaky_train = np.flatnonzero(elig & (orig <= train_end))
    leaky_valid = np.flatnonzero(elig & (orig > train_end) & (orig <= valid_end))
    leaky_test = np.flatnonzero(elig & (orig > valid_end))

    with pytest.raises(AssertionError, match="TRAIN BOUNDARY LEAK"):
        _assert_no_split_boundary_leak(orig, lend, leaky_train, leaky_valid, leaky_test, train_end, valid_end)


# ---------------------------------------------------------------------------
# 3. Future Suspension / Delisting NOT an Admission Criterion at t (GREEN + Reverse-RED)
# ---------------------------------------------------------------------------
def test_future_suspension_and_delisting_do_not_filter_origin_t_admission() -> None:
    """Future halt (t+2) and future delisting (no rows > t) MUST NOT drop stocks from as-of-t universe."""
    daily_normal = _make_synthetic_daily_panel(n_days=120, n_stocks=8, seed=707)
    unique_dates = np.sort(daily_normal["date"].unique())
    train_end = int(unique_dates[60])
    valid_end = int(unique_dates[85])
    origin_t = int(unique_dates[95])
    test_end = int(unique_dates[115])

    # Create future-event panel:
    # - stock 000001: suspended on t+2 (trading_valid=False, volume=0)
    # - stock 000002: delisted strictly after origin_t (all rows > origin_t removed)
    daily_future_event = daily_normal.copy()
    halt_date = int(unique_dates[97])  # t + 2
    halt_mask = (daily_future_event["code"] == "000001") & (daily_future_event["date"] == halt_date)
    daily_future_event.loc[halt_mask, "physical_volume"] = 0.0
    daily_future_event.loc[halt_mask, "trading_valid"] = False
    delist_mask = (daily_future_event["code"] == "000002") & (daily_future_event["date"] > origin_t)
    daily_future_event = daily_future_event.loc[~delist_mask].reset_index(drop=True)

    # 3a. dataset.split_windows_v3
    p_norm = prepare_panel_v3(daily_normal, horizon=5, a_share_only=False)
    p_ev = prepare_panel_v3(daily_future_event, horizon=5, a_share_only=False)
    s_norm = split_windows_v3(p_norm, lookback=24, train_end=train_end, valid_end=valid_end, test_end=test_end)
    s_ev = split_windows_v3(p_ev, lookback=24, train_end=train_end, valid_end=valid_end, test_end=test_end)

    keys_norm_asof = set(
        zip(p_norm.rows.iloc[s_norm.test_asof_indices]["stock_code"], p_norm.rows.iloc[s_norm.test_asof_indices]["stock_date_int"])
    )
    keys_ev_asof = set(
        zip(p_ev.rows.iloc[s_ev.test_asof_indices]["stock_code"], p_ev.rows.iloc[s_ev.test_asof_indices]["stock_date_int"])
    )
    # GREEN: as-of-t universe at origin_t is 100% invariant to future suspension & delisting!
    _assert_asof_admission_invariant_to_future_halt_or_delist(keys_norm_asof, keys_ev_asof, origin_t)
    assert ("000001", origin_t) in keys_ev_asof
    assert ("000002", origin_t) in keys_ev_asof

    # Meanwhile, label-evaluable subset properly excludes them because their t+5 label is unavailable
    keys_ev_eval = set(
        zip(p_ev.rows.iloc[s_ev.test_indices]["stock_code"], p_ev.rows.iloc[s_ev.test_indices]["stock_date_int"])
    )
    assert ("000001", origin_t) not in keys_ev_eval
    assert ("000002", origin_t) not in keys_ev_eval
    assert s_ev.audit["future_unavailable_label_rows"]["test"] >= 2

    # 3b. baselines.compute_fold_masks
    b_norm = build_track_a_panel(daily_normal, horizon=5, include_patterns=False)
    b_ev = build_track_a_panel(daily_future_event, horizon=5, include_patterns=False)
    m_norm = compute_fold_masks(b_norm, train_end=train_end, valid_end=valid_end, test_end=test_end, lookback=24)
    m_ev = compute_fold_masks(b_ev, train_end=train_end, valid_end=valid_end, test_end=test_end, lookback=24)
    bkeys_norm = set(zip(b_norm.keys.loc[m_norm["test_eligible"], "stock_code"], b_norm.keys.loc[m_norm["test_eligible"], "stock_date"]))
    bkeys_ev = set(zip(b_ev.keys.loc[m_ev["test_eligible"], "stock_code"], b_ev.keys.loc[m_ev["test_eligible"], "stock_date"]))
    _assert_asof_admission_invariant_to_future_halt_or_delist(bkeys_norm, bkeys_ev, origin_t)
    assert ("000001", origin_t) not in set(zip(b_ev.keys.loc[m_ev["test_evaluable"], "stock_code"], b_ev.keys.loc[m_ev["test_evaluable"], "stock_date"]))
    assert ("000002", origin_t) not in set(zip(b_ev.keys.loc[m_ev["test_evaluable"], "stock_code"], b_ev.keys.loc[m_ev["test_evaluable"], "stock_date"]))

    # 3c. kronos_eval.filter_keys_by_kronos_history
    k_norm = build_kronos_raw_index(daily_normal, horizon=5)
    k_ev = build_kronos_raw_index(daily_future_event, horizon=5)
    probe_keys = pd.DataFrame({"stock_code": [f"{i + 1:06d}" for i in range(8)], "stock_date": [origin_t] * 8})
    kf_norm, _ = filter_keys_by_kronos_history(k_norm, probe_keys, lookback=24, horizon=5)
    kf_ev, _ = filter_keys_by_kronos_history(k_ev, probe_keys, lookback=24, horizon=5)
    _assert_asof_admission_invariant_to_future_halt_or_delist(
        set(zip(kf_norm["stock_code"], kf_norm["stock_date"])),
        set(zip(kf_ev["stock_code"], kf_ev["stock_date"])),
        origin_t,
    )

    # 3d. Reverse-RED: if we erroneously used future-label-evaluable set (like V2) as admission at t, detector MUST FAIL!
    keys_norm_eval = set(
        zip(p_norm.rows.iloc[s_norm.test_indices]["stock_code"], p_norm.rows.iloc[s_norm.test_indices]["stock_date_int"])
    )
    with pytest.raises(AssertionError, match="FUTURE ADMISSION LEAK"):
        _assert_asof_admission_invariant_to_future_halt_or_delist(keys_norm_eval, keys_ev_eval, origin_t)


# ---------------------------------------------------------------------------
# 4. Train-Only Standardization & Imputation Invariance (GREEN + Reverse-RED)
# ---------------------------------------------------------------------------
def test_standardizer_and_ridge_scaler_never_peek_at_valid_or_test() -> None:
    """Extreme perturbations on valid/test rows must leave train-only standardizers bit-identical (plus Reverse-RED)."""
    daily = _make_synthetic_daily_panel(n_days=120, n_stocks=6, seed=808)
    unique_dates = np.sort(daily["date"].unique())
    train_end = int(unique_dates[65])
    valid_end = int(unique_dates[90])

    panel = prepare_panel_v3(daily, horizon=5, a_share_only=False)
    splits = split_windows_v3(panel, lookback=24, train_end=train_end, valid_end=valid_end)
    vals_clean, names, n_cont, n_daily, _ = assemble_feature_matrix(panel)

    # Corrupt all rows with stock_date > train_end by adding +1e5
    vals_corrupt = vals_clean.copy()
    post_train = panel.rows["stock_date_int"].to_numpy(dtype=np.int32) > train_end
    assert post_train.any()
    vals_corrupt[post_train] = vals_corrupt[post_train] + 1e5

    std_clean = fit_transforms_train_only(
        panel, vals_clean, names, n_cont=n_cont, n_daily=n_daily, train_indices=splits.train_indices, lookback=24
    )
    std_corrupt = fit_transforms_train_only(
        panel, vals_corrupt, names, n_cont=n_cont, n_daily=n_daily, train_indices=splits.train_indices, lookback=24
    )
    assert np.array_equal(std_clean.mean, std_corrupt.mean)
    assert np.array_equal(std_clean.scale, std_corrupt.scale)
    assert np.array_equal(std_clean.token_edges, std_corrupt.token_edges)
    assert std_clean.fit_max_date_int <= train_end

    # Also verify baselines Ridge imputer/scaler is train-only
    s_clean = _fit_train_imputer_scaler(vals_clean[splits.train_indices])
    s_corrupt = _fit_train_imputer_scaler(vals_corrupt[splits.train_indices])
    assert np.array_equal(s_clean["medians"], s_corrupt["medians"])
    assert np.array_equal(s_clean["means"], s_corrupt["means"])
    assert np.array_equal(s_clean["scales"], s_corrupt["scales"])

    # Reverse-RED: fitting a global (train+valid+test) scaler leaks post-train perturbations!
    global_clean = _fit_train_imputer_scaler(vals_clean)
    global_corrupt = _fit_train_imputer_scaler(vals_corrupt)
    with pytest.raises(AssertionError):
        assert np.array_equal(global_clean["means"], global_corrupt["means"])
