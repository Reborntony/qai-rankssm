"""Data edge-case, missing-minute branch zero-bias, B3 mask-only invariance, and 96-stock reconciliation tests.

Covers Task Section 6 Item 2 and P1 requirements:
1. Trading halts reset segment_age to 0 with ZERO cross-halt windows or rolling bleed.
2. Wrong-date minutes rejected; duplicate (stock_code, stock_date) raises ValueError;
   volume/amount scale anomalies caught and audited.
3. All-missing minute group -> EXACT 0.0 branch contribution (even with large non-zero Linear biases!)
   and finite outputs/gradients; partial minutes handled deterministically; B3 mask-only branch is
   100% bit-invariant to changing minute numerical values while reacting to the availability mask.
4. Real 96-stock panel reconciliation: 52,103 pre-filter -> 6,669 minute-filtered train windows
   (and 11,000 -> 6,209 valid; 15,668 -> 9,784 test).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from daily_k_forecast_v2.multifrequency import CONTRACT as MF_CONTRACT, REGULAR_MINUTES, feature_names as mf_feature_names
from daily_k_forecast_v3.baselines import build_track_a_panel, compute_causal_simple_factors
from daily_k_forecast_v3.config import (
    MF_FEATURES_96_PATH,
    MF_PANEL_96_PATH,
    make_canonical_prediction_frame,
    validate_prediction_schema,
)
from daily_k_forecast_v3.dataset import (
    INTRADAY_FREQUENCIES,
    load_minute_sidecar_v3,
    prepare_panel_v3,
    split_windows_v3,
    validate_and_clean_daily_frame,
    validate_intraday_frame_v3,
)
from daily_k_forecast_v3.metrics import recompute_actuals_from_raw_panel
from daily_k_forecast_v3.model import SpatialSequenceForecasterV3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_single_stock_bars(n_days: int = 100, code: str = "000001", start: str = "2024-01-02") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n_days)
    date_ints = np.array([int(d.strftime("%Y%m%d")) for d in dates], dtype=np.int32)
    close = 10.0 * np.exp(np.linspace(0.0, 0.25, n_days) + 0.02 * np.sin(np.arange(n_days)))
    open_px = close * (1.0 - 0.003 * np.cos(np.arange(n_days)))
    high = np.maximum(open_px, close) * 1.015
    low = np.minimum(open_px, close) * 0.985
    vol = 1_000_000.0 * (1.0 + 0.1 * np.sin(np.arange(n_days)))
    amt = vol * close
    return pd.DataFrame(
        {
            "code": code,
            "date": date_ints,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "physical_volume": vol,
            "amount": amt,
            "factor": np.ones(n_days, dtype=np.float64),
            "price_comparable": True,
            "trading_valid": True,
        }
    )


def _make_valid_minute_day(session_date: str = "2026-09-24") -> tuple[pd.DataFrame, np.ndarray]:
    ts = pd.Timestamp(session_date)
    endpoints = np.r_[570, REGULAR_MINUTES]
    prices = 10.0 + (endpoints - 570) / 100.0
    bars = pd.DataFrame(
        {
            "open": prices,
            "high": prices + 0.02,
            "low": prices - 0.02,
            "close": prices,
            "volume": 10_000.0,  # shares; expected daily volume in lots (*100 scaling)
            "amount": prices * 10_000.0,
        }
    )
    for col, off in (("bob", -1), ("eob", 0)):
        stamps = ts + pd.to_timedelta(endpoints + off, unit="m")
        bars[col] = stamps.strftime("%Y-%m-%d %H:%M:%S") + "+08:00"
    expected_daily = np.array(
        [prices[0], prices[-1] + 0.02, prices[0] - 0.02, prices[-1], float(len(endpoints) * 100.0), float(bars["amount"].sum())],
        dtype=np.float64,
    )
    return bars, expected_daily


# ---------------------------------------------------------------------------
# 1. Trading Halts: segment_age Reset & Zero Cross-Halt Windows
# ---------------------------------------------------------------------------
def test_trading_halts_reset_segment_age_and_forbid_cross_halt_windows() -> None:
    """Both dropped-bar halts and volume=0 halts must split segments, reset segment_age, and block cross-halt windows."""
    s1 = _make_single_stock_bars(n_days=120, code="000001")
    s2 = _make_single_stock_bars(n_days=120, code="000002")  # Keeps full exchange calendar intact
    s3 = _make_single_stock_bars(n_days=120, code="000003")

    # Stock 000001: 3-day halt via missing rows at sessions 50, 51, 52
    s1_halted = s1.drop(index=[50, 51, 52]).reset_index(drop=True)
    # Stock 000003: 2-day halt via trading_valid=False / volume=0 at sessions 55, 56
    s3_halted = s3.copy()
    s3_halted.loc[[55, 56], "physical_volume"] = 0.0
    s3_halted.loc[[55, 56], "trading_valid"] = False

    raw = pd.concat([s1_halted, s2, s3_halted], ignore_index=True)
    panel = prepare_panel_v3(raw, horizon=5, a_share_only=False)

    # Check stock 000001: session 53 (first bar after halt) MUST reset segment_age to 0
    r1 = panel.rows[panel.rows["stock_code"] == "000001"].reset_index(drop=True)
    post_halt_1 = r1[r1["session"] == 53]
    assert len(post_halt_1) == 1
    assert int(post_halt_1["segment_age"].iloc[0]) == 0
    assert int(post_halt_1["segment_id"].iloc[0]) != int(r1[r1["session"] == 49]["segment_id"].iloc[0])

    # First post-halt bar MUST have NaN log_close (cannot compute log(C_53 / C_49) across halt!)
    idx_post_1 = panel.rows.index[(panel.rows["stock_code"] == "000001") & (panel.rows["session"] == 53)][0]
    log_close_col = panel.names.index("log_close")
    assert np.isnan(panel.x[idx_post_1, log_close_col])

    # Targets from sessions 45..49 hit the halt at 50 -> H5 target MUST be NaN (never skips halt!)
    for pre_sess in range(45, 50):
        idx_pre = panel.rows.index[(panel.rows["stock_code"] == "000001") & (panel.rows["session"] == pre_sess)][0]
        assert np.isnan(panel.target[idx_pre, 4, 3]), f"H5 target bridged halt from session {pre_sess}!"

    # Check stock 000003 (volume=0 / trading_valid=False halt): session 57 MUST reset segment_age to 0
    r3 = panel.rows[panel.rows["stock_code"] == "000003"]
    assert int(r3.loc[r3["session"] == 57, "segment_age"].iloc[0]) == 0
    assert panel.audit["halt_gap_count"] == 2

    # Verify ZERO windows in split_windows_v3 ever cross a segment boundary!
    lookback = 24
    cal = np.sort(raw["date"].unique())
    splits = split_windows_v3(panel, lookback=lookback, train_end=int(cal[70]), valid_end=int(cal[95]), test_end=int(cal[118]))
    seg_ids = panel.rows["segment_id"].to_numpy()
    codes = panel.rows["stock_code"].to_numpy()
    for split_arr in (splits.train_indices, splits.valid_indices, splits.test_indices, splits.test_asof_indices):
        for r in split_arr:
            win_segs = seg_ids[r - lookback + 1 : r + 1]
            win_codes = codes[r - lookback + 1 : r + 1]
            assert np.all(win_segs == win_segs[-1]), f"Window ending at row {r} crosses a trading halt!"
            assert np.all(win_codes == win_codes[-1]), f"Window ending at row {r} crosses stocks!"

    # Also verify baselines simple factors & Track A panel reset across halts
    bpanel = build_track_a_panel(raw, horizon=5, include_patterns=False)
    b1 = bpanel.keys[bpanel.keys["stock_code"] == "000001"]
    idx_b1_post = b1.index[b1["session"] == 53][0]
    assert int(bpanel.keys.loc[idx_b1_post, "segment_age"]) == 0
    assert np.isnan(bpanel.simple_factors.loc[idx_b1_post, "reversal1"])
    assert np.isnan(bpanel.simple_factors.loc[idx_b1_post, "reversal20"])
    assert np.isnan(bpanel.simple_factors.loc[idx_b1_post, "lowvol20"])


# ---------------------------------------------------------------------------
# 2. Wrong-Date Minutes, Duplicate Keys, and Volume/Amount Scale Anomalies
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "corruption,expected_reason",
    [
        ("wrong_date_next_day", "invalid_timestamp"),
        ("wrong_date_prev_day", "invalid_timestamp"),
        ("lunch_bar", "outside_session"),
        ("after_close_1501", "outside_session"),
        ("duplicate_minute", "duplicate_minute"),
        ("missing_minute", "missing_minute"),
        ("ohlc_mismatch", "ohlc_mismatch"),
        ("volume_scale_10000x", "volume_mismatch"),
        ("amount_scale_100x", "amount_mismatch"),
    ],
)
def test_intraday_validator_rejects_wrong_dates_dupes_and_scale_anomalies(
    corruption: str, expected_reason: str
) -> None:
    bars, expected = _make_valid_minute_day("2026-09-24")
    # Sanity: clean day passes
    ok_vals, ok_status = validate_intraday_frame_v3(bars, "2026-09-24", expected)
    assert ok_vals is not None and ok_status == "ok_divide_volume_by_100"

    bad_bars = bars.copy()
    bad_expected = expected.copy()
    if corruption == "wrong_date_next_day":
        bad_bars.loc[10, "bob"] = "2026-09-25 09:40:00+08:00"
        bad_bars.loc[10, "eob"] = "2026-09-25 09:41:00+08:00"
    elif corruption == "wrong_date_prev_day":
        bad_bars.loc[0, "bob"] = "2026-09-23 09:29:00+08:00"
        bad_bars.loc[0, "eob"] = "2026-09-23 09:30:00+08:00"
    elif corruption == "lunch_bar":
        lunch = bad_bars.iloc[[0]].copy()
        lunch["bob"] = "2026-09-24 11:59:00+08:00"
        lunch["eob"] = "2026-09-24 12:00:00+08:00"
        bad_bars = pd.concat([bad_bars, lunch], ignore_index=True)
    elif corruption == "after_close_1501":
        late = bad_bars.iloc[[-1]].copy()
        late["bob"] = "2026-09-24 15:00:00+08:00"
        late["eob"] = "2026-09-24 15:01:00+08:00"
        bad_bars = pd.concat([bad_bars, late], ignore_index=True)
    elif corruption == "duplicate_minute":
        bad_bars = pd.concat([bad_bars, bad_bars.iloc[[5]]], ignore_index=True)
    elif corruption == "missing_minute":
        bad_bars = bad_bars.drop(index=20).reset_index(drop=True)
    elif corruption == "ohlc_mismatch":
        bad_expected[3] += 0.5
    elif corruption == "volume_scale_10000x":
        bad_bars["volume"] *= 10_000.0
    elif corruption == "amount_scale_100x":
        bad_bars["amount"] *= 100.0

    vals, reason = validate_intraday_frame_v3(bad_bars, "2026-09-24", bad_expected)
    assert vals is None and reason == expected_reason


def test_duplicate_stock_date_raises_across_all_v3_entry_points() -> None:
    """Duplicate (stock_code, stock_date) MUST raise ValueError in daily, sidecar, baseline, metrics, and schema."""
    bars = _make_single_stock_bars(n_days=40, code="000001")
    dup_bars = pd.concat([bars, bars.iloc[[10]]], ignore_index=True)

    with pytest.raises(ValueError, match="[Dd]uplicate"):
        validate_and_clean_daily_frame(dup_bars)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        prepare_panel_v3(dup_bars, horizon=5, a_share_only=False)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        build_track_a_panel(dup_bars, horizon=5, include_patterns=False)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        compute_causal_simple_factors(dup_bars)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        recompute_actuals_from_raw_panel(dup_bars, horizon=5)

    # Duplicate in minute sidecar
    all_cols = [c for freq in INTRADAY_FREQUENCIES for c in mf_feature_names(freq)]
    side = pd.DataFrame(
        {"stock_code": ["000001", "000001"], "stock_date": [20240102, 20240102], "contract": [MF_CONTRACT, MF_CONTRACT]}
    )
    side = pd.concat([side, pd.DataFrame(np.zeros((2, len(all_cols)), dtype=np.float32), columns=all_cols)], axis=1)
    rows_probe = pd.DataFrame({"stock_code": ["000001"], "stock_date_int": [20240102]})
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        load_minute_sidecar_v3(side, rows_probe, INTRADAY_FREQUENCIES)

    # Duplicate in canonical prediction frame
    dup_keys = pd.DataFrame({"stock_code": ["000001", "000001"], "stock_date": [20260105, 20260105]})
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        make_canonical_prediction_frame(
            dup_keys, score_primary=[0.01, 0.02], model_name="m", track="A_ohlcva", fold_id="f", seed=7, has_minute=False
        )


def test_daily_volume_amount_scale_anomalies_are_caught_and_dropped() -> None:
    """Zero-amount-with-volume and 100x lots/shares or 10000x amount scale errors are detected and dropped."""
    bars = _make_single_stock_bars(n_days=50, code="000001")
    # Row 10: positive volume with zero cash amount
    bars.loc[10, "amount"] = 0.0
    # Row 20: volume mistakenly in lots (100x too small -> vwap / raw_close == 100.0 > 20.0)
    bars.loc[20, "physical_volume"] /= 100.0
    # Row 30: amount mistakenly in 10,000 yuan (10,000x too small -> vwap / raw_close == 1e-4 < 1/20)
    bars.loc[30, "amount"] /= 10_000.0

    clean, _, audit = validate_and_clean_daily_frame(bars, check_unit_anomalies=True, drop_unit_anomalies=True)
    assert audit["unit_anomaly_rows"] == 3
    assert audit["kept_rows"] == 47
    dropped_dates = set(bars.loc[[10, 20, 30], "date"].tolist())
    assert dropped_dates.isdisjoint(set(clean["stock_date_int"].tolist()))


# ---------------------------------------------------------------------------
# 3. Missing-Tolerant Minute Branch (B2) & Mask-Only Branch (B3)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("minute_mode", ("values", "mask_only"))
def test_all_missing_minute_group_yields_exact_zero_contribution_even_with_large_biases(minute_mode: str) -> None:
    """All-NaN minute sections MUST yield bit-exact 0.0 residual (ZERO bias leak!) and finite gradients."""
    freq_sizes = {"15m": 6, "30m": 4}
    n_daily = 10
    n_extra = sum(freq_sizes.values())
    d_model = 16

    torch.manual_seed(17)
    base_model = SpatialSequenceForecasterV3(
        n_features=n_daily, context_indices=[6, 7], pattern_indices=[8, 9], d_model=d_model, dropout=0.0, minute_mode="none"
    ).eval()
    torch.manual_seed(17)
    extra_model = SpatialSequenceForecasterV3(
        n_features=n_daily + n_extra,
        context_indices=[6, 7],
        pattern_indices=[8, 9],
        d_model=d_model,
        dropout=0.0,
        frequency_sizes=freq_sizes,
        minute_mode=minute_mode,  # type: ignore[arg-type]
    ).eval()

    # Copy exact shared daily/backbone/head weights from base_model into extra_model
    base_sd = base_model.state_dict()
    extra_sd = extra_model.state_dict()
    for k, v in base_sd.items():
        extra_sd[k] = v.clone()
    extra_model.load_state_dict(extra_sd)

    # Deliberately set HUGE non-zero biases and open gates (+50.0) on all minute branch Linear layers!
    with torch.no_grad():
        if minute_mode == "values":
            for proj in extra_model.frequency_projections.values():
                proj[0].weight.fill_(3.5)
                proj[0].bias.fill_(50.0)
            for gate in extra_model.frequency_gates.values():
                gate.weight.fill_(1.0)
                gate.bias.fill_(25.0)
        else:
            assert extra_model.mask_projection is not None and extra_model.mask_gate is not None
            extra_model.mask_projection[0].weight.fill_(3.5)
            extra_model.mask_projection[0].bias.fill_(50.0)
            extra_model.mask_gate.weight.fill_(1.0)
            extra_model.mask_gate.bias.fill_(25.0)

    daily_x = torch.randn(3, 12, n_daily)
    all_nan_extra = torch.full((3, 12, n_extra), float("nan"))
    bar = torch.randn(3, 12, d_model)

    # Residual MUST be bit-for-bit exact 0.0!
    resid = extra_model.compute_frequency_residual(bar, all_nan_extra)
    assert torch.equal(resid, torch.zeros_like(bar)), f"{minute_mode}: non-zero residual on all-NaN minute section!"

    # Full forward output MUST be bit-identical to pure daily model AND finite!
    full_x = torch.cat([daily_x, all_nan_extra], dim=-1)
    out_base = base_model(daily_x)
    out_extra = extra_model(full_x)
    assert torch.isfinite(out_extra.quantiles).all() and torch.isfinite(out_extra.direction_logits).all()
    assert torch.equal(out_base.quantiles, out_extra.quantiles)
    assert torch.equal(out_base.direction_logits, out_extra.direction_logits)

    # Backward pass on all-NaN minute input MUST produce finite gradients everywhere (zero NaN grad!)
    extra_model.train(True)
    full_x_grad = full_x.clone().requires_grad_(False)
    out_tr = extra_model(full_x_grad)
    loss = out_tr.quantiles.pow(2).mean() + out_tr.direction_logits.pow(2).mean()
    loss.backward()
    for pname, param in extra_model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {pname} for all-NaN minute input"


def test_b2_partial_minutes_deterministic_and_b3_mask_only_invariant_to_minute_values() -> None:
    """Verify B2 partial-minute determinism & per-section masking, and B3 100% invariance to numerical minute values."""
    freq_sizes = {"15m": 6, "30m": 4}
    n_daily = 10
    n_extra = sum(freq_sizes.values())
    d_model = 16

    torch.manual_seed(29)
    b2 = SpatialSequenceForecasterV3(
        n_features=n_daily + n_extra,
        context_indices=[6, 7],
        pattern_indices=[8, 9],
        d_model=d_model,
        dropout=0.0,
        frequency_sizes=freq_sizes,
        minute_mode="values",
    ).eval()

    torch.manual_seed(29)
    b3 = SpatialSequenceForecasterV3(
        n_features=n_daily + n_extra,
        context_indices=[6, 7],
        pattern_indices=[8, 9],
        d_model=d_model,
        dropout=0.0,
        frequency_sizes=freq_sizes,
        minute_mode="mask_only",
    ).eval()

    daily_x = torch.randn(4, 14, n_daily)
    # Construct partial minutes:
    # - sample 0: all missing
    # - sample 1: only days 7..13 have 15m (with some NaN slots inside 15m); 30m all-NaN
    # - sample 2: all days have both 15m and 30m finite
    # - sample 3: alternating days present/missing
    extra_a = torch.full((4, 14, n_extra), float("nan"))
    extra_a[1, 7:, :4] = torch.randn(7, 4)  # partial slots within 15m; 30m remains all-NaN
    extra_a[2, :, :] = torch.randn(14, n_extra)
    extra_a[3, ::2, :] = torch.randn(7, n_extra)

    # B2 determinism & finite output/gradients on partial minutes
    in_b2 = torch.cat([daily_x, extra_a], dim=-1)
    out_b2_1 = b2(in_b2)
    out_b2_2 = b2(in_b2)
    assert torch.isfinite(out_b2_1.quantiles).all() and torch.isfinite(out_b2_1.direction_logits).all()
    assert torch.equal(out_b2_1.quantiles, out_b2_2.quantiles)
    assert torch.equal(out_b2_1.direction_logits, out_b2_2.direction_logits)

    # B2 reacts to changing finite minute values on present rows
    extra_b = extra_a.clone()
    fin_mask = torch.isfinite(extra_b)
    extra_b[fin_mask] = extra_b[fin_mask] * -42.5 + 123.45
    out_b2_changed = b2(torch.cat([daily_x, extra_b], dim=-1))
    assert torch.equal(out_b2_1.quantiles[0], out_b2_changed.quantiles[0])  # sample 0 all-missing -> identical
    assert not torch.allclose(out_b2_1.quantiles[2], out_b2_changed.quantiles[2])  # sample 2 present -> changes

    # B3 mask-only MUST be 100% BIT-IDENTICAL when finite minute values are wildly altered!
    bar = torch.randn(4, 14, d_model)
    res_b3_a = b3.compute_frequency_residual(bar, extra_a)
    res_b3_b = b3.compute_frequency_residual(bar, extra_b)
    assert torch.equal(res_b3_a, res_b3_b), "B3 mask_only residual leaked numerical minute values!"

    out_b3_a = b3(torch.cat([daily_x, extra_a], dim=-1))
    out_b3_b = b3(torch.cat([daily_x, extra_b], dim=-1))
    assert torch.equal(out_b3_a.quantiles, out_b3_b.quantiles), "B3 mask_only quantiles leaked minute values!"
    assert torch.equal(out_b3_a.direction_logits, out_b3_b.direction_logits), "B3 mask_only logits leaked minute values!"

    # B3 DOES react when the availability mask itself changes (all-NaN -> finite)
    extra_flipped = extra_a.clone()
    extra_flipped[0, :, :] = 0.0  # flip sample 0 from all-missing to present
    out_b3_flip = b3(torch.cat([daily_x, extra_flipped], dim=-1))
    assert not torch.allclose(out_b3_a.quantiles[0], out_b3_flip.quantiles[0])


def test_minute_sidecar_never_broadcasts_to_uncovered_stocks() -> None:
    """Uncovered stocks left-joined with 96-stock minute sidecar MUST get all-NaN features and has_minute=False."""
    all_cols = [c for freq in INTRADAY_FREQUENCIES for c in mf_feature_names(freq)]
    sidecar = pd.DataFrame({"stock_code": ["000001"], "stock_date": [20260105], "contract": [MF_CONTRACT]})
    sidecar = pd.concat([sidecar, pd.DataFrame(np.ones((1, len(all_cols)), dtype=np.float32), columns=all_cols)], axis=1)

    rows = pd.DataFrame({"stock_code": ["000001", "600519"], "stock_date_int": [20260105, 20260105]})
    sf, hm, audit = load_minute_sidecar_v3(sidecar, rows, INTRADAY_FREQUENCIES)
    assert hm.tolist() == [True, False]
    assert audit["has_minute_rows"] == 1
    for freq in INTRADAY_FREQUENCIES:
        assert np.isfinite(sf[freq][0]).all()
        assert np.isnan(sf[freq][1]).all()


# ---------------------------------------------------------------------------
# 4. Real 96-Stock Panel Reconciliation (52,103 -> 6,669)
# ---------------------------------------------------------------------------
def test_panel96_reconciliation_52103_to_6669() -> None:
    """Verify exact window reconciliation on real mf_panel_96.parquet & mf_features_96.parquet."""
    if not (MF_PANEL_96_PATH.is_file() and MF_FEATURES_96_PATH.is_file()):
        pytest.skip("Optional private 96-stock archive not bundled in public release")

    panel = prepare_panel_v3(MF_PANEL_96_PATH, horizon=5, a_share_only=False)
    side_features, has_minute, side_audit = load_minute_sidecar_v3(
        MF_FEATURES_96_PATH, panel.rows, INTRADAY_FREQUENCIES
    )
    assert side_audit["sidecar_present"] is True
    assert side_audit["has_minute_rows"] > 0

    splits_full = split_windows_v3(
        panel, lookback=32, train_end="2025-06-30", valid_end="2025-12-31", test_end="2026-09-24", min_intraday_days=0
    )
    splits_filt = split_windows_v3(
        panel,
        lookback=32,
        train_end="2025-06-30",
        valid_end="2025-12-31",
        test_end="2026-09-24",
        side_features=side_features,
        min_intraday_days=24,
    )

    assert len(splits_full.train_indices) == 52103
    assert len(splits_full.valid_indices) == 11000
    assert len(splits_full.test_indices) == 15668

    assert len(splits_filt.train_indices) == 6669
    assert len(splits_filt.valid_indices) == 6209
    assert len(splits_filt.test_indices) == 9784

    # As-of-t universe strictly includes label-evaluable subset and retains future-unavailable-label rows
    assert len(splits_full.test_asof_indices) >= len(splits_full.test_indices)
    assert splits_full.audit["future_unavailable_label_rows"]["test"] == 36
    assert has_minute.shape == (len(panel.rows),)
