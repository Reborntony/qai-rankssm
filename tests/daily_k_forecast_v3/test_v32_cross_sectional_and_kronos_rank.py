"""V3.2 Anti-Leakage, Cross-Sectional Causality, Kronos-Rank, Academic Baselines, and Public-Data E2E Tests.

Covers every V3.2 Paper-Grade Sprint invariant with explicit RED / GREEN / Reverse-RED verification:
1. Future (> t) perturbation invariance for:
   - Causal cross-sectional context & market temperature (`compute_causal_cross_sectional_context`)
   - Train-only V3.2 context standardizer (`fit_v32_context_standardizer`)
   - Frozen `CrossSectionalSpatialForecasterV32` (C1 / C2 / C3)
   - Frozen `DLinearRankForecaster` & `PatchTSTRankForecaster`
   - Frozen `KronosRankForecaster` (real offline `Kronos-base` + `KronosTokenizer`, zero mocks)
   + Reverse-RED proving our detector FAILS (RED) when lookahead leaks into day-t context.
2. Zero cross-date leakage:
   - Perturbing stock j (or all stocks) on date t2 != t1 leaves stock i on date t1 bit-identical
     across `WithinDateCrossSectionalAttention`, V3.2 C1/C2/C3, DLinear-Rank, PatchTST-Rank, Kronos-Rank.
   + Reverse-RED proving our detector FAILS (RED) under unmasked batch-wide cross-date attention.
3. Within-date permutation equivariance & edge-case safety:
   - Row-order invariance of `compute_causal_cross_sectional_context` (0.0 diff).
   - Permutation equivariance of `WithinDateCrossSectionalAttention` and full V3.2 models (< 1e-5 FP32).
   - Single-stock dates & all-NaN / partial-NaN targets produce finite loss and finite gradients.
4. Strictly as-of-t cross-section invariance:
   - Setting future t+5 targets to NaN (or removing bars strictly > t to simulate future suspension)
     leaves day-t cross-sectional features, market temperature, and V3.2 attention outputs bit-identical.
   + Reverse-RED proving our detector FAILS (RED) under post-hoc label-filtered cross-sectional stats.
5. OHLC geometry, quantile ordering, sealed post-2026-09-24 holdout guard, Kronos-Rank raw/token parity,
   and validation-only weight locking for the separately-labeled orthogonal fusion diagnostic.
6. Public A-share data converter (`AkShare`, `Baostock`, `Tushare`, `max_date`) and zero-private-data
   synthetic-panel end-to-end mini run (`C1/C2/C3 + DLinear-Rank + PatchTST-Rank + Fusion + Report`).
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import rankdata

from daily_k_forecast_v2.metrics import ohlc_components
from daily_k_forecast_v3.academic_baselines import (
    AcademicBaselineConfig,
    DLinearRankForecaster,
    PatchTSTRankForecaster,
    train_academic_baseline_single_seed,
)
from daily_k_forecast_v3.config import KRONOS_TOKENIZER_DIR, KRONOS_WEIGHTS_DIR, validate_prediction_schema
from daily_k_forecast_v3.dataset import (
    BASE_NAMES,
    assemble_feature_matrix,
    fit_transforms_train_only,
    prepare_panel_v3,
    split_windows_v3,
)
from daily_k_forecast_v3.kronos_eval import KRONOS_FEATURE_COLS, _time_stamps_array
from daily_k_forecast_v3.kronos_rank import (
    KronosRankForecaster,
    pretokenize_panel_for_kronos,
)
from daily_k_forecast_v3.public_data_builder import (
    convert_public_daily_bars,
    convert_public_daily_frame,
    generate_synthetic_panel,
    validate_public_panel,
)
from daily_k_forecast_v3.report import score_prediction_suite
from daily_k_forecast_v3.v32_cross_sectional import (
    CS_BASE_SIGNALS,
    CS_CONTEXT_FEATURE_NAMES,
    MARKET_TEMP_FEATURE_NAMES,
    CrossSectionalSpatialForecasterV32,
    WithinDateCrossSectionalAttention,
    build_orthogonal_fusion_diagnostic,
    combined_v32_loss,
    compute_causal_cross_sectional_context,
    fit_v32_context_standardizer,
    generate_v32_report,
    make_v32_arm_config,
    run_v32_ablation_fold,
    train_v32_single_seed,
)
from daily_k_forecast_v3.v32_protocol import (
    SEALED_HOLDOUT_AFTER_DATE,
    V32_CS_FEATURE_INDICATORS,
    V32_MARKET_TEMPERATURE_FEATURES,
    assert_holdout_sealed,
)


# ---------------------------------------------------------------------------
# Helpers & Shared Anti-Leakage Detectors (GREEN + Reverse-RED)
# ---------------------------------------------------------------------------
def _make_panel_df(
    *,
    n_stocks: int = 12,
    n_sessions: int = 110,
    start_date: str = "2024-01-02",
    seed: int = 123,
    inject_halts: bool = False,
) -> pd.DataFrame:
    df, _ = generate_synthetic_panel(
        out_parquet=None,
        n_stocks=n_stocks,
        n_sessions=n_sessions,
        start_date=start_date,
        seed=seed,
        inject_halts=inject_halts,
    )
    return df


def _perturb_after_date(df: pd.DataFrame, cutoff_date: int, seed: int = 999) -> pd.DataFrame:
    """Violently perturb OHLC, volume, and amount strictly AFTER cutoff_date."""
    out = df.copy()
    d_int = out["date"].astype(str).str.replace("-", "", regex=False).astype(np.int64)
    mask = d_int > int(cutoff_date)
    assert int(mask.sum()) > 0, f"No rows strictly after {cutoff_date}"
    rng = np.random.default_rng(seed)
    n_fut = int(mask.sum())
    mult = rng.uniform(0.35, 3.8, size=n_fut)
    for col in ("open", "high", "low", "close"):
        out.loc[mask, col] = out.loc[mask, col].to_numpy(dtype=np.float64) * mult
    out.loc[mask, "high"] = np.maximum.reduce(
        [out.loc[mask, "open"], out.loc[mask, "high"], out.loc[mask, "close"]]
    ) * 1.05
    out.loc[mask, "low"] = np.minimum.reduce(
        [out.loc[mask, "open"], out.loc[mask, "low"], out.loc[mask, "close"]]
    ) * 0.95
    out.loc[mask, "physical_volume"] = out.loc[mask, "physical_volume"].to_numpy(dtype=np.float64) * rng.uniform(
        0.1, 15.0, size=n_fut
    )
    out.loc[mask, "amount"] = out.loc[mask, "physical_volume"].to_numpy(dtype=np.float64) * out.loc[
        mask, "close"
    ].to_numpy(dtype=np.float64)
    return out


def _assert_bit_identical_upto_date(
    arr_base: np.ndarray,
    arr_pert: np.ndarray,
    dates: np.ndarray,
    cutoff_date: int,
    label: str,
) -> None:
    mask = np.asarray(dates, dtype=np.int64) <= int(cutoff_date)
    assert int(mask.sum()) > 0
    a = np.asarray(arr_base[mask], dtype=np.float64)
    b = np.asarray(arr_pert[mask], dtype=np.float64)
    both_nan = np.isnan(a) & np.isnan(b)
    eq = np.where(both_nan, True, a == b)
    if not bool(np.all(eq)):
        diff = np.nanmax(np.abs(np.where(both_nan, 0.0, a - b)))
        raise AssertionError(
            f"LOOKAHEAD LEAK in {label}: arrays differ on dates <= {cutoff_date} (max_abs_diff={diff:.3e})"
        )


def _assert_no_cross_date_leak(
    out_base: torch.Tensor,
    out_pert: torch.Tensor,
    date_ids: torch.Tensor,
    target_date: int,
    label: str,
) -> None:
    mask = date_ids == int(target_date)
    assert int(mask.sum()) > 0
    a = out_base[mask].detach().cpu().numpy()
    b = out_pert[mask].detach().cpu().numpy()
    if not np.array_equal(a, b):
        diff = float(np.max(np.abs(a - b)))
        raise AssertionError(
            f"CROSS-DATE LEAK in {label}: perturbing other dates altered date={target_date} (max_abs_diff={diff:.3e})"
        )


def _assert_asof_invariance(
    arr_base: np.ndarray,
    arr_nan_target: np.ndarray,
    label: str,
) -> None:
    a = np.asarray(arr_base, dtype=np.float64)
    b = np.asarray(arr_nan_target, dtype=np.float64)
    if not np.array_equal(a, b):
        diff = float(np.nanmax(np.abs(a - b)))
        raise AssertionError(
            f"POST-HOC TARGET-FILTER LEAK in {label}: setting t+5 target to NaN altered day-t features/outputs "
            f"(max_abs_diff={diff:.3e})"
        )


def _assert_valid_ohlc_and_quantiles(out, label: str) -> None:
    """Verify q10 <= q50 <= q90 and valid OHLC bar geometry (high >= max(o,c), low <= min(o,c))."""
    q = out.quantiles.detach().cpu().numpy()
    assert np.isfinite(q).all(), f"{label}: non-finite quantiles"
    assert np.isfinite(out.direction_logits.detach().cpu().numpy()).all(), f"{label}: non-finite direction_logits"
    assert (q[..., 0] <= q[..., 1] + 1e-6).all(), f"{label}: q10 > q50 ordering violation"
    assert (q[..., 1] <= q[..., 2] + 1e-6).all(), f"{label}: q50 > q90 ordering violation"
    median = q[..., 1]  # [B, H, 5]
    for h in range(median.shape[1]):
        comps = ohlc_components(median[:, h])  # [B, 4]: open, high, low, close
        o, hi, lo, c = comps[:, 0], comps[:, 1], comps[:, 2], comps[:, 3]
        if not bool((hi >= np.maximum(o, c) - 1e-6).all()):
            worst = float(np.min(hi - np.maximum(o, c)))
            raise AssertionError(f"{label} h={h+1}: invalid OHLC high < max(open, close) (min_margin={worst:.3e})")
        if not bool((lo <= np.minimum(o, c) + 1e-6).all()):
            worst = float(np.max(lo - np.minimum(o, c)))
            raise AssertionError(f"{label} h={h+1}: invalid OHLC low > min(open, close) (max_excess={worst:.3e})")


# ---------------------------------------------------------------------------
# 1. Future Perturbation (> t) Invariance + Reverse-RED
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arm_key", ["v32_cs_context", "v32_cs_attn", "v32_full"])
def test_v32_future_perturbation_invariance_cs_context_temp_and_models(arm_key: str) -> None:
    """Perturbing prices/volume/amount strictly > t leaves CS context, market temp, standardizers, and V3.2 outputs bit-identical."""
    df_base = _make_panel_df(n_stocks=10, n_sessions=95, seed=17)
    unique_dates = sorted(df_base["date"].astype(int).unique())
    cutoff_t = int(unique_dates[65])
    train_end = int(unique_dates[55])
    valid_end = int(unique_dates[70])
    test_end = int(unique_dates[-1])

    df_pert = _perturb_after_date(df_base, cutoff_t, seed=888)
    panel_b = prepare_panel_v3(df_base, horizon=5)
    panel_p = prepare_panel_v3(df_pert, horizon=5)

    assert len(panel_b.rows) == len(panel_p.rows)
    dates_b = panel_b.rows["stock_date_int"].to_numpy(dtype=np.int64)
    dates_p = panel_p.rows["stock_date_int"].to_numpy(dtype=np.int64)
    assert np.array_equal(dates_b, dates_p)

    # Confirm V3.2 feature sets are supersets of frozen protocol definitions
    assert set(V32_CS_FEATURE_INDICATORS).issubset(set(CS_BASE_SIGNALS))
    assert set(V32_MARKET_TEMPERATURE_FEATURES).issubset(set(MARKET_TEMP_FEATURE_NAMES))

    ctx_b = compute_causal_cross_sectional_context(panel_b)
    ctx_p = compute_causal_cross_sectional_context(panel_p)

    _assert_bit_identical_upto_date(ctx_b.cs_features, ctx_p.cs_features, dates_b, cutoff_t, "cs_features")
    _assert_bit_identical_upto_date(ctx_b.market_temp, ctx_p.market_temp, dates_b, cutoff_t, "market_temp")
    # Sanity: perturbation actually changed dates > cutoff_t
    assert not np.array_equal(ctx_b.cs_features[dates_b > cutoff_t], ctx_p.cs_features[dates_b > cutoff_t])
    assert not np.array_equal(ctx_b.market_temp[dates_b > cutoff_t], ctx_p.market_temp[dates_b > cutoff_t])

    # Train-only standardizers must be bit-identical
    splits_b = split_windows_v3(panel_b, lookback=32, train_end=train_end, valid_end=valid_end, test_end=test_end)
    splits_p = split_windows_v3(panel_p, lookback=32, train_end=train_end, valid_end=valid_end, test_end=test_end)
    assert np.array_equal(splits_b.train_asof_indices, splits_p.train_asof_indices)

    val_b, names_b, n_cont, n_daily, _ = assemble_feature_matrix(panel_b, feature_mode="patterns")
    val_p, _, _, _, _ = assemble_feature_matrix(panel_p, feature_mode="patterns")
    std_b = fit_transforms_train_only(panel_b, val_b, names_b, n_cont=n_cont, n_daily=n_daily, train_indices=splits_b.train_asof_indices, lookback=32)
    std_p = fit_transforms_train_only(panel_p, val_p, names_b, n_cont=n_cont, n_daily=n_daily, train_indices=splits_p.train_asof_indices, lookback=32)
    cstd_b = fit_v32_context_standardizer(panel_b, ctx_b, splits_b.train_asof_indices, lookback=32)
    cstd_p = fit_v32_context_standardizer(panel_p, ctx_p, splits_p.train_asof_indices, lookback=32)

    assert std_b.fit_max_date_int <= train_end
    assert cstd_b.fit_max_date <= train_end
    assert np.array_equal(std_b.mean, std_p.mean)
    assert np.array_equal(cstd_b.cs_mean, cstd_p.cs_mean)
    assert np.array_equal(cstd_b.mkt_mean, cstd_p.mkt_mean)

    # Frozen V3.2 model forward at date == cutoff_t must be bit-identical
    cfg = make_v32_arm_config(arm_key)
    torch.manual_seed(7)
    n_base = len(BASE_NAMES)
    model = CrossSectionalSpatialForecasterV32(
        n_daily_features=n_daily,
        horizon=5,
        context_indices=list(range(n_base, n_cont)),
        pattern_indices=list(range(n_cont, n_daily)),
        token_count=len(std_b.token_indices),
        d_model=16,
        cs_dim=ctx_b.cs_features.shape[1],
        mkt_dim=ctx_b.market_temp.shape[1],
        use_cs_context=cfg.use_cs_context,
        use_cs_attn=cfg.use_cs_attn,
        use_film=cfg.use_film,
    ).eval()

    rows_t = np.flatnonzero((dates_b == cutoff_t) & (panel_b.rows["segment_age"].to_numpy() >= 31))
    assert len(rows_t) == 10
    offsets = np.arange(-31, 1, dtype=np.int64)
    win = rows_t[:, None] + offsets[None, :]

    def _run_model(val, std, ctx, cstd):
        xd = torch.from_numpy(std.transform_features(val)[win])
        tb = torch.from_numpy(std.transform_tokens(val)[win].astype(np.int64))
        xcs = torch.from_numpy(cstd.transform_cs(ctx.cs_features)[win])
        xmkt = torch.from_numpy(cstd.transform_mkt(ctx.market_temp)[win])
        mkt_t = xmkt[:, -1, :]
        dids = torch.from_numpy(dates_b[rows_t])
        with torch.no_grad():
            return model(xd, tb, x_cs=xcs, x_mkt=xmkt, mkt_t=mkt_t, date_ids=dids)

    out_b = _run_model(val_b, std_b, ctx_b, cstd_b)
    out_p = _run_model(val_p, std_p, ctx_p, cstd_p)
    assert torch.equal(out_b.quantiles, out_p.quantiles), f"{arm_key}: quantiles drifted under >t perturbation"
    assert torch.equal(out_b.direction_logits, out_p.direction_logits), f"{arm_key}: logits drifted under >t perturbation"
    _assert_valid_ohlc_and_quantiles(out_b, arm_key)


def test_reverse_red_v32_future_perturbation_detector_catches_lookahead_market_temp() -> None:
    """Reverse-RED: injecting centered (lookahead) market-temperature smoothing MUST trigger our detector (RED)."""
    df_base = _make_panel_df(n_stocks=8, n_sessions=80, seed=21)
    unique_dates = sorted(df_base["date"].astype(int).unique())
    cutoff_t = int(unique_dates[50])
    df_pert = _perturb_after_date(df_base, cutoff_t, seed=321)

    panel_b = prepare_panel_v3(df_base, horizon=5)
    panel_p = prepare_panel_v3(df_pert, horizon=5)
    dates = panel_b.rows["stock_date_int"].to_numpy(dtype=np.int64)

    ctx_b = compute_causal_cross_sectional_context(panel_b)
    ctx_p = compute_causal_cross_sectional_context(panel_p)

    # GREEN on real V3.2 code
    _assert_bit_identical_upto_date(ctx_b.market_temp, ctx_p.market_temp, dates, cutoff_t, "real_v32_mkt")

    # Reverse-RED: inject a 3-day centered rolling mean (uses t+1) on daily market_temp[:, 3]
    def _leaky_centered_mkt(mkt: np.ndarray, d_arr: np.ndarray) -> np.ndarray:
        uniq = np.unique(d_arr)
        daily = np.array([mkt[d_arr == d, 3].mean() for d in uniq], dtype=np.float64)
        leaky_daily = pd.Series(daily).rolling(3, center=True, min_periods=1).mean().to_numpy()
        out = mkt.copy().astype(np.float64)
        for u, val in zip(uniq, leaky_daily):
            out[d_arr == u, 3] = val
        return out

    leaky_b = _leaky_centered_mkt(ctx_b.market_temp, dates)
    leaky_p = _leaky_centered_mkt(ctx_p.market_temp, dates)
    with pytest.raises(AssertionError, match="LOOKAHEAD LEAK"):
        _assert_bit_identical_upto_date(leaky_b, leaky_p, dates, cutoff_t, "injected_centered_mkt")


def test_academic_baselines_and_kronos_rank_future_perturbation_and_ohlc_geometry() -> None:
    """DLinear-Rank, PatchTST-Rank, and real offline Kronos-Rank are bit-invariant to >t perturbations & emit valid OHLC."""
    df_base = _make_panel_df(n_stocks=8, n_sessions=80, seed=31)
    unique_dates = sorted(df_base["date"].astype(int).unique())
    cutoff_t = int(unique_dates[55])
    train_end = int(unique_dates[45])
    valid_end = int(unique_dates[60])
    test_end = int(unique_dates[-1])

    df_pert = _perturb_after_date(df_base, cutoff_t, seed=444)
    panel_b = prepare_panel_v3(df_base, horizon=5)
    panel_p = prepare_panel_v3(df_pert, horizon=5)
    dates = panel_b.rows["stock_date_int"].to_numpy(dtype=np.int64)

    splits_b = split_windows_v3(panel_b, lookback=32, train_end=train_end, valid_end=valid_end, test_end=test_end)
    val_b, names_b, n_cont, n_daily, _ = assemble_feature_matrix(panel_b, feature_mode="patterns")
    val_p, _, _, _, _ = assemble_feature_matrix(panel_p, feature_mode="patterns")
    std_b = fit_transforms_train_only(panel_b, val_b, names_b, n_cont=n_cont, n_daily=n_daily, train_indices=splits_b.train_indices, lookback=32)
    std_p = fit_transforms_train_only(panel_p, val_p, names_b, n_cont=n_cont, n_daily=n_daily, train_indices=splits_b.train_indices, lookback=32)

    rows_t = np.flatnonzero((dates == cutoff_t) & (panel_b.rows["segment_age"].to_numpy() >= 31))
    offsets = np.arange(-31, 1, dtype=np.int64)
    win = rows_t[:, None] + offsets[None, :]
    xb = torch.from_numpy(std_b.transform_features(val_b)[win])
    xp = torch.from_numpy(std_p.transform_features(val_p)[win])

    # 1. DLinear-Rank & PatchTST-Rank: future >t invariance + cross-sample isolation + OHLC geometry
    for name, cls, kwargs in [
        ("dlinear_rank", DLinearRankForecaster, {"n_features": n_daily, "lookback": 32, "horizon": 5, "proj_dim": 4, "hidden_dim": 32}),
        ("patchtst_rank", PatchTSTRankForecaster, {"n_features": n_daily, "n_continuous": n_cont, "lookback": 32, "horizon": 5, "d_model": 16, "n_heads": 4, "n_layers": 1}),
    ]:
        torch.manual_seed(11)
        m = cls(**kwargs).eval()
        with torch.no_grad():
            ob = m(xb)
            op = m(xp)
        assert torch.equal(ob.quantiles, op.quantiles), f"{name}: >t perturbation leaked"
        assert torch.equal(ob.direction_logits, op.direction_logits), f"{name}: >t perturbation leaked logits"
        _assert_valid_ohlc_and_quantiles(ob, name)

        # Cross-date / cross-sample isolation: violently perturb all rows except index 0
        xb_other = xb.clone()
        xb_other[1:] = xb_other[1:] * -50.0 + 99.0
        with torch.no_grad():
            o_other = m(xb_other)
        assert torch.equal(ob.quantiles[:1], o_other.quantiles[:1]), f"{name}: cross-sample leak"
        assert torch.equal(ob.direction_logits[:1], o_other.direction_logits[:1]), f"{name}: cross-sample logit leak"

    # 2. Real offline Kronos-Rank (CPU, zero mocks): >t invariance + raw-vs-pretokenized parity + cross-sample isolation + OHLC geometry
    if not (KRONOS_WEIGHTS_DIR / "model.safetensors").exists():
        return  # Optional upstream Kronos weights not bundled in public release
    assert (KRONOS_TOKENIZER_DIR / "model.safetensors").exists()
    torch.manual_seed(13)
    kronos_rank, _ = KronosRankForecaster.from_offline_pretrained(
        device="cpu",
        horizon=5,
        lora_rank=8,
        lora_start_layer=10,
        head_hidden_dim=64,
        use_bf16=False,
        attach_tokenizer=True,
    )
    kronos_rank.eval()

    # Check frozen vs trainable parameter boundaries
    for p in kronos_rank.tokenizer.parameters():
        assert not p.requires_grad
    for li in range(10):
        for p in kronos_rank.kronos.transformer[li].parameters():
            assert not p.requires_grad
    assert kronos_rank.lora_layers_injected == 8  # 2 layers * 4 projections

    tok_b = pretokenize_panel_for_kronos(panel_b, lookback=32, device="cpu", tokenizer=kronos_rank.tokenizer, tokenizer_sha256="test")
    tok_p = pretokenize_panel_for_kronos(panel_p, lookback=32, device="cpu", tokenizer=kronos_rank.tokenizer, tokenizer_sha256="test")

    _assert_bit_identical_upto_date(tok_b.s1_ids, tok_p.s1_ids, dates, cutoff_t, "kronos_s1_ids")
    _assert_bit_identical_upto_date(tok_b.s2_ids, tok_p.s2_ids, dates, cutoff_t, "kronos_s2_ids")
    assert not np.array_equal(tok_b.s1_ids[dates > cutoff_t], tok_p.s1_ids[dates > cutoff_t])

    s1_b = torch.from_numpy(tok_b.s1_ids[rows_t].astype(np.int64))
    s2_b = torch.from_numpy(tok_b.s2_ids[rows_t].astype(np.int64))
    s1_p = torch.from_numpy(tok_p.s1_ids[rows_t].astype(np.int64))
    s2_p = torch.from_numpy(tok_p.s2_ids[rows_t].astype(np.int64))
    sess_win = tok_b.sessions[rows_t][:, None] + offsets[None, :]
    x_stamp = torch.from_numpy(tok_b.calendar_stamps[sess_win])

    raw_ohlcva_b = torch.from_numpy(panel_b.rows[list(KRONOS_FEATURE_COLS)].to_numpy(dtype=np.float64)[win])
    with torch.no_grad():
        ok_b = kronos_rank.forward_tokens(s1_b, s2_b, x_stamp)
        ok_p = kronos_rank.forward_tokens(s1_p, s2_p, x_stamp)
        ok_raw = kronos_rank.forward_from_raw(raw_ohlcva_b, x_stamp)

    assert torch.equal(ok_b.quantiles, ok_p.quantiles), "kronos_rank: >t perturbation leaked"
    assert torch.equal(ok_b.quantiles, ok_raw.quantiles), "kronos_rank: forward_from_raw vs pretokenized mismatch"
    _assert_valid_ohlc_and_quantiles(ok_b, "kronos_rank_ft")

    # Cross-sample / cross-date isolation on Kronos-Rank
    s1_other = s1_b.clone()
    s1_other[1:] = (s1_other[1:] + 17) % 1024
    with torch.no_grad():
        ok_other = kronos_rank.forward_tokens(s1_other, s2_b, x_stamp)
    assert torch.equal(ok_b.quantiles[:1], ok_other.quantiles[:1]), "kronos_rank: cross-sample leak"


# ---------------------------------------------------------------------------
# 2. Cross-Date Attention Isolation + Reverse-RED
# ---------------------------------------------------------------------------
def test_within_date_attention_and_v32_full_zero_cross_date_leak_with_reverse_red() -> None:
    """Perturbing stock j on date t2 != t1 leaves stock i on date t1 bit-identical; unmasked attention FAILS (Reverse-RED)."""
    torch.manual_seed(42)
    attn = WithinDateCrossSectionalAttention(d_model=16, n_heads=4, n_inducing=4, dropout=0.0).eval()

    date_ids = torch.tensor([20250102] * 5 + [20250103] * 6 + [20250106] * 4, dtype=torch.long)
    h_base = torch.randn(len(date_ids), 16)
    h_pert = h_base.clone()
    # Violently perturb every stock on date 20250103 and 20250106 (non-constant across features so LayerNorm sees real change)
    other_dates_mask = date_ids != 20250102
    h_pert[other_dates_mask] = torch.randn_like(h_pert[other_dates_mask]) * 10.0

    with torch.no_grad():
        out_base = attn(h_base, date_ids)
        out_pert = attn(h_pert, date_ids)

    # GREEN: exact bit-identity on date 20250102
    _assert_no_cross_date_leak(out_base, out_pert, date_ids, 20250102, "WithinDateCrossSectionalAttention")
    # Sanity: non-constant perturbation of another stock on the SAME date 20250102 DOES affect stocks on 20250102
    h_same = h_base.clone()
    h_same[4] = -h_same[4] * 3.0 + torch.linspace(-5.0, 5.0, 16)
    with torch.no_grad():
        out_same = attn(h_same, date_ids)
    assert not torch.equal(out_base[0], out_same[0]), "Attention failed to mix within the same date!"

    # Reverse-RED: unmasked batch-wide attention (ignoring date_ids) MUST fail our cross-date detector
    fake_single_date = torch.zeros_like(date_ids)
    with torch.no_grad():
        leaky_base = attn(h_base, fake_single_date)
        leaky_pert = attn(h_pert, fake_single_date)
    with pytest.raises(AssertionError, match="CROSS-DATE LEAK"):
        _assert_no_cross_date_leak(leaky_base, leaky_pert, date_ids, 20250102, "unmasked_batch_attention")

    # Full end-to-end C3 (CrossSectionalSpatialForecasterV32) multi-date batch cross-date isolation
    model = CrossSectionalSpatialForecasterV32(
        n_daily_features=20,
        horizon=5,
        context_indices=[6, 7, 8, 9],
        pattern_indices=[10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        token_count=0,
        d_model=16,
        cs_dim=len(CS_CONTEXT_FEATURE_NAMES),
        mkt_dim=len(MARKET_TEMP_FEATURE_NAMES),
        use_cs_context=True,
        use_cs_attn=True,
        use_film=True,
        cs_dropout=0.0,
    ).eval()

    bsz = len(date_ids)
    xd = torch.randn(bsz, 32, 20)
    xcs = torch.randn(bsz, 32, len(CS_CONTEXT_FEATURE_NAMES))
    xmkt = torch.randn(bsz, 32, len(MARKET_TEMP_FEATURE_NAMES))
    mkt_t = xmkt[:, -1, :].clone()

    xd_p, xcs_p, xmkt_p, mkt_t_p = xd.clone(), xcs.clone(), xmkt.clone(), mkt_t.clone()
    other = date_ids != 20250102
    xd_p[other] = torch.randn_like(xd_p[other]) * 10.0
    xcs_p[other] = torch.randn_like(xcs_p[other]) * 10.0
    xmkt_p[other] = torch.randn_like(xmkt_p[other]) * 10.0
    mkt_t_p[other] = xmkt_p[other, -1, :]

    with torch.no_grad():
        ob = model(xd, None, x_cs=xcs, x_mkt=xmkt, mkt_t=mkt_t, date_ids=date_ids)
        op = model(xd_p, None, x_cs=xcs_p, x_mkt=xmkt_p, mkt_t=mkt_t_p, date_ids=date_ids)
    _assert_no_cross_date_leak(ob.quantiles, op.quantiles, date_ids, 20250102, "V32_C3_quantiles")
    _assert_no_cross_date_leak(ob.direction_logits, op.direction_logits, date_ids, 20250102, "V32_C3_logits")


# ---------------------------------------------------------------------------
# 3. Within-Date Permutation Equivariance & Edge Cases (Single-Stock / NaN Targets)
# ---------------------------------------------------------------------------
def test_within_date_permutation_equivariance_and_single_stock_nan_safety() -> None:
    """Row-order invariance of CS context, permutation equivariance of V3.2 attention/C3, and NaN/single-stock grad safety."""
    # A. Row-order invariance of compute_causal_cross_sectional_context
    df = _make_panel_df(n_stocks=8, n_sessions=60, seed=55)
    panel_orig = prepare_panel_v3(df, horizon=5)
    ctx_orig = compute_causal_cross_sectional_context(panel_orig)

    rng = np.random.default_rng(77)
    perm_rows = rng.permutation(len(panel_orig.rows))
    panel_shuf = copy.copy(panel_orig)
    panel_shuf.rows = panel_orig.rows.iloc[perm_rows].reset_index(drop=True)
    ctx_shuf = compute_causal_cross_sectional_context(panel_shuf)

    inv_perm = np.argsort(perm_rows)
    assert np.array_equal(ctx_orig.cs_features, ctx_shuf.cs_features[inv_perm])
    assert np.array_equal(ctx_orig.market_temp, ctx_shuf.market_temp[inv_perm])

    # B. Permutation equivariance of WithinDateCrossSectionalAttention and CrossSectionalSpatialForecasterV32 (C3)
    torch.manual_seed(19)
    date_ids = torch.tensor([20250102] * 7 + [20250103] * 1 + [20250106] * 5, dtype=torch.long)
    bsz = len(date_ids)
    perm = torch.tensor(rng.permutation(bsz), dtype=torch.long)
    inv_t = torch.argsort(perm)

    model = CrossSectionalSpatialForecasterV32(
        n_daily_features=20,
        horizon=5,
        context_indices=[6, 7, 8, 9],
        pattern_indices=list(range(10, 20)),
        token_count=0,
        d_model=16,
        cs_dim=len(CS_CONTEXT_FEATURE_NAMES),
        mkt_dim=len(MARKET_TEMP_FEATURE_NAMES),
        use_cs_context=True,
        use_cs_attn=True,
        use_film=True,
        cs_dropout=0.0,
    ).eval()

    xd = torch.randn(bsz, 32, 20)
    xcs = torch.randn(bsz, 32, len(CS_CONTEXT_FEATURE_NAMES))
    xmkt = torch.randn(bsz, 32, len(MARKET_TEMP_FEATURE_NAMES))
    mkt_t = xmkt[:, -1, :]

    with torch.no_grad():
        o1 = model(xd, None, x_cs=xcs, x_mkt=xmkt, mkt_t=mkt_t, date_ids=date_ids)
        o2 = model(xd[perm], None, x_cs=xcs[perm], x_mkt=xmkt[perm], mkt_t=mkt_t[perm], date_ids=date_ids[perm])

    q_diff = float((o1.quantiles - o2.quantiles[inv_t]).abs().max().item())
    l_diff = float((o1.direction_logits - o2.direction_logits[inv_t]).abs().max().item())
    assert q_diff < 1e-5, f"Permutation equivariance broken for quantiles: max_diff={q_diff:.3e}"
    assert l_diff < 1e-5, f"Permutation equivariance broken for logits: max_diff={l_diff:.3e}"

    # C. Training step with single-stock date + partial NaN targets + all-NaN date -> zero NaN loss & finite grads
    model.train()
    target_scale = torch.full((5, 5), 0.05, dtype=torch.float32)
    target_raw = torch.randn(bsz, 5, 5) * 0.03
    target_raw[0] = float("nan")  # partial NaN inside date 20250102
    target_raw[7] = float("nan")  # single-stock date 20250103 has NaN target
    target_raw[8:] = float("nan")  # entire date 20250106 has NaN targets
    target_scaled = target_raw / target_scale[None, :, :]

    out_tr = model(xd, None, x_cs=xcs, x_mkt=xmkt, mkt_t=mkt_t, date_ids=date_ids)
    bd = combined_v32_loss(
        out_tr,
        target_scaled,
        target_raw,
        date_ids,
        target_scale=target_scale,
        ranking_weight=0.5,
        open_ranking_weight=0.25,
        close_on_open_ranking_weight=0.15,
        mh_ranking_weight=0.15,
    )
    assert torch.isfinite(bd.total), f"Non-finite combined_v32_loss: {bd}"
    bd.total.backward()
    for pname, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {pname}"

    # All-NaN entire batch must also produce 0.0 finite loss and zero NaN gradients
    model.zero_grad(set_to_none=True)
    all_nan = torch.full_like(target_raw, float("nan"))
    out_tr2 = model(xd, None, x_cs=xcs, x_mkt=xmkt, mkt_t=mkt_t, date_ids=date_ids)
    bd2 = combined_v32_loss(
        out_tr2, all_nan, all_nan, date_ids, target_scale=target_scale,
        ranking_weight=0.5, open_ranking_weight=0.25, close_on_open_ranking_weight=0.15, mh_ranking_weight=0.15,
    )
    assert torch.isfinite(bd2.total) and float(bd2.total.item()) == 0.0
    bd2.total.backward()
    for pname, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on all-NaN batch in {pname}"


# ---------------------------------------------------------------------------
# 4. As-Of-t Cross-Section Invariance Under NaN Future Targets + Reverse-RED
# ---------------------------------------------------------------------------
def test_asof_cross_section_invariance_to_nan_targets_and_future_delisting_with_reverse_red() -> None:
    """Setting t+5 targets to NaN (or delisting stocks after t) MUST NOT alter day-t CS features or attention outputs."""
    df = _make_panel_df(n_stocks=10, n_sessions=85, seed=61)
    unique_dates = sorted(df["date"].astype(int).unique())
    origin_t = int(unique_dates[55])

    panel_full = prepare_panel_v3(df, horizon=5)
    ctx_full = compute_causal_cross_sectional_context(panel_full)

    # Scenario A: mutate panel.target to NaN for 4 stocks on origin_t (and flip all_target_valid=False)
    panel_nan = copy.deepcopy(panel_full)
    dates = panel_full.rows["stock_date_int"].to_numpy(dtype=np.int64)
    codes = panel_full.rows["stock_code"].astype(str).to_numpy()
    drop_codes = sorted(set(codes))[:4]
    mask_nan = (dates == origin_t) & np.isin(codes, drop_codes)
    assert int(mask_nan.sum()) == 4
    panel_nan.target[mask_nan] = np.nan
    panel_nan.rows.loc[mask_nan, "all_target_valid"] = False
    ctx_nan = compute_causal_cross_sectional_context(panel_nan)

    # GREEN on real V3.2 code: 0.0 diff!
    _assert_asof_invariance(ctx_full.cs_features[dates == origin_t], ctx_nan.cs_features[dates == origin_t], "cs_features_nan_target")
    _assert_asof_invariance(ctx_full.market_temp[dates == origin_t], ctx_nan.market_temp[dates == origin_t], "market_temp_nan_target")

    # Scenario B: physically delete all bars > origin_t for those 4 stocks (true future delisting/suspension!)
    d_col = df["date"].astype(int)
    df_delist = df[~((d_col > origin_t) & df["code"].isin(drop_codes))].reset_index(drop=True)
    panel_delist = prepare_panel_v3(df_delist, horizon=5)
    ctx_delist = compute_causal_cross_sectional_context(panel_delist)

    d_del = panel_delist.rows["stock_date_int"].to_numpy(dtype=np.int64)
    # Match rows on origin_t by stock_code
    sub_full = panel_full.rows.index[dates == origin_t].to_numpy()
    sub_del = panel_delist.rows.index[d_del == origin_t].to_numpy()
    assert len(sub_full) == len(sub_del) == 10
    ord_f = np.argsort(panel_full.rows.iloc[sub_full]["stock_code"].to_numpy())
    ord_d = np.argsort(panel_delist.rows.iloc[sub_del]["stock_code"].to_numpy())
    _assert_asof_invariance(
        ctx_full.cs_features[sub_full[ord_f]],
        ctx_delist.cs_features[sub_del[ord_d]],
        "cs_features_future_delisting",
    )
    _assert_asof_invariance(
        ctx_full.market_temp[sub_full[ord_f]],
        ctx_delist.market_temp[sub_del[ord_d]],
        "market_temp_future_delisting",
    )
    # Verify those 4 stocks truly have NaN h5 targets in panel_delist YET stay in test_asof_indices!
    splits_del = split_windows_v3(
        panel_delist, lookback=32, train_end=int(unique_dates[40]), valid_end=int(unique_dates[50]), test_end=int(unique_dates[-1])
    )
    test_asof_t = [i for i in splits_del.test_asof_indices if int(panel_delist.rows.iloc[i]["stock_date_int"]) == origin_t]
    test_eval_t = [i for i in splits_del.test_indices if int(panel_delist.rows.iloc[i]["stock_date_int"]) == origin_t]
    assert len(test_asof_t) == 10 and len(test_eval_t) == 6

    # Reverse-RED: post-hoc filtering cross-sectional ranks by `all_target_valid == True` MUST fail our detector!
    def _leaky_posthoc_target_filtered_ranks(p: object) -> np.ndarray:
        r_idx = np.flatnonzero((p.rows["stock_date_int"].to_numpy() == origin_t) & p.rows["all_target_valid"].to_numpy(dtype=bool))
        closes = p.rows.iloc[r_idx]["close"].to_numpy(dtype=np.float64)
        ranks = 2.0 * ((rankdata(closes, method="average") - 1.0) / max(1, len(closes) - 1)) - 1.0
        # Return values only for the 6 surviving stocks
        surv = ~np.isin(p.rows.iloc[r_idx]["stock_code"].to_numpy(), drop_codes)
        return ranks[surv]

    leaky_full_ranks = _leaky_posthoc_target_filtered_ranks(panel_full)
    leaky_nan_ranks = _leaky_posthoc_target_filtered_ranks(panel_nan)
    with pytest.raises(AssertionError, match="POST-HOC TARGET-FILTER LEAK"):
        _assert_asof_invariance(leaky_full_ranks, leaky_nan_ranks, "injected_posthoc_label_filtered_cs_ranks")


# ---------------------------------------------------------------------------
# 5. Sealed Holdout Guard (> 2026-09-24) & Validation-Only Orthogonal Fusion
# ---------------------------------------------------------------------------
def test_sealed_holdout_guard_and_validation_only_orthogonal_fusion(tmp_path: Path) -> None:
    """Dates > 2026-09-24 MUST raise PermissionError across V3.2 entry points; fusion locks weights strictly on validation."""
    # Sealed holdout guard
    assert_holdout_sealed(np.array([20240102, 20260924], dtype=np.int64))
    with pytest.raises(PermissionError, match="SEALED HOLDOUT VIOLATION"):
        assert_holdout_sealed(np.array([20260924, 20260925], dtype=np.int64))

    # Build a synthetic panel crossing 2026-09-24 -> verify train_v32 / academic / kronos_rank all refuse!
    df_cross = _make_panel_df(n_stocks=6, n_sessions=60, start_date="2026-08-03", seed=73)
    assert int(df_cross["date"].astype(int).max()) > SEALED_HOLDOUT_AFTER_DATE
    panel_cross = prepare_panel_v3(df_cross, horizon=5)
    ctx_cross = compute_causal_cross_sectional_context(panel_cross)
    u_dates = sorted(panel_cross.rows["stock_date_int"].unique())
    sp = split_windows_v3(panel_cross, lookback=32, train_end=int(u_dates[40]), valid_end=int(u_dates[48]), test_end=int(u_dates[-1]))

    with pytest.raises(PermissionError, match="SEALED HOLDOUT VIOLATION"):
        train_v32_single_seed(
            panel_cross, ctx_cross,
            train_asof_indices=sp.train_asof_indices, valid_asof_indices=sp.valid_asof_indices, test_asof_indices=sp.test_asof_indices,
            cfg=make_v32_arm_config("v32_cs_context", epochs=1), fold_id="fold_sealed", seed=7, out_dir=tmp_path / "v32_s",
            device=torch.device("cpu"),
        )
    with pytest.raises(PermissionError, match="SEALED HOLDOUT VIOLATION"):
        train_academic_baseline_single_seed(
            panel_cross,
            train_indices=sp.train_indices, valid_indices=sp.valid_indices, valid_asof_indices=sp.valid_asof_indices, test_asof_indices=sp.test_asof_indices,
            cfg=AcademicBaselineConfig(model_name="dlinear_rank", arch="dlinear_rank", epochs=1), fold_id="fold_sealed", seed=7, out_dir=tmp_path / "acad_s",
            device=torch.device("cpu"),
        )
    with pytest.raises(PermissionError, match="SEALED HOLDOUT VIOLATION"):
        pretokenize_panel_for_kronos(panel_cross, lookback=32, device="cpu", tokenizer_sha256="dummy")

    # Orthogonal fusion: perturbing test targets MUST NOT alter locked validation weight!
    rng = np.random.default_rng(101)
    def _make_pred_parquet(path: Path, dates_list: list[int], noise_scale: float, flip: bool = False) -> None:
        rows = []
        for d in dates_list:
            y = rng.normal(0.0, 0.04, size=10)
            s = (-y if flip else y) + rng.normal(0.0, noise_scale, size=10)
            for i in range(10):
                rows.append({"stock_code": f"00{i:04d}", "stock_date": d, "score_primary": s[i], "h5_actual_close_log_relative": y[i]})
        df_s = pd.DataFrame(rows)
        from daily_k_forecast_v3.config import ACTUAL_COLS, make_canonical_prediction_frame, write_prediction_parquet
        act = {c: np.zeros(len(df_s), dtype=np.float64) for c in ACTUAL_COLS}
        act["h5_actual_close_log_relative"] = df_s["h5_actual_close_log_relative"].to_numpy()
        frame = make_canonical_prediction_frame(
            keys=df_s[["stock_code", "stock_date"]],
            actuals=act,
            predictions={},
            score_primary=df_s["score_primary"].to_numpy(),
            model_name="m",
            track="A_ohlcva",
            fold_id="fold_2026",
            seed=0,
            has_minute=False,
        )
        write_prediction_parquet(frame, path)

    val_dates = [20250701 + i for i in range(10)]
    test_dates = [20260105 + i for i in range(10)]
    f_dir = tmp_path / "fusion"
    f_dir.mkdir()
    # Make v32 strong on valid, lgbm weak on valid -> locked_weight_v32 should be high (>= 0.8)
    _make_pred_parquet(f_dir / "v32_va.parquet", val_dates, noise_scale=0.005)
    _make_pred_parquet(f_dir / "lgb_va.parquet", val_dates, noise_scale=0.20)
    _make_pred_parquet(f_dir / "v32_te.parquet", test_dates, noise_scale=0.05)
    _make_pred_parquet(f_dir / "lgb_te.parquet", test_dates, noise_scale=0.05)

    a1 = build_orthogonal_fusion_diagnostic(
        v32_valid_path=f_dir / "v32_va.parquet", v32_test_path=f_dir / "v32_te.parquet",
        lgbm_valid_path=f_dir / "lgb_va.parquet", lgbm_test_path=f_dir / "lgb_te.parquet",
        fold_id="fold_2026", out_dir=f_dir / "out1", min_stocks_per_day=5,
    )
    # Now invert test targets completely -> locked_weight_v32 MUST remain bit-identical!
    te1 = pd.read_parquet(f_dir / "v32_te.parquet")
    te2 = pd.read_parquet(f_dir / "lgb_te.parquet")
    te1["h5_actual_close_log_relative"] = -te1["h5_actual_close_log_relative"]
    te2["h5_actual_close_log_relative"] = -te2["h5_actual_close_log_relative"]
    te1.to_parquet(f_dir / "v32_te_inv.parquet", index=False)
    te2.to_parquet(f_dir / "lgb_te_inv.parquet", index=False)
    a2 = build_orthogonal_fusion_diagnostic(
        v32_valid_path=f_dir / "v32_va.parquet", v32_test_path=f_dir / "v32_te_inv.parquet",
        lgbm_valid_path=f_dir / "lgb_va.parquet", lgbm_test_path=f_dir / "lgb_te_inv.parquet",
        fold_id="fold_2026", out_dir=f_dir / "out2", min_stocks_per_day=5,
    )
    assert a1["not_a_single_model_claim"] is True
    assert a1["locked_weight_v32"] == a2["locked_weight_v32"]
    assert a1["locked_weight_v32"] >= 0.7


# ---------------------------------------------------------------------------
# 6. Public Data Builder & Zero-Private-Data End-to-End Smoke Test
# ---------------------------------------------------------------------------
def test_public_data_builder_converters_and_synthetic_v32_e2e_pipeline(tmp_path: Path) -> None:
    """Verify AkShare/Baostock/Tushare offline converters + deterministic synthetic E2E V3.2 run (zero private files)."""
    # A. AkShare Chinese headers + lots -> shares x100 auto-detection + max_date holdout seal
    ak_df = pd.DataFrame(
        {
            "股票代码": ["000001", "000001", "000001"],
            "日期": ["2026-09-23", "2026-09-24", "2026-09-25"],
            "开盘": [10.0, 10.2, 10.5],
            "最高": [10.5, 10.6, 10.8],
            "最低": [9.9, 10.0, 10.3],
            "收盘": [10.2, 10.4, 10.7],
            "成交量": [1000.0, 1200.0, 1500.0],  # lots (100 shares each)
            "成交额": [1020000.0, 1248000.0, 1605000.0],  # CNY -> implied VWAP/close ~ 100
        }
    )
    ak_out, ak_aud = convert_public_daily_frame(ak_df, schema="auto", max_date=SEALED_HOLDOUT_AFTER_DATE)
    assert ak_aud["detected_schema"] == "akshare"
    assert ak_aud["volume_scale_applied"] == 100.0
    assert len(ak_out) == 2 and int(ak_out["date"].astype(int).max()) == 20260924
    assert np.allclose(ak_out["physical_volume"].to_numpy(), [100000.0, 120000.0])

    # B. Tushare ts_code + thousand-CNY x1000 + lots x100 + non-A-share filter
    ts_df = pd.DataFrame(
        {
            "ts_code": ["600519.SH", "900901.SH"],  # 900901 is B-share -> dropped
            "trade_date": ["20250102", "20250102"],
            "open": [1500.0, 1.0],
            "high": [1520.0, 1.1],
            "low": [1490.0, 0.9],
            "close": [1510.0, 1.05],
            "vol": [500.0, 100.0],  # lots
            "amount": [75500.0, 10.5],  # thousand CNY -> *1000 = 75,500,000 CNY
        }
    )
    ts_out, ts_aud = convert_public_daily_frame(ts_df, schema="auto")
    assert ts_aud["detected_schema"] == "tushare"
    assert ts_aud["non_a_share_dropped"] == 1
    assert ts_aud["amount_scale_applied"] == 1000.0 and ts_aud["volume_scale_applied"] == 100.0
    assert len(ts_out) == 1 and ts_out["code"].iloc[0] == "600519"

    # C. Baostock directory of per-stock CSVs + tradestatus=0 halt drop + duplicate rejection
    bs_dir = tmp_path / "baostock_csvs"
    bs_dir.mkdir()
    pd.DataFrame(
        {
            "date": ["2025-01-02", "2025-01-03"],
            "code": ["sz.000002", "sz.000002"],
            "open": [8.0, 8.0],
            "high": [8.2, 8.0],
            "low": [7.9, 8.0],
            "close": [8.1, 8.0],
            "volume": [200000.0, 0.0],
            "amount": [1620000.0, 0.0],
            "tradestatus": [1, 0],  # 0 = halted
        }
    ).to_csv(bs_dir / "sz_000002.csv", index=False)
    bs_audit = convert_public_daily_bars(bs_dir, tmp_path / "bs_panel.parquet")
    assert bs_audit["detected_schema"] == "baostock"
    assert bs_audit["halted_tradestatus_dropped"] == 1
    assert bs_audit["output_validation"]["rows"] == 1

    with pytest.raises(ValueError, match="Duplicate"):
        convert_public_daily_frame(pd.concat([ak_df.iloc[:1], ak_df.iloc[:1]], ignore_index=True))

    # D. Deterministic synthetic panel -> V3.2 C1/C2/C3 + DLinear-Rank + PatchTST-Rank + Fusion + Report (zero mocks!)
    syn_path = tmp_path / "syn_panel.parquet"
    df_syn1, meta1 = generate_synthetic_panel(syn_path, n_stocks=16, n_sessions=120, start_date="2024-01-02", seed=42, inject_halts=True)
    df_syn2, _ = generate_synthetic_panel(None, n_stocks=16, n_sessions=120, start_date="2024-01-02", seed=42, inject_halts=True)
    pd.testing.assert_frame_equal(df_syn1, df_syn2)
    val_rep = validate_public_panel(syn_path)
    assert val_rep["valid"] is True and val_rep["weekend_sessions"] == 0 and meta1["halt_events"] >= 0

    panel = prepare_panel_v3(syn_path, horizon=5)
    u_dates = sorted(panel.rows["stock_date_int"].unique())
    splits = split_windows_v3(
        panel, lookback=32, train_end=int(u_dates[70]), valid_end=int(u_dates[92]), test_end=int(u_dates[-1])
    )
    run_dir = tmp_path / "v32_e2e"
    cpu = torch.device("cpu")

    v32_res = run_v32_ablation_fold(
        panel,
        splits=splits,
        fold_id="fold_2026",
        out_dir=run_dir / "models",
        arms=("v32_cs_context", "v32_cs_attn", "v32_full"),
        seeds=(7,),
        epochs=1,
        batch_size=128,
        d_model=16,
        device=cpu,
        resume=False,
        data_fingerprint="syn_e2e",
    )
    assert v32_res["val_selected_v32_arm"] in ("v32_cs_context", "v32_cs_attn", "v32_full")

    dl_meta = train_academic_baseline_single_seed(
        panel,
        train_indices=splits.train_indices, valid_indices=splits.valid_indices,
        valid_asof_indices=splits.valid_asof_indices, test_asof_indices=splits.test_asof_indices,
        cfg=AcademicBaselineConfig(model_name="dlinear_rank", arch="dlinear_rank", batch_size=128, epochs=1, seeds=(7,)),
        fold_id="fold_2026", seed=7, out_dir=run_dir / "academic", device=cpu, resume=False, data_fingerprint="syn_e2e",
    )
    pt_meta = train_academic_baseline_single_seed(
        panel,
        train_indices=splits.train_indices, valid_indices=splits.valid_indices,
        valid_asof_indices=splits.valid_asof_indices, test_asof_indices=splits.test_asof_indices,
        cfg=AcademicBaselineConfig(model_name="patchtst_rank", arch="patchtst_rank", d_model=16, batch_size=128, epochs=1, seeds=(7,)),
        fold_id="fold_2026", seed=7, out_dir=run_dir / "academic", device=cpu, resume=False, data_fingerprint="syn_e2e",
    )

    # Verify all generated Parquets conform strictly to 63-col canonical schema
    pred_map = {
        "v32_cs_context": Path(v32_res["arms"]["v32_cs_context"]["ensemble_test_path"]),
        "v32_cs_attn": Path(v32_res["arms"]["v32_cs_attn"]["ensemble_test_path"]),
        "v32_full": Path(v32_res["arms"]["v32_full"]["ensemble_test_path"]),
        "dlinear_rank": Path(dl_meta["test_prediction_path"]),
        "patchtst_rank": Path(pt_meta["test_prediction_path"]),
    }
    for mname, ppath in pred_map.items():
        validate_prediction_schema(pd.read_parquet(ppath), strict=True)

    # Orthogonal fusion diagnostic + independent rescore + V3.2 report + SHA256.txt
    fusion_aud = build_orthogonal_fusion_diagnostic(
        v32_valid_path=Path(v32_res["arms"]["v32_full"]["ensemble_valid_path"]),
        v32_test_path=Path(v32_res["arms"]["v32_full"]["ensemble_test_path"]),
        lgbm_valid_path=Path(dl_meta["valid_prediction_path"]),
        lgbm_test_path=Path(dl_meta["test_prediction_path"]),
        fold_id="fold_2026",
        out_dir=run_dir / "fusion_diagnostic",
        min_stocks_per_day=5,
    )
    pred_map["v32_lgbm_orthogonal_fusion"] = Path(fusion_aud["test_parquet"])

    scored = score_prediction_suite(
        pred_map,
        suite_name="v32_syn_e2e",
        universe="synthetic_16",
        fold_id="fold_2026",
        out_dir=run_dir / "scored",
        raw_panel=df_syn1,
        contrasts=[
            ("v32_full", "v32_cs_context"),
            ("v32_full", "dlinear_rank"),
            ("v32_full", "patchtst_rank"),
        ],
        min_stocks_per_day=5,
    )
    rep = generate_v32_report(
        run_dir,
        scored_payloads=[scored],
        fusion_audits=[fusion_aud],
        commands_run=[{"stage": "pytest_e2e", "cmd": "synthetic_v32_e2e"}],
    )
    assert Path(rep["report_path"]).exists()
    assert Path(rep["manifest_path"]).exists()
    assert Path(rep["sha256_path"]).exists() and rep["sha256_file_count"] >= 10
    report_txt = Path(rep["report_path"]).read_text(encoding="utf-8")
    assert "PENDING_INDEPENDENT_AUDIT" in report_txt
    assert "v32_full" in report_txt and "dlinear_rank" in report_txt and "patchtst_rank" in report_txt
