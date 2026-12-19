"""Tests for pairwise ranking loss, chronological OOF residual learning, and exact statistical metrics.

Covers Task Section 6 Items 3 & 4 and AGENTS.md Section 8:
1. Pairwise ranking loss: never pairs across dates, stock permutation invariance within date,
   chunked vs dense equivalence, inverted scores give strictly higher loss than true ordering,
   and all-flat / single-stock / all-missing dates produce ZERO NaN and finite gradients.
2. OOF residual learning: every OOF base fit uses ONLY rows with label_end_date < origin_date
   (plus Reverse-RED check catching in-sample and boundary leakage!), zero residual recovers
   exact base prediction, direction target ALWAYS uses full return (not residual), and quantiles
   restore cleanly to full return space.
3. Metrics: constant scores NEVER yield fake IC; hand-calculated small dataset verifies exact
   Spearman with ties, equal-date averaging, partial rank correlation, contiguous date-block
   bootstrap (including refusal of multi-year non-contiguous stitching), and Holm-Bonferroni.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import rankdata

from daily_k_forecast_v2.model import ForecastOutput
from daily_k_forecast_v3.config import make_canonical_prediction_frame
from daily_k_forecast_v3.dataset import (
    BASE_NAMES,
    DateBatchSampler,
    StandardizerV3,
    assemble_feature_matrix,
    fit_transforms_train_only,
    prepare_panel_v3,
    split_windows_v3,
)
from daily_k_forecast_v3.metrics import (
    block_bootstrap_mean,
    compute_partial_rank_correlation,
    daily_spearman_rank_ic,
    holm_bonferroni,
    paired_block_bootstrap,
    paired_contrast_from_frames,
)
from daily_k_forecast_v3.model import (
    SpatialSequenceForecasterV3,
    combined_v3_loss,
    cross_sectional_pairwise_ranking_loss,
    forecast_loss_v3,
)
from daily_k_forecast_v3.oof_residual import (
    _fit_ridge_on_rows,
    build_chronological_oof_residuals,
    extract_causal_base_features,
    reconstruct_full_quantiles,
    reconstruct_full_return,
    verify_oof_no_leakage,
)
from daily_k_forecast_v3.train import TrainConfigV3, _build_scaled_target_tensor, predict_to_canonical_frame


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_oof_panel(n_days: int = 160, n_stocks: int = 12, seed: int = 1234) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-03", periods=n_days)
    date_ints = np.array([int(d.strftime("%Y%m%d")) for d in dates], dtype=np.int32)
    frames: list[pd.DataFrame] = []
    for s in range(n_stocks):
        code = f"{s + 1:06d}"
        log_rets = rng.normal(0.0003, 0.02, size=n_days)
        close = 15.0 * np.exp(np.cumsum(log_rets))
        open_px = close * np.exp(rng.normal(0.0, 0.004, size=n_days))
        spread = np.abs(rng.normal(0.01, 0.004, size=n_days)) + 0.002
        high = np.maximum(open_px, close) * (1.0 + spread)
        low = np.minimum(open_px, close) * np.maximum(0.5, 1.0 - spread)
        vol = rng.uniform(5e5, 2e6, size=n_days)
        amt = vol * close
        frames.append(
            pd.DataFrame(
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
        )
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 1. Pairwise Ranking Loss Tests
# ---------------------------------------------------------------------------
def test_pairwise_ranking_loss_never_pairs_across_dates_and_matches_exact_formula() -> None:
    """Adding an arbitrary per-date shift to scores leaves loss bit-identical; matches hand formula."""
    # Date 1 has high targets & low scores (but correctly ordered within Date 1)
    # Date 2 has low targets & high scores (but correctly ordered within Date 2)
    date_ids = torch.tensor([20260105, 20260105, 20260105, 20260106, 20260106], dtype=torch.long)
    targets = torch.tensor([10.0, 10.5, 10.5, -10.5, -10.0], dtype=torch.float64)
    scores_a = torch.tensor([-5.0, -4.0, -4.5, 8.0, 9.0], dtype=torch.float64)

    # Shift Date 1 scores by +1000 and Date 2 scores by -500 -> if any cross-date pair existed, loss would explode!
    scores_shifted = scores_a + torch.tensor([1000.0, 1000.0, 1000.0, -500.0, -500.0], dtype=torch.float64)

    loss_a = cross_sectional_pairwise_ranking_loss(scores_a, targets, date_ids, score_scale=0.5)
    loss_shifted = cross_sectional_pairwise_ranking_loss(scores_shifted, targets, date_ids, score_scale=0.5)
    assert torch.isclose(loss_a, loss_shifted, rtol=0.0, atol=1e-12)

    # Exact hand-computed value:
    # Date 1 valid pairs (y_i > y_j, ties excluded!): (1, 0) and (2, 0).
    #   ds_10 = (-4.0 - (-5.0)) / 0.5 = 2.0; ds_20 = (-4.5 - (-5.0)) / 0.5 = 1.0
    #   L_d1 = 0.5 * (log(1 + exp(-2.0)) + log(1 + exp(-1.0)))
    # Date 2 valid pair: (4, 3).
    #   ds_43 = (9.0 - 8.0) / 0.5 = 2.0
    #   L_d2 = log(1 + exp(-2.0))
    # Equal-date average: (L_d1 + L_d2) / 2
    sp = lambda v: math.log1p(math.exp(-v))
    expected = 0.5 * (0.5 * (sp(2.0) + sp(1.0)) + sp(2.0))
    assert float(loss_a.item()) == pytest.approx(expected, abs=1e-12)


def test_pairwise_ranking_loss_permutation_invariance_ordering_and_chunk_equivalence() -> None:
    """Permutation invariance (loss + gradients), chunked==dense, and inverted > constant > true."""
    rng = np.random.default_rng(77)
    date_ids = torch.tensor([1] * 8 + [2] * 6 + [3] * 10, dtype=torch.long)
    targets = torch.tensor(rng.normal(0.0, 0.05, size=len(date_ids)), dtype=torch.float64)
    # Introduce an exact tie within date 1
    targets[1] = targets[0]

    true_scores = targets.clone().detach().requires_grad_(True)
    const_scores = torch.zeros_like(targets, requires_grad=True)
    inv_scores = (-targets).clone().detach().requires_grad_(True)

    loss_true = cross_sectional_pairwise_ranking_loss(true_scores, targets, date_ids, score_scale=0.05)
    loss_const = cross_sectional_pairwise_ranking_loss(const_scores, targets, date_ids, score_scale=0.05)
    loss_inv = cross_sectional_pairwise_ranking_loss(inv_scores, targets, date_ids, score_scale=0.05)
    assert float(loss_true) < float(loss_const) < float(loss_inv)
    assert float(loss_const) == pytest.approx(math.log(2.0), abs=1e-12)

    # Chunked path (chunk_size=3) MUST equal dense path (chunk_size=512)
    loss_chunked = cross_sectional_pairwise_ranking_loss(
        true_scores.detach(), targets, date_ids, score_scale=0.05, chunk_size=3
    )
    assert float(loss_chunked) == pytest.approx(float(loss_true), abs=1e-12)

    # Random permutation across the ENTIRE batch (mixing stocks within and across dates)
    loss_true.backward()
    grad_orig = true_scores.grad.clone()

    perm = torch.tensor(rng.permutation(len(date_ids)), dtype=torch.long)
    s_perm = targets[perm].clone().detach().requires_grad_(True)
    loss_perm = cross_sectional_pairwise_ranking_loss(s_perm, targets[perm], date_ids[perm], score_scale=0.05)
    loss_perm.backward()
    assert float(loss_perm) == pytest.approx(float(loss_true), abs=1e-12)
    torch.testing.assert_close(s_perm.grad, grad_orig[perm], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "case",
    ["all_flat", "single_stock_per_date", "all_missing_targets", "all_missing_scores", "mixed_edge_dates", "single_item"],
)
def test_pairwise_ranking_loss_edge_cases_produce_zero_nan_and_finite_gradients(case: str) -> None:
    """All-flat, single-stock, all-missing, and mixed degenerate batches produce ZERO NaN and finite grads."""
    if case == "all_flat":
        scores = torch.tensor([0.1, -0.2, 0.3, 0.4], dtype=torch.float32, requires_grad=True)
        targets = torch.zeros(4, dtype=torch.float32)
        date_ids = torch.tensor([1, 1, 2, 2], dtype=torch.long)
    elif case == "single_stock_per_date":
        scores = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float32, requires_grad=True)
        targets = torch.tensor([0.05, -0.02, 0.01], dtype=torch.float32)
        date_ids = torch.tensor([1, 2, 3], dtype=torch.long)
    elif case == "all_missing_targets":
        scores = torch.tensor([0.1, -0.2, 0.3, 0.4], dtype=torch.float32, requires_grad=True)
        targets = torch.full((4,), float("nan"), dtype=torch.float32)
        date_ids = torch.tensor([1, 1, 1, 1], dtype=torch.long)
    elif case == "all_missing_scores":
        scores = torch.full((4,), float("nan"), dtype=torch.float32, requires_grad=True)
        targets = torch.tensor([0.01, 0.02, 0.03, 0.04], dtype=torch.float32)
        date_ids = torch.tensor([1, 1, 2, 2], dtype=torch.long)
    elif case == "mixed_edge_dates":
        # Date 1: flat; Date 2: single stock; Date 3: all-NaN targets; Date 4: valid non-flat pair
        scores = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, -0.1, 0.8], dtype=torch.float32, requires_grad=True)
        targets = torch.tensor([0.0, 0.0, 0.05, float("nan"), float("nan"), -0.03, 0.04], dtype=torch.float32)
        date_ids = torch.tensor([1, 1, 2, 3, 3, 4, 4], dtype=torch.long)
    else:
        scores = torch.tensor([0.5], dtype=torch.float32, requires_grad=True)
        targets = torch.tensor([0.01], dtype=torch.float32)
        date_ids = torch.tensor([1], dtype=torch.long)

    loss = cross_sectional_pairwise_ranking_loss(scores, targets, date_ids, score_scale=0.05)
    assert torch.isfinite(loss), f"Non-finite loss in edge case {case}: {loss}"
    loss.backward()
    assert scores.grad is not None and torch.isfinite(scores.grad).all(), f"Non-finite grad in edge case {case}: {scores.grad}"
    if case != "mixed_edge_dates":
        assert float(loss.item()) == 0.0
        assert torch.equal(scores.grad, torch.zeros_like(scores))


def test_date_batch_sampler_never_splits_a_trading_date_across_batches() -> None:
    """DateBatchSampler keeps every stock on a trading date inside the exact same mini-batch."""
    rng = np.random.default_rng(7)
    date_ids = np.repeat(np.arange(20260101, 20260121, dtype=np.int64), 10)
    rng.shuffle(date_ids)
    sampler = DateBatchSampler(date_ids, max_batch_size=25, shuffle_dates=True, seed=7)
    seen_dates: set[int] = set()
    all_positions: list[int] = []
    for batch in sampler:
        all_positions.extend(batch)
        batch_dates = set(date_ids[batch].tolist())
        assert seen_dates.isdisjoint(batch_dates), f"Trading date split across batches: {seen_dates & batch_dates}"
        seen_dates.update(batch_dates)
    assert sorted(all_positions) == list(range(len(date_ids)))


# ---------------------------------------------------------------------------
# 2. OOF Residual Learning (GREEN + Reverse-RED)
# ---------------------------------------------------------------------------
def test_oof_base_fits_strictly_prior_labels_and_reverse_red_catches_insample_leakage() -> None:
    """Every OOF fit uses ONLY label_end_date < origin_date; perturbing >= block_start leaves block pred bit-identical."""
    raw = _make_oof_panel(n_days=160, n_stocks=12, seed=1234)
    cal = np.sort(raw["date"].unique())
    train_end = int(cal[105])
    valid_end = int(cal[130])
    test_end = int(cal[155])

    panel = prepare_panel_v3(raw, horizon=5, a_share_only=False)
    splits = split_windows_v3(panel, lookback=24, train_end=train_end, valid_end=valid_end, test_end=test_end)

    bundle = build_chronological_oof_residuals(
        panel,
        splits,
        horizon=5,
        warmup_days=30,
        block_days=10,
        alpha=100.0,  # fixed alpha to test exact per-block invariance to later targets
        test_fit_boundary="valid_end",
    )
    assert verify_oof_no_leakage(bundle, panel)["passed"] is True
    assert bundle.audit["all_blocks_strictly_causal"] is True
    assert len(bundle.block_audits) >= 3

    # Check EVERY single block boundary invariant directly
    origin_dates = panel.rows["stock_date_int"].to_numpy(dtype=np.int32)
    label_end_dates = panel.rows["label_end_date_int"].to_numpy(dtype=np.int32)
    for blk in bundle.block_audits:
        assert blk["max_fit_label_end_date"] < blk["block_start_date"]
        assert blk["max_fit_origin_date"] < blk["block_start_date"]

    # Functional causality proof: perturb targets y_h5 for ALL rows with label_end_date >= block_1_start!
    # Block 1 predictions MUST remain bit-identical!
    blk1 = bundle.block_audits[1]
    b1_start = int(blk1["block_start_date"])
    b1_end = int(blk1["block_end_date"])

    panel_pert = copy.deepcopy(panel)
    future_or_insample = label_end_dates >= b1_start
    assert future_or_insample.any()
    panel_pert.target[future_or_insample, 4, 3] = 99.0  # Massive target corruption on/after block 1!

    bundle_pert = build_chronological_oof_residuals(
        panel_pert,
        splits,
        horizon=5,
        warmup_days=30,
        block_days=10,
        alpha=100.0,
        test_fit_boundary="valid_end",
    )
    b1_rows = splits.train_indices[(origin_dates[splits.train_indices] >= b1_start) & (origin_dates[splits.train_indices] <= b1_end)]
    assert len(b1_rows) > 0
    # GREEN: real V3 OOF predictions on block 1 are bit-identical despite massive target corruption >= b1_start!
    assert np.array_equal(bundle.base_pred[b1_rows], bundle_pert.base_pred[b1_rows])

    # Reverse-RED 1: Deliberately inject in-sample leakage (fitting Ridge on block 1 itself or label_end_date == b1_start)
    # -> PROVE our perturbation check FAILS (RED)!
    x_base, _ = extract_causal_base_features(panel)
    y_clean = panel.target[:, 4, 3].astype(np.float64)
    y_corrupt = panel_pert.target[:, 4, 3].astype(np.float64)
    leaky_fit_idx = splits.train_indices[origin_dates[splits.train_indices] <= b1_end]  # includes block 1 (in-sample leak!)
    m_clean = _fit_ridge_on_rows(x_base, y_clean, origin_dates, label_end_dates, leaky_fit_idx, alpha=100.0)
    m_corrupt = _fit_ridge_on_rows(x_base, y_corrupt, origin_dates, label_end_dates, leaky_fit_idx, alpha=100.0)
    with pytest.raises(AssertionError):
        assert np.array_equal(m_clean.predict(x_base[b1_rows]), m_corrupt.predict(x_base[b1_rows]))

    # Reverse-RED 2: verify_oof_no_leakage MUST catch tampered block with max_fit_label_end_date == block_start_date!
    tampered = copy.deepcopy(bundle)
    tampered.block_audits[1]["max_fit_label_end_date"] = b1_start
    with pytest.raises(AssertionError, match="leaks future labels"):
        verify_oof_no_leakage(tampered, panel)


def test_residual_zero_recovery_full_return_direction_and_quantile_unscaling() -> None:
    """Zero residual recovers exact base prediction; direction uses full return; quantiles restore to full space."""
    # 1. Analytic helpers
    y_base = np.array([-0.04, 0.0, 0.035, 0.08], dtype=np.float64)
    zeros = np.zeros_like(y_base)
    assert np.array_equal(reconstruct_full_return(y_base, zeros, 0.025), y_base)

    q_resid_scaled = np.array([[-1.0, 0.0, 1.5], [-0.5, 0.2, 0.8], [-2.0, -0.5, 1.0], [-0.1, 0.0, 0.1]])
    q_full = reconstruct_full_quantiles(y_base, q_resid_scaled, 0.02)
    np.testing.assert_allclose(q_full[:, 0], y_base + q_resid_scaled[:, 0] * 0.02, atol=1e-12)
    np.testing.assert_allclose(q_full[:, 1], y_base + q_resid_scaled[:, 1] * 0.02, atol=1e-12)
    np.testing.assert_allclose(q_full[:, 2], y_base + q_resid_scaled[:, 2] * 0.02, atol=1e-12)

    # 2. Direction head ALWAYS targets FULL return > 0 (NOT residual > 0!)
    # Craft cases where full_return and residual have OPPOSITE signs:
    #   sample 0: base=+0.05, full=+0.02 -> residual=-0.03 < 0, but FULL return > 0 (direction label MUST be 1!)
    #   sample 1: base=-0.05, full=-0.02 -> residual=+0.03 > 0, but FULL return < 0 (direction label MUST be 0!)
    #   sample 2: base=+0.02, full=0.00 -> flat full return (MUST be excluded from BCE!)
    target_scaled = torch.zeros((3, 5, 5), dtype=torch.float32)
    target_scaled[0, 4, 3] = -1.5  # negative scaled residual
    target_scaled[1, 4, 3] = +1.5  # positive scaled residual
    target_scaled[2, 4, 3] = -1.0  # negative residual on flat full return
    full_close_h5 = torch.tensor([+0.02, -0.02, 0.0], dtype=torch.float32)

    dummy_q = torch.zeros((3, 5, 5, 3), dtype=torch.float32)
    logits_align_full = torch.zeros((3, 5), dtype=torch.float32)
    logits_align_full[0, 4] = +3.0  # predicts UP (matches full=+0.02)
    logits_align_full[1, 4] = -3.0  # predicts DOWN (matches full=-0.02)
    logits_align_full[2, 4] = +9.0  # arbitrary on flat sample

    logits_align_resid = torch.zeros((3, 5), dtype=torch.float32)
    logits_align_resid[0, 4] = -3.0  # matches residual sign (WRONG for full return!)
    logits_align_resid[1, 4] = +3.0  # matches residual sign (WRONG for full return!)
    logits_align_resid[2, 4] = -9.0

    loss_full_dir = forecast_loss_v3(
        ForecastOutput(dummy_q, logits_align_full), target_scaled, full_close_h5=full_close_h5
    )
    loss_resid_dir = forecast_loss_v3(
        ForecastOutput(dummy_q, logits_align_resid), target_scaled, full_close_h5=full_close_h5
    )
    assert float(loss_full_dir) < float(loss_resid_dir), "Direction head mistakenly targeted residual instead of full return!"

    # Verify flat full_close_h5[2] == 0.0 has ZERO effect on BCE loss
    logits_flat_flip = logits_align_full.clone()
    logits_flat_flip[2, 4] = -9.0
    loss_flat_flip = forecast_loss_v3(
        ForecastOutput(dummy_q, logits_flat_flip), target_scaled, full_close_h5=full_close_h5
    )
    assert float(loss_flat_flip) == pytest.approx(float(loss_full_dir), abs=1e-7)

    # 3. End-to-end model inference with zeroed H5 quantile head recovers exact base_pred + full-space quantiles
    raw = _make_oof_panel(n_days=140, n_stocks=6, seed=2468)
    cal = np.sort(raw["date"].unique())
    panel = prepare_panel_v3(raw, horizon=5, a_share_only=False)
    splits = split_windows_v3(panel, lookback=24, train_end=int(cal[90]), valid_end=int(cal[115]), test_end=int(cal[135]))
    oof = build_chronological_oof_residuals(panel, splits, warmup_days=25, block_days=10, alpha=100.0)
    vals, names, n_cont, n_daily, _ = assemble_feature_matrix(panel)
    std = fit_transforms_train_only(
        panel, vals, names, n_cont=n_cont, n_daily=n_daily, train_indices=oof.post_warmup_train_indices,
        lookback=24, train_resid_h5=oof.y_resid_h5[oof.post_warmup_train_indices]
    )
    model = SpatialSequenceForecasterV3(
        n_features=len(names), horizon=5, context_indices=list(range(len(BASE_NAMES), n_cont)),
        pattern_indices=list(range(n_cont, n_daily)), token_count=len(std.token_indices),
        d_model=16, dropout=0.0, minute_mode="none"
    ).eval()
    # Force quantile_head center for channel 3 (close return) to output EXACT 0.0 (zero residual!)
    with torch.no_grad():
        model.quantile_head.weight.zero_()
        model.quantile_head.bias.zero_()
        # Set non-zero left/right softplus offsets for channel 3 (idx 9=center, 10=left, 11=right)
        model.quantile_head.bias[9] = 0.0   # center = 0.0 -> zero residual!
        model.quantile_head.bias[10] = 0.0  # left = softplus(0) = ln(2)
        model.quantile_head.bias[11] = 0.0  # right = softplus(0) = ln(2)

    x_t = torch.from_numpy(std.transform_features(vals))
    tok_t = torch.from_numpy(std.transform_tokens(vals))
    tgt_t = _build_scaled_target_tensor(panel, std, use_residual=True, y_resid_h5=oof.y_resid_h5, horizon=5)
    full_h5_t = torch.from_numpy(panel.target[:, 4, 3].astype(np.float32))
    base_t = torch.from_numpy(np.where(np.isfinite(oof.base_pred), oof.base_pred, 0.0).astype(np.float32))

    cfg = TrainConfigV3(arm_name="r2_zero_test", lookback=24, d_model=16, use_residual=True)
    pred_df = predict_to_canonical_frame(
        model, panel, x_t, tok_t, tgt_t, full_h5_t, base_t, std, splits.test_indices,
        cfg=cfg, fold_id="f_test", seed=7, has_minute=False, device=torch.device("cpu")
    )
    expected_base = base_t.numpy()[splits.test_indices].astype(np.float64)
    np.testing.assert_allclose(pred_df["score_primary"].to_numpy(), expected_base, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(pred_df["h5_pred_close_log_relative"].to_numpy(), expected_base, rtol=0.0, atol=1e-7)
    # Quantiles MUST be centered at expected_base with +/- ln(2) * resid_scale_h5!
    expected_half_width = math.log(2.0) * float(std.resid_scale_h5)
    np.testing.assert_allclose(pred_df["h5_close_q10_log_relative"].to_numpy(), expected_base - expected_half_width, atol=1e-6)
    np.testing.assert_allclose(pred_df["h5_close_q90_log_relative"].to_numpy(), expected_base + expected_half_width, atol=1e-6)
    assert (pred_df["h5_close_q10_log_relative"] <= pred_df["score_primary"]).all()
    assert (pred_df["score_primary"] <= pred_df["h5_close_q90_log_relative"]).all()


# ---------------------------------------------------------------------------
# 3. Exact Metrics Verification (Constant Score, Hand Spearman w/ Ties, Equal-Date, Partial, Bootstrap, Holm)
# ---------------------------------------------------------------------------
def test_constant_score_never_yields_fake_ic() -> None:
    """Constant scores (like prev_close_flat=0.0) MUST return None mean_rank_ic and count constant_score_dates."""
    dates = np.repeat([20260105, 20260106, 20260107], 6)
    scores = np.zeros(len(dates), dtype=np.float64)
    targets = np.tile([-0.03, -0.01, 0.0, 0.0, 0.02, 0.05], 3)

    daily, summary = daily_spearman_rank_ic(dates, scores, targets, min_stocks_per_day=5)
    assert summary["has_valid_rank_ic"] is False
    assert summary["mean_rank_ic"] is None
    assert summary["valid_ic_dates"] == 0
    assert summary["constant_score_dates"] == 3
    assert daily["rank_ic"].isna().all()


def test_hand_calculated_spearman_with_ties_and_equal_date_averaging() -> None:
    """Verify exact hand-calculated average-rank Spearman with ties AND equal-date (NOT row-weighted) averaging."""
    # Day 1 (4 stocks): exact ties in BOTH score and target (including flat return 0.0!)
    #   s1 = [1.0, 2.0, 2.0, 4.0] -> avg ranks = [1.0, 2.5, 2.5, 4.0], mean=2.5, centered=[-1.5, 0.0, 0.0, 1.5], norm=sqrt(4.5)
    #   y1 = [0.0, 0.0, 0.01, 0.05] -> avg ranks = [1.5, 1.5, 3.0, 4.0], mean=2.5, centered=[-1.0, -1.0, 0.5, 1.5], norm=sqrt(4.5)
    #   dot = (-1.5)*(-1.0) + 0 + 0 + (1.5)*(1.5) = 1.5 + 2.25 = 3.75
    #   IC_day1 = 3.75 / 4.5 = 5/6 = 0.8333333333333334
    d1 = [20260105] * 4
    s1 = [1.0, 2.0, 2.0, 4.0]
    y1 = [0.0, 0.0, 0.01, 0.05]
    expected_ic1 = 5.0 / 6.0

    # Day 2 (10 stocks): strictly inverted -> IC_day2 = -1.0
    #   If someone mistakenly did row-weighted average, mean would be (4*(5/6) + 10*(-1))/14 = -0.47619
    #   With equal-date averaging, mean MUST be ((5/6) + (-1.0)) / 2 = -1/12 = -0.08333333333333333
    d2 = [20260106] * 10
    s2 = list(range(10, 0, -1))
    y2 = [float(i) * 0.01 for i in range(10)]
    expected_ic2 = -1.0

    # Day 3 (4 stocks): constant score -> excluded from mean, counted as constant_score_dates=1
    d3 = [20260107] * 4
    s3 = [0.5] * 4
    y3 = [-0.02, -0.01, 0.01, 0.02]

    # Day 4 (2 stocks < min_stocks_per_day=4): excluded, counted as below_min_stocks_dates=1
    d4 = [20260108] * 2
    s4 = [1.0, 2.0]
    y4 = [0.01, 0.02]

    daily, summary = daily_spearman_rank_ic(
        d1 + d2 + d3 + d4, s1 + s2 + s3 + s4, y1 + y2 + y3 + y4, min_stocks_per_day=4
    )
    assert daily.loc[20260105, "rank_ic"] == pytest.approx(expected_ic1, abs=1e-12)
    assert daily.loc[20260106, "rank_ic"] == pytest.approx(expected_ic2, abs=1e-12)
    assert daily.loc[20260107, "status"] == "constant_score"
    assert daily.loc[20260108, "status"] == "below_min_stocks"
    assert summary["valid_ic_dates"] == 2
    assert summary["constant_score_dates"] == 1
    assert summary["below_min_stocks_dates"] == 1
    assert summary["mean_rank_ic"] == pytest.approx(0.5 * (expected_ic1 + expected_ic2), abs=1e-12)


def test_exact_partial_rank_correlation_contiguous_bootstrap_and_holm_bonferroni() -> None:
    """Verify exact partial rank correlation, contiguous block bootstrap (refusing multi-year gap), and Holm."""
    rng = np.random.default_rng(2026)
    n_days = 15
    n_stocks = 12
    dates = pd.bdate_range("2026-01-05", periods=n_days)
    date_ints = [int(d.strftime("%Y%m%d")) for d in dates]

    rows = []
    ctrl_rows = []
    expected_partials = []
    for dt in date_ints:
        rev = rng.normal(0, 1, size=n_stocks)
        lv = rng.normal(0, 1, size=n_stocks)
        alpha = rng.normal(0, 1, size=n_stocks)
        score = 0.6 * rev + 0.3 * lv + 0.8 * alpha
        target = 0.5 * rev + 0.2 * lv + 0.7 * alpha + rng.normal(0, 0.2, size=n_stocks)

        # Independent hand/scipy reference partial rank correlation
        rs = rankdata(score, method="average")
        ry = rankdata(target, method="average")
        r1 = rankdata(rev, method="average")
        r2 = rankdata(lv, method="average")
        X = np.column_stack([np.ones(n_stocks), r1, r2])
        res_s = rs - X @ np.linalg.lstsq(X, rs, rcond=None)[0]
        res_y = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
        expected_partials.append(float(np.dot(res_s, res_y) / (np.linalg.norm(res_s) * np.linalg.norm(res_y))))

        for s in range(n_stocks):
            rows.append({"stock_code": f"{s + 1:06d}", "stock_date": dt, "score_primary": score[s],
                         "h5_actual_close_log_relative": target[s], "h1_actual_open_log_relative": 0.0})
            ctrl_rows.append({"stock_code": f"{s + 1:06d}", "stock_date": dt, "reversal20": rev[s], "lowvol20": lv[s]})

    pred_df = pd.DataFrame(rows)
    ctrl_df = pd.DataFrame(ctrl_rows)
    daily_part, part_sum = compute_partial_rank_correlation(
        pred_df, ctrl_df, min_stocks_per_day=10, bootstrap_blocks=(5, 10), n_draws=2000, seed=739
    )
    np.testing.assert_allclose(daily_part["partial_ic"].to_numpy(), np.asarray(expected_partials), atol=1e-12)
    assert part_sum["mean_partial_rank_ic"] == pytest.approx(float(np.mean(expected_partials)), abs=1e-12)

    # Exact contiguous block bootstrap verification against independent numpy implementation
    vals = np.asarray(expected_partials, dtype=np.float64)
    boot_res = block_bootstrap_mean(vals, block_size=5, n_draws=5000, seed=739)
    rng_ref = np.random.default_rng(739)
    n = len(vals)
    starts = rng_ref.integers(0, n - 5 + 1, size=(5000, (n + 4) // 5))
    ix = (starts[..., None] + np.arange(5)).reshape(5000, -1)[:, :n]
    ref_ci = np.quantile(vals[ix].mean(axis=1), [0.025, 0.975]).tolist()
    assert boot_res["mean"] == pytest.approx(float(vals.mean()), abs=1e-12)
    np.testing.assert_allclose(boot_res["ci95"], ref_ci, atol=1e-12)

    # Contiguous block bootstrap MUST refuse stitching across non-contiguous multi-year gaps!
    non_contig_dates = np.array([20240102, 20240103, 20240104, 20260105, 20260106, 20260107], dtype=np.int32)
    sa = pd.Series([0.05, 0.06, 0.04, 0.07, 0.05, 0.06], index=non_contig_dates)
    sb = pd.Series([0.01, 0.02, 0.01, 0.02, 0.01, 0.02], index=non_contig_dates)
    with pytest.raises(ValueError, match="non-contiguous"):
        paired_block_bootstrap(sa, sb, block_size=2, n_draws=200, seed=739)

    # Holm-Bonferroni exact step-down check
    hb = holm_bonferroni({"c1": 0.005, "c2": 0.02, "c3": 0.04, "c4": 0.20, "c_bad": None}, alpha=0.05)
    assert hb["c1"]["adj_p"] == pytest.approx(0.02) and hb["c1"]["reject"] is True
    assert hb["c2"]["adj_p"] == pytest.approx(0.06) and hb["c2"]["reject"] is False
    assert hb["c3"]["adj_p"] == pytest.approx(0.08) and hb["c3"]["reject"] is False
    assert hb["c4"]["adj_p"] == pytest.approx(0.20) and hb["c4"]["reject"] is False
    assert hb["c_bad"]["adj_p"] is None and hb["c_bad"]["reject"] is False
