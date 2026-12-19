"""Strictly chronological expanding-window OOF base predictor and residual target builder for XTAI-FM V3.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .config import (
    HORIZON,
    SEED_DETERMINISTIC,
    make_canonical_prediction_frame,
)
from .dataset import PanelV3, SplitBundle, build_actuals_dict

# Strictly causal <=t daily base features (reversal, momentum, volatility, activity, price location)
BASE_PANEL_FEATURES: tuple[str, ...] = (
    "return_1",
    "return_2",
    "return_3",
    "return_5",
    "return_10",
    "return_20",
    "trend_slope_5",
    "trend_slope_20",
    "trend_slope_60",
    "atr_pct_14",
    "atr_pct_20",
    "log_volume",
    "log_amount",
    "volume_ratio_5",
    "volume_ratio_20",
    "close_position_20",
    "ma_gap_5",
    "ma_gap_20",
)

# Public canonical names for the causal base predictor feature matrix
BASE_FEATURE_NAMES: tuple[str, ...] = (
    "reversal_1",
    "reversal_5",
    "reversal_20",
    "lowvol_20",
    "return_2",
    "return_3",
    "return_10",
    "trend_slope_5",
    "trend_slope_20",
    "trend_slope_60",
    "atr_pct_14",
    "atr_pct_20",
    "log_volume",
    "log_amount",
    "volume_ratio_5",
    "volume_ratio_20",
    "close_position_20",
    "ma_gap_5",
    "ma_gap_20",
)

DEFAULT_ALPHA_GRID: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10000.0)


@dataclass
class _FittedRidgeBlock:
    """Self-contained train-only imputer + standardizer + closed-form Ridge predictor for one fit boundary."""

    medians: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    alpha: float
    n_fit_rows: int
    min_fit_origin_date: int
    max_fit_origin_date: int
    max_fit_label_end_date: int

    def predict(self, x_raw: np.ndarray) -> np.ndarray:
        x = np.asarray(x_raw, dtype=np.float64).copy()
        bad = ~np.isfinite(x)
        if bad.any():
            col_idx = np.where(bad)[1]
            x[bad] = self.medians[col_idx]
        x = np.clip((x - self.mean) / self.scale, -12.0, 12.0)
        return (x @ self.coef + self.intercept).astype(np.float64, copy=False)


def _prepare_block_gram(
    x_all: np.ndarray,
    y_all: np.ndarray,
    origin_dates: np.ndarray,
    label_end_dates: np.ndarray,
    fit_indices: np.ndarray,
) -> dict[str, Any]:
    """Fit train-only median imputer + z-score scaler and precompute centered Gram matrices once per block."""
    idx = np.asarray(fit_indices, dtype=np.int64)
    if len(idx) < 2:
        raise ValueError(f"Insufficient fit rows for base Ridge: {len(idx)}")
    x_fit = np.asarray(x_all[idx], dtype=np.float64).copy()
    y_fit = np.asarray(y_all[idx], dtype=np.float64)
    if not np.isfinite(y_fit).all():
        raise ValueError("Non-finite targets passed into base Ridge fit")

    n_cols = x_fit.shape[1]
    medians = np.zeros(n_cols, dtype=np.float64)
    for j in range(n_cols):
        col = x_fit[:, j]
        fin = col[np.isfinite(col)]
        if len(fin) > 0:
            medians[j] = float(np.median(fin))
        bad = ~np.isfinite(col)
        if bad.any():
            x_fit[bad, j] = medians[j]

    mean = x_fit.mean(axis=0)
    scale = np.maximum(x_fit.std(axis=0), 1e-6)
    x_std = np.clip((x_fit - mean) / scale, -12.0, 12.0)
    x_bar = x_std.mean(axis=0)
    y_bar = float(y_fit.mean())
    xc = x_std - x_bar
    yc = y_fit - y_bar
    return {
        "medians": medians,
        "mean": mean,
        "scale": scale,
        "x_bar": x_bar,
        "y_bar": y_bar,
        "xtx": xc.T @ xc,
        "xty": xc.T @ yc,
        "n_fit_rows": int(len(idx)),
        "min_fit_origin_date": int(origin_dates[idx].min()),
        "max_fit_origin_date": int(origin_dates[idx].max()),
        "max_fit_label_end_date": int(label_end_dates[idx].max()),
    }


def _solve_ridge_from_gram(gram: Mapping[str, Any], *, alpha: float) -> _FittedRidgeBlock:
    """Solve exact Ridge with intercept from precomputed centered Gram matrix (matches sklearn Ridge)."""
    xtx = gram["xtx"]
    xty = gram["xty"]
    eye = np.eye(xtx.shape[0], dtype=np.float64)
    coef = np.linalg.solve(xtx + float(alpha) * eye, xty)
    intercept = float(gram["y_bar"] - float(np.dot(gram["x_bar"], coef)))
    return _FittedRidgeBlock(
        medians=gram["medians"],
        mean=gram["mean"],
        scale=gram["scale"],
        coef=coef,
        intercept=intercept,
        alpha=float(alpha),
        n_fit_rows=int(gram["n_fit_rows"]),
        min_fit_origin_date=int(gram["min_fit_origin_date"]),
        max_fit_origin_date=int(gram["max_fit_origin_date"]),
        max_fit_label_end_date=int(gram["max_fit_label_end_date"]),
    )


def _fit_ridge_on_rows(
    x_all: np.ndarray,
    y_all: np.ndarray,
    origin_dates: np.ndarray,
    label_end_dates: np.ndarray,
    fit_indices: np.ndarray,
    *,
    alpha: float,
) -> _FittedRidgeBlock:
    """Fit median imputer + z-score scaler + Ridge strictly on ``fit_indices``."""
    gram = _prepare_block_gram(x_all, y_all, origin_dates, label_end_dates, fit_indices)
    return _solve_ridge_from_gram(gram, alpha=alpha)


@dataclass
class OOFResidualBundle:
    """Chronological OOF base predictions, warmup exclusion indices, residual targets, and full audit."""

    base_pred: np.ndarray  # [N_panel] float64, NaN outside evaluated rows
    y_resid_h5: np.ndarray  # [N_panel] float64, y_true_h5 - base_pred where both finite
    warmup_train_indices: np.ndarray
    post_warmup_train_indices: np.ndarray
    valid_indices: np.ndarray
    valid_asof_indices: np.ndarray
    test_indices: np.ndarray
    test_asof_indices: np.ndarray
    selected_alpha: float
    test_fit_boundary: str
    feature_names: tuple[str, ...]
    block_audits: list[dict[str, Any]]
    audit: dict[str, Any] = field(default_factory=dict)


def extract_causal_base_features(panel: PanelV3) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build strictly causal <=t base feature matrix directly from ``panel.x`` and ``panel.realized_vol_20``."""
    name_to_idx = {name: i for i, name in enumerate(panel.names)}
    missing = [name for name in BASE_PANEL_FEATURES if name not in name_to_idx]
    if missing:
        raise ValueError(f"Panel is missing required causal base features: {missing}")

    cols = [
        -panel.x[:, name_to_idx["return_1"]],
        -panel.x[:, name_to_idx["return_5"]],
        -panel.x[:, name_to_idx["return_20"]],
        -panel.realized_vol_20,
        panel.x[:, name_to_idx["return_2"]],
        panel.x[:, name_to_idx["return_3"]],
        panel.x[:, name_to_idx["return_10"]],
        panel.x[:, name_to_idx["trend_slope_5"]],
        panel.x[:, name_to_idx["trend_slope_20"]],
        panel.x[:, name_to_idx["trend_slope_60"]],
        panel.x[:, name_to_idx["atr_pct_14"]],
        panel.x[:, name_to_idx["atr_pct_20"]],
        panel.x[:, name_to_idx["log_volume"]],
        panel.x[:, name_to_idx["log_amount"]],
        panel.x[:, name_to_idx["volume_ratio_5"]],
        panel.x[:, name_to_idx["volume_ratio_20"]],
        panel.x[:, name_to_idx["close_position_20"]],
        panel.x[:, name_to_idx["ma_gap_5"]],
        panel.x[:, name_to_idx["ma_gap_20"]],
    ]
    mat = np.column_stack(cols).astype(np.float64, copy=False)
    mat[~np.isfinite(mat)] = np.nan
    return mat, BASE_FEATURE_NAMES


def _daily_oof_rank_ic(dates: np.ndarray, scores: np.ndarray, targets: np.ndarray) -> float:
    """Compute equal-weight daily Spearman RankIC strictly for internal OOF alpha selection."""
    df = pd.DataFrame({"d": dates, "s": scores, "y": targets})
    df = df[np.isfinite(df["s"]) & np.isfinite(df["y"])]
    if df.empty:
        return float("-inf")
    corrs: list[float] = []
    for _, grp in df.groupby("d", sort=True):
        if len(grp) < 5:
            continue
        rs = grp["s"].rank(method="average").to_numpy(dtype=np.float64)
        ry = grp["y"].rank(method="average").to_numpy(dtype=np.float64)
        cs = rs - rs.mean()
        cy = ry - ry.mean()
        ns = float(np.sqrt(np.dot(cs, cs)))
        ny = float(np.sqrt(np.dot(cy, cy)))
        if ns > 0.0 and ny > 0.0:
            corrs.append(float(np.dot(cs, cy) / (ns * ny)))
    if not corrs:
        # Fallback to negative MSE on tiny synthetic datasets
        return -float(np.mean((df["s"].to_numpy() - df["y"].to_numpy()) ** 2))
    return float(np.mean(corrs))


def build_chronological_oof_residuals(
    panel: PanelV3,
    splits: SplitBundle,
    *,
    horizon: int = HORIZON,
    warmup_days: int = 120,
    block_days: int = 20,
    alpha: float | None = None,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    test_fit_boundary: str = "train_end",
) -> OOFResidualBundle:
    """Generate strictly chronological expanding-window OOF base predictions and H5 close residuals.

    Zero-leakage guarantees:
      1. Warmup segment (first ``warmup_days`` unique training origin dates) is excluded uniformly
         from ``post_warmup_train_indices`` across all R0-R3 experiments, while serving as early
         historical history for fitting subsequent OOF blocks.
      2. For every OOF block ``k`` starting on ``block_start_date``, the base Ridge is fit ONLY on
         training rows with ``label_end_date < block_start_date`` (strict inequality!).
      3. Validation base predictions are fit ONLY on training rows with ``label_end_date <= train_end``
         (strictly ``< min_valid_origin_date``).
      4. Test base predictions are fit ONLY on rows up to the pre-registered ``test_fit_boundary``
         (``"train_end"`` or ``"valid_end"``), strictly ``< min_test_origin_date``.
    """
    if test_fit_boundary not in ("train_end", "valid_end"):
        raise ValueError(f"test_fit_boundary must be 'train_end' or 'valid_end', got {test_fit_boundary!r}")
    if warmup_days < 1 or block_days < 1:
        raise ValueError("warmup_days and block_days must be positive integers")

    x_base, feat_names = extract_causal_base_features(panel)
    y_h5 = panel.target[:, horizon - 1, 3].astype(np.float64, copy=False)
    origin_dates = panel.rows["stock_date_int"].to_numpy(dtype=np.int32)
    label_end_dates = panel.rows["label_end_date_int"].to_numpy(dtype=np.int32)

    train_idx = np.sort(np.asarray(splits.train_indices, dtype=np.int64))
    train_origin_dates = np.unique(origin_dates[train_idx])
    if len(train_origin_dates) <= warmup_days:
        raise ValueError(
            f"Training split has only {len(train_origin_dates)} unique origin dates, "
            f"which is not greater than warmup_days={warmup_days}."
        )

    warmup_cutoff_date = int(train_origin_dates[warmup_days])
    is_warmup = origin_dates[train_idx] < warmup_cutoff_date
    warmup_train_indices = train_idx[is_warmup]
    post_warmup_train_indices = train_idx[~is_warmup]
    oof_dates = train_origin_dates[warmup_days:]

    # Build chronological OOF blocks
    blocks: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for block_start_pos in range(0, len(oof_dates), block_days):
        block_slice = oof_dates[block_start_pos : block_start_pos + block_days]
        b_start = int(block_slice[0])
        b_end = int(block_slice[-1])
        b_mask = (origin_dates[train_idx] >= b_start) & (origin_dates[train_idx] <= b_end)
        b_indices = train_idx[b_mask]
        # STRICT anti-leakage boundary: label realization date MUST be strictly BEFORE block start
        fit_mask = label_end_dates[train_idx] < b_start
        fit_indices = train_idx[fit_mask]
        if len(fit_indices) < 2:
            raise ValueError(
                f"OOF block [{b_start}..{b_end}] has only {len(fit_indices)} strictly realized "
                f"prior rows (label_end_date < {b_start}). Increase warmup_days."
            )
        blocks.append((b_start, b_end, b_indices, fit_indices))

    # Precompute strictly causal block Gram matrices ONCE across all candidate alphas
    block_grams: list[dict[str, Any]] = []
    block_audits: list[dict[str, Any]] = []
    for block_idx, (b_start, b_end, b_indices, fit_indices) in enumerate(blocks):
        gram = _prepare_block_gram(x_base, y_h5, origin_dates, label_end_dates, fit_indices)
        if not (gram["max_fit_label_end_date"] < b_start):
            raise AssertionError(
                f"OOF boundary leak in block {block_idx}: "
                f"max_fit_label_end_date={gram['max_fit_label_end_date']} >= block_start={b_start}"
            )
        block_grams.append(gram)
        block_audits.append(
            {
                "block_idx": int(block_idx),
                "block_start_date": b_start,
                "block_end_date": b_end,
                "n_block_rows": int(len(b_indices)),
                "n_fit_rows": int(gram["n_fit_rows"]),
                "min_fit_origin_date": int(gram["min_fit_origin_date"]),
                "max_fit_origin_date": int(gram["max_fit_origin_date"]),
                "max_fit_label_end_date": int(gram["max_fit_label_end_date"]),
                "strictly_before_block_start": bool(gram["max_fit_label_end_date"] < b_start),
            }
        )

    # Select alpha strictly on chronological OOF predictions (zero validation leakage)
    candidate_alphas = [float(alpha)] if alpha is not None else [float(a) for a in alpha_grid]
    alpha_scores: dict[str, float] = {}
    best_alpha = candidate_alphas[0]
    best_score = float("-inf")
    best_oof_preds: dict[int, np.ndarray] | None = None
    date_vec_all = np.concatenate([origin_dates[b_indices] for _, _, b_indices, _ in blocks])
    tgt_vec_all = np.concatenate([y_h5[b_indices] for _, _, b_indices, _ in blocks])

    for cand_alpha in candidate_alphas:
        oof_pred_map: dict[int, np.ndarray] = {}
        pred_vec_list: list[np.ndarray] = []
        for block_idx, (_, _, b_indices, _) in enumerate(blocks):
            fitted = _solve_ridge_from_gram(block_grams[block_idx], alpha=cand_alpha)
            preds_b = fitted.predict(x_base[b_indices])
            oof_pred_map[block_idx] = preds_b
            pred_vec_list.append(preds_b)

        score = _daily_oof_rank_ic(date_vec_all, np.concatenate(pred_vec_list), tgt_vec_all)
        alpha_scores[str(cand_alpha)] = float(score)
        if score > best_score or best_oof_preds is None:
            best_score = score
            best_alpha = cand_alpha
            best_oof_preds = oof_pred_map

    best_block_audits = block_audits
    assert best_oof_preds is not None

    n_panel = len(panel.rows)
    base_pred = np.full(n_panel, np.nan, dtype=np.float64)
    for block_idx, (_, _, b_indices, _) in enumerate(blocks):
        base_pred[b_indices] = best_oof_preds[block_idx]

    # Validation base predictions: fit strictly on train (label_end_date <= train_end)
    train_end_int = int(splits.audit["train_end"])
    valid_end_int = int(splits.audit["valid_end"])
    val_fit_indices = train_idx[label_end_dates[train_idx] <= train_end_int]
    val_model = _fit_ridge_on_rows(
        x_base, y_h5, origin_dates, label_end_dates, val_fit_indices, alpha=best_alpha
    )
    if len(splits.valid_asof_indices) > 0:
        min_val_origin = int(origin_dates[splits.valid_asof_indices].min())
        if not (val_model.max_fit_label_end_date < min_val_origin):
            raise AssertionError(
                f"Validation base fit leaked: max_fit_label_end={val_model.max_fit_label_end_date} "
                f">= min_val_origin={min_val_origin}"
            )
        base_pred[splits.valid_asof_indices] = val_model.predict(x_base[splits.valid_asof_indices])
    else:
        min_val_origin = None

    # Test base predictions: fit strictly on pre-registered boundary ("train_end" or "valid_end")
    if test_fit_boundary == "train_end":
        test_model = val_model
    else:
        valid_idx = np.sort(np.asarray(splits.valid_indices, dtype=np.int64))
        tv_idx = np.sort(np.concatenate([train_idx, valid_idx]))
        tv_fit_indices = tv_idx[label_end_dates[tv_idx] <= valid_end_int]
        test_model = _fit_ridge_on_rows(
            x_base, y_h5, origin_dates, label_end_dates, tv_fit_indices, alpha=best_alpha
        )

    if len(splits.test_asof_indices) > 0:
        min_test_origin = int(origin_dates[splits.test_asof_indices].min())
        if not (test_model.max_fit_label_end_date < min_test_origin):
            raise AssertionError(
                f"Test base fit leaked: max_fit_label_end={test_model.max_fit_label_end_date} "
                f">= min_test_origin={min_test_origin}"
            )
        base_pred[splits.test_asof_indices] = test_model.predict(x_base[splits.test_asof_indices])
    else:
        min_test_origin = None

    y_resid_h5 = np.full(n_panel, np.nan, dtype=np.float64)
    both_fin = np.isfinite(y_h5) & np.isfinite(base_pred)
    y_resid_h5[both_fin] = y_h5[both_fin] - base_pred[both_fin]

    audit = {
        "horizon": int(horizon),
        "feature_names": list(feat_names),
        "warmup_days": int(warmup_days),
        "block_days": int(block_days),
        "warmup_cutoff_date": int(warmup_cutoff_date),
        "warmup_excluded_rows": int(len(warmup_train_indices)),
        "warmup_excluded_days": int(warmup_days),
        "post_warmup_train_rows": int(len(post_warmup_train_indices)),
        "post_warmup_train_days": int(len(oof_dates)),
        "n_oof_blocks": int(len(blocks)),
        "selected_alpha": float(best_alpha),
        "alpha_selection_mode": "fixed" if alpha is not None else "chronological_oof_rank_ic",
        "alpha_oof_scores": alpha_scores,
        "valid_base_fit": {
            "boundary": "train_end",
            "cutoff_date": train_end_int,
            "n_fit_rows": int(val_model.n_fit_rows),
            "max_fit_origin_date": int(val_model.max_fit_origin_date),
            "max_fit_label_end_date": int(val_model.max_fit_label_end_date),
            "min_eval_origin_date": min_val_origin,
        },
        "test_base_fit": {
            "boundary": test_fit_boundary,
            "cutoff_date": train_end_int if test_fit_boundary == "train_end" else valid_end_int,
            "n_fit_rows": int(test_model.n_fit_rows),
            "max_fit_origin_date": int(test_model.max_fit_origin_date),
            "max_fit_label_end_date": int(test_model.max_fit_label_end_date),
            "min_eval_origin_date": min_test_origin,
        },
        "all_blocks_strictly_causal": all(b["strictly_before_block_start"] for b in best_block_audits),
    }

    bundle = OOFResidualBundle(
        base_pred=base_pred,
        y_resid_h5=y_resid_h5,
        warmup_train_indices=warmup_train_indices,
        post_warmup_train_indices=post_warmup_train_indices,
        valid_indices=splits.valid_indices,
        valid_asof_indices=splits.valid_asof_indices,
        test_indices=splits.test_indices,
        test_asof_indices=splits.test_asof_indices,
        selected_alpha=float(best_alpha),
        test_fit_boundary=test_fit_boundary,
        feature_names=feat_names,
        block_audits=best_block_audits,
        audit=audit,
    )
    verify_oof_no_leakage(bundle, panel)
    return bundle


def verify_oof_no_leakage(bundle: OOFResidualBundle, panel: PanelV3) -> dict[str, Any]:
    """Verify strict chronological OOF invariants; raises ``AssertionError`` on any leakage."""
    origin_dates = panel.rows["stock_date_int"].to_numpy(dtype=np.int32)
    if not bundle.block_audits:
        raise AssertionError("OOF bundle has zero blocks")

    for block in bundle.block_audits:
        if not (int(block["max_fit_label_end_date"]) < int(block["block_start_date"])):
            raise AssertionError(
                f"Block {block['block_idx']} leaks future labels: "
                f"max_fit_label_end_date={block['max_fit_label_end_date']} >= block_start_date={block['block_start_date']}"
            )
        if not (int(block["max_fit_origin_date"]) < int(block["block_start_date"])):
            raise AssertionError(
                f"Block {block['block_idx']} contains in-block origin rows: "
                f"max_fit_origin_date={block['max_fit_origin_date']} >= block_start_date={block['block_start_date']}"
            )

    if len(np.intersect1d(bundle.warmup_train_indices, bundle.post_warmup_train_indices)) > 0:
        raise AssertionError("Warmup and post-warmup training index sets overlap")

    if not np.isfinite(bundle.base_pred[bundle.post_warmup_train_indices]).all():
        raise AssertionError("Missing OOF base predictions on post-warmup training rows")

    if len(bundle.valid_asof_indices) > 0:
        v_fit = bundle.audit["valid_base_fit"]
        v_min = int(origin_dates[bundle.valid_asof_indices].min())
        if not (int(v_fit["max_fit_label_end_date"]) < v_min):
            raise AssertionError(
                f"Validation base fit crosses valid start: {v_fit['max_fit_label_end_date']} >= {v_min}"
            )
        if not np.isfinite(bundle.base_pred[bundle.valid_asof_indices]).all():
            raise AssertionError("Missing validation base predictions on as-of eligible rows")

    if len(bundle.test_asof_indices) > 0:
        t_fit = bundle.audit["test_base_fit"]
        t_min = int(origin_dates[bundle.test_asof_indices].min())
        if not (int(t_fit["max_fit_label_end_date"]) < t_min):
            raise AssertionError(
                f"Test base fit crosses test start: {t_fit['max_fit_label_end_date']} >= {t_min}"
            )
        if not np.isfinite(bundle.base_pred[bundle.test_asof_indices]).all():
            raise AssertionError("Missing test base predictions on as-of eligible rows")

    return {"passed": True, "n_blocks_checked": len(bundle.block_audits)}


def reconstruct_full_return(
    y_base: np.ndarray,
    resid_pred_scaled: np.ndarray,
    resid_scale: float,
) -> np.ndarray:
    """Reconstruct full T+5 log-return forecast from base prediction + scaled residual prediction.

    Guarantees exact recovery ``reconstruct_full_return(y_base, 0, s) == y_base``.
    """
    return np.asarray(y_base, dtype=np.float64) + np.asarray(resid_pred_scaled, dtype=np.float64) * float(resid_scale)


def reconstruct_full_quantiles(
    y_base: np.ndarray,
    q_resid_scaled: np.ndarray,
    resid_scale: float,
) -> np.ndarray:
    """Unscale residual quantiles [..., 3] (q10, q50, q90) back to full return space."""
    base = np.asarray(y_base, dtype=np.float64)
    q = np.asarray(q_resid_scaled, dtype=np.float64)
    return base[..., None] + q * float(resid_scale)


def make_base_only_prediction_frame(
    panel: PanelV3,
    oof_bundle: OOFResidualBundle,
    eval_indices: np.ndarray,
    *,
    fold_id: str,
    has_minute: np.ndarray | bool = False,
    model_name: str = "oof_base_ridge",
    track: str = "A_ohlcva",
    horizon: int = HORIZON,
) -> pd.DataFrame:
    """Build canonical prediction Parquet for the base Ridge predictor alone (R3 vs base_only control)."""
    idx = np.asarray(eval_indices, dtype=np.int64)
    keys = panel.rows.iloc[idx][["stock_code", "stock_date_int"]].rename(columns={"stock_date_int": "stock_date"})
    actuals = build_actuals_dict(panel, idx, horizon=horizon)
    scores = oof_bundle.base_pred[idx].astype(np.float64, copy=False)
    preds = {f"h{horizon}_pred_close_log_relative": scores}
    hm = has_minute if isinstance(has_minute, (bool, np.bool_)) else np.asarray(has_minute, dtype=bool)[idx]
    return make_canonical_prediction_frame(
        keys=keys,
        actuals=actuals,
        predictions=preds,
        score_primary=scores,
        model_name=model_name,
        track=track,
        fold_id=fold_id,
        seed=SEED_DETERMINISTIC,
        has_minute=hm,
    )
