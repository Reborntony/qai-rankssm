"""Unified scoring, integrity validation, coverage accounting, and statistical testing for XTAI-FM V3.

Operates on canonical prediction Parquets defined in ``daily_k_forecast_v3.config``.
All metrics are invariant to row permutation, never fill NaN with zero, never emit fake
IC on constant-score days, and compute paired date-block bootstrap strictly per fold.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import (
    ACTUAL_COLS,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_PRIMARY_BLOCK,
    BOOTSTRAP_SEED,
    BOOTSTRAP_SENSITIVITY_BLOCKS,
    CANONICAL_PREDICTION_COLUMNS,
    HORIZON,
    KEY_COLS,
    MIN_STOCKS_PER_DAY,
    PRED_COLS,
    PRED_OHLC_COLS,
    PRED_P_UP_COLS,
    PRED_Q10_COLS,
    PRED_Q90_COLS,
    PRICE_FIELDS,
    normalize_stock_code,
    normalize_stock_date,
    validate_prediction_schema,
)

# Columns checked for copied/inherited forecasts across distinct models
COPY_CHECK_COLS: tuple[str, ...] = ("score_primary",) + PRED_COLS


# ---------------------------------------------------------------------------
# Internal Helpers (strictly order-invariant & JSON-safe)
# ---------------------------------------------------------------------------
def _to_json_float(val: float | np.floating | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _canonical_sort(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy sorted canonically by (stock_date, stock_code) for order invariance."""
    out = df.copy()
    out["stock_code"] = normalize_stock_code(out["stock_code"])
    out["stock_date"] = normalize_stock_date(out["stock_date"])
    return out.sort_values(["stock_date", "stock_code"], kind="mergesort").reset_index(drop=True)


def _normalize_key_frame(keys: pd.DataFrame) -> pd.DataFrame:
    if "stock_code" not in keys.columns or "stock_date" not in keys.columns:
        raise ValueError("Key frame must contain 'stock_code' and 'stock_date'")
    out = pd.DataFrame(
        {
            "stock_code": normalize_stock_code(keys["stock_code"]),
            "stock_date": normalize_stock_date(keys["stock_date"]),
        }
    )
    if out.duplicated(list(KEY_COLS)).any():
        raise ValueError(f"Duplicate keys found in reference key frame: {int(out.duplicated(list(KEY_COLS)).sum())}")
    return out.sort_values(["stock_date", "stock_code"], kind="mergesort").reset_index(drop=True)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Exact average-rank ties (equivalent to pandas Series.rank(method='average'))."""
    return pd.Series(values, dtype=np.float64).rank(method="average").to_numpy(dtype=np.float64)


def _spearman_1d(x: np.ndarray, y: np.ndarray) -> tuple[float, str]:
    """Compute Spearman correlation with average-rank ties on finite 1D arrays.

    Returns ``(corr, status)`` where status is ``'ok'``, ``'constant_score'``,
    ``'constant_target'``, or ``'insufficient'``. Never emits a fake 0.0 IC.
    """
    n = len(x)
    if n < 2:
        return float("nan"), "insufficient"
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    cx = rx - rx.mean()
    cy = ry - ry.mean()
    nx = float(np.sqrt(np.dot(cx, cx)))
    ny = float(np.sqrt(np.dot(cy, cy)))
    if nx <= 0.0:
        return float("nan"), "constant_score"
    if ny <= 0.0:
        return float("nan"), "constant_target"
    corr = float(np.dot(cx, cy) / (nx * ny))
    return float(np.clip(corr, -1.0, 1.0)), "ok"


# ---------------------------------------------------------------------------
# 1. Integrity Validators
# ---------------------------------------------------------------------------
def recompute_actuals_from_raw_panel(
    raw_panel: pd.DataFrame,
    *,
    horizon: int = HORIZON,
    max_date: int | None = None,
) -> pd.DataFrame:
    """Independently compute h1..h{horizon} actual OHLC log-relative targets from raw daily bars.

    Follows exact exchange-calendar t+h semantics: requires consecutive valid trading sessions
    from t through t+h on the exchange calendar (matching V2 ``targets.py`` and ``review.py``).
    Accepts either (code, date, physical_volume) or (stock_code, stock_date, volume).
    """
    rename_map: dict[str, str] = {}
    if "code" in raw_panel.columns and "stock_code" not in raw_panel.columns:
        rename_map["code"] = "stock_code"
    if "date" in raw_panel.columns and "stock_date" not in raw_panel.columns:
        rename_map["date"] = "stock_date"
    if "physical_volume" in raw_panel.columns and "volume" not in raw_panel.columns:
        rename_map["physical_volume"] = "volume"

    df = raw_panel.rename(columns=rename_map).copy()
    required = {"stock_code", "stock_date", *PRICE_FIELDS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Raw panel missing required columns: {sorted(missing)}")

    df["stock_code"] = normalize_stock_code(df["stock_code"])
    df["stock_date"] = normalize_stock_date(df["stock_date"])
    if max_date is not None:
        df = df.loc[df["stock_date"] <= int(max_date)].copy()
    if df.duplicated(list(KEY_COLS)).any():
        raise ValueError(f"Duplicate (stock_code, stock_date) in raw panel: {int(df.duplicated(list(KEY_COLS)).sum())}")

    calendar = np.sort(df["stock_date"].unique())
    date_to_rank = pd.Series(np.arange(len(calendar), dtype=np.int64), index=calendar)

    price = df[list(PRICE_FIELDS)].to_numpy(dtype=np.float64)
    valid = (
        np.isfinite(price).all(axis=1)
        & (price > 0.0).all(axis=1)
        & (price[:, 1] >= np.maximum(price[:, 0], np.maximum(price[:, 2], price[:, 3])))
        & (price[:, 2] <= np.minimum(price[:, 0], np.minimum(price[:, 1], price[:, 3])))
    )
    if "volume" in df.columns:
        vol = pd.to_numeric(df["volume"], errors="coerce").to_numpy(dtype=np.float64)
        valid &= np.isfinite(vol) & (vol > 0.0)
    if "amount" in df.columns:
        amt = pd.to_numeric(df["amount"], errors="coerce").to_numpy(dtype=np.float64)
        valid &= np.isfinite(amt) & (amt >= 0.0)
    if "price_comparable" in df.columns:
        valid &= df["price_comparable"].eq(True).to_numpy()
    if "trading_valid" in df.columns:
        valid &= df["trading_valid"].eq(True).to_numpy()

    # Keep only valid trading bars (consistent with prepare_panel), using full exchange calendar
    df = df.loc[valid].sort_values(["stock_code", "stock_date"], kind="mergesort").reset_index(drop=True)
    df["_rank"] = df["stock_date"].map(date_to_rank).to_numpy(dtype=np.int64)

    grp = df.groupby("stock_code", sort=False)
    cur_close = df["close"].to_numpy(dtype=np.float64)
    cur_rank = df["_rank"].to_numpy(dtype=np.int64)

    out_cols: dict[str, Any] = {
        "stock_code": df["stock_code"].to_numpy(),
        "stock_date": df["stock_date"].to_numpy(dtype=np.int32),
    }
    for step in range(1, horizon + 1):
        fut_rank = grp["_rank"].shift(-step).to_numpy(dtype=np.float64)
        consecutive = np.isfinite(fut_rank) & (fut_rank == (cur_rank + step))
        for field in PRICE_FIELDS:
            fut_px = grp[field].shift(-step).to_numpy(dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                val = np.log(fut_px / cur_close)
            val = np.where(consecutive & np.isfinite(val), val, np.nan)
            out_cols[f"h{step}_actual_{field}_log_relative"] = val

    return pd.DataFrame(out_cols)


def verify_ground_truth_against_panel(
    pred_df: pd.DataFrame,
    raw_panel: pd.DataFrame,
    *,
    horizon: int = HORIZON,
    atol: float = 1e-6,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Verify every actual column in ``pred_df`` against independent recomputation from ``raw_panel``."""
    df = _canonical_sort(pred_df)
    if df.duplicated(list(KEY_COLS)).any():
        raise ValueError(f"Duplicate keys in prediction frame: {int(df.duplicated(list(KEY_COLS)).sum())}")

    recomputed = recompute_actuals_from_raw_panel(raw_panel, horizon=horizon)
    actual_cols = [f"h{h}_actual_{f}_log_relative" for h in range(1, horizon + 1) for f in PRICE_FIELDS]
    merged = df[list(KEY_COLS) + actual_cols].merge(
        recomputed,
        on=list(KEY_COLS),
        how="left",
        validate="one_to_one",
        suffixes=("_pred", "_raw"),
    )

    key_in_raw = merged[[f"{c}_raw" for c in actual_cols]].notna().any(axis=1)
    raw_keys = recomputed[list(KEY_COLS)].assign(_present=True)
    key_check = df[list(KEY_COLS)].merge(raw_keys, on=list(KEY_COLS), how="left", validate="one_to_one")
    missing_from_raw_keys = int(key_check["_present"].isna().sum())

    col_reports: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for col in actual_cols:
        a = merged[f"{col}_pred"].to_numpy(dtype=np.float64)
        b = merged[f"{col}_raw"].to_numpy(dtype=np.float64)
        both_valid = np.isfinite(a) & np.isfinite(b)
        pred_only = np.isfinite(a) & ~np.isfinite(b)
        raw_only = ~np.isfinite(a) & np.isfinite(b)
        if both_valid.any():
            diff = np.abs(a[both_valid] - b[both_valid])
            max_diff = float(diff.max())
            n_mismatch = int((diff > atol).sum())
        else:
            max_diff = 0.0
            n_mismatch = 0
        col_reports[col] = {
            "both_finite": int(both_valid.sum()),
            "pred_finite_raw_nan": int(pred_only.sum()),
            "pred_nan_raw_finite": int(raw_only.sum()),
            "n_mismatch": n_mismatch,
            "max_abs_diff": max_diff,
        }
        if n_mismatch > 0 or pred_only.any() or raw_only.any():
            errors.append(
                f"{col}: mismatch={n_mismatch} (max_diff={max_diff:.3e}), "
                f"pred_only_finite={int(pred_only.sum())}, raw_only_finite={int(raw_only.sum())}"
            )

    if missing_from_raw_keys > 0:
        errors.append(f"Prediction frame has {missing_from_raw_keys} keys absent from valid raw panel")

    report = {
        "passed": len(errors) == 0,
        "rows_checked": int(len(df)),
        "missing_from_raw_keys": missing_from_raw_keys,
        "rows_with_any_raw_actual": int(key_in_raw.sum()),
        "atol": float(atol),
        "errors": errors,
        "columns": col_reports,
    }
    if errors and raise_on_error:
        raise ValueError("Ground-truth verification against raw panel failed: " + "; ".join(errors[:5]))
    return report


def detect_copied_prediction_columns(
    model_frames: Mapping[str, pd.DataFrame],
    *,
    columns: Sequence[str] = COPY_CHECK_COLS,
    atol: float = 1e-12,
    min_common_finite: int = 10,
    min_std: float = 1e-12,
    exempt_pairs: Iterable[tuple[str, str]] = (),
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Detect copied or inherited non-constant prediction columns across distinct models.

    Specifically catches bugs such as V2's ``kronos = v2.copy()`` which copied SSM's
    ``h{1..5}_close_q10_log_relative`` and ``h{1..5}_close_q90_log_relative`` verbatim
    into the Kronos prediction Parquet.
    """
    exempt = {tuple(sorted(pair)) for pair in exempt_pairs}
    names = sorted(model_frames.keys())
    sorted_frames = {name: _canonical_sort(model_frames[name]) for name in names}

    flagged: list[dict[str, Any]] = []
    for i, name_a in enumerate(names):
        df_a = sorted_frames[name_a]
        for name_b in names[i + 1 :]:
            if (name_a, name_b) in exempt:
                continue
            df_b = sorted_frames[name_b]
            check_cols = [c for c in columns if c in df_a.columns and c in df_b.columns]
            if not check_cols:
                continue
            joined = df_a[list(KEY_COLS) + check_cols].merge(
                df_b[list(KEY_COLS) + check_cols],
                on=list(KEY_COLS),
                how="inner",
                validate="one_to_one",
                suffixes=("__a", "__b"),
            )
            if len(joined) < min_common_finite:
                continue
            for col in check_cols:
                va = joined[f"{col}__a"].to_numpy(dtype=np.float64)
                vb = joined[f"{col}__b"].to_numpy(dtype=np.float64)
                mask = np.isfinite(va) & np.isfinite(vb)
                n_fin = int(mask.sum())
                if n_fin < min_common_finite:
                    continue
                xa = va[mask]
                xb = vb[mask]
                if float(np.std(xa)) <= min_std and float(np.std(xb)) <= min_std:
                    # Constant columns (e.g., all-zero prev_close_flat or constant prior) are not copied predictions
                    continue
                max_diff = float(np.max(np.abs(xa - xb)))
                if max_diff <= atol:
                    flagged.append(
                        {
                            "model_a": name_a,
                            "model_b": name_b,
                            "column": col,
                            "common_finite_rows": n_fin,
                            "max_abs_diff": max_diff,
                        }
                    )

    report = {
        "passed": len(flagged) == 0,
        "flagged_count": len(flagged),
        "flagged": flagged,
    }
    if flagged and raise_on_error:
        preview = ", ".join(f"{f['model_a']}=={f['model_b']}[{f['column']}]" for f in flagged[:6])
        raise ValueError(
            f"Detected {len(flagged)} copied/inherited prediction column(s) across models: {preview}"
        )
    return report


def verify_cross_model_integrity(
    model_frames: Mapping[str, pd.DataFrame],
    *,
    reference_keys: pd.DataFrame | None = None,
    raw_panel: pd.DataFrame | None = None,
    require_exact_keys: bool = False,
    strict_schema: bool = True,
    actual_atol: float = 1e-6,
    copied_atol: float = 1e-12,
    exempt_copy_pairs: Iterable[tuple[str, str]] = (),
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Run full cross-model integrity checks: schema, keys, missing/extra rows, actuals, copied columns."""
    if not model_frames:
        raise ValueError("model_frames must not be empty")

    errors: list[str] = []
    schema_reports: dict[str, Any] = {}
    sorted_frames: dict[str, pd.DataFrame] = {}

    for name, df in model_frames.items():
        if strict_schema:
            schema_reports[name] = validate_prediction_schema(df, strict=True)
        else:
            if df.duplicated(list(KEY_COLS)).any():
                errors.append(f"{name}: duplicate keys ({int(df.duplicated(list(KEY_COLS)).sum())})")
        sorted_frames[name] = _canonical_sort(df)

    # Key-set audit (missing / extra rows vs reference_keys or vs union of keys)
    if reference_keys is not None:
        ref = _normalize_key_frame(reference_keys)
    else:
        all_keys = pd.concat([df[list(KEY_COLS)] for df in sorted_frames.values()], ignore_index=True)
        ref = all_keys.drop_duplicates(list(KEY_COLS)).sort_values(
            ["stock_date", "stock_code"], kind="mergesort"
        ).reset_index(drop=True)

    ref_idx = pd.MultiIndex.from_frame(ref[list(KEY_COLS)])
    key_audit: dict[str, dict[str, Any]] = {}
    common_idx = None
    for name, df in sorted_frames.items():
        m_idx = pd.MultiIndex.from_frame(df[list(KEY_COLS)])
        missing_idx = ref_idx.difference(m_idx)
        extra_idx = m_idx.difference(ref_idx)
        key_audit[name] = {
            "rows": int(len(df)),
            "reference_rows": int(len(ref)),
            "missing_rows": int(len(missing_idx)),
            "extra_rows": int(len(extra_idx)),
            "missing_sample": [(str(c), int(d)) for c, d in list(missing_idx[:5])],
            "extra_sample": [(str(c), int(d)) for c, d in list(extra_idx[:5])],
        }
        if require_exact_keys and (len(missing_idx) > 0 or len(extra_idx) > 0):
            errors.append(f"{name}: missing_rows={len(missing_idx)}, extra_rows={len(extra_idx)} vs reference keys")
        common_idx = m_idx if common_idx is None else common_idx.intersection(m_idx)

    # Verify identical ground-truth actuals across all models on overlapping keys
    names = sorted(sorted_frames.keys())
    anchor_name = names[0]
    anchor_df = sorted_frames[anchor_name]
    actual_cols_present = [c for c in ACTUAL_COLS if c in anchor_df.columns]
    actual_mismatches: list[dict[str, Any]] = []
    for name in names[1:]:
        other_df = sorted_frames[name]
        shared_actual_cols = [c for c in actual_cols_present if c in other_df.columns]
        if not shared_actual_cols:
            continue
        joined = anchor_df[list(KEY_COLS) + shared_actual_cols].merge(
            other_df[list(KEY_COLS) + shared_actual_cols],
            on=list(KEY_COLS),
            how="inner",
            validate="one_to_one",
            suffixes=("__a", "__b"),
        )
        for col in shared_actual_cols:
            va = joined[f"{col}__a"].to_numpy(dtype=np.float64)
            vb = joined[f"{col}__b"].to_numpy(dtype=np.float64)
            both_nan = np.isnan(va) & np.isnan(vb)
            both_fin = np.isfinite(va) & np.isfinite(vb)
            nan_mismatch = ~(both_nan | both_fin)
            val_mismatch = np.zeros(len(va), dtype=bool)
            if both_fin.any():
                val_mismatch[both_fin] = np.abs(va[both_fin] - vb[both_fin]) > actual_atol
            bad = nan_mismatch | val_mismatch
            if bad.any():
                max_diff = float(np.max(np.abs(va[both_fin] - vb[both_fin]))) if both_fin.any() else float("nan")
                actual_mismatches.append(
                    {
                        "model_a": anchor_name,
                        "model_b": name,
                        "column": col,
                        "bad_rows": int(bad.sum()),
                        "nan_mismatch_rows": int(nan_mismatch.sum()),
                        "max_abs_diff": _to_json_float(max_diff),
                    }
                )
                errors.append(
                    f"Actual mismatch {anchor_name} vs {name} on {col}: {int(bad.sum())} bad rows"
                )

    # Copied/inherited prediction column check
    copy_report = detect_copied_prediction_columns(
        sorted_frames,
        atol=copied_atol,
        exempt_pairs=exempt_copy_pairs,
        raise_on_error=False,
    )
    if not copy_report["passed"]:
        for item in copy_report["flagged"]:
            errors.append(
                f"Copied prediction column {item['column']} between {item['model_a']} and {item['model_b']} "
                f"(max_diff={item['max_abs_diff']:.3e}, n={item['common_finite_rows']})"
            )

    # Optional raw panel ground-truth verification (check union of actuals or anchor + each model)
    raw_panel_report: dict[str, Any] | None = None
    if raw_panel is not None:
        raw_panel_report = {}
        for name, df in sorted_frames.items():
            rep = verify_ground_truth_against_panel(df, raw_panel, atol=actual_atol, raise_on_error=False)
            raw_panel_report[name] = rep
            if not rep["passed"]:
                errors.append(f"{name}: raw panel ground-truth check failed ({rep['errors'][0]})")

    report = {
        "passed": len(errors) == 0,
        "models": names,
        "common_key_rows": int(len(common_idx)) if common_idx is not None else 0,
        "reference_key_rows": int(len(ref)),
        "schema": schema_reports,
        "key_audit": key_audit,
        "actual_mismatches": actual_mismatches,
        "copied_column_check": copy_report,
        "raw_panel_check": raw_panel_report,
        "errors": errors,
    }
    if errors and raise_on_error:
        raise ValueError("Cross-model integrity check failed: " + "; ".join(errors[:5]))
    return report


def verify_shuffle_invariance(
    df: pd.DataFrame,
    *,
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
    seed: int = 123,
    atol: float = 1e-12,
) -> dict[str, Any]:
    """Shuffle prediction rows randomly and verify primary & secondary metrics are invariant."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    shuffled = df.iloc[perm].reset_index(drop=True)

    rep_orig = evaluate_predictions(df, min_stocks_per_day=min_stocks_per_day)
    rep_shuf = evaluate_predictions(shuffled, min_stocks_per_day=min_stocks_per_day)

    diffs: dict[str, float] = {}
    for key in ("primary_rank_ic", "from_next_open_rank_ic"):
        a = rep_orig[key]["mean_rank_ic"]
        b = rep_shuf[key]["mean_rank_ic"]
        if (a is None) != (b is None):
            raise AssertionError(f"Shuffle invariance failed on {key}: {a} vs {b}")
        if a is not None and b is not None:
            d = abs(a - b)
            diffs[key] = d
            if d > atol:
                raise AssertionError(f"Shuffle invariance failed on {key}: diff={d} > {atol}")
    return {"passed": True, "max_diff": max(diffs.values()) if diffs else 0.0, "diffs": diffs}


# ---------------------------------------------------------------------------
# 2. Core Daily Spearman RankIC & Explicit Coverage Accounting
# ---------------------------------------------------------------------------
def daily_spearman_rank_ic(
    dates: Sequence[int] | np.ndarray | pd.Series,
    scores: Sequence[float] | np.ndarray | pd.Series,
    targets: Sequence[float] | np.ndarray | pd.Series,
    *,
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute daily cross-sectional Spearman RankIC (average-rank ties, including flat returns).

    Returns ``(daily_df, summary_dict)``.
    - Never fills NaN with 0.
    - Constant-score dates and constant-target dates yield NaN (NEVER fake 0.0 IC) and are counted.
    - Dates below ``min_stocks_per_day`` yield NaN and are explicitly counted.
    - Equal-weight mean is taken strictly across valid dates.
    """
    d_arr = normalize_stock_date(dates).to_numpy(dtype=np.int32)
    s_arr = np.asarray(scores, dtype=np.float64)
    y_arr = np.asarray(targets, dtype=np.float64)
    if not (len(d_arr) == len(s_arr) == len(y_arr)):
        raise ValueError(f"Length mismatch: dates={len(d_arr)}, scores={len(s_arr)}, targets={len(y_arr)}")

    # Stable sort by date so grouping order is deterministic and row-order invariant
    order = np.argsort(d_arr, kind="mergesort")
    d_sorted = d_arr[order]
    s_sorted = s_arr[order]
    y_sorted = y_arr[order]

    unique_dates, starts, counts = np.unique(d_sorted, return_index=True, return_counts=True)
    records: list[dict[str, Any]] = []

    for dt, start, cnt in zip(unique_dates, starts, counts):
        sl = slice(int(start), int(start + cnt))
        sv = s_sorted[sl]
        yv = y_sorted[sl]
        fin_s = np.isfinite(sv)
        fin_y = np.isfinite(yv)
        both = fin_s & fin_y
        n_total = int(cnt)
        n_score_fin = int(fin_s.sum())
        n_target_fin = int(fin_y.sum())
        n_both = int(both.sum())
        n_missing_pred = n_total - n_score_fin
        n_missing_label = n_total - n_target_fin

        if n_both == 0:
            ic_val = float("nan")
            status = "all_missing"
        elif n_both < min_stocks_per_day:
            ic_val = float("nan")
            status = "below_min_stocks"
        else:
            ic_val, status = _spearman_1d(sv[both], yv[both])

        records.append(
            {
                "stock_date": int(dt),
                "n_total": n_total,
                "n_score_finite": n_score_fin,
                "n_target_finite": n_target_fin,
                "n_evaluable_pairs": n_both,
                "n_missing_pred": n_missing_pred,
                "n_missing_label": n_missing_label,
                "status": status,
                "rank_ic": ic_val,
            }
        )

    daily_df = pd.DataFrame(records)
    if not daily_df.empty:
        daily_df["stock_date"] = daily_df["stock_date"].astype(np.int32)
        daily_df = daily_df.set_index("stock_date")
    else:
        daily_df = pd.DataFrame(
            columns=[
                "n_total",
                "n_score_finite",
                "n_target_finite",
                "n_evaluable_pairs",
                "n_missing_pred",
                "n_missing_label",
                "status",
                "rank_ic",
            ],
            index=pd.Index([], dtype=np.int32, name="stock_date"),
        )

    valid_mask = daily_df["status"].eq("ok") if len(daily_df) else pd.Series(dtype=bool)
    valid_ics = daily_df.loc[valid_mask, "rank_ic"].to_numpy(dtype=np.float64) if len(daily_df) else np.array([], dtype=np.float64)

    mean_ic = float(valid_ics.mean()) if len(valid_ics) > 0 else None
    std_ic = float(valid_ics.std(ddof=1)) if len(valid_ics) > 1 else None
    ic_ir = (mean_ic / std_ic) if (mean_ic is not None and std_ic is not None and std_ic > 0.0) else None
    pos_rate = float((valid_ics > 0.0).mean()) if len(valid_ics) > 0 else None

    status_counts = daily_df["status"].value_counts().to_dict() if len(daily_df) else {}
    summary = {
        "min_stocks_per_day": int(min_stocks_per_day),
        "total_rows": int(len(d_arr)),
        "non_null_score_rows": int(np.isfinite(s_arr).sum()),
        "missing_prediction_rows": int((~np.isfinite(s_arr)).sum()),
        "label_evaluable_rows": int(np.isfinite(y_arr).sum()),
        "missing_label_rows": int((~np.isfinite(y_arr)).sum()),
        "evaluable_pair_rows": int((np.isfinite(s_arr) & np.isfinite(y_arr)).sum()),
        "total_dates": int(len(daily_df)),
        "valid_ic_dates": int(status_counts.get("ok", 0)),
        "constant_score_dates": int(status_counts.get("constant_score", 0)),
        "constant_score_days": int(status_counts.get("constant_score", 0)),
        "constant_target_dates": int(status_counts.get("constant_target", 0)),
        "below_min_stocks_dates": int(status_counts.get("below_min_stocks", 0)),
        "all_missing_dates": int(status_counts.get("all_missing", 0)),
        "has_valid_rank_ic": bool(len(valid_ics) > 0),
        "mean_rank_ic": _to_json_float(mean_ic),
        "std_rank_ic": _to_json_float(std_ic),
        "ic_ir": _to_json_float(ic_ir),
        "positive_date_rate": _to_json_float(pos_rate),
        "median_rank_ic": _to_json_float(float(np.median(valid_ics))) if len(valid_ics) > 0 else None,
        "min_stocks_observed": int(daily_df.loc[valid_mask, "n_evaluable_pairs"].min()) if len(valid_ics) > 0 else 0,
        "max_stocks_observed": int(daily_df.loc[valid_mask, "n_evaluable_pairs"].max()) if len(valid_ics) > 0 else 0,
    }
    return daily_df, summary


def summarize_coverage(
    df: pd.DataFrame,
    *,
    eligible_keys: pd.DataFrame | None = None,
    common_keys: pd.DataFrame | None = None,
    target_col: str = "h5_actual_close_log_relative",
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
) -> dict[str, Any]:
    """Explicit coverage accounting distinguishing as-of-t eligible, label-evaluable, and common keys."""
    cdf = _canonical_sort(df)
    _, ic_summary = daily_spearman_rank_ic(
        cdf["stock_date"],
        cdf["score_primary"],
        cdf[target_col],
        min_stocks_per_day=min_stocks_per_day,
    )
    m_idx = pd.MultiIndex.from_frame(cdf[list(KEY_COLS)])
    out: dict[str, Any] = {
        "total_predicted_rows": int(len(cdf)),
        "unique_stocks": int(cdf["stock_code"].nunique()) if len(cdf) else 0,
        "unique_dates": int(cdf["stock_date"].nunique()) if len(cdf) else 0,
        "start_date": int(cdf["stock_date"].min()) if len(cdf) else None,
        "end_date": int(cdf["stock_date"].max()) if len(cdf) else None,
        "non_null_score_rows": ic_summary["non_null_score_rows"],
        "missing_prediction_rows": ic_summary["missing_prediction_rows"],
        "missing_prediction_rows_in_frame": ic_summary["missing_prediction_rows"],
        "label_evaluable_rows": ic_summary["label_evaluable_rows"],
        "missing_label_rows": ic_summary["missing_label_rows"],
        "evaluable_pair_rows": ic_summary["evaluable_pair_rows"],
        "valid_ic_dates": ic_summary["valid_ic_dates"],
        "constant_score_dates": ic_summary["constant_score_dates"],
        "constant_target_dates": ic_summary["constant_target_dates"],
        "below_min_stocks_dates": ic_summary["below_min_stocks_dates"],
        "all_missing_dates": ic_summary["all_missing_dates"],
        "has_minute_rows": int(cdf["has_minute"].sum()) if "has_minute" in cdf.columns and len(cdf) else 0,
        "missing_minute_rows": int((~cdf["has_minute"]).sum()) if "has_minute" in cdf.columns and len(cdf) else 0,
    }
    if eligible_keys is not None:
        el = _normalize_key_frame(eligible_keys)
        el_idx = pd.MultiIndex.from_frame(el[list(KEY_COLS)])
        in_el = m_idx.intersection(el_idx)
        missing_vs_el = el_idx.difference(m_idx)
        extra_vs_el = m_idx.difference(el_idx)
        out["eligible_universe_rows"] = int(len(el_idx))
        out["matched_eligible_rows"] = int(len(in_el))
        out["missing_vs_eligible_rows"] = int(len(missing_vs_el))
        out["extra_vs_eligible_rows"] = int(len(extra_vs_el))
        out["coverage_rate_vs_eligible"] = _to_json_float(len(in_el) / len(el_idx)) if len(el_idx) else None
    else:
        out["eligible_universe_rows"] = int(len(cdf))
        out["matched_eligible_rows"] = int(len(cdf))
        out["missing_vs_eligible_rows"] = 0
        out["extra_vs_eligible_rows"] = 0
        out["coverage_rate_vs_eligible"] = 1.0 if len(cdf) else None

    if common_keys is not None:
        ck = _normalize_key_frame(common_keys)
        ck_idx = pd.MultiIndex.from_frame(ck[list(KEY_COLS)])
        in_ck = m_idx.intersection(ck_idx)
        out["common_key_rows"] = int(len(in_ck))
        out["coverage_rate_vs_common"] = _to_json_float(len(in_ck) / len(ck_idx)) if len(ck_idx) else None
    else:
        out["common_key_rows"] = None
        out["coverage_rate_vs_common"] = None

    return out


# ---------------------------------------------------------------------------
# 3. Secondary Metrics (Direction, Errors, OHLC Path, Intervals, Breakdowns)
# ---------------------------------------------------------------------------
def compute_horizon_metrics(
    df: pd.DataFrame,
    *,
    horizon: int = HORIZON,
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
) -> list[dict[str, Any]]:
    """Compute per-horizon (H1..H5) RankIC, direction accuracy, close/OHLC errors, and 80% intervals."""
    cdf = _canonical_sort(df)
    dates = cdf["stock_date"].to_numpy(dtype=np.int32)
    h1_open = cdf["h1_actual_open_log_relative"].to_numpy(dtype=np.float64)
    score_primary = cdf["score_primary"].to_numpy(dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for step in range(1, horizon + 1):
        actual_c = cdf[f"h{step}_actual_close_log_relative"].to_numpy(dtype=np.float64)
        from_open = actual_c - h1_open
        pred_c = cdf[f"h{step}_pred_close_log_relative"].to_numpy(dtype=np.float64)
        p_up = cdf[f"h{step}_p_up"].to_numpy(dtype=np.float64)
        q10 = cdf[f"h{step}_close_q10_log_relative"].to_numpy(dtype=np.float64)
        q90 = cdf[f"h{step}_close_q90_log_relative"].to_numpy(dtype=np.float64)

        _, ic_close_pred = daily_spearman_rank_ic(dates, pred_c, actual_c, min_stocks_per_day=min_stocks_per_day)
        _, ic_open_pred = daily_spearman_rank_ic(dates, pred_c, from_open, min_stocks_per_day=min_stocks_per_day)
        _, ic_close_primary = daily_spearman_rank_ic(dates, score_primary, actual_c, min_stocks_per_day=min_stocks_per_day)
        _, ic_p_up = daily_spearman_rank_ic(dates, p_up, actual_c, min_stocks_per_day=min_stocks_per_day)
        _, ic_p_up_open = daily_spearman_rank_ic(dates, p_up, from_open, min_stocks_per_day=min_stocks_per_day)

        # Error metrics (percentage points: expm1 * 100)
        valid_err = np.isfinite(actual_c) & np.isfinite(pred_c)
        if valid_err.any():
            act_pp = np.expm1(actual_c[valid_err]) * 100.0
            prd_pp = np.expm1(pred_c[valid_err]) * 100.0
            diff_pp = prd_pp - act_pp
            close_mae_pp = _to_json_float(np.mean(np.abs(diff_pp)))
            close_rmse_pp = _to_json_float(np.sqrt(np.mean(diff_pp ** 2)))
        else:
            close_mae_pp = None
            close_rmse_pp = None

        # OHLC path MAE (pp) when all 4 OHLC pred channels are finite
        act_ohlc = cdf[[f"h{step}_actual_{f}_log_relative" for f in PRICE_FIELDS]].to_numpy(dtype=np.float64)
        prd_ohlc = cdf[[f"h{step}_pred_{f}_log_relative" for f in PRICE_FIELDS]].to_numpy(dtype=np.float64)
        valid_ohlc = np.isfinite(act_ohlc).all(axis=1) & np.isfinite(prd_ohlc).all(axis=1)
        if valid_ohlc.any():
            ohlc_mae_pp = _to_json_float(
                np.mean(np.abs(np.expm1(prd_ohlc[valid_ohlc]) - np.expm1(act_ohlc[valid_ohlc])) * 100.0)
            )
        else:
            ohlc_mae_pp = None

        # Non-flat direction classification metrics (flat returns counted separately)
        valid_dir = np.isfinite(actual_c) & np.isfinite(p_up)
        n_dir = int(valid_dir.sum())
        if n_dir > 0:
            y_d = actual_c[valid_dir]
            p_d = p_up[valid_dir]
            up = y_d > 0.0
            down = y_d < 0.0
            flat = y_d == 0.0
            nonflat = up | down
            pred_up = p_d >= 0.5
            n_up = int(up.sum())
            n_down = int(down.sum())
            n_flat = int(flat.sum())
            n_nonflat = int(nonflat.sum())
            dir_acc = _to_json_float((pred_up[nonflat] == up[nonflat]).mean()) if n_nonflat > 0 else None
            tpr = float(pred_up[up].mean()) if n_up > 0 else float("nan")
            tnr = float((~pred_up[down]).mean()) if n_down > 0 else float("nan")
            bal_acc = _to_json_float((tpr + tnr) / 2.0) if (n_up > 0 and n_down > 0) else None
            brier = _to_json_float(np.mean((p_d[nonflat] - up[nonflat].astype(np.float64)) ** 2)) if n_nonflat > 0 else None
            up_rate_nonflat = _to_json_float(n_up / n_nonflat) if n_nonflat > 0 else None
        else:
            # Still report flat count of actual labels for transparency
            fin_y = np.isfinite(actual_c)
            y_f = actual_c[fin_y]
            n_up = int((y_f > 0.0).sum())
            n_down = int((y_f < 0.0).sum())
            n_flat = int((y_f == 0.0).sum())
            n_nonflat = n_up + n_down
            dir_acc = None
            bal_acc = None
            brier = None
            up_rate_nonflat = _to_json_float(n_up / n_nonflat) if n_nonflat > 0 else None

        # 80% interval coverage & width (ONLY when genuine q10 & q90 exist)
        valid_q = np.isfinite(actual_c) & np.isfinite(q10) & np.isfinite(q90)
        n_q = int(valid_q.sum())
        if n_q > 0:
            aq = actual_c[valid_q]
            lo = q10[valid_q]
            hi = q90[valid_q]
            cov80 = _to_json_float(((aq >= lo) & (aq <= hi)).mean())
            width80_pp = _to_json_float(np.mean((np.expm1(hi) - np.expm1(lo)) * 100.0))
            valid_order_rate = _to_json_float((lo <= hi).mean())
            has_quantiles = True
        else:
            cov80 = None
            width80_pp = None
            valid_order_rate = None
            has_quantiles = False

        rows.append(
            {
                "horizon": step,
                "n_evaluable_close": int(valid_err.sum()),
                "n_evaluable_ohlc": int(valid_ohlc.sum()),
                "n_evaluable_direction": n_dir,
                "n_up": n_up,
                "n_down": n_down,
                "n_flat": n_flat,
                "flat_n": n_flat,
                "n_nonflat": n_nonflat,
                "up_rate_nonflat": up_rate_nonflat,
                "close_pred_rank_ic": ic_close_pred["mean_rank_ic"],
                "close_pred_from_next_open_rank_ic": ic_open_pred["mean_rank_ic"],
                "score_primary_rank_ic": ic_close_primary["mean_rank_ic"],
                "p_up_rank_ic": ic_p_up["mean_rank_ic"],
                "p_up_from_next_open_rank_ic": ic_p_up_open["mean_rank_ic"],
                "direction_accuracy_nonflat": dir_acc,
                "balanced_accuracy_nonflat": bal_acc,
                "brier_nonflat": brier,
                "close_mae_pp": close_mae_pp,
                "close_rmse_pp": close_rmse_pp,
                "ohlc_mae_pp": ohlc_mae_pp,
                "has_quantiles": has_quantiles,
                "n_evaluable_quantiles": n_q,
                "interval_80_coverage": cov80,
                "interval_80_width_pp": width80_pp,
                "close_interval_80_coverage": cov80,
                "close_interval_80_width_pp": width80_pp,
                "quantile_order_valid_rate": valid_order_rate,
            }
        )
    return rows


def compute_ohlc_path_rank_ic(df: pd.DataFrame, *, horizon: int = HORIZON) -> dict[str, Any]:
    """Per-window OHLC path Spearman RankIC across steps h=1..horizon, averaged across 4 channels and windows.

    Matches ``review.py:path_summary`` while explicitly tracking rows with missing or constant paths.
    Note: This is a shape/path similarity metric, NOT daily cross-sectional stock ranking.
    """
    cdf = _canonical_sort(df)
    per_channel_corrs: dict[str, np.ndarray] = {}
    channel_means: dict[str, float | None] = {}
    channel_valid_counts: dict[str, int] = {}
    channel_constant_counts: dict[str, int] = {}

    n = len(cdf)
    for field in PRICE_FIELDS:
        a = cdf[[f"h{step}_actual_{field}_log_relative" for step in range(1, horizon + 1)]].to_numpy(dtype=np.float64)
        b = cdf[[f"h{step}_pred_{field}_log_relative" for step in range(1, horizon + 1)]].to_numpy(dtype=np.float64)
        fin = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        corrs = np.full(n, np.nan, dtype=np.float64)
        const_n = 0
        if fin.any():
            idx = np.flatnonzero(fin)
            a_df = pd.DataFrame(a[idx])
            b_df = pd.DataFrame(b[idx])
            ar = a_df.rank(axis=1, method="average").to_numpy(dtype=np.float64)
            br = b_df.rank(axis=1, method="average").to_numpy(dtype=np.float64)
            ac = ar - ar.mean(axis=1, keepdims=True)
            bc = br - br.mean(axis=1, keepdims=True)
            an = np.sqrt((ac * ac).sum(axis=1))
            bn = np.sqrt((bc * bc).sum(axis=1))
            ok = (an > 0.0) & (bn > 0.0)
            const_n = int((~ok).sum())
            c_vals = np.full(len(idx), np.nan, dtype=np.float64)
            if ok.any():
                c_vals[ok] = np.clip((ac[ok] * bc[ok]).sum(axis=1) / (an[ok] * bn[ok]), -1.0, 1.0)
            corrs[idx] = c_vals
        per_channel_corrs[field] = corrs
        valid = np.isfinite(corrs)
        channel_valid_counts[field] = int(valid.sum())
        channel_constant_counts[field] = const_n
        channel_means[field] = _to_json_float(corrs[valid].mean()) if valid.any() else None

    mat = np.column_stack([per_channel_corrs[f] for f in PRICE_FIELDS]) if n > 0 else np.empty((0, 4))
    all_four_ok = np.isfinite(mat).all(axis=1) if n > 0 else np.array([], dtype=bool)
    mean_path_ic = _to_json_float(mat[all_four_ok].mean(axis=1).mean()) if all_four_ok.any() else None

    return {
        "ohlc_path_rank_ic": mean_path_ic,
        "valid_windows_all4_channels": int(all_four_ok.sum()),
        "total_windows": int(n),
        "per_channel_mean": channel_means,
        "per_channel_valid_windows": channel_valid_counts,
        "per_channel_constant_windows": channel_constant_counts,
    }


def compute_partial_rank_correlation(
    df: pd.DataFrame,
    controls_df: pd.DataFrame,
    *,
    score_col: str = "score_primary",
    target_col: str = "h5_actual_close_log_relative",
    use_from_next_open: bool = False,
    control_cols: Sequence[str] = ("reversal20", "lowvol20"),
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
    bootstrap_blocks: Sequence[int] = (BOOTSTRAP_PRIMARY_BLOCK, *BOOTSTRAP_SENSITIVITY_BLOCKS),
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Daily partial rank correlation controlling for reversal20 and lowvol20 ranks via OLS per date.

    Matches ``review.py`` lines 214-228:
      For each date with >= min_stocks_per_day complete rows across score, target, and controls:
      1. Rank score, target, and control columns within the date (average-rank ties).
      2. Regress score_rank and target_rank on [1, control_ranks] via OLS.
      3. Compute Pearson correlation between score_rank residual and target_rank residual.
      4. Equal-weight average across valid dates.

    Diagnostic metric only; not a fitted predictor or tradable return.
    """
    cdf = _canonical_sort(df)
    ctrl = _canonical_sort(controls_df)
    missing_ctrl = [c for c in control_cols if c not in ctrl.columns]
    if missing_ctrl:
        raise ValueError(f"controls_df missing columns: {missing_ctrl}")

    req_cols = [score_col, target_col]
    if use_from_next_open:
        req_cols.append("h1_actual_open_log_relative")
    merged = cdf[list(KEY_COLS) + list(dict.fromkeys(req_cols))].merge(
        ctrl[list(KEY_COLS) + list(control_cols)],
        on=list(KEY_COLS),
        how="left",
        validate="one_to_one",
    )

    if use_from_next_open:
        target_vals = merged[target_col].to_numpy(dtype=np.float64) - merged["h1_actual_open_log_relative"].to_numpy(
            dtype=np.float64
        )
    else:
        target_vals = merged[target_col].to_numpy(dtype=np.float64)

    panel = pd.DataFrame(
        {
            "stock_date": merged["stock_date"].to_numpy(dtype=np.int32),
            "score": merged[score_col].to_numpy(dtype=np.float64),
            "target": target_vals,
            **{c: merged[c].to_numpy(dtype=np.float64) for c in control_cols},
        }
    )

    records: list[dict[str, Any]] = []
    val_cols = ["score", "target", *control_cols]
    for dt, cross in panel.groupby("stock_date", sort=True):
        arr = cross[val_cols].to_numpy(dtype=np.float64)
        fin = np.isfinite(arr).all(axis=1)
        n_fin = int(fin.sum())
        if n_fin < min_stocks_per_day:
            records.append({"stock_date": int(dt), "n_evaluable": n_fin, "status": "below_min_stocks", "partial_ic": np.nan})
            continue
        sub = arr[fin]
        ranks = np.column_stack([_average_ranks(sub[:, j]) for j in range(sub.shape[1])])
        # Check variance on score and target before projection
        if np.std(ranks[:, 0]) <= 0.0:
            records.append({"stock_date": int(dt), "n_evaluable": n_fin, "status": "constant_score", "partial_ic": np.nan})
            continue
        if np.std(ranks[:, 1]) <= 0.0:
            records.append({"stock_date": int(dt), "n_evaluable": n_fin, "status": "constant_target", "partial_ic": np.nan})
            continue
        X = np.column_stack([np.ones(n_fin, dtype=np.float64), ranks[:, 2:]])
        Y = ranks[:, :2]
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ coef
        rs, ry = resid[:, 0], resid[:, 1]
        ns = float(np.sqrt(np.dot(rs, rs)))
        ny = float(np.sqrt(np.dot(ry, ry)))
        if ns <= 1e-12 or ny <= 1e-12:
            records.append({"stock_date": int(dt), "n_evaluable": n_fin, "status": "collinear_with_controls", "partial_ic": np.nan})
            continue
        corr = float(np.clip(np.dot(rs, ry) / (ns * ny), -1.0, 1.0))
        records.append({"stock_date": int(dt), "n_evaluable": n_fin, "status": "ok", "partial_ic": corr})

    daily_partial = pd.DataFrame(records)
    if not daily_partial.empty:
        daily_partial["stock_date"] = daily_partial["stock_date"].astype(np.int32)
        daily_partial = daily_partial.set_index("stock_date")
    else:
        daily_partial = pd.DataFrame(
            columns=["n_evaluable", "status", "partial_ic"],
            index=pd.Index([], dtype=np.int32, name="stock_date"),
        )

    ok_mask = daily_partial["status"].eq("ok") if len(daily_partial) else pd.Series(dtype=bool)
    ok_series = daily_partial.loc[ok_mask, "partial_ic"] if len(daily_partial) else pd.Series(dtype=np.float64)

    ci_by_block: dict[str, Any] = {}
    if len(ok_series) > 0:
        for blk in bootstrap_blocks:
            ci_by_block[str(blk)] = block_bootstrap_mean(
                ok_series.to_numpy(dtype=np.float64),
                block_size=int(blk),
                n_draws=n_draws,
                seed=seed,
            )

    summary = {
        "diagnostic_only": True,
        "controls": list(control_cols),
        "target": "from_next_open" if use_from_next_open else target_col,
        "valid_dates": int(len(ok_series)),
        "total_dates": int(len(daily_partial)),
        "mean_partial_rank_ic": _to_json_float(float(ok_series.mean())) if len(ok_series) > 0 else None,
        "std_partial_rank_ic": _to_json_float(float(ok_series.std(ddof=1))) if len(ok_series) > 1 else None,
        "bootstrap_ci95_by_block": ci_by_block,
    }
    return daily_partial, summary


def breakdown_by_period(daily_ic: pd.DataFrame, *, value_col: str = "rank_ic") -> dict[str, list[dict[str, Any]]]:
    """Compute monthly (YYYYMM) and yearly (YYYY) equal-weight valid-date breakdowns."""
    if daily_ic.empty:
        return {"monthly": [], "yearly": []}

    idx = daily_ic.index.to_numpy(dtype=np.int32)
    vals = daily_ic[value_col].to_numpy(dtype=np.float64)
    ok = np.isfinite(vals)

    def _agg(period_codes: np.ndarray, label: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in np.unique(period_codes):
            m = period_codes == p
            m_ok = m & ok
            v = vals[m_ok]
            out.append(
                {
                    label: int(p),
                    "total_dates": int(m.sum()),
                    "valid_dates": int(m_ok.sum()),
                    "mean_rank_ic": _to_json_float(float(v.mean())) if len(v) > 0 else None,
                    "std_rank_ic": _to_json_float(float(v.std(ddof=1))) if len(v) > 1 else None,
                    "positive_date_rate": _to_json_float(float((v > 0.0).mean())) if len(v) > 0 else None,
                }
            )
        return out

    return {
        "monthly": _agg(idx // 100, "month"),
        "yearly": _agg(idx // 10000, "year"),
    }


def evaluate_predictions(
    df: pd.DataFrame,
    *,
    controls_df: pd.DataFrame | None = None,
    eligible_keys: pd.DataFrame | None = None,
    common_keys: pd.DataFrame | None = None,
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
    strict_schema: bool = True,
    horizon: int = HORIZON,
    bootstrap_blocks: Sequence[int] = (BOOTSTRAP_PRIMARY_BLOCK, *BOOTSTRAP_SENSITIVITY_BLOCKS),
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Full single-model evaluation on a canonical prediction DataFrame (row-order invariant)."""
    if strict_schema:
        validate_prediction_schema(df, strict=True)
    cdf = _canonical_sort(df)

    dates = cdf["stock_date"].to_numpy(dtype=np.int32)
    score = cdf["score_primary"].to_numpy(dtype=np.float64)
    y_close = cdf["h5_actual_close_log_relative"].to_numpy(dtype=np.float64)
    y_from_open = y_close - cdf["h1_actual_open_log_relative"].to_numpy(dtype=np.float64)

    daily_primary, primary_summary = daily_spearman_rank_ic(
        dates, score, y_close, min_stocks_per_day=min_stocks_per_day
    )
    daily_open, open_summary = daily_spearman_rank_ic(
        dates, score, y_from_open, min_stocks_per_day=min_stocks_per_day
    )
    coverage = summarize_coverage(
        cdf,
        eligible_keys=eligible_keys,
        common_keys=common_keys,
        min_stocks_per_day=min_stocks_per_day,
    )
    horizons = compute_horizon_metrics(cdf, horizon=horizon, min_stocks_per_day=min_stocks_per_day)
    ohlc_path = compute_ohlc_path_rank_ic(cdf, horizon=horizon)
    periods_primary = breakdown_by_period(daily_primary)
    periods_open = breakdown_by_period(daily_open)

    # Single-series date-block bootstrap CIs on primary RankIC
    valid_prim = daily_primary.loc[daily_primary["status"].eq("ok"), "rank_ic"].to_numpy(dtype=np.float64)
    primary_ci = {
        str(b): block_bootstrap_mean(valid_prim, block_size=int(b), n_draws=n_draws, seed=seed)
        for b in bootstrap_blocks
    } if len(valid_prim) > 0 else {}

    # Stratification by has_minute (when both True and False exist)
    minute_strata: dict[str, Any] = {}
    if "has_minute" in cdf.columns and len(cdf) > 0:
        for flag, label in ((True, "has_minute_true"), (False, "has_minute_false")):
            sub = cdf.loc[cdf["has_minute"].eq(flag)]
            if len(sub) > 0:
                _, s_close = daily_spearman_rank_ic(
                    sub["stock_date"],
                    sub["score_primary"],
                    sub["h5_actual_close_log_relative"],
                    min_stocks_per_day=min_stocks_per_day,
                )
                _, s_open = daily_spearman_rank_ic(
                    sub["stock_date"],
                    sub["score_primary"],
                    sub["h5_actual_close_log_relative"] - sub["h1_actual_open_log_relative"],
                    min_stocks_per_day=min_stocks_per_day,
                )
                minute_strata[label] = {
                    "rows": int(len(sub)),
                    "close": s_close,
                    "from_next_open": s_open,
                }

    partial_close = None
    partial_open = None
    if controls_df is not None:
        _, partial_close = compute_partial_rank_correlation(
            cdf,
            controls_df,
            use_from_next_open=False,
            min_stocks_per_day=min_stocks_per_day,
            bootstrap_blocks=bootstrap_blocks,
            n_draws=n_draws,
            seed=seed,
        )
        _, partial_open = compute_partial_rank_correlation(
            cdf,
            controls_df,
            use_from_next_open=True,
            min_stocks_per_day=min_stocks_per_day,
            bootstrap_blocks=bootstrap_blocks,
            n_draws=n_draws,
            seed=seed,
        )

    meta = {
        "model_names": sorted(cdf["model_name"].astype(str).unique().tolist()) if "model_name" in cdf.columns and len(cdf) else [],
        "tracks": sorted(cdf["track"].astype(str).unique().tolist()) if "track" in cdf.columns and len(cdf) else [],
        "fold_ids": sorted(cdf["fold_id"].astype(str).unique().tolist()) if "fold_id" in cdf.columns and len(cdf) else [],
        "seeds": sorted(int(s) for s in cdf["seed"].unique().tolist()) if "seed" in cdf.columns and len(cdf) else [],
    }

    horizon_close_ic_map = {
        f"h{h['horizon']}": {
            "mean_rank_ic": h["close_pred_rank_ic"] if h["close_pred_rank_ic"] is not None else h["score_primary_rank_ic"],
            "close_pred_rank_ic": h["close_pred_rank_ic"],
            "score_primary_rank_ic": h["score_primary_rank_ic"],
        }
        for h in horizons
    }
    h5_dir_ic = {"mean_rank_ic": horizons[-1]["p_up_rank_ic"]} if horizons else {"mean_rank_ic": None}

    return {
        "meta": meta,
        "track": meta["tracks"][0] if len(meta["tracks"]) == 1 else (",".join(meta["tracks"]) if meta["tracks"] else None),
        "seed": meta["seeds"][0] if len(meta["seeds"]) == 1 else None,
        "coverage": coverage,
        "primary_rank_ic": primary_summary,
        "primary_rank_ic_bootstrap": primary_ci,
        "from_next_open_rank_ic": open_summary,
        "horizon_close_rank_ic": horizon_close_ic_map,
        "h5_direction_prob_rank_ic": h5_dir_ic,
        "horizons": horizons,
        "ohlc_path": ohlc_path,
        "ohlc_path_rank_ic": {"mean_ohlc_path_rank_ic": ohlc_path["ohlc_path_rank_ic"], **ohlc_path},
        "monthly_rank_ic_close": periods_primary["monthly"],
        "breakdowns": {
            "primary_close": periods_primary,
            "from_next_open": periods_open,
        },
        "minute_strata": minute_strata,
        "partial_rank_ic_close": partial_close or {},
        "partial_rank_ic_from_next_open": partial_open or {},
        "partial_rank_correlation": {
            "close": partial_close,
            "from_next_open": partial_open,
        },
        "_daily_primary": daily_primary,
        "_daily_from_next_open": daily_open,
    }


def strip_private_frames(report: Mapping[str, Any]) -> dict[str, Any]:
    """Remove private DataFrame keys (prefixed with ``_``) for strict JSON serialization."""
    return {k: v for k, v in report.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# 4. Contiguous Date-Block Bootstrap (Strictly Per Fold) & Holm-Bonferroni
# ---------------------------------------------------------------------------
def _check_date_continuity(dates: np.ndarray, *, max_gap_days: int = 45) -> dict[str, Any]:
    if len(dates) <= 1:
        return {"max_calendar_gap_days": 0, "has_large_gap": False}
    ts = pd.to_datetime(dates.astype(str), format="%Y%m%d")
    gaps = np.diff(ts.to_numpy(dtype="datetime64[D]")).astype(np.int64)
    max_gap = int(gaps.max())
    return {"max_calendar_gap_days": max_gap, "has_large_gap": bool(max_gap > max_gap_days)}


def block_bootstrap_mean(
    values: np.ndarray,
    *,
    block_size: int = BOOTSTRAP_PRIMARY_BLOCK,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Moving contiguous block bootstrap for a 1D chronological series of daily statistics."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {
            "n_days": 0,
            "block_size_requested": int(block_size),
            "block_size_effective": 0,
            "n_draws": int(n_draws),
            "seed": int(seed),
            "mean": None,
            "ci95": [None, None],
            "ci95_low": None,
            "ci95_high": None,
            "se_boot": None,
            "p_value_two_sided": None,
        }
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    eff_block = min(int(block_size), n)
    rng = np.random.default_rng(int(seed))
    n_blocks = (n + eff_block - 1) // eff_block
    starts = rng.integers(0, n - eff_block + 1, size=(int(n_draws), n_blocks))
    ix = (starts[..., None] + np.arange(eff_block)).reshape(int(n_draws), -1)[:, :n]
    boot_means = arr[ix].mean(axis=1)
    obs_mean = float(arr.mean())
    q025, q975 = np.quantile(boot_means, [0.025, 0.975]).tolist()
    # Two-sided centered-null bootstrap p-value (exact under shift-null H0: mean=0)
    p_centered = float((np.sum(np.abs(boot_means - obs_mean) >= abs(obs_mean)) + 1.0) / (len(boot_means) + 1.0))
    return {
        "n_days": int(n),
        "block_size_requested": int(block_size),
        "block_size_effective": int(eff_block),
        "n_draws": int(n_draws),
        "seed": int(seed),
        "mean": _to_json_float(obs_mean),
        "ci95": [_to_json_float(q025), _to_json_float(q975)],
        "ci95_low": _to_json_float(q025),
        "ci95_high": _to_json_float(q975),
        "se_boot": _to_json_float(float(np.std(boot_means, ddof=1))) if len(boot_means) > 1 else None,
        "p_value_two_sided": _to_json_float(p_centered),
    }


def paired_block_bootstrap(
    daily_a: pd.Series | pd.DataFrame,
    daily_b: pd.Series | pd.DataFrame,
    *,
    value_col: str = "rank_ic",
    block_size: int = BOOTSTRAP_PRIMARY_BLOCK,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    fold_id: str | None = None,
    allow_large_gap: bool = False,
    max_gap_days: int = 45,
) -> dict[str, Any]:
    """Paired contiguous date-block bootstrap of (A - B) on common valid dates within ONE fold.

    Refuses non-contiguous multi-year stitching unless ``allow_large_gap=True``.
    """
    sa = daily_a[value_col] if isinstance(daily_a, pd.DataFrame) else daily_a
    sb = daily_b[value_col] if isinstance(daily_b, pd.DataFrame) else daily_b

    sa = sa.copy()
    sb = sb.copy()
    sa.index = normalize_stock_date(sa.index)
    sb.index = normalize_stock_date(sb.index)
    sa = sa[np.isfinite(sa.to_numpy(dtype=np.float64))].sort_index()
    sb = sb[np.isfinite(sb.to_numpy(dtype=np.float64))].sort_index()

    common_dates = sa.index.intersection(sb.index).sort_values()
    if len(common_dates) == 0:
        out = block_bootstrap_mean(np.array([], dtype=np.float64), block_size=block_size, n_draws=n_draws, seed=seed)
        out.update({"fold_id": fold_id, "mean_a": None, "mean_b": None, "start_date": None, "end_date": None})
        return out

    dates_arr = common_dates.to_numpy(dtype=np.int32)
    gap_info = _check_date_continuity(dates_arr, max_gap_days=max_gap_days)
    if gap_info["has_large_gap"] and not allow_large_gap:
        raise ValueError(
            f"Refusing contiguous date-block bootstrap across non-contiguous date gap "
            f"({gap_info['max_calendar_gap_days']} calendar days > {max_gap_days}; fold_id={fold_id}). "
            f"Compute strictly per fold!"
        )

    va = sa.loc[common_dates].to_numpy(dtype=np.float64)
    vb = sb.loc[common_dates].to_numpy(dtype=np.float64)
    delta = va - vb
    stats = block_bootstrap_mean(delta, block_size=block_size, n_draws=n_draws, seed=seed)
    stats.update(
        {
            "fold_id": fold_id,
            "start_date": int(dates_arr[0]),
            "end_date": int(dates_arr[-1]),
            "mean_a": _to_json_float(float(va.mean())),
            "mean_b": _to_json_float(float(vb.mean())),
            "mean_diff": stats["mean"],
            **gap_info,
        }
    )
    return stats


def paired_contrast_from_frames(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    target_mode: str = "close",
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
    primary_block: int = BOOTSTRAP_PRIMARY_BLOCK,
    sensitivity_blocks: Sequence[int] = BOOTSTRAP_SENSITIVITY_BLOCKS,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    allow_large_gap: bool = False,
) -> dict[str, Any]:
    """Compute paired contiguous block bootstrap strictly on common keys & strictly per fold.

    If ``df_a`` / ``df_b`` contain multiple ``fold_id`` values, evaluates each fold separately
    and NEVER concatenates across folds into one block stream.
    """
    if target_mode not in ("close", "from_next_open"):
        raise ValueError(f"target_mode must be 'close' or 'from_next_open', got {target_mode!r}")

    ca = _canonical_sort(df_a)
    cb = _canonical_sort(df_b)

    folds_a = set(ca["fold_id"].astype(str).unique()) if "fold_id" in ca.columns else {"single"}
    folds_b = set(cb["fold_id"].astype(str).unique()) if "fold_id" in cb.columns else {"single"}
    shared_folds = sorted(folds_a & folds_b)
    if not shared_folds:
        raise ValueError(f"No shared fold_id between frames: {sorted(folds_a)} vs {sorted(folds_b)}")

    per_fold: dict[str, Any] = {}
    all_blocks = [int(primary_block)] + [int(b) for b in sensitivity_blocks if int(b) != int(primary_block)]

    for fid in shared_folds:
        fa = ca.loc[ca["fold_id"].astype(str).eq(fid)] if "fold_id" in ca.columns else ca
        fb = cb.loc[cb["fold_id"].astype(str).eq(fid)] if "fold_id" in cb.columns else cb

        # Strict common-key intersection per fold
        joined = fa[
            list(KEY_COLS) + ["score_primary", "h5_actual_close_log_relative", "h1_actual_open_log_relative"]
        ].merge(
            fb[list(KEY_COLS) + ["score_primary", "h5_actual_close_log_relative", "h1_actual_open_log_relative"]],
            on=list(KEY_COLS),
            how="inner",
            validate="one_to_one",
            suffixes=("__a", "__b"),
        )
        # Verify ground truth matches on common keys
        ya = joined["h5_actual_close_log_relative__a"].to_numpy(dtype=np.float64)
        yb = joined["h5_actual_close_log_relative__b"].to_numpy(dtype=np.float64)
        both_fin = np.isfinite(ya) & np.isfinite(yb)
        if both_fin.any() and np.max(np.abs(ya[both_fin] - yb[both_fin])) > 1e-6:
            raise ValueError(f"Ground truth mismatch in fold {fid} between models")

        if target_mode == "from_next_open":
            target = ya - joined["h1_actual_open_log_relative__a"].to_numpy(dtype=np.float64)
        else:
            target = ya

        daily_a, _ = daily_spearman_rank_ic(
            joined["stock_date"], joined["score_primary__a"], target, min_stocks_per_day=min_stocks_per_day
        )
        daily_b, _ = daily_spearman_rank_ic(
            joined["stock_date"], joined["score_primary__b"], target, min_stocks_per_day=min_stocks_per_day
        )

        by_block = {
            str(blk): paired_block_bootstrap(
                daily_a,
                daily_b,
                block_size=blk,
                n_draws=n_draws,
                seed=seed,
                fold_id=fid,
                allow_large_gap=allow_large_gap,
            )
            for blk in all_blocks
        }
        primary_res = by_block[str(primary_block)]
        per_fold[fid] = {
            "fold_id": fid,
            "common_rows": int(len(joined)),
            "target_mode": target_mode,
            "primary_block": int(primary_block),
            "mean_a": primary_res["mean_a"],
            "mean_b": primary_res["mean_b"],
            "mean_diff": primary_res["mean_diff"],
            "n_common_valid_dates": primary_res["n_days"],
            "valid_paired_dates": primary_res["n_days"],
            "by_block": by_block,
        }

    fold_diffs = [v["mean_diff"] for v in per_fold.values() if v["mean_diff"] is not None]
    return {
        "target_mode": target_mode,
        "folds": per_fold,
        "equal_fold_mean_diff": _to_json_float(float(np.mean(fold_diffs))) if fold_diffs else None,
        "note": "Paired contiguous date-block bootstrap computed strictly per fold; never concatenated across folds.",
    }


def holm_bonferroni(
    p_values: Mapping[str, float | None],
    *,
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni step-down multiple-comparison adjustment.

    Missing/NaN p-values are excluded from the family size ``m`` and returned with
    ``adj_p=None, reject=False`` with explicit ``excluded_reason='invalid_p_value'``.
    """
    valid_items: list[tuple[str, float]] = []
    invalid_keys: list[str] = []
    for name, p in p_values.items():
        if p is None or not math.isfinite(float(p)):
            invalid_keys.append(name)
        else:
            pf = float(p)
            if pf < 0.0 or pf > 1.0:
                raise ValueError(f"p-value for {name!r} out of [0, 1]: {pf}")
            valid_items.append((name, pf))

    # Deterministic tie-breaking by comparison name
    valid_items.sort(key=lambda kv: (kv[1], kv[0]))
    m = len(valid_items)
    results: dict[str, dict[str, Any]] = {}

    running_max = 0.0
    for rank_idx, (name, raw_p) in enumerate(valid_items):
        step_adj = min(1.0, (m - rank_idx) * raw_p)
        adj_p = max(running_max, step_adj)
        running_max = adj_p
        results[name] = {
            "raw_p": float(raw_p),
            "adj_p": float(adj_p),
            "adjusted_p": float(adj_p),
            "rank": int(rank_idx + 1),
            "m": int(m),
            "alpha": float(alpha),
            "reject": bool(adj_p <= alpha),
            "reject_alpha_005": bool(adj_p <= 0.05),
        }

    for name in invalid_keys:
        results[name] = {
            "raw_p": None,
            "adj_p": None,
            "adjusted_p": None,
            "rank": None,
            "m": int(m),
            "alpha": float(alpha),
            "reject": False,
            "reject_alpha_005": False,
            "excluded_reason": "invalid_p_value",
        }
    return results


# ---------------------------------------------------------------------------
# 5. Multi-Model / Multi-Fold / Multi-Seed Evaluation Orchestrator
# ---------------------------------------------------------------------------
def evaluate_model_suite(
    model_frames: Mapping[str, pd.DataFrame],
    *,
    controls_df: pd.DataFrame | None = None,
    eligible_keys: pd.DataFrame | None = None,
    raw_panel: pd.DataFrame | None = None,
    reference_model: str | None = None,
    contrasts: Sequence[tuple[str, str]] = (),
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
    strict_schema: bool = True,
    exempt_copy_pairs: Iterable[tuple[str, str]] = (),
    raise_on_integrity_error: bool = True,
    allow_large_gap: bool = False,
) -> dict[str, Any]:
    """Evaluate a suite of competing models on BOTH their full submitted rows and strict common keys.

    Runs full cross-model integrity checks first, then evaluates each model on:
    1. Its own submitted rows (with full coverage accounting vs ``eligible_keys``).
    2. The strict common-key intersection across all competing models.
    3. Paired contiguous date-block bootstrap contrasts (strictly per fold) + Holm-Bonferroni
       correction across secondary contrasts.
    """
    integrity = verify_cross_model_integrity(
        model_frames,
        reference_keys=eligible_keys,
        raw_panel=raw_panel,
        strict_schema=strict_schema,
        exempt_copy_pairs=exempt_copy_pairs,
        raise_on_error=raise_on_integrity_error,
    )

    sorted_frames = {name: _canonical_sort(df) for name, df in model_frames.items()}

    # Build strict common keys across all models
    common_keys_df: pd.DataFrame | None = None
    for df in sorted_frames.values():
        k = df[list(KEY_COLS)]
        common_keys_df = k if common_keys_df is None else common_keys_df.merge(k, on=list(KEY_COLS), how="inner")
    assert common_keys_df is not None
    common_keys_df = _normalize_key_frame(common_keys_df)

    full_reports: dict[str, Any] = {}
    common_reports: dict[str, Any] = {}
    for name, df in sorted_frames.items():
        rep_full = evaluate_predictions(
            df,
            controls_df=controls_df,
            eligible_keys=eligible_keys,
            common_keys=common_keys_df,
            min_stocks_per_day=min_stocks_per_day,
            strict_schema=strict_schema,
        )
        full_reports[name] = strip_private_frames(rep_full)

        sub = common_keys_df.merge(df, on=list(KEY_COLS), how="inner", validate="one_to_one")
        rep_common = evaluate_predictions(
            sub,
            controls_df=controls_df,
            eligible_keys=eligible_keys,
            common_keys=common_keys_df,
            min_stocks_per_day=min_stocks_per_day,
            strict_schema=strict_schema,
        )
        common_reports[name] = strip_private_frames(rep_common)

    # Paired contrasts
    pair_list = list(contrasts)
    if reference_model is not None and reference_model in sorted_frames:
        for name in sorted(sorted_frames.keys()):
            if name != reference_model and (name, reference_model) not in pair_list:
                pair_list.append((name, reference_model))

    contrast_reports: dict[str, Any] = {}
    p_vals_by_fold_close: dict[str, dict[str, float | None]] = {}
    p_vals_by_fold_open: dict[str, dict[str, float | None]] = {}

    for model_a, model_b in pair_list:
        if model_a not in sorted_frames or model_b not in sorted_frames:
            continue
        cid = f"{model_a}__minus__{model_b}"
        res_close = paired_contrast_from_frames(
            sorted_frames[model_a],
            sorted_frames[model_b],
            target_mode="close",
            min_stocks_per_day=min_stocks_per_day,
            allow_large_gap=allow_large_gap,
        )
        res_open = paired_contrast_from_frames(
            sorted_frames[model_a],
            sorted_frames[model_b],
            target_mode="from_next_open",
            min_stocks_per_day=min_stocks_per_day,
            allow_large_gap=allow_large_gap,
        )
        contrast_reports[cid] = {"close": res_close, "from_next_open": res_open}
        for fid, fold_res in res_close["folds"].items():
            p_vals_by_fold_close.setdefault(fid, {})[cid] = fold_res["by_block"][str(BOOTSTRAP_PRIMARY_BLOCK)]["p_value_two_sided"]
        for fid, fold_res in res_open["folds"].items():
            p_vals_by_fold_open.setdefault(fid, {})[cid] = fold_res["by_block"][str(BOOTSTRAP_PRIMARY_BLOCK)]["p_value_two_sided"]

    holm_close = {fid: holm_bonferroni(pmap) for fid, pmap in sorted(p_vals_by_fold_close.items())}
    holm_open = {fid: holm_bonferroni(pmap) for fid, pmap in sorted(p_vals_by_fold_open.items())}

    return {
        "integrity": integrity,
        "common_key_rows": int(len(common_keys_df)),
        "models_full_submitted": full_reports,
        "models_common_keys": common_reports,
        "paired_contrasts": contrast_reports,
        "holm_bonferroni": {
            "close": holm_close,
            "from_next_open": holm_open,
        },
    }


def summarize_per_fold_and_seed(
    records: Sequence[tuple[str, str, int, pd.DataFrame]],
    *,
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
) -> dict[str, Any]:
    """Summarize (model_name, fold_id, seed, pred_df) across folds and seeds."""
    rows: list[dict[str, Any]] = []
    for model_name, fold_id, seed, df in records:
        ev = evaluate_predictions(df, min_stocks_per_day=min_stocks_per_day, strict_schema=True)
        rows.append(
            {
                "model_name": model_name,
                "fold_id": fold_id,
                "seed": int(seed),
                "rows": ev["coverage"]["total_predicted_rows"],
                "evaluable_rows": ev["coverage"]["evaluable_pair_rows"],
                "valid_ic_dates": ev["primary_rank_ic"]["valid_ic_dates"],
                "primary_rank_ic": ev["primary_rank_ic"]["mean_rank_ic"],
                "from_next_open_rank_ic": ev["from_next_open_rank_ic"]["mean_rank_ic"],
                "h5_close_mae_pp": ev["horizons"][-1]["close_mae_pp"] if ev["horizons"] else None,
                "h5_balanced_acc": ev["horizons"][-1]["balanced_accuracy_nonflat"] if ev["horizons"] else None,
            }
        )
    table = pd.DataFrame(rows)
    by_model_fold: list[dict[str, Any]] = []
    if not table.empty:
        for (m, f), grp in table.groupby(["model_name", "fold_id"], sort=True):
            vals = grp["primary_rank_ic"].dropna().to_numpy(dtype=np.float64)
            by_model_fold.append(
                {
                    "model_name": m,
                    "fold_id": f,
                    "n_seeds": int(len(grp)),
                    "mean_seed_rank_ic": _to_json_float(float(vals.mean())) if len(vals) > 0 else None,
                    "std_seed_rank_ic": _to_json_float(float(vals.std(ddof=1))) if len(vals) > 1 else None,
                    "min_seed_rank_ic": _to_json_float(float(vals.min())) if len(vals) > 0 else None,
                    "max_seed_rank_ic": _to_json_float(float(vals.max())) if len(vals) > 0 else None,
                }
            )
    return {"per_seed": rows, "per_model_fold_seed_spread": by_model_fold}
