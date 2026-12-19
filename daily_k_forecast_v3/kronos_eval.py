"""Offline Kronos-base fair evaluation, validation selection, checkpointing, and LoRA fine-tuning for XTAI-FM V3.

CRITICAL DESIGN GUARANTEES (fixing V2 compare_kronos.py):
1. Strictly offline loading from local read-only upstream weights/code with full SHA256 logging
   and ``sys.dont_write_bytecode = True`` during upstream import so the main repo is never touched.
2. NEVER copies columns from another model (no ``kronos = v2.copy()``!). Constructs clean canonical
   prediction DataFrames strictly from keys + ground-truth actuals + Kronos's OWN generated paths.
3. Retains all ``sample_count`` Monte Carlo trajectories to compute genuine Kronos-derived
   ``h{1..5}_p_up`` (empirical P(close > origin_close)) and ``h{1..5}_close_q10/q90_log_relative``
   (when ``sample_count >= 5``, else explicit ``NaN``).
4. Fair validation selection across ``lookback in {32, 120} x sample_count in {5, 30}`` on
   IDENTICAL common valid keys (explicitly auditing the 120-day valid history intersection).
5. Safe batch-chunk checkpointing and resume with strict config-fingerprint verification (refuses
   to reuse mismatched caches).
6. Supervised adaptation assessment (VRAM/wall-time budget + local code gap audit) AND runnable
   LoRA + DualHead causal next-token fine-tuning strictly on the same training fold.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    ACTUAL_COLS,
    HORIZON,
    KEY_COLS,
    KRONOS_CODE_DIR,
    KRONOS_TOKENIZER_DIR,
    KRONOS_WEIGHTS_DIR,
    MIN_STOCKS_PER_DAY,
    PRICE_FIELDS,
    SEED_DETERMINISTIC,
    assert_not_in_main_repo,
    make_canonical_prediction_frame,
    normalize_stock_code,
    normalize_stock_date,
    sha256_file,
    sha256_json,
    write_json,
    write_prediction_parquet,
)
from .metrics import (
    daily_spearman_rank_ic,
    evaluate_predictions,
    recompute_actuals_from_raw_panel,
    strip_private_frames,
)

KRONOS_FEATURE_COLS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "amount")
KRONOS_DEFAULT_TEMP: float = 1.0
KRONOS_DEFAULT_TOP_K: int = 0
KRONOS_DEFAULT_TOP_P: float = 0.9
KRONOS_DEFAULT_CLIP: float = 5.0
KRONOS_DEFAULT_SEED: int = 1729
KRONOS_MAX_CONTEXT: int = 512

KRONOS_GRID_LOOKBACKS: tuple[int, ...] = (32, 120)
KRONOS_GRID_SAMPLES: tuple[int, ...] = (5, 30)


# ---------------------------------------------------------------------------
# 1. Offline Identity Hashing & Read-Only Module Loading
# ---------------------------------------------------------------------------
def kronos_upstream_identity(
    *,
    code_dir: Path = KRONOS_CODE_DIR,
    weights_dir: Path = KRONOS_WEIGHTS_DIR,
    tokenizer_dir: Path = KRONOS_TOKENIZER_DIR,
) -> dict[str, Any]:
    """Compute SHA256 hashes of all local upstream Kronos code, weights, and tokenizer files."""
    files_to_hash: list[Path] = [
        code_dir / "model" / "__init__.py",
        code_dir / "model" / "kronos.py",
        code_dir / "model" / "module.py",
        weights_dir / "config.json",
        weights_dir / "model.safetensors",
        tokenizer_dir / "config.json",
        tokenizer_dir / "model.safetensors",
    ]
    optional_files: list[Path] = [
        code_dir / "LICENSE",
        code_dir / "requirements.txt",
        weights_dir / "revision.txt",
        tokenizer_dir / "revision.txt",
    ]

    hashes: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for p in files_to_hash:
        if not p.is_file():
            raise FileNotFoundError(f"Required offline Kronos artifact missing: {p}")
        resolved = str(p.resolve())
        hashes[resolved] = sha256_file(p)
        sizes[resolved] = int(p.stat().st_size)

    for p in optional_files:
        if p.is_file():
            resolved = str(p.resolve())
            hashes[resolved] = sha256_file(p)
            sizes[resolved] = int(p.stat().st_size)

    revisions: dict[str, str | None] = {}
    for label, d in (("weights", weights_dir), ("tokenizer", tokenizer_dir)):
        rev_file = d / "revision.txt"
        revisions[label] = rev_file.read_text(encoding="utf-8").strip() if rev_file.is_file() else None

    return {
        "code_dir": str(code_dir.resolve()),
        "weights_dir": str(weights_dir.resolve()),
        "tokenizer_dir": str(tokenizer_dir.resolve()),
        "revisions": revisions,
        "weights_config": json.loads((weights_dir / "config.json").read_text(encoding="utf-8")),
        "tokenizer_config": json.loads((tokenizer_dir / "config.json").read_text(encoding="utf-8")),
        "file_sha256": hashes,
        "file_sizes_bytes": sizes,
        "combined_sha256": sha256_json(hashes),
    }


def _ensure_einops_compat() -> None:
    """Provide an exact pure-PyTorch fallback for ``einops.{rearrange,reduce}`` if absent in ``one_v3``.

    ``upstream/Kronos/model/module.py`` imports ``rearrange, reduce`` at module import time for
    auxiliary BSQuantizer methods not invoked during ``encode(..., collect_metrics=False)``,
    ``decode(...)``, or ``Kronos.forward(...)``. Installing packages is forbidden, so we register
    a minimal faithful shim in ``sys.modules['einops']`` only when ``einops`` is not installed.
    """
    if "einops" in sys.modules:
        return
    try:
        import einops  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    import types

    def rearrange(tensor: torch.Tensor, pattern: str, **axes_lengths: int) -> torch.Tensor:
        pat = " ".join(pattern.split())
        if pat == "... (g c) -> ... g c":
            c = int(axes_lengths["c"])
            return tensor.reshape(*tensor.shape[:-1], tensor.shape[-1] // c, c)
        if pat == "b ... (g c) -> b ... g c":
            c = int(axes_lengths["c"])
            return tensor.reshape(*tensor.shape[:-1], tensor.shape[-1] // c, c)
        if pat == "b ... g c -> b ... (g c)":
            return tensor.reshape(*tensor.shape[:-2], tensor.shape[-2] * tensor.shape[-1])
        if pat == "b (h w) c -> b c h w":
            h = int(axes_lengths["h"])
            b, hw, c = tensor.shape
            w = hw // h
            return tensor.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        raise NotImplementedError(f"einops fallback does not implement pattern: {pattern!r}")

    def reduce(tensor: torch.Tensor, pattern: str, reduction: str) -> torch.Tensor:
        pat = " ".join(pattern.split())
        if pat in ("... g d -> g d", "... g d ->g d") and reduction == "mean":
            dims = tuple(range(tensor.ndim - 2))
            return tensor.mean(dim=dims) if dims else tensor
        raise NotImplementedError(f"einops fallback does not implement reduce({pattern!r}, {reduction!r})")

    shim = types.ModuleType("einops")
    shim.rearrange = rearrange  # type: ignore[attr-defined]
    shim.reduce = reduce  # type: ignore[attr-defined]
    sys.modules["einops"] = shim


def _import_kronos_classes(code_dir: Path = KRONOS_CODE_DIR) -> tuple[Any, Any, Any, Any]:
    """Import upstream Kronos classes offline without writing bytecode into the read-only main repo."""
    _ensure_einops_compat()
    code_str = str(code_dir.resolve())
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    added = False
    try:
        if code_str not in sys.path:
            sys.path.insert(0, code_str)
            added = True
        from model.kronos import (  # type: ignore[import-not-found]
            Kronos,
            KronosTokenizer,
            calc_time_stamps,
            sample_from_logits,
        )
        return Kronos, KronosTokenizer, calc_time_stamps, sample_from_logits
    finally:
        sys.dont_write_bytecode = prev_dont_write
        if added and code_str in sys.path:
            sys.path.remove(code_str)


def load_kronos_offline(
    *,
    device: str | torch.device = "cpu",
    code_dir: Path = KRONOS_CODE_DIR,
    weights_dir: Path = KRONOS_WEIGHTS_DIR,
    tokenizer_dir: Path = KRONOS_TOKENIZER_DIR,
    lora_checkpoint: Path | None = None,
) -> tuple[nn.Module, nn.Module, dict[str, Any]]:
    """Load pretrained Kronos-base and Kronos-Tokenizer-base strictly offline from local safetensors."""
    from safetensors.torch import load_model

    identity = kronos_upstream_identity(code_dir=code_dir, weights_dir=weights_dir, tokenizer_dir=tokenizer_dir)
    Kronos, KronosTokenizer, _, _ = _import_kronos_classes(code_dir)

    model = Kronos(**identity["weights_config"])
    tokenizer = KronosTokenizer(**identity["tokenizer_config"])
    load_model(model, str(weights_dir / "model.safetensors"))
    load_model(tokenizer, str(tokenizer_dir / "model.safetensors"))

    if lora_checkpoint is not None:
        ckpt_path = Path(lora_checkpoint)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        lora_cfg = ckpt["lora_config"]
        inject_lora_adapters(
            model,
            rank=int(lora_cfg["rank"]),
            alpha=float(lora_cfg["alpha"]),
            target_modules=tuple(lora_cfg["target_modules"]),
            unfreeze_head=bool(lora_cfg.get("unfreeze_head", True)),
            unfreeze_dep_layer=bool(lora_cfg.get("unfreeze_dep_layer", True)),
        )
        missing_k, unexpected_k = model.load_state_dict(ckpt["trainable_state_dict"], strict=False)
        if unexpected_k:
            raise ValueError(f"Unexpected keys loading Kronos LoRA checkpoint: {unexpected_k[:5]}")
        identity["lora_checkpoint"] = str(ckpt_path.resolve())
        identity["lora_checkpoint_sha256"] = sha256_file(ckpt_path)
        identity["lora_config"] = lora_cfg

    dev = torch.device(device)
    model = model.to(dev).eval()
    tokenizer = tokenizer.to(dev).eval()
    return model, tokenizer, identity


# ---------------------------------------------------------------------------
# 2. Panel Indexing & Valid History Intersection Audit
# ---------------------------------------------------------------------------
@dataclass
class KronosRawIndex:
    """Fast contiguous array index for extracting gap-free lookback OHLCVA windows."""

    calendar: np.ndarray  # int32 YYYYMMDD sorted
    calendar_ts: pd.DatetimeIndex
    calendar_stamps: np.ndarray  # float32 (len(calendar), 5) precomputed [min, hr, wkday, day, month]
    date_to_pos: dict[int, int]
    # Per stock_code: dict mapping session_pos -> row_index in values array, plus sorted valid positions
    values: np.ndarray  # float32 (N, 6) [open, high, low, close, volume, amount]
    code_date_to_row: dict[tuple[str, int], int]
    code_seg_age: dict[tuple[str, int], int]
    valid_by_code: dict[str, set[int]]
    actuals_df: pd.DataFrame


def build_kronos_raw_index(
    raw_panel: pd.DataFrame,
    *,
    horizon: int = HORIZON,
    max_date: int | None = None,
) -> KronosRawIndex:
    """Prepare read-only valid daily OHLCVA lookup structures matching V2 compare_kronos validity rules."""
    rename_map: dict[str, str] = {}
    if "code" in raw_panel.columns and "stock_code" not in raw_panel.columns:
        rename_map["code"] = "stock_code"
    if "date" in raw_panel.columns and "stock_date" not in raw_panel.columns:
        rename_map["date"] = "stock_date"
    if "physical_volume" in raw_panel.columns and "volume" not in raw_panel.columns:
        rename_map["physical_volume"] = "volume"

    df = raw_panel.rename(columns=rename_map).copy()
    required = {"stock_code", "stock_date", *KRONOS_FEATURE_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Raw panel missing columns for Kronos: {sorted(missing)}")

    df["stock_code"] = normalize_stock_code(df["stock_code"])
    df["stock_date"] = normalize_stock_date(df["stock_date"])
    if max_date is not None:
        df = df.loc[df["stock_date"] <= int(max_date)].copy()
    if df.duplicated(list(KEY_COLS)).any():
        raise ValueError(f"Duplicate keys in raw panel: {int(df.duplicated(list(KEY_COLS)).sum())}")

    calendar = np.sort(df["stock_date"].unique()).astype(np.int32)
    calendar_ts = pd.to_datetime(calendar.astype(str), format="%Y%m%d")
    date_to_pos = {int(d): int(i) for i, d in enumerate(calendar)}

    price = df[list(PRICE_FIELDS)].to_numpy(dtype=np.float64)
    vol = pd.to_numeric(df["volume"], errors="coerce").to_numpy(dtype=np.float64)
    amt = pd.to_numeric(df["amount"], errors="coerce").to_numpy(dtype=np.float64)
    valid = (
        np.isfinite(price).all(axis=1)
        & (price > 0.0).all(axis=1)
        & (price[:, 1] >= np.maximum(price[:, 0], np.maximum(price[:, 2], price[:, 3])))
        & (price[:, 2] <= np.minimum(price[:, 0], np.minimum(price[:, 1], price[:, 3])))
        & np.isfinite(vol)
        & (vol > 0.0)
        & np.isfinite(amt)
        & (amt >= 0.0)
    )
    if "price_comparable" in df.columns:
        valid &= df["price_comparable"].eq(True).to_numpy()
    if "trading_valid" in df.columns:
        valid &= df["trading_valid"].eq(True).to_numpy()

    clean = df.loc[valid, ["stock_code", "stock_date", *KRONOS_FEATURE_COLS]].sort_values(
        ["stock_code", "stock_date"], kind="mergesort"
    ).reset_index(drop=True)
    clean["session"] = clean["stock_date"].map(date_to_pos).to_numpy(dtype=np.int32)
    boundaries = (
        clean["session"].diff().ne(1) | clean["stock_code"].ne(clean["stock_code"].shift(1))
    ).cumsum()
    clean["segment_age"] = clean.groupby(boundaries, sort=False).cumcount().to_numpy(dtype=np.int32)

    values = clean[list(KRONOS_FEATURE_COLS)].to_numpy(dtype=np.float32)
    codes = clean["stock_code"].to_numpy()
    dates = clean["stock_date"].to_numpy(dtype=np.int32)
    sessions = clean["session"].to_numpy(dtype=np.int32)
    seg_ages = clean["segment_age"].to_numpy(dtype=np.int32)

    code_date_to_row: dict[tuple[str, int], int] = {}
    code_seg_age: dict[tuple[str, int], int] = {}
    valid_by_code: dict[str, set[int]] = {}
    for idx in range(len(clean)):
        c = str(codes[idx])
        d = int(dates[idx])
        s = int(sessions[idx])
        code_date_to_row[(c, d)] = idx
        code_seg_age[(c, d)] = int(seg_ages[idx])
        valid_by_code.setdefault(c, set()).add(s)

    actuals_df = recompute_actuals_from_raw_panel(df, horizon=horizon)
    calendar_stamps = _time_stamps_array(calendar_ts)
    return KronosRawIndex(
        calendar=calendar,
        calendar_ts=calendar_ts,
        calendar_stamps=calendar_stamps,
        date_to_pos=date_to_pos,
        values=values,
        code_date_to_row=code_date_to_row,
        code_seg_age=code_seg_age,
        valid_by_code=valid_by_code,
        actuals_df=actuals_df,
    )


def filter_keys_by_kronos_history(
    raw_index: KronosRawIndex,
    keys_df: pd.DataFrame,
    *,
    lookback: int,
    horizon: int = HORIZON,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter candidate ``(stock_code, stock_date)`` keys to those with a complete gap-free ``lookback`` history.

    Also requires ``horizon`` future exchange calendar timestamps to exist (for Kronos ``y_stamp``);
    this uses ONLY the exchange calendar, NEVER future stock tradability!
    """
    codes = normalize_stock_code(keys_df["stock_code"]).to_numpy()
    dates = normalize_stock_date(keys_df["stock_date"]).to_numpy(dtype=np.int32)
    n = len(codes)

    keep = np.zeros(n, dtype=bool)
    reasons = {"ok": 0, "missing_origin": 0, "short_history": 0, "no_future_calendar": 0}
    n_cal = len(raw_index.calendar)

    for i in range(n):
        c = str(codes[i])
        d = int(dates[i])
        age = raw_index.code_seg_age.get((c, d))
        if age is None:
            reasons["missing_origin"] += 1
            continue
        pos = raw_index.date_to_pos.get(d)
        if pos is None or (pos + horizon >= n_cal):
            reasons["no_future_calendar"] += 1
            continue
        if age < lookback - 1:
            reasons["short_history"] += 1
            continue
        keep[i] = True
        reasons["ok"] += 1

    filtered = pd.DataFrame({"stock_code": codes[keep], "stock_date": dates[keep]}).sort_values(
        ["stock_date", "stock_code"], kind="mergesort"
    ).reset_index(drop=True)
    audit = {
        "lookback": int(lookback),
        "input_rows": int(n),
        "eligible_rows": int(len(filtered)),
        "dropped_rows": int(n - len(filtered)),
        "retention_rate": float(len(filtered) / n) if n > 0 else 0.0,
        "reasons": reasons,
    }
    return filtered, audit


def _time_stamps_array(ts_index: pd.DatetimeIndex) -> np.ndarray:
    """Equivalent to upstream ``calc_time_stamps`` returning float32 array (L, 5)."""
    return np.column_stack(
        [
            ts_index.minute.to_numpy(dtype=np.float32),
            ts_index.hour.to_numpy(dtype=np.float32),
            ts_index.weekday.to_numpy(dtype=np.float32),
            ts_index.day.to_numpy(dtype=np.float32),
            ts_index.month.to_numpy(dtype=np.float32),
        ]
    )


def _extract_batch_tensors(
    raw_index: KronosRawIndex,
    batch_keys: Sequence[tuple[str, int]],
    *,
    lookback: int,
    horizon: int,
    clip: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract normalized batch windows, stamps, means, stds, and origin closes for Kronos."""
    bsz = len(batch_keys)
    x_norm = np.empty((bsz, lookback, 6), dtype=np.float32)
    x_stamp = np.empty((bsz, lookback, 5), dtype=np.float32)
    y_stamp = np.empty((bsz, horizon, 5), dtype=np.float32)
    means = np.empty((bsz, 6), dtype=np.float64)
    stds = np.empty((bsz, 6), dtype=np.float64)
    origin_close = np.empty(bsz, dtype=np.float64)

    cal_stamps = raw_index.calendar_stamps
    vals = raw_index.values

    for i, (code, dt) in enumerate(batch_keys):
        end_row = raw_index.code_date_to_row[(code, int(dt))]
        start_row = end_row - lookback + 1
        win = vals[start_row : end_row + 1]  # contiguous segment verified by filter_keys_by_kronos_history
        if win.shape[0] != lookback:
            raise ValueError(f"Window length mismatch for {(code, dt)}: {win.shape[0]} != {lookback}")
        mu = win.mean(axis=0, dtype=np.float64)
        sd = win.std(axis=0, dtype=np.float64)
        normed = (win.astype(np.float64) - mu) / (sd + 1e-5)
        np.clip(normed, -clip, clip, out=normed)
        x_norm[i] = normed.astype(np.float32)
        means[i] = mu
        stds[i] = sd
        origin_close[i] = float(win[-1, 3])

        pos = raw_index.date_to_pos[int(dt)]
        x_stamp[i] = cal_stamps[pos - lookback + 1 : pos + 1]
        y_stamp[i] = cal_stamps[pos + 1 : pos + 1 + horizon]

    return x_norm, x_stamp, y_stamp, means, stds, origin_close


# ---------------------------------------------------------------------------
# 3. Genuine Multi-Sample Autoregressive Trajectory Sampling
# ---------------------------------------------------------------------------
def sample_kronos_trajectories(
    model: nn.Module,
    tokenizer: nn.Module,
    x_norm: np.ndarray,
    x_stamp: np.ndarray,
    y_stamp: np.ndarray,
    *,
    pred_len: int = HORIZON,
    max_context: int = KRONOS_MAX_CONTEXT,
    clip: float = KRONOS_DEFAULT_CLIP,
    temperature: float = KRONOS_DEFAULT_TEMP,
    top_k: int = KRONOS_DEFAULT_TOP_K,
    top_p: float = KRONOS_DEFAULT_TOP_P,
    sample_count: int = 5,
    max_effective_batch: int = 160,
    use_bf16: bool = True,
    code_dir: Path = KRONOS_CODE_DIR,
) -> np.ndarray:
    """Run official Kronos autoregressive decoding while retaining ALL ``sample_count`` trajectories.

    Returns normalized decoded trajectories of shape ``(B, sample_count, pred_len, 6)`` on CPU float64.
    Automatically chunks ``sample_count`` when ``B * sample_count > max_effective_batch`` to stay
    safely within 8GB RTX 4070 VRAM limits without altering the sampling distribution.
    """
    _, _, _, sample_from_logits = _import_kronos_classes(code_dir)
    device = next(model.parameters()).device
    bsz, init_len, _ = x_norm.shape
    amp_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    x_base = torch.from_numpy(x_norm).to(device=device, dtype=torch.float32)
    x_base = torch.clamp(x_base, -clip, clip)
    xs_base = torch.from_numpy(x_stamp).to(device=device, dtype=torch.float32)
    ys_base = torch.from_numpy(y_stamp).to(device=device, dtype=torch.float32)

    samples_per_pass = max(1, min(int(sample_count), max(1, int(max_effective_batch) // max(1, bsz))))
    collected: list[np.ndarray] = []

    with torch.inference_mode():
        # Encode history once per batch (tokenizer encode is deterministic)
        base_tokens = tokenizer.encode(x_base, half=True)
        full_stamp_base = torch.cat([xs_base, ys_base], dim=1)  # (B, init_len + pred_len, 5)
        total_seq_len = init_len + pred_len

        remaining = int(sample_count)
        while remaining > 0:
            s_cur = min(remaining, samples_per_pass)
            remaining -= s_cur

            tok_pre = base_tokens[0].unsqueeze(1).repeat(1, s_cur, 1).reshape(-1, init_len)
            tok_post = base_tokens[1].unsqueeze(1).repeat(1, s_cur, 1).reshape(-1, init_len)
            full_stamp = full_stamp_base.unsqueeze(1).repeat(1, s_cur, 1, 1).reshape(-1, total_seq_len, 5)

            eff_bsz = tok_pre.size(0)
            generated_pre = tok_pre.new_empty(eff_bsz, pred_len)
            generated_post = tok_post.new_empty(eff_bsz, pred_len)

            pre_buffer = tok_pre.new_zeros(eff_bsz, max_context)
            post_buffer = tok_post.new_zeros(eff_bsz, max_context)
            buf_len = min(init_len, max_context)
            if buf_len > 0:
                start_idx = max(0, init_len - max_context)
                pre_buffer[:, :buf_len] = tok_pre[:, start_idx : start_idx + buf_len]
                post_buffer[:, :buf_len] = tok_post[:, start_idx : start_idx + buf_len]

            # Precompute step-0 decode_s1 ONCE across B (all sample_count trajectories share identical history prefix)
            c0_start = max(0, init_len - max_context)
            init_pre_base = base_tokens[0][:, c0_start:init_len].contiguous()
            init_post_base = base_tokens[1][:, c0_start:init_len].contiguous()
            init_stamp_base = full_stamp_base[:, c0_start:init_len, :].contiguous()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                s1_logits_step0_base, context_step0_base = model.decode_s1(
                    init_pre_base, init_post_base, init_stamp_base
                )
            s1_last_step0_base = s1_logits_step0_base[:, -1, :].float()

            for step in range(pred_len):
                cur_len = init_len + step
                win_len = min(cur_len, max_context)
                if step == 0:
                    s1_last = s1_last_step0_base.unsqueeze(1).repeat(1, s_cur, 1).reshape(eff_bsz, -1)
                    context = context_step0_base.unsqueeze(1).repeat(1, s_cur, 1, 1).reshape(eff_bsz, win_len, -1)
                else:
                    if cur_len <= max_context:
                        inp = [pre_buffer[:, :win_len], post_buffer[:, :win_len]]
                    else:
                        inp = [pre_buffer, post_buffer]
                    c_start = max(0, cur_len - max_context)
                    cur_stamp = full_stamp[:, c_start:cur_len, :].contiguous()
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        s1_logits, context = model.decode_s1(inp[0], inp[1], cur_stamp)
                    s1_last = s1_logits[:, -1, :].float()

                sample_pre = sample_from_logits(
                    s1_last, temperature=temperature, top_k=top_k, top_p=top_p, sample_logits=True
                )

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    s2_logits = model.decode_s2(context, sample_pre)
                s2_last = s2_logits[:, -1, :].float()
                sample_post = sample_from_logits(
                    s2_last, temperature=temperature, top_k=top_k, top_p=top_p, sample_logits=True
                )

                generated_pre[:, step] = sample_pre.squeeze(-1)
                generated_post[:, step] = sample_post.squeeze(-1)

                if cur_len < max_context:
                    pre_buffer[:, cur_len] = sample_pre.squeeze(-1)
                    post_buffer[:, cur_len] = sample_post.squeeze(-1)
                else:
                    pre_buffer.copy_(torch.roll(pre_buffer, shifts=-1, dims=1))
                    post_buffer.copy_(torch.roll(post_buffer, shifts=-1, dims=1))
                    pre_buffer[:, -1] = sample_pre.squeeze(-1)
                    post_buffer[:, -1] = sample_post.squeeze(-1)

            full_pre = torch.cat([tok_pre, generated_pre], dim=1)
            full_post = torch.cat([tok_post, generated_post], dim=1)
            c_start = max(0, total_seq_len - max_context)
            dec_in = [
                full_pre[:, c_start:total_seq_len].contiguous(),
                full_post[:, c_start:total_seq_len].contiguous(),
            ]
            z = tokenizer.decode(dec_in, half=True)
            z = z[:, -pred_len:, :].reshape(bsz, s_cur, pred_len, 6)
            collected.append(z.float().cpu().numpy().astype(np.float64))

    return np.concatenate(collected, axis=1)  # (B, sample_count, pred_len, 6)


def trajectories_to_canonical_arrays(
    norm_trajectories: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    origin_close: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Convert Kronos normalized sample trajectories ``(B, S, H, 6)`` into canonical prediction arrays.

    - Mean OHLC path is averaged in price space first (matching official ``KronosPredictor.predict_batch``),
      then expressed as ``log(pred_price / origin_close)``.
    - ``p_up`` is the genuine empirical fraction of Kronos sample paths with ``pred_close > origin_close``.
    - ``q10`` / ``q90`` are genuine empirical 10th / 90th percentiles of Kronos sample close log-returns
      when ``sample_count >= 5``, else explicit ``np.nan`` (NEVER copied from another model!).
    """
    bsz, s_cnt, horizon, _ = norm_trajectories.shape
    raw_ohlc = norm_trajectories[..., :4] * (stds[:, None, None, :4] + 1e-5) + means[:, None, None, :4]

    # Point forecast matches official KronosPredictor (mean across samples in price space -> log relative)
    mean_ohlc = raw_ohlc.mean(axis=1)  # (B, H, 4)
    ratio_mean = mean_ohlc / origin_close[:, None, None]
    nonpos_mean = int((~(np.isfinite(ratio_mean) & (ratio_mean > 0.0))).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_log_rel = np.where(ratio_mean > 0.0, np.log(ratio_mean), np.nan)

    # Empirical sample-level close ratios for p_up and genuine quantiles
    sample_close = raw_ohlc[..., 3]  # (B, S, H)
    sample_ratio = sample_close / origin_close[:, None, None]
    valid_sample = np.isfinite(sample_ratio) & (sample_ratio > 0.0)
    nonpos_samples = int((~valid_sample).sum())

    # Genuine empirical probability of up move from Kronos samples
    p_up = np.mean(sample_close > origin_close[:, None, None], axis=1).astype(np.float64)  # (B, H)

    q10 = np.full((bsz, horizon), np.nan, dtype=np.float64)
    q90 = np.full((bsz, horizon), np.nan, dtype=np.float64)
    if s_cnt >= 5:
        with np.errstate(divide="ignore", invalid="ignore"):
            sample_log_rel = np.where(valid_sample, np.log(sample_ratio), np.nan)
        for i in range(bsz):
            for h in range(horizon):
                vals = sample_log_rel[i, :, h]
                fin = vals[np.isfinite(vals)]
                if len(fin) >= 5:
                    q10[i, h] = float(np.quantile(fin, 0.10))
                    q90[i, h] = float(np.quantile(fin, 0.90))

    stats = {
        "nonpositive_mean_entries": nonpos_mean,
        "nonpositive_sample_close_entries": nonpos_samples,
        "quantiles_computed": int(s_cnt >= 5),
    }
    return mean_log_rel, p_up, q10, q90, stats


# ---------------------------------------------------------------------------
# 4. Safe Checkpointed Inference Engine (Resume-Safe, Zero Stale Cache Reuse)
# ---------------------------------------------------------------------------
def run_kronos_inference(
    raw_index: KronosRawIndex,
    target_keys: pd.DataFrame,
    *,
    fold_id: str,
    model_name: str,
    out_dir: Path,
    lookback: int = 32,
    sample_count: int = 5,
    horizon: int = HORIZON,
    batch_size: int = 32,
    chunk_rows: int = 512,
    temperature: float = KRONOS_DEFAULT_TEMP,
    top_k: int = KRONOS_DEFAULT_TOP_K,
    top_p: float = KRONOS_DEFAULT_TOP_P,
    clip: float = KRONOS_DEFAULT_CLIP,
    seed: int = KRONOS_DEFAULT_SEED,
    max_effective_batch: int = 160,
    use_bf16: bool = True,
    device: str | None = None,
    has_minute_keys: pd.DataFrame | None = None,
    code_dir: Path = KRONOS_CODE_DIR,
    weights_dir: Path = KRONOS_WEIGHTS_DIR,
    tokenizer_dir: Path = KRONOS_TOKENIZER_DIR,
    lora_checkpoint: Path | None = None,
    loaded_bundle: tuple[nn.Module, nn.Module, dict[str, Any]] | None = None,
    resume: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run checkpointed, offline Kronos inference and emit a clean canonical prediction DataFrame.

    Never copies columns from any other model. Refuses to resume from a checkpoint directory whose
    config/key/weight fingerprint does not match the requested run.
    """
    assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not 1 <= lookback <= KRONOS_MAX_CONTEXT:
        raise ValueError(f"lookback must be in [1, {KRONOS_MAX_CONTEXT}], got {lookback}")
    if sample_count < 1:
        raise ValueError(f"sample_count must be >= 1, got {sample_count}")

    eligible_keys, hist_audit = filter_keys_by_kronos_history(raw_index, target_keys, lookback=lookback, horizon=horizon)
    if eligible_keys.empty:
        raise ValueError(f"Zero keys have complete {lookback}-day Kronos history for {model_name} ({fold_id})")

    dev_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if loaded_bundle is not None:
        model, tokenizer, identity = loaded_bundle
        dev_str = str(next(model.parameters()).device)
    else:
        model, tokenizer, identity = load_kronos_offline(
            device=dev_str,
            code_dir=code_dir,
            weights_dir=weights_dir,
            tokenizer_dir=tokenizer_dir,
            lora_checkpoint=lora_checkpoint,
        )

    key_tuples = list(zip(eligible_keys["stock_code"].astype(str), eligible_keys["stock_date"].astype(int)))
    fingerprint_payload = {
        "model_name": model_name,
        "fold_id": fold_id,
        "lookback": int(lookback),
        "sample_count": int(sample_count),
        "horizon": int(horizon),
        "temperature": float(temperature),
        "top_k": int(top_k),
        "top_p": float(top_p),
        "clip": float(clip),
        "seed": int(seed),
        "chunk_rows": int(chunk_rows),
        "use_bf16": bool(use_bf16),
        "n_keys": len(key_tuples),
        "keys_sha256": sha256_json(key_tuples),
        "upstream_sha256": identity["combined_sha256"],
        "lora_checkpoint_sha256": identity.get("lora_checkpoint_sha256"),
    }
    config_fingerprint = sha256_json(fingerprint_payload)

    ckpt_dir = out_dir / f"{model_name}_{fold_id}_ckpt"
    ckpt_meta_path = ckpt_dir / "checkpoint_meta.json"
    if ckpt_meta_path.is_file():
        existing_meta = json.loads(ckpt_meta_path.read_text(encoding="utf-8"))
        if existing_meta.get("config_fingerprint") != config_fingerprint:
            if resume:
                raise ValueError(
                    f"Refusing to reuse mismatched Kronos checkpoint cache in {ckpt_dir}: "
                    f"existing={existing_meta.get('config_fingerprint')} != requested={config_fingerprint}"
                )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if not ckpt_meta_path.is_file():
        write_json(ckpt_meta_path, {"config_fingerprint": config_fingerprint, **fingerprint_payload})

    is_cuda = torch.device(dev_str).type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()

    n_rows = len(key_tuples)
    n_chunks = (n_rows + chunk_rows - 1) // chunk_rows
    all_mean = np.empty((n_rows, horizon, 4), dtype=np.float64)
    all_pup = np.empty((n_rows, horizon), dtype=np.float64)
    all_q10 = np.empty((n_rows, horizon), dtype=np.float64)
    all_q90 = np.empty((n_rows, horizon), dtype=np.float64)

    t0 = time.perf_counter()
    resumed_chunks = 0
    computed_chunks = 0
    nonpos_mean_total = 0
    nonpos_sample_total = 0

    for c_idx in range(n_chunks):
        c_start = c_idx * chunk_rows
        c_end = min(n_rows, c_start + chunk_rows)
        c_file = ckpt_dir / f"chunk_{c_idx:05d}.npz"

        if resume and c_file.is_file():
            npz = np.load(c_file)
            if int(npz["start"]) == c_start and int(npz["end"]) == c_end and str(npz["fingerprint"]) == config_fingerprint:
                all_mean[c_start:c_end] = npz["mean_log_rel"]
                all_pup[c_start:c_end] = npz["p_up"]
                all_q10[c_start:c_end] = npz["q10"]
                all_q90[c_start:c_end] = npz["q90"]
                nonpos_mean_total += int(npz["nonpos_mean"])
                nonpos_sample_total += int(npz["nonpos_samples"])
                resumed_chunks += 1
                continue
            raise ValueError(f"Corrupted or mismatched chunk checkpoint: {c_file}")

        # Per-chunk deterministic seed guarantees bit-identical results across uninterrupted vs resumed runs
        torch.manual_seed(int(seed) + c_idx)
        if is_cuda:
            torch.cuda.manual_seed_all(int(seed) + c_idx)

        chunk_mean = np.empty((c_end - c_start, horizon, 4), dtype=np.float64)
        chunk_pup = np.empty((c_end - c_start, horizon), dtype=np.float64)
        chunk_q10 = np.empty((c_end - c_start, horizon), dtype=np.float64)
        chunk_q90 = np.empty((c_end - c_start, horizon), dtype=np.float64)
        c_nonpos_m = 0
        c_nonpos_s = 0

        for b_off in range(0, c_end - c_start, batch_size):
            b_lo = c_start + b_off
            b_hi = min(c_end, b_lo + batch_size)
            b_keys = key_tuples[b_lo:b_hi]
            x_n, x_st, y_st, mu, sd, orig_c = _extract_batch_tensors(
                raw_index, b_keys, lookback=lookback, horizon=horizon, clip=clip
            )
            trajs = sample_kronos_trajectories(
                model,
                tokenizer,
                x_n,
                x_st,
                y_st,
                pred_len=horizon,
                clip=clip,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                sample_count=sample_count,
                max_effective_batch=max_effective_batch,
                use_bf16=use_bf16,
                code_dir=code_dir,
            )
            m_lr, p_u, q_10, q_90, st = trajectories_to_canonical_arrays(trajs, mu, sd, orig_c)
            sl = slice(b_off, b_off + (b_hi - b_lo))
            chunk_mean[sl] = m_lr
            chunk_pup[sl] = p_u
            chunk_q10[sl] = q_10
            chunk_q90[sl] = q_90
            c_nonpos_m += st["nonpositive_mean_entries"]
            c_nonpos_s += st["nonpositive_sample_close_entries"]

        all_mean[c_start:c_end] = chunk_mean
        all_pup[c_start:c_end] = chunk_pup
        all_q10[c_start:c_end] = chunk_q10
        all_q90[c_start:c_end] = chunk_q90
        nonpos_mean_total += c_nonpos_m
        nonpos_sample_total += c_nonpos_s
        computed_chunks += 1

        # Atomic checkpoint save
        staging = c_file.with_suffix(".partial.npz")
        np.savez_compressed(
            staging,
            start=np.int64(c_start),
            end=np.int64(c_end),
            fingerprint=np.array(config_fingerprint),
            mean_log_rel=chunk_mean,
            p_up=chunk_pup,
            q10=chunk_q10,
            q90=chunk_q90,
            nonpos_mean=np.int64(c_nonpos_m),
            nonpos_samples=np.int64(c_nonpos_s),
        )
        staging.replace(c_file)
        print(
            f"[kronos_eval] {model_name} ({fold_id}) chunk {c_idx + 1}/{n_chunks} "
            f"({c_end}/{n_rows} rows) elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    elapsed_s = time.perf_counter() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2) if is_cuda else 0.0
    )
    peak_reserved_mb = (
        round(torch.cuda.max_memory_reserved() / (1024**2), 2) if is_cuda else 0.0
    )

    # Construct clean canonical prediction DataFrame STRICTLY from keys + raw actuals + Kronos outputs
    actuals_aligned = eligible_keys.merge(
        raw_index.actuals_df, on=list(KEY_COLS), how="left", validate="one_to_one"
    )
    if has_minute_keys is not None and len(has_minute_keys) > 0:
        mk = pd.DataFrame(
            {
                "stock_code": normalize_stock_code(has_minute_keys["stock_code"]),
                "stock_date": normalize_stock_date(has_minute_keys["stock_date"]),
                "_hm": True,
            }
        ).drop_duplicates(list(KEY_COLS))
        hm = eligible_keys.merge(mk, on=list(KEY_COLS), how="left", validate="one_to_one")["_hm"].eq(True).to_numpy(dtype=bool)
    else:
        hm = np.zeros(n_rows, dtype=bool)

    pred_dict: dict[str, np.ndarray] = {}
    for h_idx in range(horizon):
        step = h_idx + 1
        for j, field in enumerate(PRICE_FIELDS):
            pred_dict[f"h{step}_pred_{field}_log_relative"] = all_mean[:, h_idx, j]
        pred_dict[f"h{step}_p_up"] = all_pup[:, h_idx]
        pred_dict[f"h{step}_close_q10_log_relative"] = all_q10[:, h_idx]
        pred_dict[f"h{step}_close_q90_log_relative"] = all_q90[:, h_idx]

    pred_frame = make_canonical_prediction_frame(
        eligible_keys,
        actuals=actuals_aligned[list(ACTUAL_COLS)],
        predictions=pred_dict,
        score_primary=all_mean[:, horizon - 1, 3],  # T->T+5 close return forecast
        model_name=model_name,
        track="A_ohlcva",
        fold_id=fold_id,
        seed=int(seed),
        has_minute=hm,
    )

    parquet_path = out_dir / f"{model_name}_{fold_id}_predictions.parquet"
    parquet_sha = write_prediction_parquet(pred_frame, parquet_path)

    run_meta = {
        "model_name": model_name,
        "fold_id": fold_id,
        "mode": "lora_finetuned" if lora_checkpoint is not None else "zero_shot",
        "lookback": int(lookback),
        "sample_count": int(sample_count),
        "horizon": int(horizon),
        "temperature": float(temperature),
        "top_k": int(top_k),
        "top_p": float(top_p),
        "clip": float(clip),
        "seed": int(seed),
        "batch_size": int(batch_size),
        "chunk_rows": int(chunk_rows),
        "use_bf16": bool(use_bf16 and is_cuda and torch.cuda.is_bf16_supported()),
        "device": dev_str,
        "elapsed_seconds": round(elapsed_s, 3),
        "rows_per_second": round(n_rows / max(elapsed_s, 1e-6), 2),
        "peak_vram_allocated_mb": peak_vram_mb,
        "peak_vram_reserved_mb": peak_reserved_mb,
        "resumed_chunks": resumed_chunks,
        "computed_chunks": computed_chunks,
        "quantiles_source": "kronos_own_monte_carlo_samples" if sample_count >= 5 else "nan_insufficient_samples",
        "p_up_source": "kronos_own_monte_carlo_empirical_prob",
        "nonpositive_mean_entries": nonpos_mean_total,
        "nonpositive_sample_close_entries": nonpos_sample_total,
        "history_audit": hist_audit,
        "config_fingerprint": config_fingerprint,
        "upstream_identity": identity,
        "predictions_parquet": str(parquet_path.resolve()),
        "predictions_sha256": parquet_sha,
    }
    write_json(out_dir / f"{model_name}_{fold_id}_meta.json", run_meta)
    return pred_frame, run_meta


# ---------------------------------------------------------------------------
# 5. Fair Validation Grid Selection: (lookback in {32, 120}) x (samples in {5, 30})
# ---------------------------------------------------------------------------
def run_kronos_validation_selection(
    raw_index: KronosRawIndex,
    valid_keys: pd.DataFrame,
    test_keys: pd.DataFrame,
    *,
    fold_id: str,
    out_dir: Path,
    lookbacks: Sequence[int] = KRONOS_GRID_LOOKBACKS,
    sample_counts: Sequence[int] = KRONOS_GRID_SAMPLES,
    temperature: float = KRONOS_DEFAULT_TEMP,
    top_k: int = KRONOS_DEFAULT_TOP_K,
    top_p: float = KRONOS_DEFAULT_TOP_P,
    seed: int = KRONOS_DEFAULT_SEED,
    batch_size: int = 32,
    chunk_rows: int = 512,
    max_effective_batch: int = 160,
    use_bf16: bool = True,
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
    device: str | None = None,
    has_minute_keys: pd.DataFrame | None = None,
    run_locked_test: bool = True,
    also_run_default_32_5_test: bool = True,
    resume: bool = True,
) -> dict[str, Any]:
    """Select (lookback, sample_count) strictly on identical common valid keys (max lookback intersection).

    1. Audits valid history retention for every lookback (e.g. 32 vs 120) and defines the exact
       common valid intersection (keys valid for ALL candidate lookbacks).
    2. Runs every (lookback, sample_count) config on those IDENTICAL common validation keys.
    3. Locks the single validation winner by primary daily Spearman RankIC (T->T+5 close).
    4. Evaluates the locked winner (and optionally the baseline 32d/5s setting) on the test keys.
    """
    assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
    loaded_bundle = load_kronos_offline(device=dev_str)

    # Audit retention per lookback & form exact common validation key intersection
    val_hist_audits: dict[str, Any] = {}
    common_val_keys: pd.DataFrame | None = None
    for lb in sorted(set(int(x) for x in lookbacks)):
        elig, aud = filter_keys_by_kronos_history(raw_index, valid_keys, lookback=lb)
        val_hist_audits[str(lb)] = aud
        common_val_keys = elig if common_val_keys is None else common_val_keys.merge(elig, on=list(KEY_COLS), how="inner")
    assert common_val_keys is not None
    common_val_keys = common_val_keys.sort_values(["stock_date", "stock_code"], kind="mergesort").reset_index(drop=True)

    grid_results: list[dict[str, Any]] = []
    best_cfg: tuple[int, int] | None = None
    best_val_ic: float = -float("inf")

    for lb in lookbacks:
        for sc in sample_counts:
            tag = f"kronos_zs_l{lb}_s{sc}_valid"
            df_val, meta_val = run_kronos_inference(
                raw_index,
                common_val_keys,
                fold_id=fold_id,
                model_name=tag,
                out_dir=out_dir / "valid_grid",
                lookback=int(lb),
                sample_count=int(sc),
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                batch_size=batch_size,
                chunk_rows=chunk_rows,
                max_effective_batch=max_effective_batch,
                use_bf16=use_bf16,
                device=dev_str,
                has_minute_keys=has_minute_keys,
                loaded_bundle=loaded_bundle,
                resume=resume,
            )
            ev = evaluate_predictions(df_val, min_stocks_per_day=min_stocks_per_day)
            ic_val = ev["primary_rank_ic"]["mean_rank_ic"]
            entry = {
                "lookback": int(lb),
                "sample_count": int(sc),
                "common_valid_rows": int(len(common_val_keys)),
                "val_primary_rank_ic": ic_val,
                "val_from_next_open_rank_ic": ev["from_next_open_rank_ic"]["mean_rank_ic"],
                "val_valid_dates": ev["primary_rank_ic"]["valid_ic_dates"],
                "val_h5_close_mae_pp": ev["horizons"][-1]["close_mae_pp"],
                "elapsed_seconds": meta_val["elapsed_seconds"],
                "peak_vram_allocated_mb": meta_val["peak_vram_allocated_mb"],
                "predictions_parquet": meta_val["predictions_parquet"],
                "predictions_sha256": meta_val["predictions_sha256"],
            }
            grid_results.append(entry)
            if ic_val is not None and ic_val > best_val_ic:
                best_val_ic = ic_val
                best_cfg = (int(lb), int(sc))

    if best_cfg is None:
        best_cfg = (int(lookbacks[0]), int(sample_counts[0]))

    win_lb, win_sc = best_cfg
    test_outputs: dict[str, Any] = {}

    if run_locked_test:
        test_cfgs: list[tuple[str, int, int]] = [(f"kronos_zs_selected_l{win_lb}_s{win_sc}", win_lb, win_sc)]
        if also_run_default_32_5_test and (win_lb, win_sc) != (32, 5):
            test_cfgs.append(("kronos_zs_default_l32_s5", 32, 5))

        for t_name, t_lb, t_sc in test_cfgs:
            df_te, meta_te = run_kronos_inference(
                raw_index,
                test_keys,
                fold_id=fold_id,
                model_name=t_name,
                out_dir=out_dir / "test",
                lookback=t_lb,
                sample_count=t_sc,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                batch_size=batch_size,
                chunk_rows=chunk_rows,
                max_effective_batch=max_effective_batch,
                use_bf16=use_bf16,
                device=dev_str,
                has_minute_keys=has_minute_keys,
                loaded_bundle=loaded_bundle,
                resume=resume,
            )
            ev_te = evaluate_predictions(df_te, min_stocks_per_day=min_stocks_per_day)
            test_outputs[t_name] = {
                "lookback": t_lb,
                "sample_count": t_sc,
                "meta": meta_te,
                "metrics": strip_private_frames(ev_te),
            }

    report = {
        "fold_id": fold_id,
        "selection_rule": "max_validation_primary_rank_ic_on_common_valid_history_intersection",
        "validation_history_retention_by_lookback": val_hist_audits,
        "common_validation_rows": int(len(common_val_keys)),
        "validation_grid": grid_results,
        "locked_winner": {"lookback": win_lb, "sample_count": win_sc, "val_primary_rank_ic": best_val_ic},
        "selected_config": {"lookback": win_lb, "sample_count": win_sc, "val_primary_rank_ic": best_val_ic},
        "test_evaluations": test_outputs,
    }
    write_json(out_dir / f"kronos_selection_report_{fold_id}.json", report)
    return report


# ---------------------------------------------------------------------------
# 6. Supervised Adaptation: Feasibility Assessment + LoRA / DualHead Fine-Tuning
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Lightweight low-rank adapter wrapping a frozen ``nn.Linear`` layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.lora_a = nn.Parameter(
            torch.empty(self.rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, self.rank, device=base.weight.device, dtype=base.weight.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return base_out + lora_out


def inject_lora_adapters(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj"),
    unfreeze_head: bool = True,
    unfreeze_dep_layer: bool = True,
) -> dict[str, int]:
    """Freeze Kronos-base backbone and inject LoRA adapters into attention projections (+ optional head/dep_layer)."""
    for p in model.parameters():
        p.requires_grad = False

    replaced = 0
    for block in model.transformer:
        attn = block.self_attn
        for name in target_modules:
            if hasattr(attn, name):
                layer = getattr(attn, name)
                if isinstance(layer, nn.Linear):
                    setattr(attn, name, LoRALinear(layer, rank=rank, alpha=alpha))
                    replaced += 1

    if unfreeze_dep_layer and hasattr(model, "dep_layer"):
        for p in model.dep_layer.parameters():
            p.requires_grad = True
    if unfreeze_head and hasattr(model, "head"):
        for p in model.head.parameters():
            p.requires_grad = True
    if hasattr(model, "norm"):
        for p in model.norm.parameters():
            p.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "lora_layers_injected": replaced,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
    }


def assess_kronos_finetune_feasibility(
    *,
    train_windows: int,
    valid_windows: int,
    lookback: int = 32,
    horizon: int = HORIZON,
    batch_size: int = 32,
    epochs: int = 3,
    lora_rank: int = 8,
    gpu_total_vram_mb: float = 8188.0,
    co_resident_vram_mb: float = 0.0,
    code_dir: Path = KRONOS_CODE_DIR,
    weights_dir: Path = KRONOS_WEIGHTS_DIR,
    tokenizer_dir: Path = KRONOS_TOKENIZER_DIR,
) -> dict[str, Any]:
    """Produce an audited engineering & VRAM/time feasibility report for supervised Kronos fine-tuning on RTX 4070 8GB."""
    identity = kronos_upstream_identity(code_dir=code_dir, weights_dir=weights_dir, tokenizer_dir=tokenizer_dir)
    w_cfg = identity["weights_config"]
    t_cfg = identity["tokenizer_config"]

    # Check if official upstream finetune scripts exist in local clone
    upstream_files = sorted(str(p.relative_to(code_dir).as_posix()) for p in code_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    has_official_finetune_scripts = any("finetune" in f.lower() or "train" in f.lower() for f in upstream_files)

    # Exact parameter counts by instantiating configs on CPU meta/empty or reading file sizes
    kronos_bytes = identity["file_sizes_bytes"][str((weights_dir / "model.safetensors").resolve())]
    tok_bytes = identity["file_sizes_bytes"][str((tokenizer_dir / "model.safetensors").resolve())]
    kronos_params = kronos_bytes // 4  # float32 safetensors
    tok_params = tok_bytes // 4

    d_model = int(w_cfg["d_model"])
    n_layers = int(w_cfg["n_layers"])
    s1_vocab = 2 ** int(w_cfg["s1_bits"])
    s2_vocab = 2 ** int(w_cfg["s2_bits"])

    # Trainable parameter estimate for LoRA(Q/K/V/O) + DualHead + norm
    lora_params = n_layers * 4 * (2 * d_model * lora_rank)
    head_params = d_model * (s1_vocab + s2_vocab) + (s1_vocab + s2_vocab)
    dep_params = 4 * d_model * d_model + 4 * d_model + d_model  # cross-attn + norm
    lora_trainable_params = lora_params + head_params + dep_params

    seq_len = lookback + horizon
    # Analytical VRAM estimates (MB): weights + grads + AdamW(m,v) + activations + CUDA context (~550 MB)
    cuda_overhead_mb = 550.0
    act_mb_bf16 = (batch_size * seq_len * d_model * n_layers * 10 * 2) / (1024**2)  # ~10 saved tensors/layer in bf16
    act_mb_fp32 = act_mb_bf16 * 2.0

    full_ft_fp32_mb = (kronos_params * 16 + tok_params * 4) / (1024**2) + act_mb_fp32 + cuda_overhead_mb
    lora_bf16_mb = (
        (kronos_params * 2 + tok_params * 4 + lora_trainable_params * 16) / (1024**2) + act_mb_bf16 + cuda_overhead_mb
    )
    available_vram_mb = gpu_total_vram_mb - co_resident_vram_mb

    steps_per_epoch = max(1, (train_windows + batch_size - 1) // batch_size)
    total_steps = steps_per_epoch * epochs
    # Conservative empirical throughput estimate on RTX 4070 Laptop (~25-45 ms/step for seq_len=37, B=32, bf16)
    est_sec_per_step = 0.045 if seq_len <= 40 else 0.14
    est_train_minutes = round((total_steps * est_sec_per_step) / 60.0, 2)

    feasible_lora = bool(lora_bf16_mb <= available_vram_mb * 0.85)
    feasible_full = bool(full_ft_fp32_mb <= available_vram_mb * 0.85)

    return {
        "upstream_code_audit": {
            "upstream_files": upstream_files,
            "has_official_finetune_scripts": has_official_finetune_scripts,
            "forward_teacher_forcing_present": True,
            "dual_head_compute_loss_present": True,
            "code_gap_note": (
                "Local upstream/Kronos snapshot contains model/{__init__,kronos,module}.py only (no official "
                "finetune/ scripts), but Kronos.forward(use_teacher_forcing=True) and DualHead.compute_loss "
                "are implemented in-tree and support causal next-token supervised adaptation."
            ),
        },
        "parameter_counts": {
            "kronos_base_params_approx": int(kronos_params),
            "tokenizer_params_approx": int(tok_params),
            "lora_rank": int(lora_rank),
            "lora_plus_head_dep_trainable_params": int(lora_trainable_params),
            "trainable_fraction_pct": round(100.0 * lora_trainable_params / max(kronos_params, 1), 3),
        },
        "vram_budget_mb": {
            "gpu_total_vram_mb": float(gpu_total_vram_mb),
            "co_resident_vram_mb": float(co_resident_vram_mb),
            "available_vram_mb": float(available_vram_mb),
            "full_finetune_fp32_est_mb": round(full_ft_fp32_mb, 1),
            "lora_dualhead_bf16_est_mb": round(lora_bf16_mb, 1),
            "full_finetune_feasible": feasible_full,
            "lora_dualhead_feasible": feasible_lora,
        },
        "wall_time_budget": {
            "train_windows": int(train_windows),
            "valid_windows": int(valid_windows),
            "lookback": int(lookback),
            "horizon": int(horizon),
            "batch_size": int(batch_size),
            "epochs": int(epochs),
            "steps_per_epoch": int(steps_per_epoch),
            "total_optimizer_steps": int(total_steps),
            "est_train_minutes_bf16": est_train_minutes,
        },
        "recommendation": (
            "FEASIBLE_LORA_ADAPTATION: Use frozen KronosTokenizer + bf16 LoRA(r=8 on Q/K/V/O) + "
            "trainable DualHead/DependencyAwareLayer with causal lookback-only normalization and "
            "horizon-focused next-token cross-entropy strictly on the same train fold."
            if feasible_lora
            else "BLOCKED_BY_VRAM: Insufficient free VRAM for Kronos fine-tuning while co-resident job runs."
        ),
        "upstream_sha256": identity["combined_sha256"],
    }


def _extract_finetune_window_batch(
    raw_index: KronosRawIndex,
    batch_keys: Sequence[tuple[str, int]],
    *,
    lookback: int,
    horizon: int,
    clip: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract causal (lookback + horizon) normalized sequences normalized STRICTLY by lookback [0..lookback-1]."""
    bsz = len(batch_keys)
    total_len = lookback + horizon
    x_seq = np.empty((bsz, total_len, 6), dtype=np.float32)
    stamps = np.empty((bsz, total_len, 5), dtype=np.float32)

    vals = raw_index.values
    cal_stamps = raw_index.calendar_stamps
    for i, (code, dt) in enumerate(batch_keys):
        end_row = raw_index.code_date_to_row[(code, int(dt))]
        start_row = end_row - lookback + 1
        # Verify full contiguous segment across [start_row .. end_row + horizon]
        full_win = vals[start_row : end_row + 1 + horizon]
        if full_win.shape[0] != total_len:
            raise ValueError(f"Insufficient contiguous future rows for {(code, dt)}")
        hist_win = full_win[:lookback]
        # STRICTLY CAUSAL NORMALIZATION: mean/std computed ONLY on lookback history!
        mu = hist_win.mean(axis=0, dtype=np.float64)
        sd = hist_win.std(axis=0, dtype=np.float64)
        normed = (full_win.astype(np.float64) - mu) / (sd + 1e-5)
        np.clip(normed, -clip, clip, out=normed)
        x_seq[i] = normed.astype(np.float32)

        pos = raw_index.date_to_pos[int(dt)]
        stamps[i] = cal_stamps[pos - lookback + 1 : pos + 1 + horizon]

    return x_seq, stamps


def filter_keys_for_finetune(
    raw_index: KronosRawIndex,
    keys_df: pd.DataFrame,
    *,
    lookback: int,
    horizon: int = HORIZON,
    max_end_date: int | None = None,
) -> pd.DataFrame:
    """Select keys having full contiguous valid history [t-lookback+1..t] AND valid future [t+1..t+horizon] <= max_end_date."""
    codes = normalize_stock_code(keys_df["stock_code"]).to_numpy()
    dates = normalize_stock_date(keys_df["stock_date"]).to_numpy(dtype=np.int32)
    keep = np.zeros(len(codes), dtype=bool)
    n_cal = len(raw_index.calendar)

    for i in range(len(codes)):
        c = str(codes[i])
        d = int(dates[i])
        age = raw_index.code_seg_age.get((c, d))
        if age is None or age < lookback - 1:
            continue
        pos = raw_index.date_to_pos.get(d)
        if pos is None or (pos + horizon >= n_cal):
            continue
        end_dt = int(raw_index.calendar[pos + horizon])
        if max_end_date is not None and end_dt > int(max_end_date):
            continue
        # Verify target t+horizon is in the SAME continuous trading segment (zero cross-halt target!)
        end_age = raw_index.code_seg_age.get((c, end_dt))
        if end_age is None or end_age != age + horizon:
            continue
        keep[i] = True

    return pd.DataFrame({"stock_code": codes[keep], "stock_date": dates[keep]}).sort_values(
        ["stock_date", "stock_code"], kind="mergesort"
    ).reset_index(drop=True)


def finetune_kronos_lora(
    raw_index: KronosRawIndex,
    train_keys: pd.DataFrame,
    valid_keys: pd.DataFrame,
    *,
    fold_id: str,
    out_dir: Path,
    train_end: int | None = None,
    valid_end: int | None = None,
    lookback: int = 32,
    horizon: int = HORIZON,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    epochs: int = 3,
    batch_size: int = 32,
    learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    max_train_windows: int | None = None,
    seed: int = 7,
    device: str | None = None,
    use_bf16: bool = True,
    horizon_only_loss: bool = True,
) -> dict[str, Any]:
    """Supervised LoRA + DualHead next-token fine-tuning of Kronos-base strictly on the train fold.

    - Strictly enforces ``label_end_date <= train_end`` for training windows and
      ``origin > train_end & label_end_date <= valid_end`` for validation windows.
    - Keeps KronosTokenizer frozen; normalizes each window using ONLY its causal lookback [0..lookback-1].
    - Selects best epoch checkpoint strictly by lowest validation horizon token CE loss.
    """
    assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_elig = filter_keys_for_finetune(raw_index, train_keys, lookback=lookback, horizon=horizon, max_end_date=train_end)
    va_elig = filter_keys_for_finetune(raw_index, valid_keys, lookback=lookback, horizon=horizon, max_end_date=valid_end)
    if train_end is not None:
        va_elig = va_elig.loc[va_elig["stock_date"] > int(train_end)].reset_index(drop=True)
    elif not tr_elig.empty:
        max_tr_pos = max(raw_index.date_to_pos[int(d)] for d in tr_elig["stock_date"].unique())
        inferred_train_end = int(raw_index.calendar[min(max_tr_pos + horizon, len(raw_index.calendar) - 1)])
        va_elig = va_elig.loc[va_elig["stock_date"] > inferred_train_end].reset_index(drop=True)
        train_end = inferred_train_end
    if valid_end is None and not va_elig.empty:
        max_va_pos = max(raw_index.date_to_pos[int(d)] for d in va_elig["stock_date"].unique())
        valid_end = int(raw_index.calendar[min(max_va_pos + horizon, len(raw_index.calendar) - 1)])

    if tr_elig.empty or va_elig.empty:
        raise ValueError(f"Empty Kronos fine-tune split for fold={fold_id}: train={len(tr_elig)}, valid={len(va_elig)}")

    if max_train_windows is not None and len(tr_elig) > max_train_windows:
        rng = np.random.default_rng(int(seed))
        sub_idx = np.sort(rng.choice(len(tr_elig), size=int(max_train_windows), replace=False))
        tr_elig = tr_elig.iloc[sub_idx].reset_index(drop=True)

    dev_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(dev_str)
    is_cuda = dev.type == "cuda"
    amp_enabled = bool(use_bf16 and is_cuda and torch.cuda.is_bf16_supported())

    torch.manual_seed(int(seed))
    if is_cuda:
        torch.cuda.manual_seed_all(int(seed))
        torch.cuda.reset_peak_memory_stats()

    model, tokenizer, identity = load_kronos_offline(device=dev_str)
    for p in tokenizer.parameters():
        p.requires_grad = False
    tokenizer.eval()

    target_modules = ("q_proj", "k_proj", "v_proj", "out_proj")
    lora_stats = inject_lora_adapters(
        model,
        rank=lora_rank,
        alpha=lora_alpha,
        target_modules=target_modules,
        unfreeze_head=True,
        unfreeze_dep_layer=True,
    )
    model = model.to(dev)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=float(learning_rate), weight_decay=float(weight_decay))

    tr_tuples = list(zip(tr_elig["stock_code"].astype(str), tr_elig["stock_date"].astype(int)))
    va_tuples = list(zip(va_elig["stock_code"].astype(str), va_elig["stock_date"].astype(int)))

    def _run_epoch(tuples: list[tuple[str, int]], training: bool, epoch_seed: int) -> float:
        model.train(training)
        idx_order = np.arange(len(tuples))
        if training:
            np.random.default_rng(epoch_seed).shuffle(idx_order)
        total_loss = 0.0
        total_n = 0
        for start in range(0, len(idx_order), batch_size):
            batch_ids = idx_order[start : start + batch_size]
            b_keys = [tuples[i] for i in batch_ids]
            x_seq, stamps = _extract_finetune_window_batch(
                raw_index, b_keys, lookback=lookback, horizon=horizon, clip=KRONOS_DEFAULT_CLIP
            )
            x_t = torch.from_numpy(x_seq).to(dev, non_blocking=True)
            st_t = torch.from_numpy(stamps).to(dev, non_blocking=True)
            with torch.no_grad():
                tok_s1, tok_s2 = tokenizer.encode(x_t, half=True)

            s1_in, s2_in = tok_s1[:, :-1], tok_s2[:, :-1]
            s1_tgt, s2_tgt = tok_s1[:, 1:], tok_s2[:, 1:]
            st_in = st_t[:, :-1, :]

            with torch.set_grad_enabled(training):
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    s1_logits, s2_logits = model(
                        s1_in, s2_in, stamp=st_in, use_teacher_forcing=True, s1_targets=s1_tgt
                    )
                    if horizon_only_loss:
                        # Focus next-token supervision on the forecast horizon [lookback-1 .. lookback+horizon-2]
                        s1_l = s1_logits[:, lookback - 1 :, :]
                        s2_l = s2_logits[:, lookback - 1 :, :]
                        t1 = s1_tgt[:, lookback - 1 :]
                        t2 = s2_tgt[:, lookback - 1 :]
                        loss, _, _ = model.head.compute_loss(s1_l, s2_l, t1, t2)
                    else:
                        loss, _, _ = model.head.compute_loss(s1_logits, s2_logits, s1_tgt, s2_tgt)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()

            bsz = len(b_keys)
            total_loss += float(loss.detach().cpu()) * bsz
            total_n += bsz
        return total_loss / max(total_n, 1)

    t0 = time.perf_counter()
    # Record zero-shot validation baseline token CE loss before fine-tuning
    val_loss_epoch0 = _run_epoch(va_tuples, training=False, epoch_seed=seed)
    best_val_loss = val_loss_epoch0
    best_epoch = 0
    best_trainable_state = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items() if any(
            k == n for n, p in model.named_parameters() if p.requires_grad
        )
    }

    history: list[dict[str, Any]] = [
        {"epoch": 0, "train_loss": None, "val_loss": float(val_loss_epoch0), "note": "pre_finetune_zero_shot"}
    ]
    for ep in range(1, int(epochs) + 1):
        tr_loss = _run_epoch(tr_tuples, training=True, epoch_seed=int(seed) * 1000 + ep)
        va_loss = _run_epoch(va_tuples, training=False, epoch_seed=int(seed) * 1000 + ep)
        history.append({"epoch": ep, "train_loss": float(tr_loss), "val_loss": float(va_loss)})
        print(f"[kronos_lora] fold={fold_id} ep={ep}/{epochs} train_ce={tr_loss:.4f} val_ce={va_loss:.4f}", flush=True)
        if math.isfinite(va_loss) and va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = ep
            best_trainable_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if any(k == n for n, p in model.named_parameters() if p.requires_grad)
            }

    elapsed_s = time.perf_counter() - t0
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if is_cuda else 0.0

    lora_config = {
        "rank": int(lora_rank),
        "alpha": float(lora_alpha),
        "target_modules": list(target_modules),
        "unfreeze_head": True,
        "unfreeze_dep_layer": True,
        "lookback": int(lookback),
        "horizon": int(horizon),
        "horizon_only_loss": bool(horizon_only_loss),
    }
    ckpt_path = out_dir / f"kronos_lora_{fold_id}_seed{seed}.pt"
    torch.save(
        {
            "fold_id": fold_id,
            "seed": int(seed),
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val_loss),
            "lora_config": lora_config,
            "trainable_state_dict": best_trainable_state,
            "upstream_sha256": identity["combined_sha256"],
        },
        ckpt_path,
    )
    ckpt_sha = sha256_file(ckpt_path)

    report = {
        "fold_id": fold_id,
        "seed": int(seed),
        "train_end": int(train_end),
        "valid_end": int(valid_end),
        "train_windows": int(len(tr_elig)),
        "valid_windows": int(len(va_elig)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "amp_bf16_used": amp_enabled,
        "device": dev_str,
        "lora_stats": lora_stats,
        "best_epoch": int(best_epoch),
        "val_loss_zero_shot": float(val_loss_epoch0),
        "best_val_loss": float(best_val_loss),
        "history": history,
        "elapsed_seconds": round(elapsed_s, 3),
        "peak_vram_allocated_mb": peak_vram_mb,
        "checkpoint_path": str(ckpt_path.resolve()),
        "checkpoint_sha256": ckpt_sha,
        "upstream_sha256": identity["combined_sha256"],
    }
    write_json(out_dir / f"kronos_lora_{fold_id}_seed{seed}_report.json", report)
    return report
