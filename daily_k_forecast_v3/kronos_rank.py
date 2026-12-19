"""Equal-Objective Kronos-base Ranking Fine-Tune (`kronos_rank_ft`) and Full-512 Zero-Shot Control for XTAI-FM V3.2.

Eliminates the generative next-token CE vs cross-sectional ranking objective mismatch from V3.0:
- Wraps pretrained offline ``Kronos-base`` (12 layers, d_model=832) + frozen ``KronosTokenizer``.
- Injects BF16-compatible LoRA adapters (``rank=8, alpha=16.0``) into attention projections
  (``q_proj, k_proj, v_proj, out_proj``) of the upper Transformer layers (``lora_start_layer..11``)
  plus unfrozen final ``norm``.
- Replaces autoregressive token sampling with a single-pass causal encoder (``embedding + time_emb +
  transformer + norm``) followed by ``[last_bar, mean_pool]`` pooling and a multi-horizon
  quantile/direction head returning ``ForecastOutput(quantiles=[B, 5, 5, 3], direction_logits=[B, 5])``.
- Trained under the EXACT same ``DateBatchSampler`` + ``combined_v3_loss``
  (``cross_sectional_pairwise_ranking_loss`` + pinball quantile + direction BCE) + identical
  chronological splits + seeds ``(7, 19, 37)`` + 3-seed equal-weight ensemble as ``XTAI-FM R1``.

Strict Causality & Zero-Copy Guarantees:
- Pre-tokenization uses ONLY the frozen pretrained ``KronosTokenizer`` and strictly causal
  per-window ``[t - lookback + 1 .. t]`` normalization (zero future or cross-stock leakage).
- Exposes BOTH ``forward_from_raw(x_ohlcva_raw, x_stamp)`` and ``forward_tokens(s1, s2, x_stamp)``
  which are mathematically identical for causal windows.
- Operates strictly sample-by-sample inside ``forward`` (zero cross-sample / cross-date mixing).
- Every canonical prediction column (OHLC, ``p_up``, ``q10``, ``q90``, ``score_primary``) is
  generated strictly by Kronos itself—NEVER copied from another model.
- Enforces ``assert_holdout_sealed`` on all panel dates (hard-blocks dates ``> 20260924``).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from daily_k_forecast_v2.metrics import ohlc_components

from .config import (
    HORIZON,
    KEY_COLS,
    KRONOS_CODE_DIR,
    KRONOS_TOKENIZER_DIR,
    KRONOS_WEIGHTS_DIR,
    LOOKBACK_DEFAULT,
    MF_PANEL_96_PATH,
    MIN_STOCKS_PER_DAY,
    PANEL_512_PATH,
    PRICE_FIELDS,
    SEED_ENSEMBLE,
    TRAIN_SEEDS,
    WORKTREE_ROOT,
    assert_not_in_main_repo,
    make_canonical_prediction_frame,
    sha256_file,
    sha256_json,
    validate_prediction_schema,
    write_json,
    write_prediction_parquet,
)
from .dataset import (
    DateBatchSampler,
    PanelV3,
    RandomWindowSampler,
    build_actuals_dict,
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
    KRONOS_FEATURE_COLS,
    LoRALinear,
    _time_stamps_array,
    build_kronos_raw_index,
    kronos_upstream_identity,
    load_kronos_offline,
    run_kronos_inference,
)
from .metrics import evaluate_predictions, strip_private_frames
from .model import ForecastOutput, combined_v3_loss
from .protocol import FROZEN_FOLDS
from .train import _quick_daily_spearman, ensemble_seed_predictions, resolve_device, set_deterministic_seed
from .v32_protocol import (
    SEALED_HOLDOUT_AFTER_DATE,
    V32_BASELINES_KRONOS_DIR,
    V32_OUTPUT_DIR,
    assert_holdout_sealed,
)


# ---------------------------------------------------------------------------
# 1. Kronos-Rank Single-Pass Encoder + LoRA + Multi-Horizon Ranking Head
# ---------------------------------------------------------------------------
class KronosRankForecaster(nn.Module):
    """Pretrained Kronos-base + LoRA + pooling head outputting ``ForecastOutput`` for ranking training.

    Accepts either pre-tokenized ``(s1_ids, s2_ids, x_stamp)`` via ``forward`` / ``forward_tokens``
    or raw causal OHLCVA windows ``(x_ohlcva_raw, x_stamp)`` via ``forward_from_raw``.
    """

    def __init__(
        self,
        kronos_model: nn.Module,
        tokenizer: nn.Module | None = None,
        *,
        horizon: int = HORIZON,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_start_layer: int = 8,
        lora_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj"),
        head_hidden_dim: int = 256,
        dropout: float = 0.1,
        use_grad_checkpoint: bool = False,
        bf16_frozen_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.kronos = kronos_model
        self.tokenizer = tokenizer
        self.horizon = int(horizon)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_target_modules = tuple(lora_target_modules)
        self.head_hidden_dim = int(head_hidden_dim)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)

        n_layers = len(self.kronos.transformer)
        if not 0 <= int(lora_start_layer) <= n_layers:
            raise ValueError(f"lora_start_layer={lora_start_layer} out of range [0, {n_layers}]")
        self.n_layers = n_layers
        self.lora_start_layer = int(lora_start_layer)

        # Freeze entire tokenizer and entire Kronos backbone first
        if self.tokenizer is not None:
            for p in self.tokenizer.parameters():
                p.requires_grad = False
            self.tokenizer.eval()

        for p in self.kronos.parameters():
            p.requires_grad = False

        if bf16_frozen_backbone:
            self.kronos.to(dtype=torch.bfloat16)

        # Inject FP32 LoRA adapters into attention projections of layers [lora_start_layer .. n_layers-1]
        lora_replaced = 0
        for li in range(self.lora_start_layer, n_layers):
            attn = self.kronos.transformer[li].self_attn
            for attr in self.lora_target_modules:
                if hasattr(attn, attr):
                    layer = getattr(attn, attr)
                    if isinstance(layer, nn.Linear):
                        lora_layer = LoRALinear(layer, rank=self.lora_rank, alpha=self.lora_alpha)
                        lora_layer.lora_a.data = lora_layer.lora_a.data.float()
                        lora_layer.lora_b.data = lora_layer.lora_b.data.float()
                        setattr(attn, attr, lora_layer)
                        lora_replaced += 1

        # Unfreeze final RMSNorm in FP32
        if hasattr(self.kronos, "norm"):
            self.kronos.norm.float()
            for p in self.kronos.norm.parameters():
                p.requires_grad = True

        self.d_model = int(getattr(self.kronos, "d_model", self.kronos.norm.weight.shape[0]))
        self.lora_layers_injected = lora_replaced

        # Pooling ([last_bar, mean_pool]) -> multi-horizon quantile + direction head (FP32)
        pooled_dim = self.d_model * 2
        self.head_trunk = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, self.head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.head_hidden_dim),
        )
        self.quantile_head = nn.Linear(self.head_hidden_dim, self.horizon * 5 * 3)
        self.direction_head = nn.Linear(self.head_hidden_dim, self.horizon)

    def train(self, mode: bool = True) -> "KronosRankForecaster":
        """Keep frozen tokenizer and frozen lower Kronos layers strictly in eval mode."""
        super().train(mode)
        if self.tokenizer is not None:
            self.tokenizer.eval()
        if hasattr(self.kronos, "embedding"):
            self.kronos.embedding.eval()
        if hasattr(self.kronos, "time_emb"):
            self.kronos.time_emb.eval()
        for li in range(self.lora_start_layer):
            self.kronos.transformer[li].eval()
        return self

    def lora_and_head_param_groups(self, *, lora_lr: float = 2e-4, head_lr: float = 1e-3) -> list[dict[str, Any]]:
        """Separate LoRA/norm parameters from randomly-initialized ranking head parameters."""
        backbone_params = [p for p in self.kronos.parameters() if p.requires_grad]
        head_params = (
            list(self.head_trunk.parameters())
            + list(self.quantile_head.parameters())
            + list(self.direction_head.parameters())
        )
        groups: list[dict[str, Any]] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": float(lora_lr), "name": "kronos_lora_norm"})
        if head_params:
            groups.append({"params": head_params, "lr": float(head_lr), "name": "ranking_head"})
        return groups

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract compact trainable-only state dict (LoRA + norm + ranking head)."""
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if k in trainable_names}

    def load_trainable_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys loading KronosRank trainable state: {unexpected[:5]}")
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        missing_trainable = [k for k in missing if k in trainable_names]
        if missing_trainable:
            raise ValueError(f"Missing trainable keys loading KronosRank state: {missing_trainable[:5]}")

    def param_summary(self) -> dict[str, Any]:
        total = int(sum(p.numel() for p in self.parameters()))
        trainable = int(sum(p.numel() for p in self.parameters() if p.requires_grad))
        backbone_trainable = int(sum(p.numel() for p in self.kronos.parameters() if p.requires_grad))
        head_trainable = trainable - backbone_trainable
        return {
            "total_params": total,
            "trainable_params": trainable,
            "backbone_lora_norm_params": backbone_trainable,
            "ranking_head_params": head_trainable,
            "trainable_pct": round(100.0 * trainable / max(1, total), 4),
            "n_layers": self.n_layers,
            "lora_start_layer": self.lora_start_layer,
            "lora_layers_injected": self.lora_layers_injected,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
        }

    def encode_context(
        self,
        s1_ids: torch.Tensor,
        s2_ids: torch.Tensor,
        x_stamp: torch.Tensor,
    ) -> torch.Tensor:
        """Single-pass causal Kronos-base Transformer encoding returning [B, L, d_model] float32."""
        # Guard against upstream RotaryPositionalEmbedding caching inference-mode tensors
        if self.training:
            for block in self.kronos.transformer:
                rot = getattr(getattr(block, "self_attn", None), "rotary", None)
                if rot is not None and rot.cos_cached is not None and rot.cos_cached.is_inference():
                    rot.seq_len_cached = None
                    rot.cos_cached = None
                    rot.sin_cached = None

        if self.lora_start_layer > 0:
            with torch.no_grad():
                x = self.kronos.embedding([s1_ids, s2_ids])
                x = x + self.kronos.time_emb(x_stamp)
                for li in range(self.lora_start_layer):
                    x = self.kronos.transformer[li](x)
            x = x.detach()
            for li in range(self.lora_start_layer, self.n_layers):
                block = self.kronos.transformer[li]
                if self.training and self.use_grad_checkpoint:
                    x = grad_checkpoint(block, x, use_reentrant=False)
                else:
                    x = block(x)
        else:
            x = self.kronos.embedding([s1_ids, s2_ids])
            x = x + self.kronos.time_emb(x_stamp)
            for li in range(self.n_layers):
                block = self.kronos.transformer[li]
                if self.training and self.use_grad_checkpoint:
                    x = grad_checkpoint(block, x, use_reentrant=False)
                else:
                    x = block(x)
        return self.kronos.norm(x).float()

    def forward_tokens(
        self,
        s1_ids: torch.Tensor,
        s2_ids: torch.Tensor,
        x_stamp: torch.Tensor,
    ) -> ForecastOutput:
        """Forward pass from pre-tokenized causal ``(s1_ids, s2_ids, x_stamp)``."""
        h = self.encode_context(s1_ids, s2_ids, x_stamp)  # [B, L, d_model] float32
        pooled = torch.cat([h[:, -1, :], h.mean(dim=1)], dim=-1)  # [B, 2*d_model]
        feat = self.head_trunk(pooled)
        raw_q = self.quantile_head(feat).view(h.shape[0], self.horizon, 5, 3)
        q50 = raw_q[..., 1]
        q10 = q50 - F.softplus(raw_q[..., 0])
        q90 = q50 + F.softplus(raw_q[..., 2])
        quantiles = torch.stack((q10, q50, q90), dim=-1)
        # Enforce non-negative upper/lower wicks (channels 1:3) matching SpatialSequenceForecasterV3
        quantiles = torch.cat((quantiles[:, :, :1], F.softplus(quantiles[:, :, 1:3]), quantiles[:, :, 3:]), dim=2)
        dir_logits = self.direction_head(feat)
        return ForecastOutput(quantiles=quantiles, direction_logits=dir_logits)

    def forward_from_raw(
        self,
        x_ohlcva_raw: torch.Tensor,
        x_stamp: torch.Tensor,
        *,
        clip: float = KRONOS_DEFAULT_CLIP,
    ) -> ForecastOutput:
        """End-to-end strictly causal forward from raw OHLCVA windows ``[B, L, 6]`` + ``x_stamp [B, L, 5]``.

        Normalizes each window using ONLY its own ``[t-L+1..t]`` statistics (float64 parity with
        ``pretokenize_panel_for_kronos``), encodes via frozen ``KronosTokenizer``, and runs
        ``forward_tokens``.
        """
        if self.tokenizer is None:
            raise RuntimeError("forward_from_raw requires a frozen KronosTokenizer attached to KronosRankForecaster")
        if x_ohlcva_raw.ndim != 3 or x_ohlcva_raw.shape[-1] != 6:
            raise ValueError(f"Expected raw OHLCVA tensor [B, L, 6], got {tuple(x_ohlcva_raw.shape)}")

        with torch.no_grad():
            raw64 = x_ohlcva_raw.to(dtype=torch.float64)
            mu = raw64.mean(dim=1, keepdim=True)
            sd = raw64.std(dim=1, unbiased=False, keepdim=True)
            x_norm = ((raw64 - mu) / (sd + 1e-5)).clamp(-float(clip), float(clip)).to(dtype=torch.float32)
            tok_dev = next(self.tokenizer.parameters()).device
            # Always run frozen KronosTokenizer in exact FP32 to match pretokenize_panel_for_kronos bit-for-bit
            with torch.amp.autocast(device_type=tok_dev.type, enabled=False):
                s1_ids, s2_ids = self.tokenizer.encode(x_norm.to(tok_dev), half=True)
            s1_ids = s1_ids.to(x_stamp.device, dtype=torch.long)
            s2_ids = s2_ids.to(x_stamp.device, dtype=torch.long)
        return self.forward_tokens(s1_ids, s2_ids, x_stamp)

    def forward(
        self,
        s1_ids: torch.Tensor,
        s2_ids: torch.Tensor,
        x_stamp: torch.Tensor,
    ) -> ForecastOutput:
        return self.forward_tokens(s1_ids, s2_ids, x_stamp)

    @classmethod
    def from_offline_pretrained(
        cls,
        *,
        device: str | torch.device = "cpu",
        horizon: int = HORIZON,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_start_layer: int = 8,
        head_hidden_dim: int = 256,
        dropout: float = 0.1,
        use_grad_checkpoint: bool = False,
        use_bf16: bool = True,
        attach_tokenizer: bool = True,
        code_dir: Path = KRONOS_CODE_DIR,
        weights_dir: Path = KRONOS_WEIGHTS_DIR,
        tokenizer_dir: Path = KRONOS_TOKENIZER_DIR,
    ) -> tuple["KronosRankForecaster", dict[str, Any]]:
        dev = torch.device(device)
        bf16_ok = bool(use_bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported())
        kronos_model, tokenizer, identity = load_kronos_offline(
            device="cpu",
            code_dir=code_dir,
            weights_dir=weights_dir,
            tokenizer_dir=tokenizer_dir,
        )
        forecaster = cls(
            kronos_model,
            tokenizer=tokenizer if attach_tokenizer else None,
            horizon=horizon,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_start_layer=lora_start_layer,
            head_hidden_dim=head_hidden_dim,
            dropout=dropout,
            use_grad_checkpoint=use_grad_checkpoint,
            bf16_frozen_backbone=bf16_ok,
        ).to(dev)
        if not attach_tokenizer:
            del tokenizer
        return forecaster, identity


# ---------------------------------------------------------------------------
# 2. Strictly Causal Pre-Tokenization with Frozen KronosTokenizer
# ---------------------------------------------------------------------------
@dataclass
class KronosTokenizedPanel:
    """Frozen-tokenizer causal token arrays aligned 1:1 with ``PanelV3.rows``."""

    s1_ids: np.ndarray  # uint16 [N_panel, lookback]
    s2_ids: np.ndarray  # uint16 [N_panel, lookback]
    valid_mask: np.ndarray  # bool [N_panel] (segment_age >= lookback - 1)
    sessions: np.ndarray  # int32 [N_panel]
    calendar_stamps: np.ndarray  # float32 [N_cal, 5]
    lookback: int
    clip: float
    tokenizer_sha256: str
    cache_path: str | None = None


def pretokenize_panel_for_kronos(
    panel: PanelV3,
    *,
    lookback: int = LOOKBACK_DEFAULT,
    clip: float = KRONOS_DEFAULT_CLIP,
    device: torch.device | str = "auto",
    batch_size: int = 1024,
    cache_dir: Path | None = None,
    panel_fingerprint: str = "",
    tokenizer: nn.Module | None = None,
    tokenizer_sha256: str | None = None,
    code_dir: Path = KRONOS_CODE_DIR,
    weights_dir: Path = KRONOS_WEIGHTS_DIR,
    tokenizer_dir: Path = KRONOS_TOKENIZER_DIR,
) -> KronosTokenizedPanel:
    """Pre-tokenize every as-of-t eligible ``[t-L+1..t]`` OHLCVA window with frozen ``KronosTokenizer``.

    Strictly causal & split-invariant:
    - Uses ONLY frozen pretrained ``KronosTokenizer`` weights (never trained on any split).
    - Normalizes every window ``[row - lookback + 1 .. row]`` independently using ONLY its own
      ``<= t`` values (identical float64 formula to ``forward_from_raw``).
    - Checks ``assert_holdout_sealed`` before reading any bars.
    """
    assert_holdout_sealed(panel.rows["stock_date_int"].to_numpy(dtype=np.int64))
    n_rows = len(panel.rows)
    dev = resolve_device(str(device)) if not isinstance(device, torch.device) else device

    if tokenizer_sha256 is None:
        ident = kronos_upstream_identity(code_dir=code_dir, weights_dir=weights_dir, tokenizer_dir=tokenizer_dir)
        tokenizer_sha256 = ident["file_sha256"][str((tokenizer_dir / "model.safetensors").resolve())]

    cache_file: Path | None = None
    if cache_dir is not None and panel_fingerprint:
        cache_dir = assert_not_in_main_repo(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key_hash = sha256_json(
            {
                "panel_fingerprint": panel_fingerprint,
                "n_rows": n_rows,
                "lookback": int(lookback),
                "clip": float(clip),
                "tokenizer_sha256": tokenizer_sha256,
                "max_date": int(panel.rows["stock_date_int"].max()),
            }
        )[:16]
        cache_file = cache_dir / f"kronos_tokens_l{lookback}_{key_hash}.npz"
        if cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as data:
                if (
                    int(data["lookback"]) == int(lookback)
                    and len(data["s1_ids"]) == n_rows
                    and str(data["tokenizer_sha256"]) == str(tokenizer_sha256)
                ):
                    return KronosTokenizedPanel(
                        s1_ids=data["s1_ids"],
                        s2_ids=data["s2_ids"],
                        valid_mask=data["valid_mask"].astype(bool),
                        sessions=data["sessions"].astype(np.int32),
                        calendar_stamps=data["calendar_stamps"].astype(np.float32),
                        lookback=int(lookback),
                        clip=float(clip),
                        tokenizer_sha256=str(tokenizer_sha256),
                        cache_path=str(cache_file),
                    )

    owns_tok = tokenizer is None
    if tokenizer is None:
        _, tokenizer, _ = load_kronos_offline(
            device=dev,
            code_dir=code_dir,
            weights_dir=weights_dir,
            tokenizer_dir=tokenizer_dir,
        )
    else:
        tokenizer = tokenizer.to(dev).eval()

    ohlcva = panel.rows[list(KRONOS_FEATURE_COLS)].to_numpy(dtype=np.float64, copy=False)
    seg_age = panel.rows["segment_age"].to_numpy(dtype=np.int64, copy=False)
    sessions = panel.rows["session"].to_numpy(dtype=np.int32, copy=False)
    cal_stamps = _time_stamps_array(panel.calendar)

    valid_mask = seg_age >= (int(lookback) - 1)
    elig_rows = np.flatnonzero(valid_mask)
    offsets = np.arange(-int(lookback) + 1, 1, dtype=np.int64)

    s1_all = np.zeros((n_rows, int(lookback)), dtype=np.uint16)
    s2_all = np.zeros((n_rows, int(lookback)), dtype=np.uint16)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(elig_rows), int(batch_size)):
            rows_b = elig_rows[start : start + int(batch_size)]
            win_idx = rows_b[:, None] + offsets[None, :]  # [B, L]
            raw_b = ohlcva[win_idx]  # [B, L, 6] float64
            mu = raw_b.mean(axis=1, keepdims=True)
            sd = raw_b.std(axis=1, keepdims=True)
            normed = np.clip((raw_b - mu) / (sd + 1e-5), -float(clip), float(clip)).astype(np.float32)

            x_t = torch.from_numpy(normed).to(dev, non_blocking=True)
            s1_b, s2_b = tokenizer.encode(x_t, half=True)
            s1_all[rows_b] = s1_b.cpu().numpy().astype(np.uint16)
            s2_all[rows_b] = s2_b.cpu().numpy().astype(np.uint16)

    dt = time.perf_counter() - t0
    print(
        f"[kronos_rank] pre-tokenized {len(elig_rows):,} causal windows (L={lookback}) in {dt:.1f}s "
        f"({len(elig_rows)/max(dt, 1e-6):,.0f} rows/s)",
        flush=True,
    )

    if owns_tok:
        del tokenizer
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if cache_file is not None:
        staging = cache_file.with_suffix(".partial.npz")
        np.savez(
            staging,
            s1_ids=s1_all,
            s2_ids=s2_all,
            valid_mask=valid_mask,
            sessions=sessions,
            calendar_stamps=cal_stamps,
            lookback=np.int32(lookback),
            tokenizer_sha256=np.array(str(tokenizer_sha256)),
        )
        staging.replace(cache_file)

    return KronosTokenizedPanel(
        s1_ids=s1_all,
        s2_ids=s2_all,
        valid_mask=valid_mask,
        sessions=sessions,
        calendar_stamps=cal_stamps,
        lookback=int(lookback),
        clip=float(clip),
        tokenizer_sha256=str(tokenizer_sha256),
        cache_path=str(cache_file) if cache_file is not None else None,
    )


# ---------------------------------------------------------------------------
# 3. Fast Tokenized Date-Grouped Loader
# ---------------------------------------------------------------------------
class _KronosTokenBatchLoader:
    """Yields ``(s1, s2, x_stamp, y_scaled, full_h5, base_h5, date_ids, rows)`` strictly by batch sampler."""

    def __init__(
        self,
        tok_panel: KronosTokenizedPanel,
        target_scaled: np.ndarray,
        full_close_h5: np.ndarray,
        date_ids: np.ndarray,
        indices: np.ndarray,
        sampler: DateBatchSampler | RandomWindowSampler,
    ) -> None:
        self.tok_panel = tok_panel
        self.target_scaled = target_scaled
        self.full_close_h5 = full_close_h5
        self.date_ids = date_ids
        self.indices = np.asarray(indices, dtype=np.int64)
        self.sampler = sampler
        self.lookback = int(tok_panel.lookback)
        self.stamp_offsets = np.arange(-self.lookback + 1, 1, dtype=np.int32)

    def __len__(self) -> int:
        return len(self.sampler)

    def __iter__(self):
        tp = self.tok_panel
        cal_stamps = tp.calendar_stamps
        sessions = tp.sessions
        offsets = self.stamp_offsets
        for pos_list in self.sampler:
            pos = np.asarray(pos_list, dtype=np.int64)
            rows = self.indices[pos]
            s1 = torch.from_numpy(tp.s1_ids[rows].astype(np.int64, copy=False))
            s2 = torch.from_numpy(tp.s2_ids[rows].astype(np.int64, copy=False))
            sess_win = sessions[rows][:, None] + offsets[None, :]
            st = torch.from_numpy(cal_stamps[sess_win])
            yb = torch.from_numpy(self.target_scaled[rows])
            fh5 = torch.from_numpy(self.full_close_h5[rows])
            bh5 = torch.zeros(len(rows), dtype=torch.float32)
            dids = torch.from_numpy(self.date_ids[rows])
            yield s1, s2, st, yb, fh5, bh5, dids, rows


# ---------------------------------------------------------------------------
# 4. Equal-Objective Training, Validation Selection, Inference & Multi-Seed
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KronosRankConfig:
    """Equal-objective Kronos-Rank fine-tune configuration matching XTAI-FM R1."""

    model_name: str = "kronos_rank_ft"
    track: str = "A_ohlcva"
    lookback: int = LOOKBACK_DEFAULT
    horizon: int = HORIZON
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_start_layer: int = 8  # top-4 Transformer blocks (8..11) + norm + ranking head
    head_hidden_dim: int = 256
    dropout: float = 0.1
    batch_size: int = 256
    epochs: int = 3
    evals_per_epoch: int = 1
    lora_lr: float = 2e-4
    head_lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    direction_weight: float = 0.35
    use_ranking: bool = True
    ranking_weight: float = 0.5
    grad_clip: float = 1.0
    use_bf16: bool = True
    use_grad_checkpoint: bool = False
    seeds: tuple[int, ...] = TRAIN_SEEDS
    num_threads: int = 4


def _eval_kronos_rank_loader(
    model: KronosRankForecaster,
    loader: _KronosTokenBatchLoader,
    *,
    h5_close_scale: float,
    cfg: KronosRankConfig,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, Any]:
    """Evaluate validation loss and diagnostic daily Spearman RankIC strictly on ``valid_indices``."""
    model.train(False)
    val_total = 0.0
    val_forecast = 0.0
    val_ranking = 0.0
    val_count = 0
    scores_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    dates_list: list[np.ndarray] = []

    with torch.no_grad():
        for s1, s2, st, yb, fh5, bh5, dids, _ in loader:
            s1 = s1.to(device, non_blocking=True)
            s2 = s2.to(device, non_blocking=True)
            st = st.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            fh5 = fh5.to(device, non_blocking=True)
            bh5 = bh5.to(device, non_blocking=True)
            dids = dids.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model.forward_tokens(s1, s2, st)
            loss_bd = combined_v3_loss(
                out,
                yb,
                fh5,
                bh5,
                dids,
                target_scale_h5_close=h5_close_scale,
                resid_scale_h5=None,
                use_residual=False,
                use_ranking=cfg.use_ranking,
                ranking_weight=cfg.ranking_weight,
                direction_weight=cfg.direction_weight,
            )
            bsz = int(len(yb))
            val_total += float(loss_bd.total.item()) * bsz
            val_forecast += float(loss_bd.forecast.item()) * bsz
            val_ranking += float(loss_bd.ranking.item()) * bsz
            val_count += bsz

            scores_list.append(out.quantiles[:, -1, 3, 1].float().cpu().numpy() * h5_close_scale)
            targets_list.append(fh5.float().cpu().numpy())
            dates_list.append(dids.cpu().numpy())

    val_ic = _quick_daily_spearman(
        np.concatenate(dates_list),
        np.concatenate(scores_list),
        np.concatenate(targets_list),
    )
    return {
        "val_loss": float(val_total / max(1, val_count)),
        "val_forecast_loss": float(val_forecast / max(1, val_count)),
        "val_ranking_loss": float(val_ranking / max(1, val_count)),
        "val_h5_rank_ic": val_ic,
    }


def predict_kronos_rank_to_canonical_frame(
    model: KronosRankForecaster,
    panel: PanelV3,
    tok_panel: KronosTokenizedPanel,
    target_scale: np.ndarray,
    eval_indices: np.ndarray,
    *,
    cfg: KronosRankConfig,
    fold_id: str,
    seed: int,
    has_minute: np.ndarray | bool,
    device: torch.device,
    amp_enabled: bool,
    eval_batch_size: int = 512,
) -> pd.DataFrame:
    """Run deterministic inference on ``eval_indices`` and construct canonical 63-col Parquet frame."""
    idx = np.asarray(eval_indices, dtype=np.int64)
    assert_holdout_sealed(panel.rows.iloc[idx]["stock_date_int"].to_numpy(dtype=np.int64))
    if not tok_panel.valid_mask[idx].all():
        bad = int((~tok_panel.valid_mask[idx]).sum())
        raise ValueError(f"Found {bad} eval rows lacking causal lookback={cfg.lookback} history")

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
        raise RuntimeError(f"Non-finite predictions emitted by {cfg.model_name} fold={fold_id} seed={seed}")

    median = q_full[..., 1]
    preds: dict[str, np.ndarray] = {}
    for step in range(cfg.horizon):
        comps = ohlc_components(median[:, step])
        for j, field_name in enumerate(PRICE_FIELDS):
            preds[f"h{step + 1}_pred_{field_name}_log_relative"] = comps[:, j]
        preds[f"h{step + 1}_p_up"] = p_up[:, step]
        preds[f"h{step + 1}_close_q10_log_relative"] = q_full[:, step, 3, 0]
        preds[f"h{step + 1}_close_q90_log_relative"] = q_full[:, step, 3, 2]

    score_primary = q_full[:, cfg.horizon - 1, 3, 1].astype(np.float64, copy=False)
    keys = panel.rows.iloc[idx][["stock_code", "stock_date_int"]].rename(columns={"stock_date_int": "stock_date"})
    actuals = build_actuals_dict(panel, idx, horizon=cfg.horizon)
    hm = has_minute if isinstance(has_minute, (bool, np.bool_)) else np.asarray(has_minute, dtype=bool)[idx]
    return make_canonical_prediction_frame(
        keys=keys,
        actuals=actuals,
        predictions=preds,
        score_primary=score_primary,
        model_name=cfg.model_name,
        track=cfg.track,
        fold_id=fold_id,
        seed=int(seed),
        has_minute=hm,
    )


def train_kronos_rank_single_seed(
    panel: PanelV3,
    tok_panel: KronosTokenizedPanel,
    *,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    valid_asof_indices: np.ndarray,
    test_asof_indices: np.ndarray,
    cfg: KronosRankConfig,
    fold_id: str,
    seed: int,
    out_dir: Path,
    has_minute: np.ndarray | bool = False,
    device: torch.device | None = None,
    resume: bool = True,
    data_fingerprint: str = "",
) -> dict[str, Any]:
    """Train one deterministic seed of ``kronos_rank_ft`` under exact R1 DateBatchSampler + ranking objective."""
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_holdout_sealed(panel.rows["stock_date_int"].to_numpy(dtype=np.int64))

    dev = device if device is not None else resolve_device("auto")
    torch.set_num_threads(cfg.num_threads)
    torch.set_float32_matmul_precision("high")
    amp_enabled = bool(cfg.use_bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported())

    tag = f"{cfg.model_name}__{fold_id}__seed{int(seed)}"
    ckpt_path = out_dir / "checkpoints" / f"{tag}.pt"
    meta_path = out_dir / "checkpoints" / f"{tag}_meta.json"
    valid_pred_path = out_dir / "predictions" / f"{tag}_valid.parquet"
    test_pred_path = out_dir / "predictions" / f"{tag}_test.parquet"

    config_payload = {
        "cfg": asdict(cfg),
        "fold_id": fold_id,
        "seed": int(seed),
        "n_train": int(len(train_indices)),
        "n_valid": int(len(valid_indices)),
        "n_valid_asof": int(len(valid_asof_indices)),
        "n_test_asof": int(len(test_asof_indices)),
        "train_idx_hash": sha256_json(
            [int(train_indices[0]), int(train_indices[-1]), int(len(train_indices)), int(train_indices.sum())]
        ),
        "data_fingerprint": data_fingerprint,
        "tokenizer_sha256": tok_panel.tokenizer_sha256,
    }
    config_hash = sha256_json(config_payload)

    if resume and ckpt_path.exists() and meta_path.exists() and valid_pred_path.exists() and test_pred_path.exists():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing_meta.get("config_hash") == config_hash:
                validate_prediction_schema(pd.read_parquet(test_pred_path), strict=True)
                validate_prediction_schema(pd.read_parquet(valid_pred_path), strict=True)
                return existing_meta
        except Exception:
            pass

    t0 = time.perf_counter()
    set_deterministic_seed(seed)

    # Strictly train-only target scaling (matches dataset.fit_transforms_train_only)
    train_targets = panel.target[train_indices]
    target_scale = np.maximum(np.nanquantile(np.abs(train_targets), 0.75, axis=0), 0.001).astype(np.float32)
    target_scaled = (panel.target / target_scale[None, :, :]).astype(np.float32, copy=True)
    full_close_h5 = panel.target[:, cfg.horizon - 1, 3].astype(np.float32, copy=False)
    h5_close_scale = float(target_scale[cfg.horizon - 1, 3])
    date_ids_all = panel.rows["stock_date_int"].to_numpy(dtype=np.int64)

    train_sampler = DateBatchSampler(
        date_ids_all[train_indices],
        max_batch_size=cfg.batch_size,
        shuffle_dates=True,
        shuffle_within_date=False,
        seed=seed,
    )
    valid_sampler = DateBatchSampler(
        date_ids_all[valid_indices],
        max_batch_size=max(cfg.batch_size, 512),
        shuffle_dates=False,
        shuffle_within_date=False,
        seed=seed,
    )
    train_loader = _KronosTokenBatchLoader(
        tok_panel, target_scaled, full_close_h5, date_ids_all, train_indices, train_sampler
    )
    valid_loader = _KronosTokenBatchLoader(
        tok_panel, target_scaled, full_close_h5, date_ids_all, valid_indices, valid_sampler
    )

    set_deterministic_seed(seed)
    model, identity = KronosRankForecaster.from_offline_pretrained(
        device=dev,
        horizon=cfg.horizon,
        lora_rank=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_start_layer=cfg.lora_start_layer,
        head_hidden_dim=cfg.head_hidden_dim,
        dropout=cfg.dropout,
        use_grad_checkpoint=cfg.use_grad_checkpoint,
        use_bf16=cfg.use_bf16,
        attach_tokenizer=False,  # windows are already causally pre-tokenized
    )
    p_stats = model.param_summary()

    param_groups = model.lora_and_head_param_groups(lora_lr=cfg.lora_lr, head_lr=cfg.head_lr)
    trainable_params = [p for g in param_groups for p in g["params"]]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = max(1, steps_per_epoch * int(cfg.epochs))
    warmup_steps = max(1, int(round(total_steps * float(cfg.warmup_ratio))))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    # Compute intra-epoch validation evaluation step points
    n_evals = max(1, int(cfg.evals_per_epoch))
    eval_step_points = sorted({max(1, int(round(steps_per_epoch * k / n_evals))) for k in range(1, n_evals + 1)})

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch_frac = 0.0
    best_step = 0
    global_step = 0

    for epoch in range(1, int(cfg.epochs) + 1):
        train_sampler.set_epoch(epoch - 1)
        model.train(True)
        tr_total = 0.0
        tr_forecast = 0.0
        tr_ranking = 0.0
        tr_count = 0
        ep_t0 = time.perf_counter()

        for step_in_ep, (s1, s2, st, yb, fh5, bh5, dids, _) in enumerate(train_loader, start=1):
            s1 = s1.to(dev, non_blocking=True)
            s2 = s2.to(dev, non_blocking=True)
            st = st.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            fh5 = fh5.to(dev, non_blocking=True)
            bh5 = bh5.to(dev, non_blocking=True)
            dids = dids.to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model.forward_tokens(s1, s2, st)
            loss_bd = combined_v3_loss(
                out,
                yb,
                fh5,
                bh5,
                dids,
                target_scale_h5_close=h5_close_scale,
                resid_scale_h5=None,
                use_residual=False,
                use_ranking=cfg.use_ranking,
                ranking_weight=cfg.ranking_weight,
                direction_weight=cfg.direction_weight,
            )
            loss_bd.total.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1

            bsz = int(len(yb))
            tr_total += float(loss_bd.total.detach().item()) * bsz
            tr_forecast += float(loss_bd.forecast.item()) * bsz
            tr_ranking += float(loss_bd.ranking.item()) * bsz
            tr_count += bsz

            if step_in_ep in eval_step_points:
                val_res = _eval_kronos_rank_loader(
                    model,
                    valid_loader,
                    h5_close_scale=h5_close_scale,
                    cfg=cfg,
                    device=dev,
                    amp_enabled=amp_enabled,
                )
                model.train(True)
                ep_frac = float(epoch - 1) + float(step_in_ep) / float(steps_per_epoch)
                entry = {
                    "epoch": int(epoch),
                    "epoch_frac": round(ep_frac, 3),
                    "global_step": int(global_step),
                    "train_loss": float(tr_total / max(1, tr_count)),
                    "train_forecast_loss": float(tr_forecast / max(1, tr_count)),
                    "train_ranking_loss": float(tr_ranking / max(1, tr_count)),
                    **val_res,
                    "elapsed_so_far_s": round(time.perf_counter() - t0, 1),
                }
                history.append(entry)
                print(
                    f"[kronos_rank] {tag} ep={ep_frac:.2f}/{cfg.epochs} step={global_step}/{total_steps} "
                    f"tr_loss={entry['train_loss']:.4f} val_loss={entry['val_loss']:.4f} "
                    f"val_IC={entry['val_h5_rank_ic']} ({time.perf_counter()-ep_t0:.0f}s)",
                    flush=True,
                )
                if math.isfinite(val_res["val_loss"]) and val_res["val_loss"] < best_val_loss:
                    best_val_loss = float(val_res["val_loss"])
                    best_epoch_frac = ep_frac
                    best_step = int(global_step)
                    best_state = model.trainable_state_dict()

    if best_state is None:
        raise RuntimeError(f"{tag} failed to produce a finite validation loss")

    model.load_trainable_state_dict(best_state)
    valid_frame = predict_kronos_rank_to_canonical_frame(
        model,
        panel,
        tok_panel,
        target_scale,
        valid_asof_indices,
        cfg=cfg,
        fold_id=fold_id,
        seed=seed,
        has_minute=has_minute,
        device=dev,
        amp_enabled=amp_enabled,
    )
    test_frame = predict_kronos_rank_to_canonical_frame(
        model,
        panel,
        tok_panel,
        target_scale,
        test_asof_indices,
        cfg=cfg,
        fold_id=fold_id,
        seed=seed,
        has_minute=has_minute,
        device=dev,
        amp_enabled=amp_enabled,
    )

    valid_sha = write_prediction_parquet(valid_frame, valid_pred_path)
    test_sha = write_prediction_parquet(test_frame, test_pred_path)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    staging_ckpt = ckpt_path.with_suffix(".pt.partial")
    torch.save(
        {
            "trainable_state_dict": best_state,
            "target_scale": target_scale.tolist(),
            "cfg": asdict(cfg),
            "param_summary": p_stats,
            "fold_id": fold_id,
            "seed": int(seed),
            "config_hash": config_hash,
            "upstream_sha256": identity["combined_sha256"],
        },
        staging_ckpt,
    )
    staging_ckpt.replace(ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2) if dev.type == "cuda" else 0.0
    elapsed_sec = round(time.perf_counter() - t0, 3)

    del model, optimizer, scheduler
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    meta = {
        "model_name": cfg.model_name,
        "track": cfg.track,
        "fold_id": fold_id,
        "seed": int(seed),
        "config_hash": config_hash,
        "device": str(dev),
        "amp_bf16_used": amp_enabled,
        "param_summary": p_stats,
        "train_rows": int(len(train_indices)),
        "valid_rows": int(len(valid_indices)),
        "valid_asof_rows": int(len(valid_asof_indices)),
        "test_asof_rows": int(len(test_asof_indices)),
        "total_optimizer_steps": int(global_step),
        "best_epoch_frac": float(best_epoch_frac),
        "best_step": int(best_step),
        "best_val_loss": float(best_val_loss),
        "selection_criterion": "min_val_total_loss",
        "elapsed_seconds": float(elapsed_sec),
        "peak_vram_mb": float(peak_vram_mb),
        "upstream_identity": identity,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "valid_prediction_path": str(valid_pred_path),
        "valid_prediction_sha256": valid_sha,
        "test_prediction_path": str(test_pred_path),
        "test_prediction_sha256": test_sha,
        "cfg": asdict(cfg),
        "evaluations": history,
    }
    write_json(meta_path, meta)
    return meta


def train_kronos_rank_multiseed(
    panel: PanelV3,
    tok_panel: KronosTokenizedPanel,
    *,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    valid_asof_indices: np.ndarray,
    test_asof_indices: np.ndarray,
    cfg: KronosRankConfig,
    fold_id: str,
    out_dir: Path,
    has_minute: np.ndarray | bool = False,
    device: torch.device | None = None,
    resume: bool = True,
    data_fingerprint: str = "",
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
) -> dict[str, Any]:
    """Train all seeds in ``cfg.seeds`` for ``kronos_rank_ft`` and emit 3-seed ensemble canonical Parquets."""
    dev = device if device is not None else resolve_device("auto")
    seed_metas: list[dict[str, Any]] = []
    valid_frames: list[pd.DataFrame] = []
    test_frames: list[pd.DataFrame] = []

    for seed in cfg.seeds:
        meta = train_kronos_rank_single_seed(
            panel,
            tok_panel,
            train_indices=train_indices,
            valid_indices=valid_indices,
            valid_asof_indices=valid_asof_indices,
            test_asof_indices=test_asof_indices,
            cfg=cfg,
            fold_id=fold_id,
            seed=int(seed),
            out_dir=out_dir,
            has_minute=has_minute,
            device=dev,
            resume=resume,
            data_fingerprint=data_fingerprint,
        )
        seed_metas.append(meta)
        valid_frames.append(pd.read_parquet(meta["valid_prediction_path"]))
        test_frames.append(pd.read_parquet(meta["test_prediction_path"]))

    ens_valid = ensemble_seed_predictions(
        valid_frames, model_name=cfg.model_name, track=cfg.track, fold_id=fold_id, seed=SEED_ENSEMBLE
    )
    ens_test = ensemble_seed_predictions(
        test_frames, model_name=cfg.model_name, track=cfg.track, fold_id=fold_id, seed=SEED_ENSEMBLE
    )

    ens_valid_path = out_dir / "predictions" / f"{cfg.model_name}__{fold_id}__ensemble_valid.parquet"
    ens_test_path = out_dir / "predictions" / f"{cfg.model_name}__{fold_id}__ensemble_test.parquet"
    ens_valid_sha = write_prediction_parquet(ens_valid, ens_valid_path)
    ens_test_sha = write_prediction_parquet(ens_test, ens_test_path)

    per_seed_test_ic: dict[str, float | None] = {}
    for meta, tf in zip(seed_metas, test_frames):
        ev_s = evaluate_predictions(tf, min_stocks_per_day=min_stocks_per_day)
        per_seed_test_ic[str(meta["seed"])] = ev_s["primary_rank_ic"]["mean_rank_ic"]

    ev_val = evaluate_predictions(ens_valid, min_stocks_per_day=min_stocks_per_day)
    ev_test = evaluate_predictions(ens_test, min_stocks_per_day=min_stocks_per_day)

    return {
        "model_name": cfg.model_name,
        "track": cfg.track,
        "fold_id": fold_id,
        "seeds": [int(s) for s in cfg.seeds],
        "seed_runs": seed_metas,
        "per_seed_test_rank_ic": per_seed_test_ic,
        "ensemble_valid_path": str(ens_valid_path),
        "ensemble_valid_sha256": ens_valid_sha,
        "ensemble_test_path": str(ens_test_path),
        "ensemble_test_sha256": ens_test_sha,
        "ensemble_valid_metrics": strip_private_frames(ev_val),
        "ensemble_test_metrics": strip_private_frames(ev_test),
        "total_optimizer_steps_per_seed": [int(m["total_optimizer_steps"]) for m in seed_metas],
        "total_elapsed_seconds": round(sum(float(m["elapsed_seconds"]) for m in seed_metas), 3),
        "max_peak_vram_mb": round(max(float(m["peak_vram_mb"]) for m in seed_metas), 2),
    }


# ---------------------------------------------------------------------------
# 5. Full V3.2 Kronos-Rank & Full-512 Zero-Shot Runners
# ---------------------------------------------------------------------------
def run_kronos_rank_suite(
    *,
    out_dir: Path = V32_BASELINES_KRONOS_DIR / "kronos_rank_ft",
    universes: Sequence[str] = ("panel_96_v2", "panel_512_fixed"),
    folds_filter: Sequence[str] | None = None,
    seeds: tuple[int, ...] = TRAIN_SEEDS,
    lora_start_layer: int = 8,
    use_grad_checkpoint: bool = False,
    device: str = "auto",
    resume: bool = True,
) -> dict[str, Any]:
    """Run equal-objective ``kronos_rank_ft`` on panel_96_v2 (fold_2026) and FULL panel_512_fixed (3 folds)."""
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)
    token_cache_dir = V32_OUTPUT_DIR / "_kronos_token_cache"

    folds_by_id = {f["fold_id"]: f for f in FROZEN_FOLDS}
    universe_specs: dict[str, dict[str, Any]] = {
        "panel_96_v2": {
            "source_path": MF_PANEL_96_PATH,
            "folds": ["fold_2026"],
            "epochs": 3,
            "evals_per_epoch": 1,
            "batch_size": 256,
        },
        "panel_512_fixed": {
            "source_path": PANEL_512_PATH,
            "folds": ["fold_2024", "fold_2025", "fold_2026"],
            "epochs": 1,  # 100% of training dates (ZERO subsampling), ~1,800-2,250 date-grouped steps/seed (> R1!)
            "evals_per_epoch": 4,  # validate at 25%, 50%, 75%, and 100% of epoch to capture optimal LoRA step
            "batch_size": 512,  # exact 1 full trading date per batch (never splits a trading date)
        },
    }

    summary_path = out_dir / "kronos_rank_ft_summary.json"
    if resume and summary_path.exists():
        try:
            suite_results = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            suite_results = {}
    else:
        suite_results = {}

    suite_results.setdefault("suite", "v32_kronos_rank_ft")
    suite_results["device"] = str(dev)
    suite_results["sealed_holdout_after_date"] = SEALED_HOLDOUT_AFTER_DATE
    suite_results.setdefault("universes", {})

    for uname in universes:
        if uname not in universe_specs:
            raise ValueError(f"Unsupported universe for kronos_rank_ft: {uname!r}")
        spec = universe_specs[uname]
        src_path = Path(spec["source_path"])
        src_sha = sha256_file(src_path)

        panel_cache = (
            WORKTREE_ROOT
            / "tmp"
            / "daily_k_forecast_v3"
            / "_panel_cache"
            / f"panel512_{src_sha[:16]}_20160104_{SEALED_HOLDOUT_AFTER_DATE}.pkl"
        )
        if uname == "panel_512_fixed" and panel_cache.is_file():
            with panel_cache.open("rb") as f:
                panel = pickle.load(f)
            print(f"[kronos_rank] loaded cached panel_512_fixed ({len(panel.rows):,} rows)", flush=True)
        else:
            panel = prepare_panel_v3(src_path, end_date=SEALED_HOLDOUT_AFTER_DATE, horizon=HORIZON)
        assert_holdout_sealed(panel.rows["stock_date_int"].to_numpy(dtype=np.int64))
        tok_panel = pretokenize_panel_for_kronos(
            panel,
            lookback=LOOKBACK_DEFAULT,
            clip=KRONOS_DEFAULT_CLIP,
            device=dev,
            cache_dir=token_cache_dir,
            panel_fingerprint=src_sha,
        )

        u_out = out_dir / uname
        u_entry = suite_results["universes"].setdefault(
            uname,
            {
                "source_path": str(src_path),
                "source_sha256": src_sha,
                "panel_audit": panel.audit,
                "token_cache_path": tok_panel.cache_path,
                "folds": {},
            },
        )
        target_folds = [fid for fid in spec["folds"] if folds_filter is None or fid in folds_filter]
        for fid in target_folds:
            f_spec = folds_by_id[fid]
            splits = split_windows_v3(
                panel,
                lookback=LOOKBACK_DEFAULT,
                train_end=f_spec["train_end"],
                valid_end=f_spec["valid_end"],
                test_end=f_spec["test_end"],
            )
            cfg = KronosRankConfig(
                model_name="kronos_rank_ft",
                lora_start_layer=lora_start_layer,
                batch_size=int(spec["batch_size"]),
                epochs=int(spec["epochs"]),
                evals_per_epoch=int(spec["evals_per_epoch"]),
                use_grad_checkpoint=use_grad_checkpoint,
                seeds=seeds,
            )
            print(
                f"[kronos_rank] {uname} | {fid} | train={len(splits.train_indices):,} "
                f"valid={len(splits.valid_indices):,} test_asof={len(splits.test_asof_indices):,} "
                f"epochs={cfg.epochs} evals/ep={cfg.evals_per_epoch} bs={cfg.batch_size} "
                f"lora_layers={lora_start_layer}..11",
                flush=True,
            )
            res = train_kronos_rank_multiseed(
                panel,
                tok_panel,
                train_indices=splits.train_indices,
                valid_indices=splits.valid_indices,
                valid_asof_indices=splits.valid_asof_indices,
                test_asof_indices=splits.test_asof_indices,
                cfg=cfg,
                fold_id=fid,
                out_dir=u_out / fid,
                device=dev,
                resume=resume,
                data_fingerprint=src_sha,
            )
            test_ic = res["ensemble_test_metrics"]["primary_rank_ic"]["mean_rank_ic"]
            val_ic = res["ensemble_valid_metrics"]["primary_rank_ic"]["mean_rank_ic"]
            print(
                f"  -> DONE {uname}/{fid}/kronos_rank_ft: val_IC={val_ic} test_IC={test_ic} "
                f"per_seed={res['per_seed_test_rank_ic']} elapsed={res['total_elapsed_seconds']}s "
                f"vram={res['max_peak_vram_mb']}MB",
                flush=True,
            )
            u_entry["folds"][fid] = {
                "splits_audit": splits.audit,
                "kronos_pretraining_overlap_flag": f_spec.get("kronos_pretraining_overlap_flag", "UNKNOWN"),
                "result": res,
            }
            write_json(summary_path, suite_results)

    write_json(summary_path, suite_results)
    return suite_results


def run_kronos_zs_full512_fold2026(
    *,
    out_dir: Path = V32_BASELINES_KRONOS_DIR / "kronos_zs_32d_5s_full512",
    batch_size: int = 64,
    chunk_rows: int = 512,
    max_effective_batch: int = 320,
    device: str = "auto",
    resume: bool = True,
) -> dict[str, Any]:
    """Run zero-shot Kronos-base (32d/5s) on ALL 80,602 as-of-t rows of panel_512_fixed / fold_2026."""
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)

    f2026 = [f for f in FROZEN_FOLDS if f["fold_id"] == "fold_2026"][0]
    src_sha = sha256_file(PANEL_512_PATH)
    panel_cache = (
        WORKTREE_ROOT
        / "tmp"
        / "daily_k_forecast_v3"
        / "_panel_cache"
        / f"panel512_{src_sha[:16]}_20160104_{SEALED_HOLDOUT_AFTER_DATE}.pkl"
    )
    if panel_cache.is_file():
        with panel_cache.open("rb") as f:
            panel = pickle.load(f)
        print(f"[kronos_zs_full512] loaded cached panel_512_fixed ({len(panel.rows):,} rows)", flush=True)
    else:
        panel = prepare_panel_v3(PANEL_512_PATH, end_date=SEALED_HOLDOUT_AFTER_DATE, horizon=HORIZON)
    assert_holdout_sealed(panel.rows["stock_date_int"].to_numpy(dtype=np.int64))
    splits = split_windows_v3(
        panel,
        lookback=LOOKBACK_DEFAULT,
        train_end=f2026["train_end"],
        valid_end=f2026["valid_end"],
        test_end=f2026["test_end"],
    )
    test_keys = (
        panel.rows.iloc[splits.test_asof_indices][["stock_code", "stock_date_int"]]
        .rename(columns={"stock_date_int": "stock_date"})
        .sort_values(["stock_date", "stock_code"], kind="mergesort")
        .reset_index(drop=True)
    )
    assert_holdout_sealed(test_keys["stock_date"].to_numpy(dtype=np.int64))

    raw_df, _ = load_raw_daily_frame(PANEL_512_PATH, end_date=SEALED_HOLDOUT_AFTER_DATE)
    raw_index = build_kronos_raw_index(raw_df, horizon=HORIZON, max_date=SEALED_HOLDOUT_AFTER_DATE)

    print(
        f"[kronos_zs_full512] Running zero-shot 32d/5s on ALL {len(test_keys):,} as-of-t rows "
        f"of panel_512_fixed/fold_2026 (ZERO subsampling)...",
        flush=True,
    )
    pred_df, run_meta = run_kronos_inference(
        raw_index,
        test_keys,
        fold_id="fold_2026",
        model_name="kronos_zs_32d_5s_full512",
        out_dir=out_dir,
        lookback=LOOKBACK_DEFAULT,
        sample_count=5,
        horizon=HORIZON,
        temperature=KRONOS_DEFAULT_TEMP,
        top_k=KRONOS_DEFAULT_TOP_K,
        top_p=KRONOS_DEFAULT_TOP_P,
        clip=KRONOS_DEFAULT_CLIP,
        seed=KRONOS_DEFAULT_SEED,
        batch_size=batch_size,
        chunk_rows=chunk_rows,
        max_effective_batch=max_effective_batch,
        use_bf16=True,
        device=str(dev),
        resume=resume,
    )
    ev = evaluate_predictions(pred_df, min_stocks_per_day=MIN_STOCKS_PER_DAY)
    report = {
        "suite": "v32_kronos_zs_32d_5s_full512",
        "universe": "panel_512_fixed",
        "fold_id": "fold_2026",
        "zero_subsampling": True,
        "requested_test_asof_rows": int(len(test_keys)),
        "predicted_rows": int(len(pred_df)),
        "meta": run_meta,
        "test_metrics": strip_private_frames(ev),
    }
    write_json(out_dir / "kronos_zs_32d_5s_full512_summary.json", report)
    print(
        f"  -> DONE kronos_zs_32d_5s_full512: rows={len(pred_df):,} "
        f"test_IC={ev['primary_rank_ic']['mean_rank_ic']} "
        f"elapsed={run_meta['elapsed_seconds']}s vram={run_meta['peak_vram_allocated_mb']}MB",
        flush=True,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run V3.2 Kronos-Rank FT and Full-512 Zero-Shot Kronos.")
    parser.add_argument(
        "--mode",
        choices=("kronos_rank_ft", "kronos_zs_full512", "all"),
        default="all",
    )
    parser.add_argument("--universes", nargs="+", default=["panel_96_v2", "panel_512_fixed"])
    parser.add_argument("--folds", nargs="+", default=None)
    parser.add_argument("--lora-start-layer", type=int, default=8)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    if args.mode in ("kronos_rank_ft", "all"):
        run_kronos_rank_suite(
            universes=args.universes,
            folds_filter=args.folds,
            lora_start_layer=args.lora_start_layer,
            use_grad_checkpoint=args.grad_checkpoint,
            device=args.device,
            resume=not args.no_resume,
        )
    if args.mode in ("kronos_zs_full512", "all"):
        run_kronos_zs_full512_fold2026(
            device=args.device,
            resume=not args.no_resume,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
