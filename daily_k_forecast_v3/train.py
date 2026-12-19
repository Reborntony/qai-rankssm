"""Deterministic multi-seed V3.0 (B0-B3 + universe expansion) & V3.1 (R0-R3 2x2 ablation) training engine."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from daily_k_forecast_v2.metrics import ohlc_components

from .config import (
    ACTUAL_COLS,
    CANONICAL_PREDICTION_COLUMNS,
    HORIZON,
    KEY_COLS,
    LOOKBACK_DEFAULT,
    PRED_COLS,
    PRICE_FIELDS,
    SEED_ENSEMBLE,
    TRAIN_SEEDS,
    assert_not_in_main_repo,
    make_canonical_prediction_frame,
    sha256_file,
    sha256_json,
    validate_prediction_schema,
    write_json,
    write_prediction_parquet,
)
from .dataset import (
    BASE_NAMES,
    INTRADAY_FREQUENCIES,
    CandleWindowsV3,
    DateBatchSampler,
    PanelV3,
    RandomWindowSampler,
    SplitBundle,
    StandardizerV3,
    assemble_feature_matrix,
    build_actuals_dict,
    fit_transforms_train_only,
)
from .model import MinuteMode, SpatialSequenceForecasterV3, combined_v3_loss
from .oof_residual import (
    OOFResidualBundle,
    build_chronological_oof_residuals,
    make_base_only_prediction_frame,
    reconstruct_full_quantiles,
)


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_spec: str = "auto") -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


@dataclass(frozen=True)
class TrainConfigV3:
    """Hyperparameter and objective specification for a single V3 model arm."""

    arm_name: str
    track: str = "A_ohlcva"
    lookback: int = LOOKBACK_DEFAULT
    horizon: int = HORIZON
    d_model: int = 32
    backbone: str = "ssm"
    dropout: float = 0.1
    feature_mode: str = "patterns"
    use_tokens: bool = True
    frequencies: tuple[str, ...] = ()
    minute_mode: MinuteMode = "none"
    min_intraday_days: int = 0
    sampler_type: str = "random"  # "random" or "date"
    batch_size: int = 256
    epochs: int = 4
    max_steps: int | None = None
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    direction_weight: float = 0.35
    use_ranking: bool = False
    ranking_weight: float = 0.5
    use_residual: bool = False
    grad_clip: float = 1.0
    seeds: tuple[int, ...] = TRAIN_SEEDS
    num_threads: int = 4


def _quick_daily_spearman(dates: np.ndarray, scores: np.ndarray, targets: np.ndarray) -> float | None:
    """Fast diagnostic daily Spearman RankIC for epoch logging (validation only)."""
    mask = np.isfinite(scores) & np.isfinite(targets)
    if mask.sum() < 4:
        return None
    df = pd.DataFrame({"d": dates[mask], "s": scores[mask], "y": targets[mask]})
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
    return float(np.mean(corrs)) if corrs else None


def _build_scaled_target_tensor(
    panel: PanelV3,
    standardizer: StandardizerV3,
    *,
    use_residual: bool,
    y_resid_h5: np.ndarray | None,
    horizon: int,
) -> torch.Tensor:
    """Create [N, H, 5] scaled target tensor; replaces H5 close channel with scaled residual when enabled."""
    scaled = (panel.target / standardizer.target_scale[None, :, :]).astype(np.float32, copy=True)
    if use_residual:
        if y_resid_h5 is None or standardizer.resid_scale_h5 is None:
            raise ValueError("use_residual=True requires y_resid_h5 and standardizer.resid_scale_h5")
        scaled[:, horizon - 1, 3] = (y_resid_h5 / float(standardizer.resid_scale_h5)).astype(np.float32)
    return torch.from_numpy(scaled)


class _FastWindowLoader:
    """Vectorized window gather yielding bit-identical batches to CandleWindowsV3 + DataLoader without per-item Python overhead."""

    def __init__(
        self,
        dataset: CandleWindowsV3,
        batch_sampler: DateBatchSampler | RandomWindowSampler,
    ) -> None:
        self.dataset = dataset
        self.batch_sampler = batch_sampler
        tdev = dataset.x.device
        self.offsets = torch.arange(-dataset.lookback + 1, 1, dtype=torch.long, device=tdev)
        self.date_ids_tensor = torch.from_numpy(dataset.date_ids).to(tdev)
        self.indices_tensor = torch.from_numpy(dataset.indices).to(tdev)

    def __len__(self) -> int:
        return len(self.batch_sampler)

    def __iter__(self):
        ds = self.dataset
        offsets = self.offsets
        tdev = ds.x.device
        batches = list(self.batch_sampler)
        if not batches:
            return
        sizes = [len(b) for b in batches]
        flat = [item for b in batches for item in b]
        all_pos = torch.tensor(flat, dtype=torch.long, device=tdev)
        cursor = 0
        for blen in sizes:
            pos = all_pos[cursor : cursor + blen]
            cursor += blen
            rows = self.indices_tensor.index_select(0, pos)
            win_idx = rows.unsqueeze(1) + offsets.unsqueeze(0)
            xb = ds.x[win_idx]
            tb = ds.tokens[win_idx]
            yb = ds.target_scaled.index_select(0, rows)
            fh5 = ds.full_close_h5.index_select(0, rows)
            bh5 = ds.base_pred_h5.index_select(0, rows)
            dids = self.date_ids_tensor.index_select(0, rows)
            yield xb, tb, yb, fh5, bh5, dids, rows


def _make_loader(
    dataset: CandleWindowsV3,
    *,
    sampler_type: str,
    batch_size: int,
    shuffle: bool,
    seed: int,
    pin_memory: bool,
) -> tuple[_FastWindowLoader, DateBatchSampler | RandomWindowSampler]:
    del pin_memory
    if sampler_type == "date":
        ds_dates = dataset.date_ids[dataset.indices]
        sampler: DateBatchSampler | RandomWindowSampler = DateBatchSampler(
            ds_dates,
            max_batch_size=batch_size,
            shuffle_dates=shuffle,
            shuffle_within_date=False,
            seed=seed,
        )
    elif sampler_type == "random":
        sampler = RandomWindowSampler(
            len(dataset),
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown sampler_type: {sampler_type!r}")

    loader = _FastWindowLoader(dataset, sampler)
    return loader, sampler


def predict_to_canonical_frame(
    model: SpatialSequenceForecasterV3,
    panel: PanelV3,
    x_tensor: torch.Tensor,
    tokens_tensor: torch.Tensor,
    target_scaled_tensor: torch.Tensor,
    full_close_h5_tensor: torch.Tensor,
    base_pred_h5_tensor: torch.Tensor,
    standardizer: StandardizerV3,
    eval_indices: np.ndarray,
    *,
    cfg: TrainConfigV3,
    fold_id: str,
    seed: int,
    has_minute: np.ndarray | bool,
    device: torch.device,
    eval_batch_size: int = 512,
) -> pd.DataFrame:
    """Run deterministic inference on ``eval_indices`` (as-of eligible) and build canonical prediction DataFrame."""
    idx = np.asarray(eval_indices, dtype=np.int64)
    date_ids = panel.rows["stock_date_int"].to_numpy(dtype=np.int64)
    ds = CandleWindowsV3(
        x_tensor,
        tokens_tensor,
        target_scaled_tensor,
        full_close_h5_tensor,
        base_pred_h5_tensor,
        date_ids,
        idx,
        cfg.lookback,
    )
    eval_sampler = RandomWindowSampler(len(ds), batch_size=eval_batch_size, shuffle=False, seed=seed)
    loader = _FastWindowLoader(ds, eval_sampler)

    model.eval()
    q_parts: list[np.ndarray] = []
    p_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for xb, tb, _, _, _, _, _ in loader:
            out = model(xb.to(device, non_blocking=True), tb.to(device, non_blocking=True) if cfg.use_tokens else None)
            q_parts.append(out.quantiles.float().cpu().numpy())
            p_parts.append(out.direction_logits.float().sigmoid().cpu().numpy())

    q_scaled = np.concatenate(q_parts, axis=0).astype(np.float64)  # [N, H, 5, 3]
    p_up = np.concatenate(p_parts, axis=0).astype(np.float64)  # [N, H]

    # Exact consistent unscaling back to full log-return space
    q_full = q_scaled * standardizer.target_scale.astype(np.float64)[None, :, :, None]
    if cfg.use_residual:
        if standardizer.resid_scale_h5 is None:
            raise ValueError("Missing resid_scale_h5 for residual unscaling")
        base_eval = base_pred_h5_tensor.detach().cpu().numpy()[idx].astype(np.float64)
        q_full[:, cfg.horizon - 1, 3, :] = reconstruct_full_quantiles(
            base_eval,
            q_scaled[:, cfg.horizon - 1, 3, :],
            float(standardizer.resid_scale_h5),
        )

    if not np.isfinite(q_full).all() or not np.isfinite(p_up).all():
        raise RuntimeError(f"Non-finite model predictions emitted for {cfg.arm_name} fold={fold_id} seed={seed}")

    median = q_full[..., 1]  # [N, H, 5]
    preds: dict[str, np.ndarray] = {}
    for step in range(cfg.horizon):
        comps = ohlc_components(median[:, step])
        for j, field_name in enumerate(PRICE_FIELDS):
            preds[f"h{step + 1}_pred_{field_name}_log_relative"] = comps[:, j]
        preds[f"h{step + 1}_p_up"] = p_up[:, step]
        preds[f"h{step + 1}_close_q10_log_relative"] = q_full[:, step, 3, 0]
        preds[f"h{step + 1}_close_q90_log_relative"] = q_full[:, step, 3, 2]

    # Primary score is ALWAYS full deployable T+5 close log-return forecast (never direction head!)
    score_primary = q_full[:, cfg.horizon - 1, 3, 1].astype(np.float64, copy=False)

    keys = panel.rows.iloc[idx][["stock_code", "stock_date_int"]].rename(columns={"stock_date_int": "stock_date"})
    actuals = build_actuals_dict(panel, idx, horizon=cfg.horizon)
    hm = has_minute if isinstance(has_minute, (bool, np.bool_)) else np.asarray(has_minute, dtype=bool)[idx]
    return make_canonical_prediction_frame(
        keys=keys,
        actuals=actuals,
        predictions=preds,
        score_primary=score_primary,
        model_name=cfg.arm_name,
        track=cfg.track,
        fold_id=fold_id,
        seed=int(seed),
        has_minute=hm,
    )


def ensemble_seed_predictions(
    seed_frames: Sequence[pd.DataFrame],
    *,
    model_name: str,
    track: str,
    fold_id: str,
    seed: int = SEED_ENSEMBLE,
) -> pd.DataFrame:
    """Compute equal-weight ensemble across trained seeds on aligned (stock_code, stock_date) keys."""
    if not seed_frames:
        raise ValueError("seed_frames cannot be empty")
    canonical = [
        f.sort_values(["stock_date", "stock_code"], kind="mergesort").reset_index(drop=True)
        for f in seed_frames
    ]
    ref = canonical[0]
    for idx, other in enumerate(canonical[1:], start=1):
        if len(other) != len(ref):
            raise ValueError(f"Seed frame {idx} length {len(other)} != ref length {len(ref)}")
        if not (other["stock_code"].equals(ref["stock_code"]) and other["stock_date"].equals(ref["stock_date"])):
            raise ValueError(f"Seed frame {idx} keys do not match reference keys")
        for col in ACTUAL_COLS:
            a = ref[col].to_numpy(dtype=np.float64)
            b = other[col].to_numpy(dtype=np.float64)
            if not np.array_equal(a, b, equal_nan=True):
                raise ValueError(f"Ground truth mismatch across seeds in column {col}")

    ens_preds: dict[str, np.ndarray] = {}
    for col in PRED_COLS:
        stack = np.stack([f[col].to_numpy(dtype=np.float64) for f in canonical], axis=0)
        if np.isnan(stack).all():
            ens_preds[col] = np.full(len(ref), np.nan, dtype=np.float64)
        else:
            ens_preds[col] = np.mean(stack, axis=0)

    score_stack = np.stack([f["score_primary"].to_numpy(dtype=np.float64) for f in canonical], axis=0)
    score_primary = np.mean(score_stack, axis=0)

    return make_canonical_prediction_frame(
        keys=ref[list(KEY_COLS)],
        actuals=ref[list(ACTUAL_COLS)],
        predictions=ens_preds,
        score_primary=score_primary,
        model_name=model_name,
        track=track,
        fold_id=fold_id,
        seed=int(seed),
        has_minute=ref["has_minute"].to_numpy(dtype=bool),
    )


def _prepare_shared_tensors(
    panel: PanelV3,
    *,
    train_indices: np.ndarray,
    cfg: TrainConfigV3,
    side_features: Mapping[str, np.ndarray] | None,
    oof_bundle: OOFResidualBundle | None,
    device: torch.device,
) -> dict[str, Any]:
    """Build deterministic train-only standardizer & tensors once (reused cleanly across seeds)."""
    values, feat_names, n_cont, n_daily, frequency_sizes = assemble_feature_matrix(
        panel,
        feature_mode=cfg.feature_mode,
        frequencies=cfg.frequencies,
        side_features=side_features,
    )

    if cfg.use_residual:
        if oof_bundle is None:
            raise ValueError("use_residual=True requires oof_bundle")
        y_resid_h5 = oof_bundle.y_resid_h5
        base_pred_h5 = np.where(np.isfinite(oof_bundle.base_pred), oof_bundle.base_pred, 0.0).astype(np.float32)
        train_resid_slice = y_resid_h5[train_indices]
    else:
        y_resid_h5 = None
        base_pred_h5 = np.zeros(len(panel.rows), dtype=np.float32)
        train_resid_slice = None

    standardizer = fit_transforms_train_only(
        panel,
        values,
        feat_names,
        n_cont=n_cont,
        n_daily=n_daily,
        train_indices=train_indices,
        lookback=cfg.lookback,
        use_tokens=cfg.use_tokens,
        train_resid_h5=train_resid_slice,
    )

    x_tensor = torch.from_numpy(standardizer.transform_features(values))
    tokens_tensor = torch.from_numpy(standardizer.transform_tokens(values))
    target_scaled_tensor = _build_scaled_target_tensor(
        panel,
        standardizer,
        use_residual=cfg.use_residual,
        y_resid_h5=y_resid_h5,
        horizon=cfg.horizon,
    )
    full_close_h5_tensor = torch.from_numpy(panel.target[:, cfg.horizon - 1, 3].astype(np.float32, copy=False))
    base_pred_h5_tensor = torch.from_numpy(base_pred_h5)

    # Move tensors onto GPU once when comfortably within free VRAM (eliminates CPU gather + PCIe copies)
    total_bytes = (
        x_tensor.nbytes
        + tokens_tensor.nbytes
        + target_scaled_tensor.nbytes
        + full_close_h5_tensor.nbytes
        + base_pred_h5_tensor.nbytes
    )
    gpu_resident = False
    if device.type == "cuda" and total_bytes <= 2_200_000_000:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes > total_bytes + 1_800_000_000:
            x_tensor = x_tensor.to(device)
            tokens_tensor = tokens_tensor.to(device)
            target_scaled_tensor = target_scaled_tensor.to(device)
            full_close_h5_tensor = full_close_h5_tensor.to(device)
            base_pred_h5_tensor = base_pred_h5_tensor.to(device)
            gpu_resident = True

    return {
        "feat_names": feat_names,
        "n_cont": n_cont,
        "n_daily": n_daily,
        "frequency_sizes": frequency_sizes,
        "standardizer": standardizer,
        "x_tensor": x_tensor,
        "tokens_tensor": tokens_tensor,
        "target_scaled_tensor": target_scaled_tensor,
        "full_close_h5_tensor": full_close_h5_tensor,
        "base_pred_h5_tensor": base_pred_h5_tensor,
        "gpu_resident": gpu_resident,
    }


def train_single_seed(
    panel: PanelV3,
    *,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    valid_asof_indices: np.ndarray,
    test_asof_indices: np.ndarray,
    cfg: TrainConfigV3,
    fold_id: str,
    seed: int,
    out_dir: Path,
    side_features: Mapping[str, np.ndarray] | None = None,
    has_minute: np.ndarray | bool = False,
    oof_bundle: OOFResidualBundle | None = None,
    device: torch.device | None = None,
    resume: bool = True,
    data_fingerprint: str = "",
    precomputed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train one deterministic seed, checkpoint safely, select best validation epoch, and emit Parquets."""
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device if device is not None else resolve_device("auto")
    torch.set_num_threads(cfg.num_threads)
    torch.set_float32_matmul_precision("high")

    tag = f"{cfg.arm_name}__{fold_id}__seed{seed}"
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
        "train_idx_hash": sha256_json([int(train_indices[0]), int(train_indices[-1]), int(len(train_indices)), int(train_indices.sum())]),
        "data_fingerprint": data_fingerprint,
        "oof_alpha": None if oof_bundle is None else float(oof_bundle.selected_alpha),
        "oof_boundary": None if oof_bundle is None else str(oof_bundle.test_fit_boundary),
    }
    config_hash = sha256_json(config_payload)

    # Safe resume: ONLY reuse when config_hash matches AND all artifacts exist and validate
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

    pack = (
        precomputed
        if precomputed is not None
        else _prepare_shared_tensors(
            panel,
            train_indices=train_indices,
            cfg=cfg,
            side_features=side_features,
            oof_bundle=oof_bundle,
            device=dev,
        )
    )
    feat_names = pack["feat_names"]
    n_cont = pack["n_cont"]
    n_daily = pack["n_daily"]
    frequency_sizes = pack["frequency_sizes"]
    standardizer = pack["standardizer"]
    x_tensor = pack["x_tensor"]
    tokens_tensor = pack["tokens_tensor"]
    target_scaled_tensor = pack["target_scaled_tensor"]
    full_close_h5_tensor = pack["full_close_h5_tensor"]
    base_pred_h5_tensor = pack["base_pred_h5_tensor"]
    date_ids_all = panel.rows["stock_date_int"].to_numpy(dtype=np.int64)

    n_base = len(BASE_NAMES)
    model_args: dict[str, Any] = {
        "n_features": len(feat_names),
        "horizon": cfg.horizon,
        "context_indices": list(range(n_base, n_cont)),
        "pattern_indices": list(range(n_cont, n_daily)),
        "token_count": len(standardizer.token_indices),
        "d_model": cfg.d_model,
        "backbone": cfg.backbone,
        "dropout": cfg.dropout,
        "frequency_sizes": frequency_sizes if cfg.minute_mode != "none" else None,
        "minute_mode": cfg.minute_mode,
    }

    set_deterministic_seed(seed)
    model = SpatialSequenceForecasterV3(**model_args).to(dev)
    param_count = int(sum(p.numel() for p in model.parameters()))

    train_ds = CandleWindowsV3(
        x_tensor, tokens_tensor, target_scaled_tensor, full_close_h5_tensor, base_pred_h5_tensor,
        date_ids_all, train_indices, cfg.lookback,
    )
    valid_ds = CandleWindowsV3(
        x_tensor, tokens_tensor, target_scaled_tensor, full_close_h5_tensor, base_pred_h5_tensor,
        date_ids_all, valid_indices, cfg.lookback,
    )

    pin = dev.type == "cuda"
    train_loader, train_sampler = _make_loader(
        train_ds, sampler_type=cfg.sampler_type, batch_size=cfg.batch_size, shuffle=True, seed=seed, pin_memory=pin
    )
    # Use date-grouped validation when ranking loss is enabled so validation ranking loss is exact
    val_sampler_type = "date" if cfg.use_ranking else "random"
    valid_loader, _ = _make_loader(
        valid_ds, sampler_type=val_sampler_type, batch_size=max(cfg.batch_size, 512), shuffle=False, seed=seed, pin_memory=pin
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    h5_close_scale = float(standardizer.target_scale[cfg.horizon - 1, 3])
    resid_scale = standardizer.resid_scale_h5

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_step = 0
    global_step = 0

    max_epochs = cfg.epochs
    if cfg.max_steps is not None:
        steps_per_epoch = max(1, len(train_loader))
        max_epochs = max(cfg.epochs, int(math.ceil(cfg.max_steps / steps_per_epoch)))

    for epoch in range(1, max_epochs + 1):
        train_sampler.set_epoch(epoch - 1)
        model.train(True)
        tr_total_t = torch.zeros((), dtype=torch.float64, device=dev)
        tr_forecast_t = torch.zeros((), dtype=torch.float64, device=dev)
        tr_ranking_t = torch.zeros((), dtype=torch.float64, device=dev)
        tr_count = 0

        for xb, tb, yb, full_h5, base_h5, d_ids, _ in train_loader:
            if cfg.max_steps is not None and global_step >= cfg.max_steps:
                break
            if xb.device != dev:
                xb = xb.to(dev, non_blocking=True)
                tb_dev = tb.to(dev, non_blocking=True) if cfg.use_tokens else None
                yb = yb.to(dev, non_blocking=True)
                full_h5 = full_h5.to(dev, non_blocking=True)
                base_h5 = base_h5.to(dev, non_blocking=True)
                d_ids = d_ids.to(dev, non_blocking=True)
            else:
                tb_dev = tb if cfg.use_tokens else None

            out = model(xb, tb_dev)
            loss_bd = combined_v3_loss(
                out,
                yb,
                full_h5,
                base_h5,
                d_ids,
                target_scale_h5_close=h5_close_scale,
                resid_scale_h5=resid_scale,
                use_residual=cfg.use_residual,
                use_ranking=cfg.use_ranking,
                ranking_weight=cfg.ranking_weight,
                direction_weight=cfg.direction_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss_bd.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            global_step += 1

            bsz = int(len(yb))
            tr_total_t.add_(loss_bd.total.detach().to(torch.float64) * bsz)
            tr_forecast_t.add_(loss_bd.forecast.to(torch.float64) * bsz)
            tr_ranking_t.add_(loss_bd.ranking.to(torch.float64) * bsz)
            tr_count += bsz

        if tr_count == 0:
            break
        tr_total = float(tr_total_t.item())
        tr_forecast = float(tr_forecast_t.item())
        tr_ranking = float(tr_ranking_t.item())

        # Strictly validation-only evaluation
        model.train(False)
        val_total = 0.0
        val_forecast = 0.0
        val_ranking = 0.0
        val_count = 0
        val_scores_list: list[np.ndarray] = []
        val_targets_list: list[np.ndarray] = []
        val_dates_list: list[np.ndarray] = []

        with torch.inference_mode():
            for xb, tb, yb, full_h5, base_h5, d_ids, _ in valid_loader:
                xb = xb.to(dev, non_blocking=True)
                tb_dev = tb.to(dev, non_blocking=True) if cfg.use_tokens else None
                yb = yb.to(dev, non_blocking=True)
                full_h5 = full_h5.to(dev, non_blocking=True)
                base_h5 = base_h5.to(dev, non_blocking=True)
                d_ids = d_ids.to(dev, non_blocking=True)

                out = model(xb, tb_dev)
                loss_bd = combined_v3_loss(
                    out,
                    yb,
                    full_h5,
                    base_h5,
                    d_ids,
                    target_scale_h5_close=h5_close_scale,
                    resid_scale_h5=resid_scale,
                    use_residual=cfg.use_residual,
                    use_ranking=cfg.use_ranking,
                    ranking_weight=cfg.ranking_weight,
                    direction_weight=cfg.direction_weight,
                )
                bsz = int(len(yb))
                val_total += float(loss_bd.total.item()) * bsz
                val_forecast += float(loss_bd.forecast.item()) * bsz
                val_ranking += float(loss_bd.ranking.item()) * bsz
                val_count += bsz

                q50 = out.quantiles[:, -1, 3, 1].float().cpu().numpy()
                if cfg.use_residual:
                    assert resid_scale is not None
                    pred_score = base_h5.float().cpu().numpy() + q50 * float(resid_scale)
                else:
                    pred_score = q50 * h5_close_scale
                val_scores_list.append(pred_score)
                val_targets_list.append(full_h5.float().cpu().numpy())
                val_dates_list.append(d_ids.cpu().numpy())

        ep_tr_loss = tr_total / max(1, tr_count)
        ep_val_loss = val_total / max(1, val_count)
        ep_val_ic = _quick_daily_spearman(
            np.concatenate(val_dates_list),
            np.concatenate(val_scores_list),
            np.concatenate(val_targets_list),
        )
        history.append(
            {
                "epoch": int(epoch),
                "global_step": int(global_step),
                "train_loss": float(ep_tr_loss),
                "train_forecast_loss": float(tr_forecast / max(1, tr_count)),
                "train_ranking_loss": float(tr_ranking / max(1, tr_count)),
                "val_loss": float(ep_val_loss),
                "val_forecast_loss": float(val_forecast / max(1, val_count)),
                "val_ranking_loss": float(val_ranking / max(1, val_count)),
                "val_h5_rank_ic": ep_val_ic,
            }
        )
        if math.isfinite(ep_val_loss) and ep_val_loss < best_val_loss:
            best_val_loss = ep_val_loss
            best_epoch = int(epoch)
            best_step = int(global_step)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if cfg.max_steps is not None and global_step >= cfg.max_steps:
            break

    if best_state is None:
        raise RuntimeError(f"{tag} failed to produce a finite validation loss")

    model.load_state_dict(best_state)

    valid_frame = predict_to_canonical_frame(
        model,
        panel,
        x_tensor,
        tokens_tensor,
        target_scaled_tensor,
        full_close_h5_tensor,
        base_pred_h5_tensor,
        standardizer,
        valid_asof_indices,
        cfg=cfg,
        fold_id=fold_id,
        seed=seed,
        has_minute=has_minute,
        device=dev,
    )
    test_frame = predict_to_canonical_frame(
        model,
        panel,
        x_tensor,
        tokens_tensor,
        target_scaled_tensor,
        full_close_h5_tensor,
        base_pred_h5_tensor,
        standardizer,
        test_asof_indices,
        cfg=cfg,
        fold_id=fold_id,
        seed=seed,
        has_minute=has_minute,
        device=dev,
    )

    valid_sha = write_prediction_parquet(valid_frame, valid_pred_path)
    test_sha = write_prediction_parquet(test_frame, test_pred_path)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    staging_ckpt = ckpt_path.with_suffix(".pt.partial")
    torch.save(
        {
            "state_dict": best_state,
            "model_args": model_args,
            "standardizer": standardizer.to_dict(),
            "cfg": asdict(cfg),
            "fold_id": fold_id,
            "seed": int(seed),
            "config_hash": config_hash,
        },
        staging_ckpt,
    )
    staging_ckpt.replace(ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2) if dev.type == "cuda" else 0.0
    )
    elapsed_sec = round(time.perf_counter() - t0, 3)

    meta = {
        "arm_name": cfg.arm_name,
        "track": cfg.track,
        "fold_id": fold_id,
        "seed": int(seed),
        "config_hash": config_hash,
        "device": str(dev),
        "parameters": param_count,
        "train_rows": int(len(train_indices)),
        "valid_rows": int(len(valid_indices)),
        "valid_asof_rows": int(len(valid_asof_indices)),
        "test_asof_rows": int(len(test_asof_indices)),
        "total_optimizer_steps": int(global_step),
        "best_epoch": int(best_epoch),
        "best_step": int(best_step),
        "best_val_loss": float(best_val_loss),
        "selection_criterion": "min_val_total_loss",
        "elapsed_seconds": float(elapsed_sec),
        "peak_vram_mb": float(peak_vram_mb),
        "standardizer_fit_rows": int(standardizer.fit_row_count),
        "standardizer_fit_max_date": int(standardizer.fit_max_date_int),
        "resid_scale_h5": standardizer.resid_scale_h5,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "valid_prediction_path": str(valid_pred_path),
        "valid_prediction_sha256": valid_sha,
        "test_prediction_path": str(test_pred_path),
        "test_prediction_sha256": test_sha,
        "cfg": asdict(cfg),
        "epochs": history,
    }
    write_json(meta_path, meta)
    return meta


def train_multiseed_arm(
    panel: PanelV3,
    *,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    valid_asof_indices: np.ndarray,
    test_asof_indices: np.ndarray,
    cfg: TrainConfigV3,
    fold_id: str,
    out_dir: Path,
    side_features: Mapping[str, np.ndarray] | None = None,
    has_minute: np.ndarray | bool = False,
    oof_bundle: OOFResidualBundle | None = None,
    device: torch.device | None = None,
    resume: bool = True,
    data_fingerprint: str = "",
) -> dict[str, Any]:
    """Train all seeds in ``cfg.seeds`` and write equal-weight ensemble canonical Parquets."""
    dev = device if device is not None else resolve_device("auto")
    seed_metas: list[dict[str, Any]] = []
    valid_frames: list[pd.DataFrame] = []
    test_frames: list[pd.DataFrame] = []

    # Prepare train-only tensors ONCE across seeds (reused safely, freed in finally)
    shared_pack: dict[str, Any] | None = None
    try:
        for seed in cfg.seeds:
            tag = f"{cfg.arm_name}__{fold_id}__seed{int(seed)}"
            need_compute = not (
                resume
                and (out_dir / "checkpoints" / f"{tag}.pt").exists()
                and (out_dir / "checkpoints" / f"{tag}_meta.json").exists()
                and (out_dir / "predictions" / f"{tag}_valid.parquet").exists()
                and (out_dir / "predictions" / f"{tag}_test.parquet").exists()
            )
            if need_compute and shared_pack is None:
                shared_pack = _prepare_shared_tensors(
                    panel,
                    train_indices=train_indices,
                    cfg=cfg,
                    side_features=side_features,
                    oof_bundle=oof_bundle,
                    device=dev,
                )
            meta = train_single_seed(
                panel,
                train_indices=train_indices,
                valid_indices=valid_indices,
                valid_asof_indices=valid_asof_indices,
                test_asof_indices=test_asof_indices,
                cfg=cfg,
                fold_id=fold_id,
                seed=int(seed),
                out_dir=out_dir,
                side_features=side_features,
                has_minute=has_minute,
                oof_bundle=oof_bundle,
                device=dev,
                resume=resume,
                data_fingerprint=data_fingerprint,
                precomputed=shared_pack,
            )
            seed_metas.append(meta)
            valid_frames.append(pd.read_parquet(meta["valid_prediction_path"]))
            test_frames.append(pd.read_parquet(meta["test_prediction_path"]))
    finally:
        if shared_pack is not None:
            shared_pack.clear()
            del shared_pack
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    ens_valid = ensemble_seed_predictions(
        valid_frames, model_name=cfg.arm_name, track=cfg.track, fold_id=fold_id, seed=SEED_ENSEMBLE
    )
    ens_test = ensemble_seed_predictions(
        test_frames, model_name=cfg.arm_name, track=cfg.track, fold_id=fold_id, seed=SEED_ENSEMBLE
    )

    ens_valid_path = out_dir / "predictions" / f"{cfg.arm_name}__{fold_id}__ensemble_valid.parquet"
    ens_test_path = out_dir / "predictions" / f"{cfg.arm_name}__{fold_id}__ensemble_test.parquet"
    ens_valid_sha = write_prediction_parquet(ens_valid, ens_valid_path)
    ens_test_sha = write_prediction_parquet(ens_test, ens_test_path)

    return {
        "arm_name": cfg.arm_name,
        "track": cfg.track,
        "fold_id": fold_id,
        "seeds": [int(s) for s in cfg.seeds],
        "seed_runs": seed_metas,
        "ensemble_valid_path": str(ens_valid_path),
        "ensemble_valid_sha256": ens_valid_sha,
        "ensemble_test_path": str(ens_test_path),
        "ensemble_test_sha256": ens_test_sha,
        "total_optimizer_steps_per_seed": [int(m["total_optimizer_steps"]) for m in seed_metas],
        "total_elapsed_seconds": round(sum(float(m["elapsed_seconds"]) for m in seed_metas), 3),
    }


def run_v30_p1_panel96_suite(
    panel: PanelV3,
    *,
    side_features: Mapping[str, np.ndarray],
    has_minute: np.ndarray,
    splits_filtered: SplitBundle,
    splits_full: SplitBundle,
    out_dir: Path,
    fold_id: str = "panel96_2026",
    seeds: tuple[int, ...] = TRAIN_SEEDS,
    epochs: int = 4,
    batch_size: int = 256,
    lookback: int = LOOKBACK_DEFAULT,
    d_model: int = 32,
    device: torch.device | None = None,
    resume: bool = True,
    data_fingerprint: str = "",
) -> dict[str, Any]:
    """Run controlled V3.0 P1 experiments B0, B1(eq-steps), B1(eq-epochs), B2, B3 on 96-stock panel."""
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # B0: original minute-filtered daily model (min_intraday_days=24)
    # Note: evaluate B0 on BOTH full test_asof_indices (to report full coverage) AND common 9,784 cohort!
    b0_cfg = TrainConfigV3(
        arm_name="b0_daily_filtered",
        track="A_ohlcva",
        lookback=lookback,
        d_model=d_model,
        batch_size=batch_size,
        epochs=epochs,
        min_intraday_days=24,
        minute_mode="none",
        frequencies=(),
        sampler_type="random",
        seeds=seeds,
    )
    b0_res = train_multiseed_arm(
        panel,
        train_indices=splits_filtered.train_indices,
        valid_indices=splits_filtered.valid_indices,
        valid_asof_indices=splits_full.valid_asof_indices,
        test_asof_indices=splits_full.test_asof_indices,
        cfg=b0_cfg,
        fold_id=fold_id,
        out_dir=out_dir,
        has_minute=has_minute,
        device=device,
        resume=resume,
        data_fingerprint=data_fingerprint,
    )
    b0_steps = int(b0_res["total_optimizer_steps_per_seed"][0])

    # B1 (equal-update-steps vs B0): coverage-restored daily model capped at exact B0 optimizer steps
    b1_eqsteps_cfg = TrainConfigV3(
        arm_name="b1_daily_full_eqsteps",
        track="A_ohlcva",
        lookback=lookback,
        d_model=d_model,
        batch_size=batch_size,
        epochs=epochs,
        max_steps=b0_steps,
        min_intraday_days=0,
        minute_mode="none",
        frequencies=(),
        sampler_type="random",
        seeds=seeds,
    )
    b1_eqsteps_res = train_multiseed_arm(
        panel,
        train_indices=splits_full.train_indices,
        valid_indices=splits_full.valid_indices,
        valid_asof_indices=splits_full.valid_asof_indices,
        test_asof_indices=splits_full.test_asof_indices,
        cfg=b1_eqsteps_cfg,
        fold_id=fold_id,
        out_dir=out_dir,
        has_minute=has_minute,
        device=device,
        resume=resume,
        data_fingerprint=data_fingerprint,
    )

    # B1 (equal-epochs vs B0, equal-budget vs B2/B3): coverage-restored daily model
    b1_cfg = TrainConfigV3(
        arm_name="b1_daily_full",
        track="A_ohlcva",
        lookback=lookback,
        d_model=d_model,
        batch_size=batch_size,
        epochs=epochs,
        min_intraday_days=0,
        minute_mode="none",
        frequencies=(),
        sampler_type="random",
        seeds=seeds,
    )
    b1_res = train_multiseed_arm(
        panel,
        train_indices=splits_full.train_indices,
        valid_indices=splits_full.valid_indices,
        valid_asof_indices=splits_full.valid_asof_indices,
        test_asof_indices=splits_full.test_asof_indices,
        cfg=b1_cfg,
        fold_id=fold_id,
        out_dir=out_dir,
        has_minute=has_minute,
        device=device,
        resume=resume,
        data_fingerprint=data_fingerprint,
    )

    # B2: B1 + missing-tolerant intraday minute branch (Track B)
    b2_cfg = TrainConfigV3(
        arm_name="b2_multifreq_missing_tolerant",
        track="B_extra",
        lookback=lookback,
        d_model=d_model,
        batch_size=batch_size,
        epochs=epochs,
        min_intraday_days=0,
        minute_mode="values",
        frequencies=INTRADAY_FREQUENCIES,
        sampler_type="random",
        seeds=seeds,
    )
    b2_res = train_multiseed_arm(
        panel,
        train_indices=splits_full.train_indices,
        valid_indices=splits_full.valid_indices,
        valid_asof_indices=splits_full.valid_asof_indices,
        test_asof_indices=splits_full.test_asof_indices,
        cfg=b2_cfg,
        fold_id=fold_id,
        out_dir=out_dir,
        side_features=side_features,
        has_minute=has_minute,
        device=device,
        resume=resume,
        data_fingerprint=data_fingerprint,
    )

    # B3: B1 + minute-availability-mask-only branch (reads ZERO minute numerical values; Track B)
    b3_cfg = TrainConfigV3(
        arm_name="b3_minute_mask_only",
        track="B_extra",
        lookback=lookback,
        d_model=d_model,
        batch_size=batch_size,
        epochs=epochs,
        min_intraday_days=0,
        minute_mode="mask_only",
        frequencies=INTRADAY_FREQUENCIES,
        sampler_type="random",
        seeds=seeds,
    )
    b3_res = train_multiseed_arm(
        panel,
        train_indices=splits_full.train_indices,
        valid_indices=splits_full.valid_indices,
        valid_asof_indices=splits_full.valid_asof_indices,
        test_asof_indices=splits_full.test_asof_indices,
        cfg=b3_cfg,
        fold_id=fold_id,
        out_dir=out_dir,
        side_features=side_features,
        has_minute=has_minute,
        device=device,
        resume=resume,
        data_fingerprint=data_fingerprint,
    )

    summary = {
        "suite": "v30_p1_panel96",
        "fold_id": fold_id,
        "splits_filtered_audit": splits_filtered.audit,
        "splits_full_audit": splits_full.audit,
        "budget_reconciliation": {
            "b0_train_rows": int(len(splits_filtered.train_indices)),
            "b1_train_rows": int(len(splits_full.train_indices)),
            "b0_optimizer_steps": b0_steps,
            "b1_eqsteps_optimizer_steps": int(b1_eqsteps_res["total_optimizer_steps_per_seed"][0]),
            "b1_eqepochs_optimizer_steps": int(b1_res["total_optimizer_steps_per_seed"][0]),
            "b2_optimizer_steps": int(b2_res["total_optimizer_steps_per_seed"][0]),
            "b3_optimizer_steps": int(b3_res["total_optimizer_steps_per_seed"][0]),
        },
        "arms": {
            "b0_daily_filtered": b0_res,
            "b1_daily_full_eqsteps": b1_eqsteps_res,
            "b1_daily_full": b1_res,
            "b2_multifreq_missing_tolerant": b2_res,
            "b3_minute_mask_only": b3_res,
        },
    }
    write_json(out_dir / f"v30_p1_summary__{fold_id}.json", summary)
    return summary


def run_v31_ablation_fold(
    panel: PanelV3,
    *,
    splits: SplitBundle,
    fold_id: str,
    out_dir: Path,
    has_minute: np.ndarray | bool = False,
    seeds: tuple[int, ...] = TRAIN_SEEDS,
    epochs: int = 4,
    batch_size: int = 512,
    lookback: int = LOOKBACK_DEFAULT,
    d_model: int = 32,
    ranking_weight: float = 0.5,
    warmup_days: int = 120,
    block_days: int = 20,
    oof_alpha: float | None = None,
    test_fit_boundary: str = "train_end",
    include_random_sampler_control: bool = True,
    device: torch.device | None = None,
    resume: bool = True,
    data_fingerprint: str = "",
) -> dict[str, Any]:
    """Run V3.1 2x2 ablation (R0/R1/R2/R3) + random-sampler control + OOF base Ridge on one fold."""
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    oof_bundle = build_chronological_oof_residuals(
        panel,
        splits,
        horizon=HORIZON,
        warmup_days=warmup_days,
        block_days=block_days,
        alpha=oof_alpha,
        test_fit_boundary=test_fit_boundary,
    )
    write_json(
        out_dir / f"oof_audit__{fold_id}.json",
        {"fold_id": fold_id, "audit": oof_bundle.audit, "blocks": oof_bundle.block_audits},
    )

    # Save standalone OOF base Ridge canonical Parquets (valid + test) for R3 vs base_only contrast
    base_valid_df = make_base_only_prediction_frame(
        panel, oof_bundle, splits.valid_asof_indices, fold_id=fold_id, has_minute=has_minute
    )
    base_test_df = make_base_only_prediction_frame(
        panel, oof_bundle, splits.test_asof_indices, fold_id=fold_id, has_minute=has_minute
    )
    base_valid_path = out_dir / "predictions" / f"oof_base_ridge__{fold_id}__valid.parquet"
    base_test_path = out_dir / "predictions" / f"oof_base_ridge__{fold_id}__test.parquet"
    base_valid_sha = write_prediction_parquet(base_valid_df, base_valid_path)
    base_test_sha = write_prediction_parquet(base_test_df, base_test_path)

    # UNIFORM post-warmup training rows across ALL R0, R1, R2, R3, and R0_random
    shared_train_indices = oof_bundle.post_warmup_train_indices

    arm_specs: list[TrainConfigV3] = [
        TrainConfigV3(
            arm_name="r0_date_supervised",
            track="A_ohlcva",
            lookback=lookback,
            d_model=d_model,
            batch_size=batch_size,
            epochs=epochs,
            sampler_type="date",
            use_ranking=False,
            use_residual=False,
            seeds=seeds,
        ),
        TrainConfigV3(
            arm_name="r1_date_ranking",
            track="A_ohlcva",
            lookback=lookback,
            d_model=d_model,
            batch_size=batch_size,
            epochs=epochs,
            sampler_type="date",
            use_ranking=True,
            ranking_weight=ranking_weight,
            use_residual=False,
            seeds=seeds,
        ),
        TrainConfigV3(
            arm_name="r2_date_residual",
            track="A_ohlcva",
            lookback=lookback,
            d_model=d_model,
            batch_size=batch_size,
            epochs=epochs,
            sampler_type="date",
            use_ranking=False,
            use_residual=True,
            seeds=seeds,
        ),
        TrainConfigV3(
            arm_name="r3_date_ranking_residual",
            track="A_ohlcva",
            lookback=lookback,
            d_model=d_model,
            batch_size=batch_size,
            epochs=epochs,
            sampler_type="date",
            use_ranking=True,
            ranking_weight=ranking_weight,
            use_residual=True,
            seeds=seeds,
        ),
    ]
    if include_random_sampler_control:
        arm_specs.append(
            TrainConfigV3(
                arm_name="r0_random_sampler_control",
                track="A_ohlcva",
                lookback=lookback,
                d_model=d_model,
                batch_size=batch_size,
                epochs=epochs,
                sampler_type="random",
                use_ranking=False,
                use_residual=False,
                seeds=seeds,
            )
        )

    arm_results: dict[str, Any] = {}
    for cfg in arm_specs:
        arm_results[cfg.arm_name] = train_multiseed_arm(
            panel,
            train_indices=shared_train_indices,
            valid_indices=splits.valid_indices,
            valid_asof_indices=splits.valid_asof_indices,
            test_asof_indices=splits.test_asof_indices,
            cfg=cfg,
            fold_id=fold_id,
            out_dir=out_dir,
            has_minute=has_minute,
            oof_bundle=oof_bundle if cfg.use_residual else None,
            device=device,
            resume=resume,
            data_fingerprint=data_fingerprint,
        )

    summary = {
        "suite": "v31_2x2_ablation",
        "fold_id": fold_id,
        "splits_audit": splits.audit,
        "oof_audit": oof_bundle.audit,
        "oof_base_ridge": {
            "valid_prediction_path": str(base_valid_path),
            "valid_prediction_sha256": base_valid_sha,
            "test_prediction_path": str(base_test_path),
            "test_prediction_sha256": base_test_sha,
        },
        "arms": arm_results,
    }
    write_json(out_dir / f"v31_summary__{fold_id}.json", summary)
    return summary
