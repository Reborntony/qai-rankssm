"""Reproducible CLI entry point for XTAI-FM V3.0 / V3.1 / V3.2 offline research.

Usage:
    python -m daily_k_forecast_v3.cli p0
    python -m daily_k_forecast_v3.cli audit
    python -m daily_k_forecast_v3.cli protocol
    python -m daily_k_forecast_v3.cli protocol-v32
    python -m daily_k_forecast_v3.cli baselines --run-id v3_0_run --universe panel96 --folds fold_2026
    python -m daily_k_forecast_v3.cli train-v30 --run-id v3_0_run --universe panel96
    python -m daily_k_forecast_v3.cli train-v31 --run-id v3_1_run --universe panel512 --folds fold_2024 fold_2025 fold_2026
    python -m daily_k_forecast_v3.cli train-v32 --run-id v3_2_paper_grade --universe panel512 --folds fold_2024 fold_2025 fold_2026
    python -m daily_k_forecast_v3.cli kronos --run-id v3_0_run --universe panel96 --fold fold_2026 --mode val-select
    python -m daily_k_forecast_v3.cli score --run-id v3_0_run ...
    python -m daily_k_forecast_v3.cli report --run-id v3_0_run
    python -m daily_k_forecast_v3.cli report-v32 --run-id v3_2_paper_grade
    python -m daily_k_forecast_v3.cli smoke --run-id v3_smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from .baselines import build_track_a_panel, run_baselines_for_fold
from .config import (
    DAILY_FULL_PATH,
    HORIZON,
    KEY_COLS,
    LOOKBACK_DEFAULT,
    MF_FEATURES_96_PATH,
    MF_PANEL_96_PATH,
    MIN_STOCKS_PER_DAY,
    PANEL_512_PATH,
    TRAIN_SEEDS,
    V3_AUDIT_DIR,
    assert_not_in_main_repo,
    get_run_dir,
    sha256_file,
    write_json,
    write_sha256_manifest,
)
from .data_audit import run_data_audit
from .dataset import (
    INTRADAY_FREQUENCIES,
    load_minute_sidecar_v3,
    prepare_panel_v3,
    split_windows_v3,
)
from .kronos_eval import (
    assess_kronos_finetune_feasibility,
    build_kronos_raw_index,
    finetune_kronos_lora,
    run_kronos_inference,
    run_kronos_validation_selection,
)
from .p0_repro import run_p0_repro
from .protocol import FROZEN_FOLDS, build_and_freeze_protocol
from .report import build_controls_from_raw_panel, generate_final_report, score_prediction_suite
from .train import (
    TrainConfigV3,
    resolve_device,
    run_v30_p1_panel96_suite,
    run_v31_ablation_fold,
    train_multiseed_arm,
)
from .v32_cross_sectional import (
    compute_causal_cross_sectional_context,
    generate_v32_report,
    run_v32_ablation_fold,
)
from .v32_protocol import (
    V32_OUTPUT_DIR,
    V32_RUN_ID,
    build_and_freeze_v32_protocol,
)

FOLD_BY_ID: dict[str, dict[str, Any]] = {f["fold_id"]: f for f in FROZEN_FOLDS}


def _resolve_universe_source(universe: str) -> tuple[Path, Path | None, dict[str, Any]]:
    if universe == "panel96":
        return MF_PANEL_96_PATH, MF_FEATURES_96_PATH, {"start_date": "20230103", "end_date": "20260924"}
    if universe == "panel512":
        return PANEL_512_PATH, None, {"start_date": "20160104", "end_date": "20260924"}
    if universe == "expanded":
        # Strictly causal as-of historical membership (stocks observed on or before 2022-12-30)
        return DAILY_FULL_PATH, None, {
            "start_date": "20190102",
            "end_date": "20260924",
            "universe_as_of": "20221230",
            "a_share_only": True,
        }
    raise ValueError(f"Unknown universe: {universe!r}. Expected panel96, panel512, or expanded.")


def _parse_folds(universe: str, fold_ids: Sequence[str] | None, *, smoke: bool = False) -> list[dict[str, Any]]:
    if fold_ids:
        unknown = [f for f in fold_ids if f not in FOLD_BY_ID]
        if unknown:
            raise ValueError(f"Unknown fold IDs: {unknown}. Valid: {list(FOLD_BY_ID)}")
        return [FOLD_BY_ID[f] for f in fold_ids]
    if universe == "panel96" or smoke:
        return [FOLD_BY_ID["fold_2026"]]
    return list(FROZEN_FOLDS)


def _cmd_p0(args: argparse.Namespace) -> int:
    out_dir = get_run_dir(args.run_id) if args.run_id else V3_AUDIT_DIR
    report = run_p0_repro(out_dir=out_dir)
    passed = bool(report.get("status") == "PASS")
    print(json.dumps({"cmd": "p0", "out_dir": str(out_dir), "status": report.get("status"), "passed": passed}, indent=2))
    return 0 if passed else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    out_dir = get_run_dir(args.run_id) if args.run_id else V3_AUDIT_DIR
    run_data_audit(out_dir=out_dir)
    print(json.dumps({"cmd": "audit", "out_dir": str(out_dir), "status": "ok"}, indent=2))
    return 0


def _cmd_protocol(args: argparse.Namespace) -> int:
    out_dir = get_run_dir(args.run_id) if args.run_id else V3_AUDIT_DIR
    protocol, _ = build_and_freeze_protocol(out_dir=out_dir)
    print(json.dumps({"cmd": "protocol", "out_dir": str(out_dir), "protocol_sha256": protocol.get("protocol_sha256")}, indent=2))
    return 0


def _cmd_baselines(args: argparse.Namespace) -> int:
    out_dir = get_run_dir(args.run_id) / "baselines" / args.universe
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path, side_path, u_kwargs = _resolve_universe_source(args.universe)
    folds = _parse_folds(args.universe, args.folds, smoke=args.smoke)

    # Load raw dataframe consistent with dataset.py causal filtering
    from .dataset import load_raw_daily_frame

    max_stocks = args.max_stocks if args.max_stocks is not None else (40 if args.smoke else None)
    raw_df, load_audit = load_raw_daily_frame(
        src_path,
        start_date=u_kwargs.get("start_date"),
        end_date=u_kwargs.get("end_date"),
        universe_as_of=u_kwargs.get("universe_as_of"),
        max_stocks=max_stocks,
        a_share_only=u_kwargs.get("a_share_only", True),
    )
    has_minute_keys = None
    if side_path is not None and side_path.exists():
        sf = pd.read_parquet(side_path, columns=["stock_code", "stock_date", "mf_15m_01_open"])
        has_minute_keys = sf[sf["mf_15m_01_open"].notna()][["stock_code", "stock_date"]].copy()

    panel = build_track_a_panel(raw_df, has_minute_keys=has_minute_keys)
    seeds = (7,) if args.smoke else tuple(args.seeds)
    n_est = 40 if args.smoke else args.lgbm_estimators
    lgbm_vars = ("lgbm_reg",) if args.smoke else ("lgbm_reg", "lgbm_huber", "lgbm_ranker")
    min_stocks_day = 10 if args.smoke else MIN_STOCKS_PER_DAY

    results: dict[str, Any] = {}
    for fold in folds:
        fid = fold["fold_id"]
        res = run_baselines_for_fold(
            panel,
            fold_id=fid,
            train_end=int(fold["train_end"]),
            valid_end=int(fold["valid_end"]),
            test_end=int(fold["test_end"]),
            out_dir=out_dir,
            lookback=args.lookback,
            min_stocks_per_day=min_stocks_day,
            seeds=seeds,
            lgbm_variants=lgbm_vars,
            lgbm_n_estimators=n_est,
            lgbm_early_stopping=15 if args.smoke else 50,
            multi_horizon=not args.smoke,
            source_meta={"source_path": str(src_path), "load_audit": load_audit},
        )
        results[fid] = res
    write_json(out_dir / "baselines_summary.json", {"universe": args.universe, "folds": list(results.keys())})
    print(json.dumps({"cmd": "baselines", "universe": args.universe, "folds": list(results.keys()), "out_dir": str(out_dir)}, indent=2))
    return 0


def _cmd_train_v30(args: argparse.Namespace) -> int:
    out_dir = get_run_dir(args.run_id) / "v30" / args.universe
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path, side_path, u_kwargs = _resolve_universe_source(args.universe)
    folds = _parse_folds(args.universe, args.folds, smoke=args.smoke)
    device = resolve_device(args.device)
    seeds = (7,) if args.smoke else tuple(args.seeds)
    epochs = 1 if args.smoke else args.epochs
    max_stocks = args.max_stocks if args.max_stocks is not None else (40 if args.smoke else None)
    src_fp = sha256_file(src_path)[:16]

    panel = prepare_panel_v3(
        src_path,
        horizon=HORIZON,
        start_date=u_kwargs.get("start_date"),
        end_date=u_kwargs.get("end_date"),
        universe_as_of=u_kwargs.get("universe_as_of"),
        max_stocks=max_stocks,
        a_share_only=u_kwargs.get("a_share_only", True),
    )

    if args.universe == "panel96":
        side_features, has_minute, side_audit = load_minute_sidecar_v3(
            side_path, panel.rows, frequencies=INTRADAY_FREQUENCIES
        )
        fold = folds[0]
        splits_filtered = split_windows_v3(
            panel,
            lookback=args.lookback,
            train_end=fold["train_end"],
            valid_end=fold["valid_end"],
            test_end=fold["test_end"],
            side_features=side_features,
            min_intraday_days=24,
        )
        splits_full = split_windows_v3(
            panel,
            lookback=args.lookback,
            train_end=fold["train_end"],
            valid_end=fold["valid_end"],
            test_end=fold["test_end"],
            side_features=side_features,
            min_intraday_days=0,
        )
        res = run_v30_p1_panel96_suite(
            panel,
            side_features=side_features,
            has_minute=has_minute,
            splits_filtered=splits_filtered,
            splits_full=splits_full,
            out_dir=out_dir,
            fold_id=fold["fold_id"],
            seeds=seeds,
            epochs=epochs,
            batch_size=args.batch_size,
            lookback=args.lookback,
            d_model=args.width,
            device=device,
            resume=args.resume,
            data_fingerprint=f"{src_fp}_{len(panel.rows)}",
        )
        write_json(out_dir / "sidecar_audit.json", side_audit)
        print(json.dumps({"cmd": "train-v30", "universe": "panel96", "budget": res["budget_reconciliation"]}, indent=2))
        return 0

    # Multi-fold daily expansion (panel512 or expanded)
    fold_results: dict[str, Any] = {}
    for fold in folds:
        fid = fold["fold_id"]
        splits = split_windows_v3(
            panel,
            lookback=args.lookback,
            train_end=fold["train_end"],
            valid_end=fold["valid_end"],
            test_end=fold["test_end"],
            min_intraday_days=0,
        )
        cfg = TrainConfigV3(
            arm_name="b1_daily_full",
            track="A_ohlcva",
            lookback=args.lookback,
            d_model=args.width,
            batch_size=args.batch_size,
            epochs=epochs,
            sampler_type="random",
            seeds=seeds,
        )
        fold_results[fid] = train_multiseed_arm(
            panel,
            train_indices=splits.train_indices,
            valid_indices=splits.valid_indices,
            valid_asof_indices=splits.valid_asof_indices,
            test_asof_indices=splits.test_asof_indices,
            cfg=cfg,
            fold_id=fid,
            out_dir=out_dir,
            has_minute=False,
            device=device,
            resume=args.resume,
            data_fingerprint=f"{src_fp}_{len(panel.rows)}",
        )
    write_json(out_dir / "v30_multifold_summary.json", {"universe": args.universe, "folds": fold_results})
    print(json.dumps({"cmd": "train-v30", "universe": args.universe, "folds": list(fold_results.keys())}, indent=2))
    return 0


def _cmd_train_v31(args: argparse.Namespace) -> int:
    out_dir = get_run_dir(args.run_id) / "v31" / args.universe
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path, side_path, u_kwargs = _resolve_universe_source(args.universe)
    folds = _parse_folds(args.universe, args.folds, smoke=args.smoke)
    device = resolve_device(args.device)
    seeds = (7,) if args.smoke else tuple(args.seeds)
    epochs = 1 if args.smoke else args.epochs
    warmup_days = 40 if args.smoke else args.warmup_days
    max_stocks = args.max_stocks if args.max_stocks is not None else (40 if args.smoke else None)
    src_fp = sha256_file(src_path)[:16]

    panel = prepare_panel_v3(
        src_path,
        horizon=HORIZON,
        start_date=u_kwargs.get("start_date"),
        end_date=u_kwargs.get("end_date"),
        universe_as_of=u_kwargs.get("universe_as_of"),
        max_stocks=max_stocks,
        a_share_only=u_kwargs.get("a_share_only", True),
    )
    has_minute: Any = False
    if args.universe == "panel96" and side_path is not None:
        _, has_minute, _ = load_minute_sidecar_v3(side_path, panel.rows, frequencies=INTRADAY_FREQUENCIES)

    fold_summaries: dict[str, Any] = {}
    for fold in folds:
        fid = fold["fold_id"]
        splits = split_windows_v3(
            panel,
            lookback=args.lookback,
            train_end=fold["train_end"],
            valid_end=fold["valid_end"],
            test_end=fold["test_end"],
            min_intraday_days=0,
        )
        fold_summaries[fid] = run_v31_ablation_fold(
            panel,
            splits=splits,
            fold_id=fid,
            out_dir=out_dir,
            has_minute=has_minute,
            seeds=seeds,
            epochs=epochs,
            batch_size=args.batch_size,
            lookback=args.lookback,
            d_model=args.width,
            ranking_weight=args.ranking_weight,
            warmup_days=warmup_days,
            block_days=args.block_days,
            test_fit_boundary=args.test_fit_boundary,
            include_random_sampler_control=not args.skip_random_control,
            device=device,
            resume=args.resume,
            data_fingerprint=f"{src_fp}_{len(panel.rows)}",
        )
    write_json(out_dir / "v31_multifold_summary.json", {"universe": args.universe, "folds": list(fold_summaries.keys())})
    print(json.dumps({"cmd": "train-v31", "universe": args.universe, "folds": list(fold_summaries.keys())}, indent=2))
    return 0


def _cmd_kronos(args: argparse.Namespace) -> int:
    out_dir = get_run_dir(args.run_id) / "kronos" / args.universe
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path, side_path, u_kwargs = _resolve_universe_source(args.universe)
    fold = FOLD_BY_ID[args.fold]

    if args.mode == "finetune-assess":
        rep = assess_kronos_finetune_feasibility(
            train_windows=args.train_windows,
            valid_windows=args.valid_windows,
            lookback=args.lookback,
            batch_size=args.batch_size,
            epochs=args.epochs,
        )
        write_json(out_dir / "kronos_finetune_feasibility.json", rep)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0

    from .dataset import load_raw_daily_frame

    max_stocks = args.max_stocks if args.max_stocks is not None else (20 if args.smoke else None)
    raw_df, _ = load_raw_daily_frame(
        src_path,
        start_date=u_kwargs.get("start_date"),
        end_date=u_kwargs.get("end_date"),
        universe_as_of=u_kwargs.get("universe_as_of"),
        max_stocks=max_stocks,
        a_share_only=u_kwargs.get("a_share_only", True),
    )
    raw_index = build_kronos_raw_index(raw_df, horizon=HORIZON)
    panel = prepare_panel_v3(raw_df, horizon=HORIZON)
    splits = split_windows_v3(
        panel,
        lookback=args.lookback,
        train_end=fold["train_end"],
        valid_end=fold["valid_end"],
        test_end=fold["test_end"],
    )
    valid_keys = panel.rows.iloc[splits.valid_asof_indices][["stock_code", "stock_date_int"]].rename(
        columns={"stock_date_int": "stock_date"}
    )
    test_keys = panel.rows.iloc[splits.test_asof_indices][["stock_code", "stock_date_int"]].rename(
        columns={"stock_date_int": "stock_date"}
    )
    if args.smoke:
        valid_keys = valid_keys.head(64).reset_index(drop=True)
        test_keys = test_keys.head(64).reset_index(drop=True)

    has_minute_keys = None
    if side_path is not None and side_path.exists():
        sf = pd.read_parquet(side_path, columns=["stock_code", "stock_date", "mf_15m_01_open"])
        has_minute_keys = sf[sf["mf_15m_01_open"].notna()][["stock_code", "stock_date"]].copy()

    if args.mode == "val-select":
        lbs = (32,) if args.smoke else (32, 120)
        samps = (5,) if args.smoke else (5, 30)
        res = run_kronos_validation_selection(
            raw_index,
            valid_keys,
            test_keys,
            fold_id=fold["fold_id"],
            out_dir=out_dir / fold["fold_id"],
            lookbacks=lbs,
            sample_counts=samps,
            batch_size=args.batch_size,
            min_stocks_per_day=5 if args.smoke else MIN_STOCKS_PER_DAY,
            device=None if args.device == "auto" else args.device,
            has_minute_keys=has_minute_keys,
            resume=args.resume,
        )
        write_json(out_dir / f"kronos_val_select__{fold['fold_id']}.json", res)
        print(json.dumps({"cmd": "kronos", "mode": "val-select", "locked_winner": res.get("locked_winner")}, indent=2))
        return 0

    if args.mode == "zeroshot":
        _, meta = run_kronos_inference(
            raw_index,
            test_keys,
            fold_id=fold["fold_id"],
            model_name=f"kronos_base_{args.lookback}d_{args.samples}s",
            out_dir=out_dir / fold["fold_id"] / f"zs_{args.lookback}d_{args.samples}s",
            lookback=args.lookback,
            sample_count=args.samples,
            batch_size=args.batch_size,
            device=None if args.device == "auto" else args.device,
            has_minute_keys=has_minute_keys,
            resume=args.resume,
        )
        print(json.dumps({"cmd": "kronos", "mode": "zeroshot", "meta": meta}, indent=2))
        return 0

    if args.mode == "finetune":
        train_keys = panel.rows.iloc[splits.train_indices][["stock_code", "stock_date_int"]].rename(
            columns={"stock_date_int": "stock_date"}
        )
        if args.smoke:
            train_keys = train_keys.head(128).reset_index(drop=True)
        res = finetune_kronos_lora(
            raw_index,
            train_keys,
            valid_keys,
            fold_id=fold["fold_id"],
            out_dir=out_dir / fold["fold_id"] / "lora_finetune",
            train_end=int(fold["train_end"]),
            valid_end=int(fold["valid_end"]),
            lookback=args.lookback,
            batch_size=args.batch_size,
            epochs=1 if args.smoke else args.epochs,
            device=None if args.device == "auto" else args.device,
        )
        print(json.dumps({"cmd": "kronos", "mode": "finetune", "status": "ok", "out_dir": str(out_dir)}, indent=2))
        return 0

    raise ValueError(f"Unknown kronos mode: {args.mode}")


def _cmd_score(args: argparse.Namespace) -> int:
    run_dir = get_run_dir(args.run_id)
    pred_map = {}
    for item in args.model:
        name, path_str = item.split("=", 1)
        pred_map[name] = Path(path_str)
    contrasts = [tuple(c.split(":", 1)) for c in (args.contrast or [])]
    src_path, _, u_kwargs = _resolve_universe_source(args.universe)
    from .dataset import load_raw_daily_frame

    raw_df, _ = load_raw_daily_frame(
        src_path,
        start_date=u_kwargs.get("start_date"),
        end_date=u_kwargs.get("end_date"),
        universe_as_of=u_kwargs.get("universe_as_of"),
        a_share_only=u_kwargs.get("a_share_only", True),
    )
    res = score_prediction_suite(
        pred_map,
        suite_name=args.suite_name,
        universe=args.universe,
        fold_id=args.fold,
        out_dir=run_dir / "scored",
        raw_panel=raw_df,
        contrasts=contrasts,
        stratify_by_minute=args.stratify_minute,
        min_stocks_per_day=args.min_stocks_per_day,
    )
    print(json.dumps({"cmd": "score", "suite": args.suite_name, "rows": len(res["summary_rows"])}, indent=2))
    return 0


def _cmd_protocol_v32(args: argparse.Namespace) -> int:
    out_dir = get_run_dir(args.run_id) if args.run_id else V32_OUTPUT_DIR
    payload = build_and_freeze_v32_protocol(out_dir=out_dir)
    print(
        json.dumps(
            {
                "cmd": "protocol-v32",
                "out_dir": str(out_dir),
                "v32_protocol_sha256": payload.get("v32_protocol_sha256"),
                "prospective_holdout_sealed": payload.get("prospective_holdout_sealed"),
            },
            indent=2,
        )
    )
    return 0


def _cmd_train_v32(args: argparse.Namespace) -> int:
    run_dir = get_run_dir(args.run_id)
    out_dir = run_dir / "models" / args.universe
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.panel_path is not None:
        src_path = Path(args.panel_path)
        side_path = None
        u_kwargs: dict[str, Any] = {"end_date": "20260924"}
    else:
        src_path, side_path, u_kwargs = _resolve_universe_source(args.universe)
    folds = _parse_folds(args.universe, args.folds, smoke=args.smoke)
    device = resolve_device(args.device)
    seeds = (7,) if args.smoke else tuple(args.seeds)
    epochs = 1 if args.smoke else args.epochs
    max_stocks = args.max_stocks if args.max_stocks is not None else (40 if args.smoke else None)
    src_fp = sha256_file(src_path)[:16]

    panel = prepare_panel_v3(
        src_path,
        horizon=HORIZON,
        start_date=u_kwargs.get("start_date"),
        end_date=u_kwargs.get("end_date"),
        universe_as_of=u_kwargs.get("universe_as_of"),
        max_stocks=max_stocks,
        a_share_only=u_kwargs.get("a_share_only", True),
    )
    has_minute: Any = False
    if args.universe == "panel96" and side_path is not None and side_path.exists():
        _, has_minute, _ = load_minute_sidecar_v3(side_path, panel.rows, frequencies=INTRADAY_FREQUENCIES)

    cs_ctx = compute_causal_cross_sectional_context(panel)
    fold_summaries: dict[str, Any] = {}
    for fold in folds:
        fid = fold["fold_id"]
        splits = split_windows_v3(
            panel,
            lookback=args.lookback,
            train_end=fold["train_end"],
            valid_end=fold["valid_end"],
            test_end=fold["test_end"],
            min_intraday_days=0,
        )
        fold_summaries[fid] = run_v32_ablation_fold(
            panel,
            splits=splits,
            fold_id=fid,
            out_dir=out_dir,
            arms=tuple(args.arms),
            cs_ctx=cs_ctx,
            has_minute=has_minute,
            seeds=seeds,
            epochs=epochs,
            batch_size=args.batch_size,
            lookback=args.lookback,
            d_model=args.width,
            device=device,
            resume=args.resume,
            data_fingerprint=f"{src_fp}_{len(panel.rows)}",
        )
    write_json(
        out_dir / "v32_multifold_summary.json",
        {"universe": args.universe, "arms": list(args.arms), "folds": list(fold_summaries.keys())},
    )
    print(
        json.dumps(
            {"cmd": "train-v32", "universe": args.universe, "arms": list(args.arms), "folds": list(fold_summaries.keys())},
            indent=2,
        )
    )
    return 0


def _cmd_report_v32(args: argparse.Namespace) -> int:
    v32_dir = get_run_dir(args.run_id)
    scored_dir = v32_dir / "scored"
    payloads = []
    if scored_dir.exists():
        for fp in sorted(scored_dir.glob("scored__*.json")):
            payloads.append(json.loads(fp.read_text(encoding="utf-8")))
    fusion_audits = []
    fusion_dir = v32_dir / "fusion_diagnostic"
    if fusion_dir.exists():
        for fp in sorted(fusion_dir.glob("*__audit.json")):
            fusion_audits.append(json.loads(fp.read_text(encoding="utf-8")))
    seed_summary_path = v32_dir / "per_seed_metrics_v3_2.json"
    seed_summary = json.loads(seed_summary_path.read_text(encoding="utf-8")) if seed_summary_path.exists() else None
    audit_dir = Path(args.audit_dir) if args.audit_dir else V3_AUDIT_DIR
    res = generate_v32_report(
        v32_dir,
        scored_payloads=payloads,
        seed_summary=seed_summary,
        fusion_audits=fusion_audits,
        audit_dir=audit_dir,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    run_dir = get_run_dir(args.run_id)
    scored_dir = run_dir / "scored"
    payloads = []
    if scored_dir.exists():
        for fp in sorted(scored_dir.glob("scored__*.json")):
            payloads.append(json.loads(fp.read_text(encoding="utf-8")))
    audit_dir = Path(args.audit_dir) if args.audit_dir else V3_AUDIT_DIR
    res = generate_final_report(run_dir, audit_dir=audit_dir, scored_payloads=payloads)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    """Fast end-to-end real-data smoke test: dataset -> baselines -> train-v30 -> train-v31 -> score -> report."""
    t0 = time.perf_counter()
    run_id = args.run_id or "v3_smoke"
    run_dir = get_run_dir(run_id)
    device = resolve_device(args.device)
    max_stocks = 40

    panel = prepare_panel_v3(
        MF_PANEL_96_PATH,
        horizon=HORIZON,
        start_date="20230103",
        end_date="20260924",
        max_stocks=max_stocks,
        universe_seed=83,
    )
    side_features, has_minute, _ = load_minute_sidecar_v3(
        MF_FEATURES_96_PATH, panel.rows, frequencies=INTRADAY_FREQUENCIES
    )
    fold = FOLD_BY_ID["fold_2026"]
    splits_filtered = split_windows_v3(
        panel, lookback=32, train_end=fold["train_end"], valid_end=fold["valid_end"],
        test_end=fold["test_end"], side_features=side_features, min_intraday_days=24,
    )
    splits_full = split_windows_v3(
        panel, lookback=32, train_end=fold["train_end"], valid_end=fold["valid_end"],
        test_end=fold["test_end"], side_features=side_features, min_intraday_days=0,
    )

    v30_res = run_v30_p1_panel96_suite(
        panel,
        side_features=side_features,
        has_minute=has_minute,
        splits_filtered=splits_filtered,
        splits_full=splits_full,
        out_dir=run_dir / "v30" / "panel96",
        fold_id="fold_2026",
        seeds=(7,),
        epochs=1,
        batch_size=256,
        device=device,
        resume=False,
        data_fingerprint="smoke_p96",
    )
    v31_res = run_v31_ablation_fold(
        panel,
        splits=splits_full,
        fold_id="fold_2026",
        out_dir=run_dir / "v31" / "panel96",
        has_minute=has_minute,
        seeds=(7,),
        epochs=1,
        batch_size=256,
        warmup_days=40,
        block_days=20,
        device=device,
        resume=False,
        data_fingerprint="smoke_p96",
    )

    # Independent rescore using metrics.py
    from .dataset import load_raw_daily_frame

    raw_df, _ = load_raw_daily_frame(
        MF_PANEL_96_PATH, start_date="20230103", end_date="20260924", max_stocks=max_stocks, universe_seed=83
    )
    pred_map = {
        **{k: Path(v["ensemble_test_path"]) for k, v in v30_res["arms"].items()},
        **{k: Path(v["ensemble_test_path"]) for k, v in v31_res["arms"].items()},
        "oof_base_ridge": Path(v31_res["oof_base_ridge"]["test_prediction_path"]),
    }
    scored = score_prediction_suite(
        pred_map,
        suite_name="smoke_panel96",
        universe="panel96_smoke40",
        fold_id="fold_2026",
        out_dir=run_dir / "scored",
        raw_panel=raw_df,
        contrasts=[
            ("b1_daily_full", "b0_daily_filtered"),
            ("b2_multifreq_missing_tolerant", "b1_daily_full"),
            ("b2_multifreq_missing_tolerant", "b3_minute_mask_only"),
            ("r3_date_ranking_residual", "r0_date_supervised"),
            ("r3_date_ranking_residual", "oof_base_ridge"),
        ],
        stratify_by_minute=True,
        min_stocks_per_day=10,
    )
    rep = generate_final_report(
        run_dir,
        scored_payloads=[scored],
        commands_run=[{"cmd": "smoke", "elapsed_seconds": round(time.perf_counter() - t0, 2)}],
    )
    print(json.dumps({"cmd": "smoke", "elapsed_seconds": round(time.perf_counter() - t0, 2), **rep}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m daily_k_forecast_v3.cli", description="XTAI-FM V3.0/V3.1 Research CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_p0 = sub.add_parser("p0", help="Run P0 frozen reproduction anchor verification (<=0.0001)")
    p_p0.add_argument("--run-id", default=None)
    p_p0.set_defaults(func=_cmd_p0)

    p_aud = sub.add_parser("audit", help="Run full data & V3.2 availability audit")
    p_aud.add_argument("--run-id", default=None)
    p_aud.set_defaults(func=_cmd_audit)

    p_pro = sub.add_parser("protocol", help="Freeze protocol.json and split_audit.json")
    p_pro.add_argument("--run-id", default=None)
    p_pro.set_defaults(func=_cmd_protocol)

    p_pro32 = sub.add_parser("protocol-v32", help="Freeze V3.2 paper-grade v3_2_protocol.json")
    p_pro32.add_argument("--run-id", default=V32_RUN_ID)
    p_pro32.set_defaults(func=_cmd_protocol_v32)

    p_base = sub.add_parser("baselines", help="Run Track A simple factors, Ridge, and LightGBM baselines")
    p_base.add_argument("--run-id", required=True)
    p_base.add_argument("--universe", choices=["panel96", "panel512", "expanded"], default="panel96")
    p_base.add_argument("--folds", nargs="*", default=None)
    p_base.add_argument("--lookback", type=int, default=LOOKBACK_DEFAULT)
    p_base.add_argument("--seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    p_base.add_argument("--lgbm-estimators", type=int, default=600)
    p_base.add_argument("--max-stocks", type=int, default=None)
    p_base.add_argument("--smoke", action="store_true")
    p_base.set_defaults(func=_cmd_baselines)

    p_v30 = sub.add_parser("train-v30", help="Run V3.0 P1 experiments (B0-B3 on panel96 or daily expansion)")
    p_v30.add_argument("--run-id", required=True)
    p_v30.add_argument("--universe", choices=["panel96", "panel512", "expanded"], default="panel96")
    p_v30.add_argument("--folds", nargs="*", default=None)
    p_v30.add_argument("--lookback", type=int, default=LOOKBACK_DEFAULT)
    p_v30.add_argument("--width", type=int, default=32)
    p_v30.add_argument("--batch-size", type=int, default=256)
    p_v30.add_argument("--epochs", type=int, default=4)
    p_v30.add_argument("--seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    p_v30.add_argument("--max-stocks", type=int, default=None)
    p_v30.add_argument("--device", default="auto")
    p_v30.add_argument("--resume", action="store_true", default=True)
    p_v30.add_argument("--no-resume", dest="resume", action="store_false")
    p_v30.add_argument("--smoke", action="store_true")
    p_v30.set_defaults(func=_cmd_train_v30)

    p_v31 = sub.add_parser("train-v31", help="Run V3.1 2x2 ablation (R0-R3 + random-sampler control + OOF Ridge)")
    p_v31.add_argument("--run-id", required=True)
    p_v31.add_argument("--universe", choices=["panel96", "panel512", "expanded"], default="panel512")
    p_v31.add_argument("--folds", nargs="*", default=None)
    p_v31.add_argument("--lookback", type=int, default=LOOKBACK_DEFAULT)
    p_v31.add_argument("--width", type=int, default=32)
    p_v31.add_argument("--batch-size", type=int, default=512)
    p_v31.add_argument("--epochs", type=int, default=4)
    p_v31.add_argument("--seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    p_v31.add_argument("--ranking-weight", type=float, default=0.5)
    p_v31.add_argument("--warmup-days", type=int, default=120)
    p_v31.add_argument("--block-days", type=int, default=20)
    p_v31.add_argument("--test-fit-boundary", choices=["train_end", "valid_end"], default="train_end")
    p_v31.add_argument("--skip-random-control", action="store_true")
    p_v31.add_argument("--max-stocks", type=int, default=None)
    p_v31.add_argument("--device", default="auto")
    p_v31.add_argument("--resume", action="store_true", default=True)
    p_v31.add_argument("--no-resume", dest="resume", action="store_false")
    p_v31.add_argument("--smoke", action="store_true")
    p_v31.set_defaults(func=_cmd_train_v31)

    p_v32 = sub.add_parser(
        "train-v32",
        help="Run V3.2 strictly causal cross-sectional & regime-gating ablations (C1/C2/C3)",
    )
    p_v32.add_argument("--run-id", default=V32_RUN_ID)
    p_v32.add_argument("--universe", choices=["panel96", "panel512", "expanded"], default="panel512")
    p_v32.add_argument("--panel-path", default=None, help="Optional public/synthetic Parquet panel path")
    p_v32.add_argument("--folds", nargs="*", default=None)
    p_v32.add_argument(
        "--arms",
        nargs="+",
        default=["v32_cs_context", "v32_cs_attn", "v32_full"],
        choices=["v32_cs_context", "v32_cs_attn", "v32_full", "c1", "c2", "c3"],
    )
    p_v32.add_argument("--lookback", type=int, default=LOOKBACK_DEFAULT)
    p_v32.add_argument("--width", type=int, default=32)
    p_v32.add_argument("--batch-size", type=int, default=2048)
    p_v32.add_argument("--epochs", type=int, default=3)
    p_v32.add_argument("--seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    p_v32.add_argument("--max-stocks", type=int, default=None)
    p_v32.add_argument("--device", default="auto")
    p_v32.add_argument("--resume", action="store_true", default=True)
    p_v32.add_argument("--no-resume", dest="resume", action="store_false")
    p_v32.add_argument("--smoke", action="store_true")
    p_v32.set_defaults(func=_cmd_train_v32)

    p_kr = sub.add_parser("kronos", help="Run offline Kronos-base evaluation, val selection, or finetune assessment")
    p_kr.add_argument("--run-id", required=True)
    p_kr.add_argument("--universe", choices=["panel96", "panel512", "expanded"], default="panel96")
    p_kr.add_argument("--fold", default="fold_2026")
    p_kr.add_argument("--mode", choices=["zeroshot", "val-select", "finetune-assess", "finetune"], default="val-select")
    p_kr.add_argument("--lookback", type=int, default=32)
    p_kr.add_argument("--samples", type=int, default=5)
    p_kr.add_argument("--batch-size", type=int, default=32)
    p_kr.add_argument("--epochs", type=int, default=2)
    p_kr.add_argument("--train-windows", type=int, default=52103)
    p_kr.add_argument("--valid-windows", type=int, default=11000)
    p_kr.add_argument("--max-stocks", type=int, default=None)
    p_kr.add_argument("--device", default="auto")
    p_kr.add_argument("--resume", action="store_true", default=True)
    p_kr.add_argument("--smoke", action="store_true")
    p_kr.set_defaults(func=_cmd_kronos)

    p_sc = sub.add_parser("score", help="Score canonical prediction Parquets with integrity checks & bootstrap")
    p_sc.add_argument("--run-id", required=True)
    p_sc.add_argument("--suite-name", required=True)
    p_sc.add_argument("--universe", choices=["panel96", "panel512", "expanded"], default="panel96")
    p_sc.add_argument("--fold", default="fold_2026")
    p_sc.add_argument("--model", action="append", required=True, help="Format: name=path/to/pred.parquet")
    p_sc.add_argument("--contrast", action="append", default=[], help="Format: model_a:model_b")
    p_sc.add_argument("--stratify-minute", action="store_true")
    p_sc.add_argument("--min-stocks-per-day", type=int, default=MIN_STOCKS_PER_DAY)
    p_sc.set_defaults(func=_cmd_score)

    p_rep = sub.add_parser("report", help="Generate manifest.json, SHA256.txt, ablation tables, and Chinese REPORT.md")
    p_rep.add_argument("--run-id", required=True)
    p_rep.add_argument("--audit-dir", default=None)
    p_rep.set_defaults(func=_cmd_report)

    p_rep32 = sub.add_parser(
        "report-v32",
        help="Generate V3.2 manifest_v3_2.json, SHA256.txt, ablation CSV/JSON, and Chinese REPORT_V3_2.md",
    )
    p_rep32.add_argument("--run-id", default=V32_RUN_ID)
    p_rep32.add_argument("--audit-dir", default=None)
    p_rep32.set_defaults(func=_cmd_report_v32)

    p_smk = sub.add_parser("smoke", help="Fast end-to-end real-data smoke test on panel96 subset")
    p_smk.add_argument("--run-id", default="v3_smoke")
    p_smk.add_argument("--device", default="auto")
    p_smk.set_defaults(func=_cmd_smoke)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
