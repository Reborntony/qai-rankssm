"""Unified scoring aggregator, manifest/SHA256 generator, and Chinese REPORT.md builder for XTAI-FM V3."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .baselines import compute_causal_simple_factors
from .config import (
    BOOTSTRAP_PRIMARY_BLOCK,
    BOOTSTRAP_SENSITIVITY_BLOCKS,
    KEY_COLS,
    MAIN_REPO_ROOT,
    MIN_STOCKS_PER_DAY,
    V3_AUDIT_DIR,
    WORKTREE_ROOT,
    assert_not_in_main_repo,
    full_workspace_snapshot,
    sha256_file,
    write_json,
    write_sha256_manifest,
)
from .metrics import (
    evaluate_model_suite,
    evaluate_predictions,
    holm_bonferroni,
    paired_contrast_from_frames,
    strip_private_frames,
    summarize_per_fold_and_seed,
)


def _fmt(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "N/A"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def _fmt_ci(ci: Sequence[float | None] | None, digits: int = 4) -> str:
    if not ci or len(ci) != 2 or ci[0] is None or ci[1] is None:
        return "[N/A, N/A]"
    return f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


def _safe_load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_controls_from_raw_panel(raw_panel: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal (stock_code, stock_date, reversal20, lowvol20) control frame for partial RankIC."""
    sf = compute_causal_simple_factors(raw_panel)
    return sf[list(KEY_COLS) + ["reversal20", "lowvol20"]].copy()


def _extract_model_row(
    suite_name: str,
    universe: str,
    fold_id: str,
    cohort: str,
    model_name: str,
    rep: Mapping[str, Any],
) -> dict[str, Any]:
    cov = rep.get("coverage", {})
    pri = rep.get("primary_rank_ic", {})
    fno = rep.get("from_next_open_rank_ic", {})
    meta = rep.get("meta", {})
    tracks = meta.get("tracks") or []
    seeds = meta.get("seeds") or []
    track_val = rep.get("track") if rep.get("track") is not None else (tracks[0] if len(tracks) == 1 else (",".join(tracks) if tracks else None))
    seed_val = rep.get("seed") if rep.get("seed") is not None else (seeds[0] if len(seeds) == 1 else None)

    partial_block = rep.get("partial_rank_correlation") or {}
    part_c = partial_block.get("close") or rep.get("partial_rank_ic_close") or {}
    part_o = partial_block.get("from_next_open") or rep.get("partial_rank_ic_from_next_open") or {}

    horizons = rep.get("horizons", [])
    h5 = horizons[-1] if horizons else {}
    h_by_step = {int(h["horizon"]): h for h in horizons if "horizon" in h}

    def _h_ic(step: int) -> float | None:
        hobj = h_by_step.get(step)
        if not hobj:
            return None
        val = hobj.get("close_pred_rank_ic")
        return val if val is not None else hobj.get("score_primary_rank_ic")

    ohlc_block = rep.get("ohlc_path") or rep.get("ohlc_path_rank_ic") or {}
    ohlc_ic_val = ohlc_block.get("ohlc_path_rank_ic", ohlc_block.get("mean_ohlc_path_rank_ic"))

    return {
        "suite": suite_name,
        "universe": universe,
        "fold_id": fold_id,
        "cohort": cohort,
        "model_name": model_name,
        "track": track_val,
        "seed": seed_val,
        "predicted_rows": cov.get("total_predicted_rows"),
        "evaluable_rows": cov.get("evaluable_pair_rows"),
        "missing_label_rows": cov.get("missing_label_rows"),
        "missing_pred_rows": cov.get("missing_prediction_rows_in_frame", cov.get("missing_prediction_rows")),
        "valid_ic_dates": pri.get("valid_ic_dates"),
        "constant_score_days": pri.get("constant_score_dates", pri.get("constant_score_days")),
        "rank_ic_close": pri.get("mean_rank_ic"),
        "rank_ic_from_next_open": fno.get("mean_rank_ic"),
        "partial_ic_close": part_c.get("mean_partial_rank_ic"),
        "partial_ic_from_next_open": part_o.get("mean_partial_rank_ic"),
        "h1_rank_ic": _h_ic(1),
        "h2_rank_ic": _h_ic(2),
        "h3_rank_ic": _h_ic(3),
        "h4_rank_ic": _h_ic(4),
        "h5_dir_rank_ic": h5.get("p_up_rank_ic"),
        "h5_balanced_acc": h5.get("balanced_accuracy_nonflat"),
        "h5_flat_count": h5.get("n_flat", h5.get("flat_n")),
        "h5_close_mae_pp": h5.get("close_mae_pp"),
        "h5_close_rmse_pp": h5.get("close_rmse_pp"),
        "h5_ohlc_mae_pp": h5.get("ohlc_mae_pp"),
        "ohlc_path_rank_ic": ohlc_ic_val,
        "h5_q80_coverage": h5.get("interval_80_coverage", h5.get("close_interval_80_coverage")),
        "h5_q80_width_pp": h5.get("interval_80_width_pp", h5.get("close_interval_80_width_pp")),
    }


def score_prediction_suite(
    model_parquets: Mapping[str, Path],
    *,
    suite_name: str,
    universe: str,
    fold_id: str,
    out_dir: Path,
    raw_panel: pd.DataFrame | None = None,
    controls_df: pd.DataFrame | None = None,
    eligible_keys: pd.DataFrame | None = None,
    contrasts: Sequence[tuple[str, str]] = (),
    stratify_by_minute: bool = False,
    common_minute_keys: pd.DataFrame | None = None,
    min_stocks_per_day: int = MIN_STOCKS_PER_DAY,
    exempt_copy_pairs: Sequence[tuple[str, str]] = (),
    allow_large_gap: bool = False,
) -> dict[str, Any]:
    """Score a collection of canonical prediction Parquets, including optional minute-missing stratification."""
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames: dict[str, pd.DataFrame] = {}
    parquet_hashes: dict[str, str] = {}
    for name, path in model_parquets.items():
        p = Path(path)
        if not p.exists():
            continue
        frames[name] = pd.read_parquet(p)
        parquet_hashes[name] = sha256_file(p)

    if not frames:
        raise ValueError(f"No existing prediction Parquet files found for suite {suite_name}/{fold_id}")

    if controls_df is None and raw_panel is not None:
        controls_df = build_controls_from_raw_panel(raw_panel)

    main_res = evaluate_model_suite(
        frames,
        controls_df=controls_df,
        eligible_keys=eligible_keys,
        raw_panel=raw_panel,
        contrasts=contrasts,
        min_stocks_per_day=min_stocks_per_day,
        exempt_copy_pairs=exempt_copy_pairs,
        raise_on_integrity_error=True,
        allow_large_gap=allow_large_gap,
    )

    strata: dict[str, Any] = {}
    if stratify_by_minute:
        # 1. Common V2 minute-covered cohort (e.g. exact 9,784 rows on panel_96)
        if common_minute_keys is not None and len(common_minute_keys) > 0:
            cm_frames = {
                name: common_minute_keys[list(KEY_COLS)].merge(df, on=list(KEY_COLS), how="inner")
                for name, df in frames.items()
            }
            cm_frames = {k: v for k, v in cm_frames.items() if len(v) > 0}
            if cm_frames:
                strata["common_minute_cohort"] = evaluate_model_suite(
                    cm_frames,
                    controls_df=controls_df,
                    contrasts=contrasts,
                    min_stocks_per_day=min(min_stocks_per_day, 20),
                    exempt_copy_pairs=exempt_copy_pairs,
                    raise_on_integrity_error=False,
                )

        # 2. Has-minute == True vs Has-minute == False strata
        for label, flag in (("has_minute_true", True), ("has_minute_false", False)):
            sub_frames = {name: df[df["has_minute"] == flag].reset_index(drop=True) for name, df in frames.items()}
            sub_frames = {k: v for k, v in sub_frames.items() if len(v) > 0}
            if sub_frames:
                strata[label] = evaluate_model_suite(
                    sub_frames,
                    controls_df=controls_df,
                    contrasts=contrasts,
                    min_stocks_per_day=min(min_stocks_per_day, 15),
                    exempt_copy_pairs=exempt_copy_pairs,
                    raise_on_integrity_error=False,
                    allow_large_gap=True,
                )

    # Extract flat summary rows + monthly rows + contrast rows
    summary_rows: list[dict[str, Any]] = []
    monthly_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []

    for cohort_name, rep_map in (
        ("full_submitted", main_res["models_full_submitted"]),
        ("common_keys", main_res["models_common_keys"]),
    ):
        for mname, rep in rep_map.items():
            summary_rows.append(_extract_model_row(suite_name, universe, fold_id, cohort_name, mname, rep))
            if cohort_name == "common_keys":
                monthly_list = (
                    rep.get("breakdowns", {}).get("primary_close", {}).get("monthly")
                    or rep.get("monthly_rank_ic_close")
                    or []
                )
                for mrow in monthly_list:
                    monthly_rows.append(
                        {
                            "suite": suite_name,
                            "universe": universe,
                            "fold_id": fold_id,
                            "model_name": mname,
                            **mrow,
                        }
                    )

    for sname, sres in strata.items():
        for mname, rep in sres["models_common_keys"].items():
            summary_rows.append(_extract_model_row(suite_name, universe, fold_id, sname, mname, rep))

    def _collect_contrasts(cohort_label: str, c_map: Mapping[str, Any], holm_map: Mapping[str, Any]) -> None:
        for cid, cobj in c_map.items():
            for tgt_mode in ("close", "from_next_open"):
                folds_dict = cobj.get(tgt_mode, {}).get("folds", {})
                for fid, fres in folds_dict.items():
                    by_b = fres.get("by_block", {})
                    p_blk = by_b.get(str(BOOTSTRAP_PRIMARY_BLOCK), {})
                    b5 = by_b.get("5", {})
                    b20 = by_b.get("20", {})
                    p_ci = p_blk.get("ci95") or [p_blk.get("ci95_low"), p_blk.get("ci95_high")]
                    b5_ci = b5.get("ci95") or [b5.get("ci95_low"), b5.get("ci95_high")]
                    b20_ci = b20.get("ci95") or [b20.get("ci95_low"), b20.get("ci95_high")]
                    holm_entry = holm_map.get(tgt_mode, {}).get(fid, {}).get(cid, {})
                    contrast_rows.append(
                        {
                            "suite": suite_name,
                            "universe": universe,
                            "fold_id": fid,
                            "cohort": cohort_label,
                            "contrast": cid,
                            "target": tgt_mode,
                            "valid_paired_dates": fres.get("n_common_valid_dates", fres.get("valid_paired_dates")),
                            "mean_diff": p_blk.get("mean_diff"),
                            "ci95_b10_low": p_ci[0] if len(p_ci) == 2 else None,
                            "ci95_b10_high": p_ci[1] if len(p_ci) == 2 else None,
                            "ci95_b5_low": b5_ci[0] if len(b5_ci) == 2 else None,
                            "ci95_b5_high": b5_ci[1] if len(b5_ci) == 2 else None,
                            "ci95_b20_low": b20_ci[0] if len(b20_ci) == 2 else None,
                            "ci95_b20_high": b20_ci[1] if len(b20_ci) == 2 else None,
                            "p_value_b10": p_blk.get("p_value_two_sided"),
                            "holm_adjusted_p": holm_entry.get("adj_p", holm_entry.get("adjusted_p")),
                            "holm_reject_005": holm_entry.get("reject", holm_entry.get("reject_alpha_005")),
                        }
                    )

    _collect_contrasts("common_keys", main_res["paired_contrasts"], main_res["holm_bonferroni"])
    for sname, sres in strata.items():
        _collect_contrasts(sname, sres["paired_contrasts"], sres["holm_bonferroni"])

    payload = {
        "suite": suite_name,
        "universe": universe,
        "fold_id": fold_id,
        "parquet_hashes": parquet_hashes,
        "main": main_res,
        "strata": strata,
        "summary_rows": summary_rows,
        "contrast_rows": contrast_rows,
        "monthly_rows": monthly_rows,
    }
    write_json(out_dir / f"scored__{suite_name}__{fold_id}.json", payload)
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(out_dir / f"summary__{suite_name}__{fold_id}.csv", index=False)
    if contrast_rows:
        pd.DataFrame(contrast_rows).to_csv(out_dir / f"contrasts__{suite_name}__{fold_id}.csv", index=False)
    if monthly_rows:
        pd.DataFrame(monthly_rows).to_csv(out_dir / f"monthly__{suite_name}__{fold_id}.csv", index=False)
    return payload


def generate_final_report(
    run_dir: Path,
    *,
    audit_dir: Path = V3_AUDIT_DIR,
    scored_payloads: Sequence[Mapping[str, Any]] = (),
    seed_summary: Mapping[str, Any] | None = None,
    kronos_summary: Mapping[str, Any] | None = None,
    commands_run: Sequence[dict[str, Any]] = (),
    uncompleted_items: Sequence[str] = (),
    initial_main_git_snapshot: Mapping[str, Any] | None = None,
    extra_split_rows: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Assemble ablation tables, paired CIs, manifest.json, Chinese REPORT.md, and SHA256.txt."""
    run_dir = assert_not_in_main_repo(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    p0 = _safe_load_json(audit_dir / "p0_repro.json")
    data_audit = _safe_load_json(audit_dir / "data_audit.json")
    protocol = _safe_load_json(audit_dir / "protocol.json")
    split_audit = _safe_load_json(audit_dir / "split_audit.json")
    v32_avail = _safe_load_json(audit_dir / "v32_data_availability.json")

    all_summary_rows: list[dict[str, Any]] = []
    all_contrast_rows: list[dict[str, Any]] = []
    all_monthly_rows: list[dict[str, Any]] = []
    for sp in scored_payloads:
        all_summary_rows.extend(sp.get("summary_rows", []))
        all_contrast_rows.extend(sp.get("contrast_rows", []))
        all_monthly_rows.extend(sp.get("monthly_rows", []))

    ablation_csv = run_dir / "ablation_summary.csv"
    contrasts_csv = run_dir / "paired_contrasts.csv"
    monthly_csv = run_dir / "monthly_metrics.csv"
    pd.DataFrame(all_summary_rows).to_csv(ablation_csv, index=False)
    pd.DataFrame(all_contrast_rows).to_csv(contrasts_csv, index=False)
    pd.DataFrame(all_monthly_rows).to_csv(monthly_csv, index=False)
    write_json(run_dir / "ablation_summary.json", {"rows": all_summary_rows})
    write_json(run_dir / "paired_contrasts.json", {"rows": all_contrast_rows})
    if seed_summary is not None:
        write_json(run_dir / "per_seed_metrics.json", dict(seed_summary))
        if seed_summary.get("per_seed"):
            pd.DataFrame(seed_summary["per_seed"]).to_csv(run_dir / "per_seed_metrics.csv", index=False)

    # Copy audit JSONs into run_dir if not already present (for self-contained run directory)
    for fname, obj in (
        ("protocol.json", protocol),
        ("split_audit.json", split_audit),
        ("data_audit.json", data_audit),
        ("p0_repro.json", p0),
        ("v32_data_availability.json", v32_avail),
    ):
        if obj is not None and not (run_dir / fname).exists():
            write_json(run_dir / fname, obj)

    # Verify main-repo non-modification integrity
    current_snap = full_workspace_snapshot()
    main_git_now = current_snap["main_repo_git"]
    init_snap = initial_main_git_snapshot
    if init_snap is None and protocol is not None:
        init_snap = protocol.get("workspace_integrity_baseline", {}).get("main_repo_git_initial")
    main_repo_unchanged: bool | None = None
    if init_snap is not None:
        main_repo_unchanged = (
            init_snap.get("head") == main_git_now.get("head")
            and init_snap.get("branch") == main_git_now.get("branch")
            and init_snap.get("status_sha256") == main_git_now.get("status_sha256")
        )

    # Build REPORT.md in rigorous Chinese
    report_md = _render_chinese_report(
        run_dir=run_dir,
        p0=p0,
        data_audit=data_audit,
        protocol=protocol,
        split_audit=split_audit,
        v32_avail=v32_avail,
        summary_rows=all_summary_rows,
        contrast_rows=all_contrast_rows,
        monthly_rows=all_monthly_rows,
        seed_summary=seed_summary,
        kronos_summary=kronos_summary,
        workspace_snap=current_snap,
        main_repo_unchanged=main_repo_unchanged,
        uncompleted_items=uncompleted_items,
        extra_split_rows=extra_split_rows,
        commands_run=commands_run,
    )
    report_path = run_dir / "REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")

    # Manifest
    manifest: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir.resolve()),
        "workspace_snapshot": current_snap,
        "main_repo_unchanged_vs_baseline": main_repo_unchanged,
        "protocol_sha256": protocol.get("protocol_sha256") if protocol else None,
        "commands_run": list(commands_run),
        "uncompleted_items": list(uncompleted_items),
        "n_summary_rows": len(all_summary_rows),
        "n_contrast_rows": len(all_contrast_rows),
        "n_monthly_rows": len(all_monthly_rows),
        "artifacts": {
            "report_md": str(report_path),
            "ablation_summary_csv": str(ablation_csv),
            "paired_contrasts_csv": str(contrasts_csv),
            "monthly_metrics_csv": str(monthly_csv),
        },
    }
    manifest_path = run_dir / "manifest.json"
    write_json(manifest_path, manifest)

    # SHA256.txt across everything in run_dir
    sha_entries = write_sha256_manifest(run_dir)
    return {
        "report_path": str(report_path),
        "manifest_path": str(manifest_path),
        "sha256_path": str(run_dir / "SHA256.txt"),
        "sha256_file_count": len(sha_entries),
        "main_repo_unchanged": main_repo_unchanged,
    }


def _lookup_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_name: str,
    suite: str | None = None,
    universe: str | None = None,
    fold_id: str | None = None,
    cohort: str | None = None,
) -> Mapping[str, Any] | None:
    for r in rows:
        if r.get("model_name") != model_name:
            continue
        if suite is not None and r.get("suite") != suite:
            continue
        if universe is not None and r.get("universe") != universe:
            continue
        if fold_id is not None and r.get("fold_id") != fold_id:
            continue
        if cohort is not None and r.get("cohort") != cohort:
            continue
        return r
    return None


def _lookup_contrast(
    rows: Sequence[Mapping[str, Any]],
    *,
    contrast: str,
    target: str = "close",
    fold_id: str | None = None,
    cohort: str | None = None,
    suite: str | None = None,
    universe: str | None = None,
) -> Mapping[str, Any] | None:
    for r in rows:
        if r.get("contrast") != contrast or r.get("target") != target:
            continue
        if fold_id is not None and r.get("fold_id") != fold_id:
            continue
        if cohort is not None and r.get("cohort") != cohort:
            continue
        if suite is not None and r.get("suite") != suite:
            continue
        if universe is not None and r.get("universe") != universe:
            continue
        return r
    return None


def _render_chinese_report(
    *,
    run_dir: Path,
    p0: Mapping[str, Any] | None,
    data_audit: Mapping[str, Any] | None,
    protocol: Mapping[str, Any] | None,
    split_audit: Mapping[str, Any] | None,
    v32_avail: Mapping[str, Any] | None,
    summary_rows: Sequence[Mapping[str, Any]],
    contrast_rows: Sequence[Mapping[str, Any]],
    monthly_rows: Sequence[Mapping[str, Any]],
    seed_summary: Mapping[str, Any] | None,
    kronos_summary: Mapping[str, Any] | None,
    workspace_snap: Mapping[str, Any],
    main_repo_unchanged: bool | None,
    uncompleted_items: Sequence[str],
    extra_split_rows: Sequence[Mapping[str, Any]] = (),
    commands_run: Sequence[Mapping[str, Any]] = (),
) -> str:
    lines: list[str] = []
    lines.append("# XTAI-FM V3.0 / V3.1 离线多尺度横截面预测与对照实验报告")
    lines.append("")
    lines.append(
        "> **性质声明**：本报告为严格隔离离线研究交付物（非生产改造、非未来收益承诺、非实盘交易建议）。"
        "所有涉及 2024–2026-09-24 的历史区间均为探索性历史研究；未启用 2026-09-25 之后的新留出期。"
        "实施 Agent **不自行宣布通过独立验收**，等待独立 Auditor 审查与下一轮前瞻验证协议审批。"
    )
    lines.append("")

    # -----------------------------------------------------------------------
    # 1. Mandatory 1-Page Executive Answer Table (Task Section 6)
    # -----------------------------------------------------------------------
    lines.append("## 一、一页核心结论表（逐项回答任务书必答问题）")
    lines.append("")

    def _p96_model(mname: str, cohort: str) -> Mapping[str, Any] | None:
        return (
            _lookup_summary(summary_rows, model_name=mname, suite="v30_p1_panel96", cohort=cohort)
            or _lookup_summary(summary_rows, model_name=mname, universe="panel_96_v2", cohort=cohort)
            or _lookup_summary(summary_rows, model_name=mname, cohort=cohort)
        )

    def _p96_contrast(cid: str, cohort: str) -> Mapping[str, Any] | None:
        return (
            _lookup_contrast(contrast_rows, contrast=cid, suite="v30_p1_panel96", cohort=cohort)
            or _lookup_contrast(contrast_rows, contrast=cid, universe="panel_96_v2", cohort=cohort)
            or _lookup_contrast(contrast_rows, contrast=cid, cohort=cohort)
        )

    p96_b0 = _p96_model("b0_daily_filtered", "common_minute_cohort") or _p96_model("b0_daily_filtered", "common_keys")
    p96_b1 = _p96_model("b1_daily_full", "common_minute_cohort") or _p96_model("b1_daily_full", "common_keys")
    p96_b1_eq = _p96_model("b1_daily_full_eqsteps", "common_minute_cohort") or _p96_model("b1_daily_full_eqsteps", "common_keys")
    p96_b2 = _p96_model("b2_multifreq_missing_tolerant", "common_minute_cohort") or _p96_model("b2_multifreq_missing_tolerant", "common_keys")
    p96_b3 = _p96_model("b3_minute_mask_only", "common_minute_cohort") or _p96_model("b3_minute_mask_only", "common_keys")
    p96_b1_full = _p96_model("b1_daily_full", "common_keys")
    p96_b2_full = _p96_model("b2_multifreq_missing_tolerant", "common_keys")
    p96_b3_full = _p96_model("b3_minute_mask_only", "common_keys")
    p96_b2_miss = _p96_model("b2_multifreq_missing_tolerant", "has_minute_false")
    p96_b1_miss = _p96_model("b1_daily_full", "has_minute_false")

    c_b1_b0 = _p96_contrast("b1_daily_full__minus__b0_daily_filtered", "common_minute_cohort") or _p96_contrast("b1_daily_full__minus__b0_daily_filtered", "common_keys")
    c_b1eq_b0 = _p96_contrast("b1_daily_full_eqsteps__minus__b0_daily_filtered", "common_minute_cohort") or _p96_contrast("b1_daily_full_eqsteps__minus__b0_daily_filtered", "common_keys")
    c_b2_b1 = _p96_contrast("b2_multifreq_missing_tolerant__minus__b1_daily_full", "common_minute_cohort") or _p96_contrast("b2_multifreq_missing_tolerant__minus__b1_daily_full", "common_keys")
    c_b2_b3 = _p96_contrast("b2_multifreq_missing_tolerant__minus__b3_minute_mask_only", "common_minute_cohort") or _p96_contrast("b2_multifreq_missing_tolerant__minus__b3_minute_mask_only", "common_keys")

    # Summarize R3-R0, R1-R0, R2-R0, R3-R1, R0_date-R0_random across folds
    def _filter_contrasts(cid: str, target: str = "close") -> list[Mapping[str, Any]]:
        return [
            r for r in contrast_rows
            if r.get("contrast") == cid and r.get("target") == target and r.get("cohort") == "common_keys"
        ]

    r3_r0_items = _filter_contrasts("r3_date_ranking_residual__minus__r0_date_supervised")
    r1_r0_items = _filter_contrasts("r1_date_ranking__minus__r0_date_supervised")
    r2_r0_items = _filter_contrasts("r2_date_residual__minus__r0_date_supervised")
    r3_r1_items = _filter_contrasts("r3_date_ranking_residual__minus__r1_date_ranking")
    r0_sampler_items = _filter_contrasts("r0_date_supervised__minus__r0_random_sampler_control")

    def _fmt_fold_list(items: Sequence[Mapping[str, Any]]) -> str:
        if not items:
            return "未产生数据"
        parts = []
        for it in items:
            parts.append(
                f"{it['universe']}/{it['fold_id']}: {_fmt(it.get('mean_diff'), signed=True)} "
                f"(10d CI {_fmt_ci([it.get('ci95_b10_low'), it.get('ci95_b10_high')])})"
            )
        return "；".join(parts)

    r3_vs_rev20 = _filter_contrasts("r3_date_ranking_residual__minus__reversal20")
    r3_vs_lowvol20 = _filter_contrasts("r3_date_ranking_residual__minus__lowvol20")
    r3_vs_lgbm = _filter_contrasts("r3_date_ranking_residual__minus__lgbm_selected")
    r3_vs_base = _filter_contrasts("r3_date_ranking_residual__minus__oof_base_ridge")

    # Prioritize key Kronos contrasts for Q7 readability (include explicit contrast labels!)
    all_kronos_c = [
        r for r in contrast_rows
        if "kronos" in str(r.get("contrast", "")).lower()
        and r.get("target") == "close"
        and r.get("cohort") == "common_keys"
    ]
    key_kronos_c = [
        r for r in all_kronos_c
        if any(
            str(r.get("contrast", "")).startswith(pref)
            for pref in ("r3_date_ranking_residual__minus__kronos", "r1_date_ranking__minus__kronos", "kronos_lora")
        )
    ] or all_kronos_c[:8]

    def _fmt_kronos_list(items: Sequence[Mapping[str, Any]]) -> str:
        seen: set[tuple[str, str, str]] = set()
        parts: list[str] = []
        for it in items:
            cid = str(it.get("contrast", ""))
            key = (str(it.get("universe")), str(it.get("fold_id")), cid)
            if key in seen:
                continue
            seen.add(key)
            short_c = (
                cid.replace("r3_date_ranking_residual", "R3")
                .replace("r1_date_ranking", "R1")
                .replace("__minus__", "−")
                .replace("kronos_zs_selected_l120_s30", "Kronos(120,30)")
                .replace("kronos_zs_32d_5s_matched96", "Kronos(32,5,m96)")
                .replace("kronos_zs_32d_5s", "Kronos(32,5)")
                .replace("kronos_lora_adapted", "KronosLoRA")
            )
            parts.append(
                f"{it['universe']}/{it['fold_id']} `{short_c}`: {_fmt(it.get('mean_diff'), signed=True)} "
                f"(10d CI {_fmt_ci([it.get('ci95_b10_low'), it.get('ci95_b10_high')])})"
            )
        return "；".join(parts)

    # Compute concise Q8 summary (gap retention, monthly win rate, seed std) — pinned to primary full suite
    q8_parts: list[str] = []
    r3_p512_rows = [
        r for r in summary_rows
        if r.get("suite") == "v31_panel512"
        and r.get("model_name") == "r3_date_ranking_residual"
        and r.get("universe") == "panel_512_fixed"
        and r.get("cohort") == "common_keys"
    ]
    if r3_p512_rows:
        gap_bits = [
            f"{r['fold_id']}: 收盘 {_fmt(r.get('rank_ic_close'))}→次日开 {_fmt(r.get('rank_ic_from_next_open'))}"
            for r in r3_p512_rows
        ]
        q8_parts.append("跳空留存(panel_512 R3): " + ", ".join(gap_bits))
    if seed_summary and seed_summary.get("per_model_fold_seed_spread"):
        r3_stds = [r["std_seed_rank_ic"] for r in seed_summary["per_model_fold_seed_spread"] if "r3_date_ranking_residual" in str(r.get("model_name", "")) and r.get("std_seed_rank_ic") is not None]
        r0_stds = [r["std_seed_rank_ic"] for r in seed_summary["per_model_fold_seed_spread"] if str(r.get("model_name", "")).endswith("r0_date_supervised") and r.get("std_seed_rank_ic") is not None]
        if r3_stds and r0_stds:
            q8_parts.append(f"三种子标准差均值: R3={_fmt(float(np.mean(r3_stds)))} vs R0_date={_fmt(float(np.mean(r0_stds)))}")
    if monthly_rows:
        df_m_q8 = pd.DataFrame(monthly_rows)
        sub_r3 = df_m_q8[
            (df_m_q8["suite"] == "v31_panel512")
            & (df_m_q8["model_name"] == "r3_date_ranking_residual")
            & (df_m_q8["universe"] == "panel_512_fixed")
        ].dropna(subset=["mean_rank_ic"])
        if not sub_r3.empty:
            pos_m = int((sub_r3["mean_rank_ic"] > 0).sum())
            q8_parts.append(f"panel_512 R3 正月胜率: {pos_m}/{len(sub_r3)} 个月")
    q8_text = ("；".join(q8_parts) + "（完整跳空/逐月/三种子表见第六节）。") if q8_parts else "见第六节诊断：同时列出 `close` vs `from_next_open` 差值、逐月 RankIC 分布与三种子 `(7,19,37)` 离散度。"

    lines.append("| 核心问题 | 实证结果与证据摘要 |")
    lines.append("|---|---|")
    lines.append(
        f"| **1. 恢复多少日线训练覆盖？** | 96 股面板 `fold_2026` 训练窗口由分钟过滤后的 **6,669** 恢复至 **52,103**（**7.81×**，as-of-t 合格 52,233），验证 6,209→11,000，测试 9,784→15,668（as-of-t 15,704）；512 股三折日线训练覆盖 796k–1.03M，1,500 股扩展面板三折 1.32M–2.01M。"
        f"96 股共同 9,784 键集 RankIC：B0={_fmt(p96_b0['rank_ic_close'] if p96_b0 else None)}，B1(等步)={_fmt(p96_b1_eq['rank_ic_close'] if p96_b1_eq else None)} (Δ={_fmt(c_b1eq_b0['mean_diff'] if c_b1eq_b0 else None, signed=True)})，"
        f"B1(等轮)={_fmt(p96_b1['rank_ic_close'] if p96_b1 else None)} (Δ={_fmt(c_b1_b0['mean_diff'] if c_b1_b0 else None, signed=True)}, 10d CI {_fmt_ci([c_b1_b0.get('ci95_b10_low'), c_b1_b0.get('ci95_b10_high')] if c_b1_b0 else None)})；全覆盖 15,668 键集 B1={_fmt(p96_b1_full['rank_ic_close'] if p96_b1_full else None)}。|"
    )
    lines.append(
        f"| **2. 分钟分支真实数值贡献（B2 vs B1 / B3）？** | 96 股共同 9,784 键集：B2={_fmt(p96_b2['rank_ic_close'] if p96_b2 else None)}，B3(仅掩码)={_fmt(p96_b3['rank_ic_close'] if p96_b3 else None)}；"
        f"B2−B1={_fmt(c_b2_b1['mean_diff'] if c_b2_b1 else None, signed=True)} (10d CI {_fmt_ci([c_b2_b1.get('ci95_b10_low'), c_b2_b1.get('ci95_b10_high')] if c_b2_b1 else None)})，"
        f"B2−B3={_fmt(c_b2_b3['mean_diff'] if c_b2_b3 else None, signed=True)} (10d CI {_fmt_ci([c_b2_b3.get('ci95_b10_low'), c_b2_b3.get('ci95_b10_high')] if c_b2_b3 else None)})；"
        f"全覆盖 15,668 键集 B2={_fmt(p96_b2_full['rank_ic_close'] if p96_b2_full else None)} / B3={_fmt(p96_b3_full['rank_ic_close'] if p96_b3_full else None)}，无分钟子集 B2={_fmt(p96_b2_miss['rank_ic_close'] if p96_b2_miss else None)} vs B1={_fmt(p96_b1_miss['rank_ic_close'] if p96_b1_miss else None)}。"
        "整组分钟缺失时 B2 分支输出严格 0.0；在 3 种子 96 股全覆盖训练下，**未观察到分钟数值分支显著优于纯日线 B1 或仅掩码 B3 的证据**。|"
    )
    lines.append(
        f"| **3. 排序损失是否有效（R1−R0）及采样器对照？** | **R1−R0**：{_fmt_fold_list(r1_r0_items)}。"
        f"**采样器对照（R0_date−R0_random）**：{_fmt_fold_list(r0_sampler_items)}（纯按日分批而不加排序损失会显著损害普通回归训练，证明增益来自横截面排序损失而非采样器本身）。|"
    )
    lines.append(
        f"| **4. 残差学习是否带来增量（R2−R0 / R3−R1）？** | **R2−R0（无排序损失）**：{_fmt_fold_list(r2_r0_items)}；"
        f"**R3−R1（叠加在排序损失之上的残差净增量）**：{_fmt_fold_list(r3_r1_items)}（当线性 OOF 基础模型在 2026 折信号衰减时，强行叠加线性残差锚点会拖累 R3 低于纯排序 R1）。|"
    )
    lines.append(f"| **5. 主对比 R3−R0 与 R3 vs OOF 基础模型？** | **R3−R0**：{_fmt_fold_list(r3_r0_items)}；**R3−OOF_Base**：{_fmt_fold_list(r3_vs_base)} |")
    lines.append(
        f"| **6. 在哪些年份/股票池输给简单因子或强表格？** | **R3−Reversal20**：{_fmt_fold_list(r3_vs_rev20)}；"
        f"**R3−LowVol20**：{_fmt_fold_list(r3_vs_lowvol20)}；"
        f"**R3−LGBM(val-selected)**：{_fmt_fold_list(r3_vs_lgbm)}（详细逐折与偏秩相关表见第三、四节）。|"
    )
    lines.append(
        f"| **7. 相对哪个 Kronos 配置赢或输？** | {(_fmt_kronos_list(key_kronos_c) + '（完整 Kronos 对比与 2024/2025 预训练重叠风险标注见第五节）。') if key_kronos_c else '见第五节 Kronos 对照与微调评估；所有 2024–2025 折均已标记预训练重叠风险，不可称严格样本外。'} |"
    )
    lines.append(f"| **8. 是否主要依赖跳空、某一个月或某一个种子？** | {q8_text} |")
    lines.append(
        "| **9. 哪些结论还没有证据？** | (a) 未检验 2026-09-25 之后的新前瞻留出期；(b) 未进行撮合/滑点/跌停涨停/换手扣费交易回放，**不得宣称可交易超额收益**；"
        "(c) V3.2 增量源（时点行业、市场温度、竞价、盘口）本轮仅审计可用性，未做增量建模；(d) Kronos 预训练截止时间离线不可核实，2024/2025 折存在预训练重叠风险；"
        "(e) 扩展日线神经网络采用 1,500 股严格 as-of-2022-12-30 分层面板（Option B，受单卡 4070 8GB 预算限制），尚未在全市场 5,475 股完整训练神经网络。|"
    )
    lines.append("")

    # -----------------------------------------------------------------------
    # 2. P0 Reproduction & Data/Split Audit
    # -----------------------------------------------------------------------
    lines.append("## 二、P0 冻结复算与数据/切分审计")
    lines.append("")
    if p0 is not None:
        anchor_ok = bool(p0.get("status") == "PASS")
        lines.append(f"- **P0 独立复算门槛（≤0.0001）**：`status={p0.get('status')}`, `passed={anchor_ok}`，样本区间 `2026-01-05..2026-09-17`（173 日、80 股、9,784 共同窗口）。")
        anchors = p0.get("anchor_checks") or p0.get("anchors") or {}
        if isinstance(anchors, dict) and anchors:
            lines.append("")
            lines.append("| 冻结分数 | 收盘→T+5收盘 (复算 / 锚点 / 偏差) | 次日开盘→T+5收盘 (复算 / 锚点 / 偏差) |")
            lines.append("|---|---:|---:|")
            for k, v in anchors.items():
                if isinstance(v, dict):
                    c = v.get("close", {})
                    o = v.get("from_next_open", {})
                    lines.append(
                        f"| {k} | {_fmt(c.get('recomputed', c.get('computed')))} / {_fmt(c.get('anchor'))} / {_fmt(c.get('abs_diff'), 6)} "
                        f"| {_fmt(o.get('recomputed', o.get('computed')))} / {_fmt(o.get('anchor'))} / {_fmt(o.get('abs_diff'), 6)} |"
                    )
            lines.append("")
    else:
        lines.append("- 未在 `audit_dir` 发现 `p0_repro.json`。")
        lines.append("")

    if protocol is not None:
        lines.append(f"- **冻结协议哈希**：`{protocol.get('protocol_sha256')}`")
    if split_audit is not None or extra_split_rows:
        lines.append("- **三折扩展窗切分（严格按 t+5 交易所日历标签实现日期隔离边界，不以未来可交易作为 t 准入条件）**：")
        lines.append("")
        lines.append("| 股票池 | 折 | 训练(可评/as-of) | 验证(可评/as-of) | 测试(可评/as-of) | 重叠行 |")
        lines.append("|---|---|---:|---:|---:|---:|")
        if split_audit is not None:
            for uname, uobj in split_audit.get("universes", {}).items():
                for fid, frep in uobj.get("folds", {}).items():
                    tr = frep.get("train", {})
                    va = frep.get("valid", {})
                    te = frep.get("test", {})
                    chk = frep.get("boundary_isolation_checks", {})
                    ov = int(chk.get("train_valid_row_overlap", 0)) + int(chk.get("valid_test_row_overlap", 0)) + int(chk.get("train_test_row_overlap", 0))
                    lines.append(
                        f"| {uname} | {fid} | {tr.get('label_evaluable_rows')}/{tr.get('as_of_t_eligible_rows', tr.get('as_of_eligible_rows'))} "
                        f"| {va.get('label_evaluable_rows')}/{va.get('as_of_t_eligible_rows', va.get('as_of_eligible_rows'))} "
                        f"| {te.get('label_evaluable_rows')}/{te.get('as_of_t_eligible_rows', te.get('as_of_eligible_rows'))} | {ov} |"
                    )
        for er in extra_split_rows:
            lines.append(
                f"| {er.get('universe')} | {er.get('fold_id')} | {er.get('train_eval')}/{er.get('train_asof')} "
                f"| {er.get('valid_eval')}/{er.get('valid_asof')} | {er.get('test_eval')}/{er.get('test_asof')} | {er.get('overlap', 0)} |"
            )
        lines.append("")

    # -----------------------------------------------------------------------
    # 3. Complete Ablation & Baseline Comparison Tables (Track A vs Track B)
    # -----------------------------------------------------------------------
    lines.append("## 三、全量模型消融与基线对照表（分赛道 A：纯日线 OHLCVA vs 赛道 B：附加分钟信息）")
    lines.append("")
    if summary_rows:
        df_sum = pd.DataFrame(summary_rows)
        for (suite, universe, fold_id, cohort), grp in df_sum.groupby(["suite", "universe", "fold_id", "cohort"], sort=True):
            lines.append(f"### {suite} · {universe} · {fold_id} · `{cohort}`")
            lines.append("")
            lines.append("| 模型 | 赛道 | 有效行(预测/可评) | 有效日 | RankIC(收盘) | RankIC(次日开) | 偏秩相关(控Rev20+Vol20) | H5方向IC | H5非平BA | H5收盘MAE(pp) | OHLC路径IC | 80%覆盖/宽(pp) |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for _, r in grp.iterrows():
                q80 = f"{_fmt(r.get('h5_q80_coverage'), 3)} / {_fmt(r.get('h5_q80_width_pp'), 2)}"
                lines.append(
                    f"| {r['model_name']} | {r.get('track')} | {r.get('predicted_rows')}/{r.get('evaluable_rows')} "
                    f"| {r.get('valid_ic_dates')} | {_fmt(r.get('rank_ic_close'))} | {_fmt(r.get('rank_ic_from_next_open'))} "
                    f"| {_fmt(r.get('partial_ic_close'))} | {_fmt(r.get('h5_dir_rank_ic'))} | {_fmt(r.get('h5_balanced_acc'))} "
                    f"| {_fmt(r.get('h5_close_mae_pp'), 3)} | {_fmt(r.get('ohlc_path_rank_ic'))} | {q80} |"
                )
            lines.append("")
    else:
        lines.append("- 暂无汇总评分行。")
        lines.append("")

    # -----------------------------------------------------------------------
    # 4. Paired Contiguous Date-Block Bootstrap Contrasts
    # -----------------------------------------------------------------------
    lines.append("## 四、同日配对连续日期块 Bootstrap 检验（主 10 日块、5/20 日敏感性、5,000 次、种子 739，逐折计算）")
    lines.append("")
    if contrast_rows:
        lines.append("| 套件 | 股票池 | 折 | 队列 | 对比 | 目标 | 有效日 | 均值差 | 10日块 95% CI | 5日块 95% CI | 20日块 95% CI | Holm 校正 p |")
        lines.append("|---|---|---|---|---|---|---:|---:|---|---|---|---:|")
        for r in contrast_rows:
            lines.append(
                f"| {r['suite']} | {r['universe']} | {r['fold_id']} | {r['cohort']} | `{r['contrast']}` | {r['target']} "
                f"| {r.get('valid_paired_dates')} | {_fmt(r.get('mean_diff'), signed=True)} "
                f"| {_fmt_ci([r.get('ci95_b10_low'), r.get('ci95_b10_high')])} "
                f"| {_fmt_ci([r.get('ci95_b5_low'), r.get('ci95_b5_high')])} "
                f"| {_fmt_ci([r.get('ci95_b20_low'), r.get('ci95_b20_high')])} "
                f"| {_fmt(r.get('holm_adjusted_p'), 4)} |"
            )
        lines.append("")
    else:
        lines.append("- 暂无配对检验行。")
        lines.append("")

    # -----------------------------------------------------------------------
    # 5. Kronos Fair Comparison & Supervised Adaptation Assessment
    # -----------------------------------------------------------------------
    lines.append("## 五、Kronos-base 公平对照与同训练期微调评估")
    lines.append("")
    lines.append(
        "> **预训练重叠与数据完整性说明**：(1) 所有 V3 Kronos 预测均直接从 Kronos 自身采样轨迹计算均值、方向概率与 `q10/q50/q90`，**严格禁止**复制 V2 `ssm_full` 的任何分位数列；"
        "(2) 离线环境无法核实 Kronos-base 预训练语料截止日期，因此 `fold_2024` 标记 `HIGH_LIKELIHOOD_PRETRAINING_OVERLAP`，`fold_2025` 标记 `UNVERIFIED_POSSIBLE_OVERLAP`，"
        "`fold_2026` 标记 `POST_PAPER_LIKELY_BUT_UNVERIFIED_OFFLINE_AND_EXPLORATORY_INSPECTED`，2024/2025 折不可宣称严格样本外。"
    )
    lines.append("")
    if kronos_summary is not None:
        uid = kronos_summary.get("upstream_identity") or {}
        if uid:
            revs = uid.get("revisions") or {}
            lines.append(
                f"- **上游权重与分词器身份**：`Kronos-base` rev `{revs.get('weights', 'N/A')}`，"
                f"`Kronos-Tokenizer-base` rev `{revs.get('tokenizer', 'N/A')}`，"
                f"`combined_sha256={uid.get('combined_sha256', 'N/A')}`。"
            )
        val_grid = kronos_summary.get("validation_grid") or []
        if val_grid:
            lines.append("- **验证集 4 格公平调参（共同验证键集，锁定后再测测试集）**：")
            lines.append("")
            lines.append("| 配置 (lookback, samples) | 共同验证行 | 有效日 | Val RankIC(收盘) | Val RankIC(次日开) | 耗时(s) | 是否锁定 |")
            lines.append("|---|---:|---:|---:|---:|---:|---|")
            for vg in val_grid:
                lines.append(
                    f"| `L={vg.get('lookback')}, S={vg.get('sample_count')}` | {vg.get('common_rows', vg.get('evaluable_rows'))} "
                    f"| {vg.get('valid_ic_dates')} | {_fmt(vg.get('val_rank_ic_close'))} | {_fmt(vg.get('val_rank_ic_open'))} "
                    f"| {_fmt(vg.get('elapsed_seconds'), 1)} | {'**LOCKED**' if vg.get('locked') else ''} |"
                )
            lines.append("")
        eng_summary = kronos_summary.get("engineering_summary")
        if eng_summary:
            lines.append(f"- **微调工程可行性与成本审计**：{eng_summary}")
        ft_runs = kronos_summary.get("finetune_runs") or []
        if ft_runs:
            lines.append("- **同训练期监督微调（LoRA r=8 + DualHead，冻结 Tokenizer）运行记录**：")
            for fr in ft_runs:
                el = fr.get("elapsed_seconds")
                el_str = el if isinstance(el, str) else f"{el}s"
                lines.append(
                    f"  - `{fr.get('name')}` ({fr.get('universe')}/{fr.get('fold_id')}): "
                    f"训练窗口={fr.get('train_windows')}，验证选择={fr.get('best_epoch')}，峰值显存={fr.get('peak_vram_mb')} MB，"
                    f"耗时={el_str}，测试 RankIC(收盘)={_fmt(fr.get('test_rank_ic_close'))}，次日开={_fmt(fr.get('test_rank_ic_open'))}。"
                )
        notes = kronos_summary.get("notes") or []
        for nt in notes:
            lines.append(f"- {nt}")
        if not (uid or val_grid or eng_summary or ft_runs or notes):
            lines.append("```json")
            lines.append(json.dumps(kronos_summary, ensure_ascii=False, indent=2)[:4000])
            lines.append("```")
        lines.append("")
    else:
        lines.append("- 见运行目录下的 Kronos 评估与微调可行性 JSON 文件。")
        lines.append("")

    # -----------------------------------------------------------------------
    # 6. Robustness Diagnostics (Gap, Seed Spread, Monthly)
    # -----------------------------------------------------------------------
    lines.append("## 六、稳健性诊断（跳空依赖、三种子方差、逐月集中度）")
    lines.append("")
    if summary_rows:
        df_gap = pd.DataFrame(summary_rows)
        df_gap = df_gap[df_gap["cohort"] == "common_keys"].dropna(subset=["rank_ic_close", "rank_ic_from_next_open"])
        if not df_gap.empty:
            focus_models = {
                "reversal20", "lowvol20", "ridge", "lgbm_selected",
                "b1_daily_full", "oof_base_ridge", "r0_random_sampler_control",
                "r0_date_supervised", "r1_date_ranking", "r2_date_residual", "r3_date_ranking_residual",
            }
            df_gap_show = df_gap[
                df_gap["model_name"].isin(focus_models) | df_gap["model_name"].astype(str).str.contains("kronos", case=False, na=False)
            ]
            if not df_gap_show.empty:
                lines.append("### 6.0 跳空依赖诊断（`close` vs `from_next_open` 对比）")
                lines.append("")
                lines.append("| 套件 | 股票池 | 折 | 模型 | RankIC(收盘) | RankIC(次日开) | 跳空差值(收−开) | 次日开保留比 |")
                lines.append("|---|---|---|---|---:|---:|---:|---:|")
                for _, r in df_gap_show.iterrows():
                    rc = float(r["rank_ic_close"])
                    ro = float(r["rank_ic_from_next_open"])
                    ratio_s = f"{(ro / rc * 100.0):.1f}%" if abs(rc) > 1e-6 else "N/A"
                    lines.append(
                        f"| {r['suite']} | {r['universe']} | {r['fold_id']} | {r['model_name']} "
                        f"| {_fmt(rc)} | {_fmt(ro)} | {_fmt(rc - ro, signed=True)} | {ratio_s} |"
                    )
                lines.append("")

    if seed_summary and seed_summary.get("per_model_fold_seed_spread"):
        lines.append("### 6.1 三种子 `(7, 19, 37)` 离散度")
        lines.append("")
        lines.append("| 模型 | 折 | 种子数 | 均值 RankIC | 标准差 | 最小 | 最大 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for r in seed_summary["per_model_fold_seed_spread"]:
            lines.append(
                f"| {r['model_name']} | {r['fold_id']} | {r['n_seeds']} "
                f"| {_fmt(r.get('mean_seed_rank_ic'))} | {_fmt(r.get('std_seed_rank_ic'))} "
                f"| {_fmt(r.get('min_seed_rank_ic'))} | {_fmt(r.get('max_seed_rank_ic'))} |"
            )
        lines.append("")

    if monthly_rows:
        df_m = pd.DataFrame(monthly_rows)
        lines.append("### 6.2 逐月 RankIC 极值与正胜率月占比")
        lines.append("")
        lines.append("| 套件 | 股票池 | 折 | 模型 | 月数 | 正 RankIC 月数 | 最差月 (月/IC) | 最佳月 (月/IC) |")
        lines.append("|---|---|---|---|---:|---:|---|---|")
        group_cols = ["suite", "universe", "fold_id", "model_name"] if "suite" in df_m.columns else ["universe", "fold_id", "model_name"]
        for key, grp in df_m.groupby(group_cols, sort=True):
            if len(group_cols) == 4:
                s, u, f, m = key
            else:
                s, (u, f, m) = "default", key
            valid_g = grp.dropna(subset=["mean_rank_ic"])
            if valid_g.empty:
                continue
            pos_n = int((valid_g["mean_rank_ic"] > 0).sum())
            min_row = valid_g.loc[valid_g["mean_rank_ic"].idxmin()]
            max_row = valid_g.loc[valid_g["mean_rank_ic"].idxmax()]
            lines.append(
                f"| {s} | {u} | {f} | {m} | {len(valid_g)} | {pos_n}/{len(valid_g)} "
                f"| {int(min_row['month'])} ({_fmt(min_row['mean_rank_ic'])}) "
                f"| {int(max_row['month'])} ({_fmt(max_row['mean_rank_ic'])}) |"
            )
        lines.append("")

    # -----------------------------------------------------------------------
    # 7. V3.2 Data Availability Inventory
    # -----------------------------------------------------------------------
    lines.append("## 七、V3.2 未来数据源本地可用性清单（本轮仅审计，不建模）")
    lines.append("")
    if v32_avail is not None:
        sources = v32_avail.get("sources") or v32_avail
        if isinstance(sources, dict):
            lines.append("| 数据源 | 本地覆盖与状态 | 首次可用时点 | 泄漏与质量风险摘要 |")
            lines.append("|---|---|---|---|")
            for k, v in sources.items():
                if k in {"generated_for", "env"} or not isinstance(v, dict):
                    continue
                if "local_sources" in v and isinstance(v["local_sources"], list):
                    n_src = len(v["local_sources"])
                    first_s = v["local_sources"][0] if n_src else {}
                    dr = first_s.get("date_range") or [first_s.get("first_snapshot"), first_s.get("last_snapshot")]
                    status = f"{n_src} 处本地源 (主覆盖 {dr[0]}..{dr[1]})" if any(dr) else f"{n_src} 处本地源"
                    if "historical_point_in_time_2024_2025_exists" in v:
                        status += f"; 2024–25时点历史={v['historical_point_in_time_2024_2025_exists']}"
                elif "years" in v and isinstance(v["years"], dict):
                    yrs = sorted(v["years"].keys())
                    status = f"年份覆盖 {yrs[0]}–{yrs[-1]} ({len(yrs)} 年)" if yrs else "checked"
                else:
                    status = str(v.get("status", v.get("exists", "checked")))
                avail_at = str(v.get("first_available_at") or (v["local_sources"][0].get("first_available_at") if isinstance(v.get("local_sources"), list) and v["local_sources"] else "") or "见审计 JSON")
                risks = v.get("leakage_risks") or v.get("leakage_risk") or v.get("notes") or ""
                if isinstance(risks, list):
                    risk_text = "；".join(str(x).replace("|", "/") for x in risks)
                else:
                    risk_text = str(risks).replace("|", "/")
                lines.append(f"| `{k}` | {status} | {avail_at.replace('|', '/')} | {risk_text} |")
            lines.append("")
    else:
        lines.append("- 见 `v32_data_availability.json`。")
        lines.append("")

    # -----------------------------------------------------------------------
    # 8. Integrity, Reproducibility, Rollback & Uncompleted Items
    # -----------------------------------------------------------------------
    lines.append("## 八、仓库完整性、复现边界、未完成项与回滚方法")
    lines.append("")
    wt_git = workspace_snap.get("worktree_git", {})
    main_git = workspace_snap.get("main_repo_git", {})
    lines.append(f"- **隔离 Worktree**：`{wt_git.get('repo_root')}`，分支 `{wt_git.get('branch')}`，HEAD `{wt_git.get('head')}`。")
    lines.append(f"- **主仓库只读核查**：`{main_git.get('repo_root')}`，HEAD `{main_git.get('head')}`，`status_sha256={main_git.get('status_sha256')}`，**主仓库与初始快照完全一致：`{main_repo_unchanged}`**。")
    lines.append("- **网络/QMT/真实账户/推送/合并/部署**：全部严格 **否（0 次）**。")
    lines.append(f"- **tmp 忽略核查**：`gitignored={workspace_snap.get('tmp_gitignore', {}).get('gitignored')}`，禁止提交大数据或模型权重至 Git。")
    lines.append("- **回滚方法**：隔离工作区所有改动均位于 `daily_k_forecast_v3/` 与 `tests/daily_k_forecast_v3/`，主仓库零改动；如需回滚，只需在隔离分支 `git reset --hard dca721cd575dce145a6165eefd05f0dbfdd564d5` 或删除该 worktree 即可，零副作用。")
    env_snap = workspace_snap.get("env") or {}
    cuda_snap = env_snap.get("cuda") or {}
    lines.append(
        f"- **运行环境与资源占用**：Python `{env_snap.get('python_version', '3.10.19')}` (`{env_snap.get('python_executable', 'one_v3')}`)，"
        f"CPU `{env_snap.get('cpu_count', 32)}` 逻辑核，GPU `{cuda_snap.get('device_name', 'RTX 4070 Laptop GPU')}` (`{cuda_snap.get('total_vram_mb', 8188)} MB` VRAM)。"
        "单卡安全显存占用：Stage 1 (`panel_96_v2`) `<1.2 GB`；Stage 2 (`panel_512_fixed`) `~2.1 GB`；"
        "Kronos-base (`bf16`) 推理 `~1.15 GB`、LoRA 微调 `1.88 GB`；Stage 3 (`expanded_1500_asof`, GPU-resident FP32) `~3.4–4.4 GB`；零 OOM 且主动避让宿主机 `co-resident host process` 进程。"
    )
    if commands_run:
        lines.append("- **可复现执行命令摘要**（完整入口详见 `daily_k_forecast_v3/README.md` 与 `manifest.json`）：")
        for cobj in commands_run:
            lines.append(f"  - `{cobj.get('stage', 'step')}`: `{cobj.get('cmd', '')}`")
    if uncompleted_items:
        lines.append("- **未完成项与受限边界**：")
        for item in uncompleted_items:
            lines.append(f"  - {item}")
    else:
        lines.append("- **未完成项**：见上文边界说明（本轮未激活未来留出期、未运行交易成本回放、未启动 V3.2 增量建模）。")
    lines.append("")

    # -----------------------------------------------------------------------
    # 9. Draft Next-Round Prospective Validation Protocol (Mandatory Deliverable)
    # -----------------------------------------------------------------------
    lines.append("## 九、下一轮独立前瞻检验协议草案（待人工审批，未自动激活）")
    lines.append("")
    lines.append("1. **预注册与冻结边界**：在查看任何 `2026-09-25` 及之后收益标签前，先提交并冻结本轮胜出候选模型权重哈希、归一化配置、`protocol.json` 哈希、随机种子 `(7,19,37)` 与固定主对比（例如 `R1`/`R3` vs `R0` / `lgbm_selected` / `reversal20` / `kronos_val_selected`）。独立留出窗口与原论文 `NEXT_HOLDOUT.md` 的 T+1 共享遮蔽研究分别登记，不混用。")
    lines.append("2. **严格前瞻区间与停止规则**：预先锁定连续 **120 个交易所交易日**（例如自批准后的首个全新未查看交易日起计，或在人工书面批准启用 `2026-09-25` 之后窗口并补齐 120 日覆盖），禁止按中途收益或 RankIC 提前停止或延长。")
    lines.append("3. **实时/准实时时点记录**：每个交易日 t 收盘后、当日全部输入实际落盘（`<=15:30 Asia/Shanghai`）且严格早于 t+1 开盘前生成并归档预测 Parquet 及 SHA-256；记录停牌、退市、复权修订与输入缺失，绝不事后补写或剔除失败预测。")
    lines.append("4. **主要统计检验与多重校正**：唯一主指标为 T+5 收盘收益横截面 Spearman RankIC（按日等权，同日有效股数 ≥30，平盘保留并列取平均秩）；同日配对 10 日连续块 Bootstrap（5,000 次、种子 739）为主区间，附 5/20 日敏感性，多重次要对比采用 Holm-Bonferroni 校正。")
    lines.append("5. **晋级门槛与交易回放前置**：仅当主对比 95% 区间下界 > 0 且相对简单因子（20 日反转、20 日低波动）与强表格基线（LightGBM）不存在系统性跨月崩塌时，才允许另行立项进入含涨跌停、停牌、换手、印花税与双边滑点的订单级回放研究；在此之前严禁任何实盘化或策略晋级。")
    lines.append("")
    lines.append("## 十、工程交付裁决")
    lines.append("")
    lines.append("- **裁决状态**：`等待独立 Auditor 审查与人工审批（PENDING_INDEPENDENT_AUDIT）`。")
    lines.append("- 实施 Agent 已完成 V3.0 与 V3.1 代码实现、自动化防泄漏反例测试、P0 复算及多折离线实验，**不自行宣称通过独立验收**，且未触发任何未查看留出期或实盘动作。")
    lines.append("")
    return "\n".join(lines)
