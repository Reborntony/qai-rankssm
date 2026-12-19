"""Pre-unseal cryptographic lock bundle for XTAI-FM V3 Option B Tier 1 Holdout.

Hashes every frozen fold_2026 checkpoint, upstream Kronos weight, V3.0/V3.2 protocol,
validation-locked winner/fusion weight, and tabular parity reference Parquet, plus a
STRICTLY METADATA-ONLY (code, date) inventory of `through_20261217/daily_history.parquet`
(ZERO OHLC, price, return, or label reads!) BEFORE Tier 1 inference is permitted to run.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .config import (
    DAILY_FULL_PATH,
    EXPECTED_BRANCH,
    KRONOS_CODE_DIR,
    KRONOS_TOKENIZER_DIR,
    KRONOS_WEIGHTS_DIR,
    MAIN_REPO_ROOT,
    PANEL_512_PATH,
    PROTOCOL_PATH,
    TRAIN_SEEDS,
    V3_OUTPUT_ROOT,
    WORKTREE_ROOT,
    assert_not_in_main_repo,
    env_snapshot,
    git_snapshot,
    normalize_stock_code,
    normalize_stock_date,
    sha256_file,
    sha256_json,
    write_json,
)
from .v32_protocol import (
    EXPANDED_1500_SPEC,
    SEALED_HOLDOUT_AFTER_DATE,
    V30_COMMIT_SHA,
    V31_COMMIT_SHA,
    V32_OUTPUT_DIR,
    V32_PROTOCOL_PATH,
)

# ---------------------------------------------------------------------------
# Central Tier 1 Holdout Constants (Option B approved 2026-12-19)
# ---------------------------------------------------------------------------
V32_COMMIT_SHA: str = "1921b17579afef350f94c499ff8650d30dda61bb"
TIER1_RUN_ID: str = "v3_3_tier1_holdout"
TIER1_OUTPUT_DIR: Path = V3_OUTPUT_ROOT / TIER1_RUN_ID
TIER1_LOCK_BUNDLE_PATH: Path = TIER1_OUTPUT_DIR / "tier1_lock_bundle.json"
TIER1_LOCK_SHA256_PATH: Path = TIER1_OUTPUT_DIR / "tier1_lock_SHA256.txt"

TIER1_DAILY_HISTORY_PATH: Path = (
    MAIN_REPO_ROOT / "data" / "run03_rolling_inputs" / "through_20261217" / "daily_history.parquet"
)
TIER1_START_DATE: int = 20260928
TIER1_LAST_ORIGIN_DATE: int = 20261210
TIER1_LAST_SESSION_DATE: int = 20261217
TIER1_EXPECTED_H5_ORIGINS: int = 49
TIER2_SEALED_AFTER_DATE: int = 20261217
TIER2_REQUIRED_FUTURE_SESSIONS: int = 120


def _hash_entry(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Required frozen Tier 1 lock file missing: {resolved}")
    return {
        "path": str(resolved),
        "size_bytes": int(resolved.stat().st_size),
        "sha256": sha256_file(resolved),
    }


def _collect_checkpoint_group(
    ckpt_dir: Path,
    prefix: str,
    seeds: tuple[int, ...] = TRAIN_SEEDS,
) -> dict[str, dict[str, Any]]:
    group: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        pt_path = ckpt_dir / f"{prefix}__fold_2026__seed{seed}.pt"
        meta_path = ckpt_dir / f"{prefix}__fold_2026__seed{seed}_meta.json"
        group[f"seed_{seed}"] = {
            "checkpoint": _hash_entry(pt_path),
            "meta": _hash_entry(meta_path),
        }
    return group


def _metadata_only_tier1_inventory(daily_path: Path) -> dict[str, Any]:
    """Read STRICTLY (code, date) columns from through_20261217 — ZERO OHLC/return/label reads!"""
    if not daily_path.is_file():
        raise FileNotFoundError(f"Tier 1 rolling daily feed missing: {daily_path}")

    pf = pq.ParquetFile(daily_path)
    schema_names = list(pf.schema_arrow.names)
    code_col = "code" if "code" in schema_names else "stock_code"
    date_col = "date" if "date" in schema_names else "stock_date"

    # STRICT AUDIT INVARIANT: read ONLY code and date columns; never open OHLC/prices/returns!
    meta_tbl = pq.read_table(daily_path, columns=[code_col, date_col]).to_pandas()
    codes = normalize_stock_code(meta_tbl[code_col])
    dates = normalize_stock_date(meta_tbl[date_col]).to_numpy(dtype=np.int32)

    all_sessions = np.sort(np.unique(dates))
    warmup_sessions = all_sessions[all_sessions <= SEALED_HOLDOUT_AFTER_DATE]
    tier1_sessions = all_sessions[all_sessions > SEALED_HOLDOUT_AFTER_DATE]
    if len(tier1_sessions) < 6:
        raise RuntimeError(f"Unexpectedly few post-2026-09-24 sessions in {daily_path}: {len(tier1_sessions)}")

    h5_origins = tier1_sessions[:-5]
    trailing_no_label = tier1_sessions[-5:]

    tier1_mask = dates > SEALED_HOLDOUT_AFTER_DATE
    tier1_codes = set(codes.loc[tier1_mask].unique().tolist())

    # Metadata-only overlap with frozen panel_512_fixed and expanded_1500_asof universes (strictly as-of <= 2026-09-24!)
    p512_codes = set(
        normalize_stock_code(pq.read_table(PANEL_512_PATH, columns=["code"]).to_pandas()["code"]).unique().tolist()
    )

    # Reconstruct exact Option B expanded_1500_asof code list using ONLY (code, date) <= 20221230 (seed 83)
    full_idx = pq.read_table(
        DAILY_FULL_PATH,
        columns=["code", "date"],
        filters=[("date", ">=", str(EXPANDED_1500_SPEC["start_date"])), ("date", "<=", str(EXPANDED_1500_SPEC["universe_as_of"]))],
    ).to_pandas()
    elig_codes = sorted(
        c
        for c in normalize_stock_code(full_idx["code"]).unique().tolist()
        if c.startswith(("00", "30", "60", "68"))
    )
    rng = np.random.default_rng(int(EXPANDED_1500_SPEC["universe_seed"]))
    chosen_1500 = set(
        str(c) for c in rng.choice(np.asarray(elig_codes, dtype=object), size=int(EXPANDED_1500_SPEC["max_stocks"]), replace=False).tolist()
    )

    return {
        "source_file": _hash_entry(daily_path),
        "columns_in_parquet_schema": schema_names,
        "columns_read_during_lock": [code_col, date_col],
        "zero_price_or_return_columns_read": True,
        "total_rows": int(len(meta_tbl)),
        "total_sessions": int(len(all_sessions)),
        "full_date_span": [int(all_sessions[0]), int(all_sessions[-1])],
        "warmup_le_20260924_sessions": int(len(warmup_sessions)),
        "warmup_date_span": [int(warmup_sessions[0]), int(warmup_sessions[-1])] if len(warmup_sessions) else None,
        "tier1_post_20260924_rows": int(tier1_mask.sum()),
        "tier1_total_sessions": int(len(tier1_sessions)),
        "tier1_session_span": [int(tier1_sessions[0]), int(tier1_sessions[-1])],
        "tier1_h5_origin_count": int(len(h5_origins)),
        "tier1_h5_origin_span": [int(h5_origins[0]), int(h5_origins[-1])],
        "tier1_trailing_unlabeled_sessions": [int(d) for d in trailing_no_label.tolist()],
        "tier1_unique_codes_all": int(len(tier1_codes)),
        "panel_512_universe_total_codes": int(len(p512_codes)),
        "panel_512_codes_present_in_tier1": int(len(p512_codes & tier1_codes)),
        "expanded_1500_universe_total_codes": int(len(chosen_1500)),
        "expanded_1500_codes_present_in_tier1": int(len(chosen_1500 & tier1_codes)),
    }


def build_tier1_lock_bundle(out_dir: Path = TIER1_OUTPUT_DIR) -> dict[str, Any]:
    """Generate and verify the immutable pre-unseal Tier 1 lock bundle."""
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify main repo invariance vs V3.0 baseline
    v30_proto = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    init_main_git = v30_proto["workspace_integrity_baseline"]["main_repo_git_initial"]
    curr_main_git = git_snapshot(MAIN_REPO_ROOT)
    if (
        curr_main_git["head"] != init_main_git["head"]
        or curr_main_git["status_sha256"] != init_main_git["status_sha256"]
    ):
        raise RuntimeError(
            f"Main repo local_data drifted from baseline! "
            f"expected={init_main_git['status_sha256']} actual={curr_main_git['status_sha256']}"
        )

    v32_proto = json.loads(V32_PROTOCOL_PATH.read_text(encoding="utf-8"))
    winner_meta = json.loads((V32_OUTPUT_DIR / "models" / "v32_val_locked_winner.json").read_text(encoding="utf-8"))
    fusion_512_path = V32_OUTPUT_DIR / "fusion_diagnostic" / "panel_512_fixed" / "v32_lgbm_orthogonal_fusion__fold_2026__audit.json"
    fusion_1500_path = V32_OUTPUT_DIR / "fusion_diagnostic" / "expanded_1500_asof" / "v32_lgbm_orthogonal_fusion__fold_2026__audit.json"
    fusion_512_meta = json.loads(fusion_512_path.read_text(encoding="utf-8"))
    fusion_1500_meta = json.loads(fusion_1500_path.read_text(encoding="utf-8"))

    # 2. Hash ALL frozen fold_2026 model checkpoints (zero retuning!)
    v31_dir = V3_OUTPUT_ROOT / "v3_0_v3_1_official" / "v31"
    v32_models = V32_OUTPUT_DIR / "models"
    v32_base = V32_OUTPUT_DIR / "baselines_and_kronos_rank"

    frozen_checkpoints: dict[str, Any] = {
        "panel_512_fixed": {
            "v32_cs_attn": _collect_checkpoint_group(v32_models / "panel512" / "checkpoints", "v32_cs_attn"),
            "v32_cs_context": _collect_checkpoint_group(v32_models / "panel512" / "checkpoints", "v32_cs_context"),
            "v32_full": _collect_checkpoint_group(v32_models / "panel512" / "checkpoints", "v32_full"),
            "r1_date_ranking": _collect_checkpoint_group(v31_dir / "panel512" / "checkpoints", "r1_date_ranking"),
            "dlinear_rank": _collect_checkpoint_group(
                v32_base / "academic_baselines" / "panel_512_fixed" / "fold_2026" / "checkpoints", "dlinear_rank"
            ),
            "patchtst_rank": _collect_checkpoint_group(
                v32_base / "academic_baselines" / "panel_512_fixed" / "fold_2026" / "checkpoints", "patchtst_rank"
            ),
            "kronos_rank_ft": _collect_checkpoint_group(
                v32_base / "kronos_rank_ft" / "panel_512_fixed" / "fold_2026" / "checkpoints", "kronos_rank_ft"
            ),
        },
        "expanded_1500_asof": {
            "v32_cs_attn": _collect_checkpoint_group(v32_models / "expanded1500" / "checkpoints", "v32_cs_attn"),
            "r1_date_ranking": _collect_checkpoint_group(v31_dir / "expanded_1500" / "checkpoints", "r1_date_ranking"),
        },
    }

    # 3. Hash upstream Kronos-base & Tokenizer weights + code
    upstream_kronos = {
        "kronos_base_safetensors": _hash_entry(KRONOS_WEIGHTS_DIR / "model.safetensors"),
        "kronos_base_config": _hash_entry(KRONOS_WEIGHTS_DIR / "config.json"),
        "kronos_base_revision": _hash_entry(KRONOS_WEIGHTS_DIR / "revision.txt"),
        "kronos_tokenizer_safetensors": _hash_entry(KRONOS_TOKENIZER_DIR / "model.safetensors"),
        "kronos_tokenizer_config": _hash_entry(KRONOS_TOKENIZER_DIR / "config.json"),
        "kronos_tokenizer_revision": _hash_entry(KRONOS_TOKENIZER_DIR / "revision.txt"),
        "kronos_code_init": _hash_entry(KRONOS_CODE_DIR / "model" / "__init__.py"),
        "kronos_code_kronos": _hash_entry(KRONOS_CODE_DIR / "model" / "kronos.py"),
        "kronos_code_module": _hash_entry(KRONOS_CODE_DIR / "model" / "module.py"),
    }

    # 4. Hash protocol, winner lock, fusion audits, and fold_2026 tabular parity reference Parquets
    protocol_and_decisions = {
        "v30_protocol_json": _hash_entry(PROTOCOL_PATH),
        "v32_protocol_json": _hash_entry(V32_PROTOCOL_PATH),
        "v32_val_locked_winner_json": _hash_entry(v32_models / "v32_val_locked_winner.json"),
        "fusion_audit_panel_512_fold_2026": _hash_entry(fusion_512_path),
        "fusion_audit_expanded_1500_fold_2026": _hash_entry(fusion_1500_path),
        "locked_v32_winner": str(winner_meta["locked_v32_winner"]),
        "locked_fusion_weights_fold_2026": {
            "panel_512_fixed": {
                "weight_v32": float(fusion_512_meta["locked_weight_v32"]),
                "weight_lgbm": float(fusion_512_meta["locked_weight_lgbm"]),
                "not_a_single_model_claim": True,
            },
            "expanded_1500_asof": {
                "weight_v32": float(fusion_1500_meta["locked_weight_v32"]),
                "weight_lgbm": float(fusion_1500_meta["locked_weight_lgbm"]),
                "not_a_single_model_claim": True,
            },
        },
    }

    tabular_parity_references: dict[str, Any] = {}
    for uname in ("panel_512_fixed", "expanded_1500_asof"):
        bdir = V3_OUTPUT_ROOT / "v3_0_baselines" / uname / "fold_2026"
        pdir = bdir / "predictions"
        tabular_parity_references[uname] = {
            "baselines_fold_report": _hash_entry(bdir / "baselines_fold_report.json"),
            "feature_input_manifest": _hash_entry(bdir / "feature_input_manifest.json"),
            "ridge_test_parquet": _hash_entry(pdir / "ridge_seed_det_test.parquet"),
            "lgbm_ranker_ensemble_test_parquet": _hash_entry(pdir / "lgbm_ranker_ensemble_test.parquet"),
            "lgbm_selected_ensemble_test_parquet": _hash_entry(pdir / "lgbm_selected_ensemble_test.parquet"),
            "parity_tolerance": 1e-6,
        }

    # 5. Metadata-only inventory of through_20261217 (ZERO OHLC/returns read!)
    tier1_feed_inventory = _metadata_only_tier1_inventory(TIER1_DAILY_HISTORY_PATH)
    if tier1_feed_inventory["tier1_h5_origin_count"] != TIER1_EXPECTED_H5_ORIGINS:
        raise AssertionError(
            f"Expected {TIER1_EXPECTED_H5_ORIGINS} H5 origins in Tier 1, found {tier1_feed_inventory['tier1_h5_origin_count']}"
        )

    locked_at_utc = datetime.now(timezone.utc).isoformat()
    wt_git = git_snapshot(WORKTREE_ROOT)

    core: dict[str, Any] = {
        "lock_version": "xtai_fm_v3_tier1_option_b_lock_v1",
        "locked_at_utc": locked_at_utc,
        "approval_record": {
            "approved_by": "Human Sponsor / Author",
            "approved_date": "2026-12-19",
            "approved_option": "Option B — Tier 1 ONLY unsealed once with frozen fold_2026 weights (ZERO retuning)",
            "tier1_window": {
                "h5_origins_span": [TIER1_START_DATE, TIER1_LAST_ORIGIN_DATE],
                "expected_h5_origins": TIER1_EXPECTED_H5_ORIGINS,
                "last_realization_session": TIER1_LAST_SESSION_DATE,
            },
            "tier2_sealed": True,
            "tier2_sealed_after_date": TIER2_SEALED_AFTER_DATE,
            "tier2_required_future_sessions": TIER2_REQUIRED_FUTURE_SESSIONS,
        },
        "milestone_commits": {
            "v3_0": V30_COMMIT_SHA,
            "v3_1": V31_COMMIT_SHA,
            "v3_2": V32_COMMIT_SHA,
        },
        "protocol_hashes": {
            "v30_v31_protocol_sha256": str(v30_proto["protocol_sha256"]),
            "v32_protocol_sha256": str(v32_proto["v32_protocol_sha256"]),
        },
        "frozen_fold_2026_checkpoints": frozen_checkpoints,
        "upstream_kronos": upstream_kronos,
        "protocol_and_decisions": protocol_and_decisions,
        "tabular_fold_2026_parity_references": tabular_parity_references,
        "tier1_feed_metadata_only_inventory": tier1_feed_inventory,
        "workspace_integrity_at_lock": {
            "expected_branch": EXPECTED_BRANCH,
            "worktree_git": wt_git,
            "main_repo_git": curr_main_git,
            "main_repo_matches_v30_baseline": True,
            "env": env_snapshot(),
        },
    }

    lock_bundle_sha = sha256_json(core)
    bundle = {"tier1_lock_bundle_sha256": lock_bundle_sha, **core}
    bundle_path = out_dir / TIER1_LOCK_BUNDLE_PATH.name
    bundle_file_sha = write_json(bundle_path, bundle)

    # Collect all hashed artifacts into tier1_lock_SHA256.txt for immutable audit trail
    sha_lines: list[tuple[str, str]] = [(bundle_file_sha, str(bundle_path.resolve()))]

    def _walk_entries(obj: Any) -> None:
        if isinstance(obj, dict):
            if "path" in obj and "sha256" in obj and isinstance(obj["path"], str) and isinstance(obj["sha256"], str):
                sha_lines.append((obj["sha256"], obj["path"]))
            else:
                for val in obj.values():
                    _walk_entries(val)
        elif isinstance(obj, list):
            for item in obj:
                _walk_entries(item)

    _walk_entries(core)
    # Deduplicate by path while preserving sorted deterministic order
    unique_map = {path_str: digest for digest, path_str in sha_lines}
    manifest_text = "\n".join(f"{unique_map[p]}  {p}" for p in sorted(unique_map)) + "\n"
    sha_txt_path = assert_not_in_main_repo(out_dir / TIER1_LOCK_SHA256_PATH.name)
    sha_txt_path.write_text(manifest_text, encoding="utf-8")

    bundle["_bundle_file_sha256"] = bundle_file_sha
    bundle["_lock_sha256_file"] = str(sha_txt_path.resolve())
    bundle["_locked_file_count"] = len(unique_map)
    return bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build immutable Tier 1 pre-unseal cryptographic lock bundle.")
    parser.add_argument("--out-dir", type=Path, default=TIER1_OUTPUT_DIR)
    args = parser.parse_args(argv)
    bundle = build_tier1_lock_bundle(out_dir=args.out_dir)
    inv = bundle["tier1_feed_metadata_only_inventory"]
    dec = bundle["protocol_and_decisions"]
    summary = {
        "tier1_lock_bundle_json": str(args.out_dir / TIER1_LOCK_BUNDLE_PATH.name),
        "tier1_lock_SHA256_txt": bundle["_lock_sha256_file"],
        "tier1_lock_bundle_sha256": bundle["tier1_lock_bundle_sha256"],
        "bundle_file_sha256": bundle["_bundle_file_sha256"],
        "locked_file_count": bundle["_locked_file_count"],
        "locked_at_utc": bundle["locked_at_utc"],
        "locked_v32_winner": dec["locked_v32_winner"],
        "locked_fusion_weights_fold_2026": dec["locked_fusion_weights_fold_2026"],
        "tier1_metadata_only": {
            "zero_price_or_return_columns_read": inv["zero_price_or_return_columns_read"],
            "tier1_session_span": inv["tier1_session_span"],
            "tier1_total_sessions": inv["tier1_total_sessions"],
            "tier1_h5_origin_span": inv["tier1_h5_origin_span"],
            "tier1_h5_origin_count": inv["tier1_h5_origin_count"],
            "panel_512_codes_present": inv["panel_512_codes_present_in_tier1"],
            "expanded_1500_codes_present": inv["expanded_1500_codes_present_in_tier1"],
        },
        "tier2_sealed": bundle["approval_record"]["tier2_sealed"],
        "main_repo_matches_v30_baseline": bundle["workspace_integrity_at_lock"]["main_repo_matches_v30_baseline"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
