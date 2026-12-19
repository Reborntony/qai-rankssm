"""Frozen V3.2 Paper-Grade Experiment Protocol for XTAI-FM.

Pre-registers all V3.2 cross-sectional/regime ablations, equal-objective Kronos-base
ranking fine-tuning, standard academic sequence baselines (DLinear-Rank, PatchTST-Rank),
full-512 fold_2026 zero-shot Kronos control, separately-labeled orthogonal ensemble
diagnostic, primary contrasts, Holm-Bonferroni family, seeds, and strict post-2026-09-24
prospective holdout sealing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_PRIMARY_BLOCK,
    BOOTSTRAP_SEED,
    BOOTSTRAP_SENSITIVITY_BLOCKS,
    DAILY_FULL_PATH,
    EXPECTED_BRANCH,
    HORIZON,
    KRONOS_CODE_DIR,
    KRONOS_TOKENIZER_DIR,
    KRONOS_WEIGHTS_DIR,
    LOOKBACK_DEFAULT,
    MAIN_REPO_ROOT,
    MF_PANEL_96_PATH,
    MIN_STOCKS_PER_DAY,
    PANEL_512_PATH,
    PROTOCOL_PATH,
    TRAIN_SEEDS,
    V3_OUTPUT_ROOT,
    WORKTREE_ROOT,
    assert_not_in_main_repo,
    env_snapshot,
    git_snapshot,
    sha256_file,
    sha256_json,
    verify_tmp_gitignored,
    write_json,
)
from .protocol import FROZEN_FOLDS

# ---------------------------------------------------------------------------
# Central V3.2 Paths & Sealed Holdout Constants
# ---------------------------------------------------------------------------
V32_RUN_ID: str = "v3_2_paper_grade"
V32_OUTPUT_DIR: Path = V3_OUTPUT_ROOT / V32_RUN_ID
V32_PROTOCOL_PATH: Path = V32_OUTPUT_DIR / "v3_2_protocol.json"
V32_BASELINES_KRONOS_DIR: Path = V32_OUTPUT_DIR / "baselines_and_kronos_rank"
V32_MODELS_DIR: Path = V32_OUTPUT_DIR / "models"
V32_REPORT_PATH: Path = V32_OUTPUT_DIR / "REPORT_V3_2.md"
V32_MANIFEST_PATH: Path = V32_OUTPUT_DIR / "manifest_v3_2.json"

# Strictly sealed prospective holdout boundary: ZERO returns/labels/inference > 20260924!
SEALED_HOLDOUT_AFTER_DATE: int = 20260924
SEALED_HOLDOUT_AFTER_DATE_STR: str = "2026-09-24"

IMMUTABLE_PRIOR_RUN_DIRS: tuple[str, ...] = (
    "v3_0_audit",
    "v3_0_baselines",
    "v3_0_kronos",
    "v3_0_v3_1_official",
)

V30_COMMIT_SHA: str = "495697ee685afba3a1b42f0a717b36959497282a"
V31_COMMIT_SHA: str = "9364391a797da903b3e1f5cba2ad036a6ffd2af5"

# Causal Option B 1,500-stock universe specification (matching V3.0/V3.1 Stage 3 exactly)
EXPANDED_1500_SPEC: dict[str, Any] = {
    "universe_name": "expanded_1500_asof",
    "source_path": str(DAILY_FULL_PATH),
    "start_date": 20190101,
    "end_date": SEALED_HOLDOUT_AFTER_DATE,
    "universe_as_of": 20221230,
    "max_stocks": 1500,
    "universe_seed": 83,
    "a_share_only": True,
    "applicable_folds": ["fold_2024", "fold_2025", "fold_2026"],
}

# Canonical V3.2 Cross-Sectional & Market Temperature Feature Definitions (strictly as-of t)
V32_CS_FEATURE_INDICATORS: tuple[str, ...] = (
    "r1",
    "r5",
    "r20",
    "vol20",
    "log_volume",
    "log_amount",
    "volume_ratio_20",
    "close_position_20",
    "amplitude",
)
V32_MARKET_TEMPERATURE_FEATURES: tuple[str, ...] = (
    "mkt_breadth_up",
    "mkt_median_r1",
    "mkt_iqr_r1",
    "mkt_cs_dispersion_r1",
    "mkt_turnover_surge",
    "mkt_vol20_median",
    "mkt_trend_r20_median",
)

# Pre-registered V3.2 Model Catalog (all Track A_ohlcva; strictly same daily OHLCVA source)
V32_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "v32_cs_context": {
        "arm_code": "C1",
        "track": "A_ohlcva",
        "category": "xtai_fm_v32_ablation",
        "is_ensemble_diagnostic": False,
        "base_backbone": "v31_r1_ssm_width32_no_static_linear_residual",
        "description": (
            "V3.1 R1 SSM backbone + strictly causal as-of-t within-date cross-sectional percentile ranks ([-1,1]) "
            "and demeaned indicators + strictly <=t daily Market Temperature vector."
        ),
        "training_objective": "DateBatchSampler + cross_sectional_pairwise_ranking_loss + pinball + direction BCE",
        "seeds": list(TRAIN_SEEDS),
        "universes_and_folds": {
            "panel_96_v2": ["fold_2026"],
            "panel_512_fixed": ["fold_2024", "fold_2025", "fold_2026"],
        },
        "selection_rule": "best validation fold H5 close RankIC / validation loss strictly on valid split",
    },
    "v32_cs_attn": {
        "arm_code": "C2",
        "track": "A_ohlcva",
        "category": "xtai_fm_v32_ablation",
        "is_ensemble_diagnostic": False,
        "base_backbone": "v32_cs_context",
        "description": (
            "C1 + permutation-equivariant Within-Date Cross-Sectional Attention (strictly masked within date_id, "
            "O(N_t) global-summary / multi-head cross-sectional mixing) + Market-Temperature FiLM Regime Gating "
            "with date-shared dropout regularization."
        ),
        "training_objective": "DateBatchSampler + cross_sectional_pairwise_ranking_loss + pinball + direction BCE",
        "seeds": list(TRAIN_SEEDS),
        "universes_and_folds": {
            "panel_96_v2": ["fold_2026"],
            "panel_512_fixed": ["fold_2024", "fold_2025", "fold_2026"],
        },
        "selection_rule": "best validation fold H5 close RankIC / validation loss strictly on valid split",
    },
    "v32_full": {
        "arm_code": "C3",
        "track": "A_ohlcva",
        "category": "xtai_fm_v32_ablation",
        "is_ensemble_diagnostic": False,
        "base_backbone": "v32_cs_attn",
        "description": (
            "C1 + C2 + multi-horizon / open-to-close-aware ranking regularization while preserving fixed "
            "score_primary = h5_pred_close_log_relative (never swapped post-hoc)."
        ),
        "training_objective": (
            "DateBatchSampler + primary H5 close pairwise ranking loss + auxiliary multi-horizon / "
            "open-to-close ranking regularization + pinball + direction BCE"
        ),
        "seeds": list(TRAIN_SEEDS),
        "universes_and_folds": {
            "panel_96_v2": ["fold_2026"],
            "panel_512_fixed": ["fold_2024", "fold_2025", "fold_2026"],
        },
        "selection_rule": "best validation fold H5 close RankIC / validation loss strictly on valid split",
    },
    "v32_winner_expanded1500": {
        "arm_code": "C_WIN_1500",
        "track": "A_ohlcva",
        "category": "xtai_fm_v32_scale_validation",
        "is_ensemble_diagnostic": False,
        "description": (
            "Single architecture winner among {v32_cs_context, v32_cs_attn, v32_full} locked strictly by "
            "3-fold validation H5 close RankIC on panel_512_fixed, evaluated cleanly on expanded_1500_asof."
        ),
        "seeds": list(TRAIN_SEEDS),
        "universes_and_folds": {
            "expanded_1500_asof": ["fold_2024", "fold_2025", "fold_2026"],
        },
        "selection_rule": "locked strictly on panel_512_fixed validation mean H5 close RankIC before running expanded_1500_asof",
    },
    "kronos_rank_ft": {
        "arm_code": "K_RANK_FT",
        "track": "A_ohlcva",
        "category": "equal_objective_foundation_model",
        "is_ensemble_diagnostic": False,
        "description": (
            "Kronos-base (bf16, LoRA rank=8) with single-pass encoder pooling + H5 return/ranking head trained "
            "under the EXACT SAME DateBatchSampler + cross_sectional_pairwise_ranking_loss + splits + seeds (7,19,37) "
            "as XTAI-FM R1 / V3.2 (eliminates generative token-CE vs ranking objective mismatch)."
        ),
        "training_objective": "DateBatchSampler + cross_sectional_pairwise_ranking_loss (+ Huber/MSE calibration)",
        "seeds": list(TRAIN_SEEDS),
        "universes_and_folds": {
            "panel_96_v2": ["fold_2026"],
            "panel_512_fixed": ["fold_2024", "fold_2025", "fold_2026"],
        },
        "zero_subsampling": True,
        "pretraining_overlap_caveat": "Retains fold-level Kronos pretraining overlap flags (2024 HIGH, 2025 UNVERIFIED, 2026 EXPLORATORY).",
    },
    "kronos_zs_32d_5s_full512": {
        "arm_code": "K_ZS_FULL512",
        "track": "A_ohlcva",
        "category": "zero_shot_foundation_model",
        "is_ensemble_diagnostic": False,
        "description": (
            "Official Kronos-base zero-shot (lookback=32, samples=5, genuine Kronos multi-sample paths only) "
            "evaluated on ALL 80,602 as-of-t rows (80,409 evaluable) of panel_512_fixed / fold_2026 with ZERO subsampling."
        ),
        "training_objective": "zero_shot_autoregressive",
        "seeds": [1729],
        "universes_and_folds": {
            "panel_512_fixed": ["fold_2026"],
        },
        "zero_subsampling": True,
    },
    "dlinear_rank": {
        "arm_code": "B_DLINEAR",
        "track": "A_ohlcva",
        "category": "academic_sequence_baseline",
        "is_ensemble_diagnostic": False,
        "description": (
            "Standard DLinear (moving-average trend/seasonal decomposition + linear temporal heads) on Track A OHLCVA, "
            "trained with identical DateBatchSampler + cross_sectional_pairwise_ranking_loss + seeds (7,19,37)."
        ),
        "training_objective": "DateBatchSampler + cross_sectional_pairwise_ranking_loss",
        "seeds": list(TRAIN_SEEDS),
        "universes_and_folds": {
            "panel_96_v2": ["fold_2026"],
            "panel_512_fixed": ["fold_2024", "fold_2025", "fold_2026"],
        },
    },
    "patchtst_rank": {
        "arm_code": "B_PATCHTST",
        "track": "A_ohlcva",
        "category": "academic_sequence_baseline",
        "is_ensemble_diagnostic": False,
        "description": (
            "Standard PatchTST (channel-independent patching + Transformer encoder) on Track A OHLCVA, "
            "trained with identical DateBatchSampler + cross_sectional_pairwise_ranking_loss + seeds (7,19,37)."
        ),
        "training_objective": "DateBatchSampler + cross_sectional_pairwise_ranking_loss",
        "seeds": list(TRAIN_SEEDS),
        "universes_and_folds": {
            "panel_96_v2": ["fold_2026"],
            "panel_512_fixed": ["fold_2024", "fold_2025", "fold_2026"],
        },
    },
    "v32_lgbm_orthogonal_fusion": {
        "arm_code": "ENS_DIAG",
        "track": "A_ohlcva",
        "category": "orthogonal_ensemble_diagnostic",
        "is_ensemble_diagnostic": True,
        "description": (
            "SEPARATELY LABELED ENSEMBLE DIAGNOSTIC (NEVER counted as a single-model win): validation-locked convex "
            "blend of daily rank-standardized v32_winner + lgbm_selected/lgbm_ranker, weight w in "
            "{0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0} chosen strictly on validation H5 close RankIC."
        ),
        "seeds": [0],
        "universes_and_folds": {
            "panel_512_fixed": ["fold_2024", "fold_2025", "fold_2026"],
            "expanded_1500_asof": ["fold_2024", "fold_2025", "fold_2026"],
        },
        "selection_rule": "blend weight locked strictly on validation fold H5 close RankIC; reported in dedicated ensemble section only",
    },
}

# Pre-registered Contrasts
V32_PRIMARY_CONTRASTS: tuple[dict[str, str], ...] = (
    {"id": "v32_winner_vs_r1", "a": "v32_winner", "b": "r1_date_ranking", "scope": "primary_single_model"},
    {"id": "v32_winner_vs_lgbm_selected", "a": "v32_winner", "b": "lgbm_selected", "scope": "primary_single_model"},
    {"id": "v32_winner_vs_kronos_rank_ft", "a": "v32_winner", "b": "kronos_rank_ft", "scope": "primary_equal_objective"},
    {"id": "r1_vs_kronos_rank_ft", "a": "r1_date_ranking", "b": "kronos_rank_ft", "scope": "primary_equal_objective"},
)

V32_COMPONENT_ABLATION_CONTRASTS: tuple[dict[str, str], ...] = (
    {"id": "c1_vs_r1", "a": "v32_cs_context", "b": "r1_date_ranking", "scope": "component_ablation"},
    {"id": "c2_vs_c1", "a": "v32_cs_attn", "b": "v32_cs_context", "scope": "component_ablation"},
    {"id": "c3_vs_c2", "a": "v32_full", "b": "v32_cs_attn", "scope": "component_ablation"},
    {"id": "c3_vs_r1", "a": "v32_full", "b": "r1_date_ranking", "scope": "component_ablation"},
)

V32_HOLM_FAMILY_CONTRASTS: tuple[dict[str, str], ...] = (
    {"id": "v32_winner_vs_dlinear_rank", "a": "v32_winner", "b": "dlinear_rank", "scope": "holm_secondary_family"},
    {"id": "v32_winner_vs_patchtst_rank", "a": "v32_winner", "b": "patchtst_rank", "scope": "holm_secondary_family"},
    {"id": "v32_winner_vs_kronos_rank_ft", "a": "v32_winner", "b": "kronos_rank_ft", "scope": "holm_secondary_family"},
    {"id": "v32_winner_vs_kronos_zs_full512", "a": "v32_winner", "b": "kronos_zs_32d_5s_full512", "scope": "holm_secondary_family"},
    {"id": "v32_winner_vs_reversal20", "a": "v32_winner", "b": "reversal20", "scope": "holm_secondary_family"},
    {"id": "kronos_rank_ft_vs_kronos_zs_full512", "a": "kronos_rank_ft", "b": "kronos_zs_32d_5s_full512", "scope": "holm_secondary_family"},
)

V32_ENSEMBLE_DIAGNOSTIC_CONTRASTS: tuple[dict[str, str], ...] = (
    {"id": "ens_vs_v32_winner", "a": "v32_lgbm_orthogonal_fusion", "b": "v32_winner", "scope": "ensemble_diagnostic_only"},
    {"id": "ens_vs_lgbm_selected", "a": "v32_lgbm_orthogonal_fusion", "b": "lgbm_selected", "scope": "ensemble_diagnostic_only"},
)


def assert_holdout_sealed(dates: Any, *, max_allowed_date: int = SEALED_HOLDOUT_AFTER_DATE) -> None:
    """Refuse any exploratory V3.2 data/evaluation touching dates strictly after 2026-09-24."""
    arr = np.asarray(dates, dtype=np.int64)
    if arr.size == 0:
        return
    observed_max = int(np.max(arr))
    if observed_max > max_allowed_date:
        raise PermissionError(
            f"SEALED HOLDOUT VIOLATION: observed date {observed_max} > sealed cutoff {max_allowed_date}. "
            "Dates > 2026-09-24 are strictly sealed for prospective holdout approval."
        )


def build_and_freeze_v32_protocol(out_dir: Path = V32_OUTPUT_DIR) -> dict[str, Any]:
    """Build, verify, and atomically write frozen v3_2_protocol.json."""
    out_dir = assert_not_in_main_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read V3.0/V3.1 protocol strictly read-only to anchor provenance and verify main repo invariance
    v30_proto = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    v30_proto_sha = str(v30_proto["protocol_sha256"])
    init_main_git = v30_proto["workspace_integrity_baseline"]["main_repo_git_initial"]
    curr_main_git = git_snapshot(MAIN_REPO_ROOT)
    if (
        curr_main_git["head"] != init_main_git["head"]
        or curr_main_git["status_sha256"] != init_main_git["status_sha256"]
    ):
        raise RuntimeError(
            "Main repo local_data git status drifted from V3.0 baseline! "
            f"expected={init_main_git['status_sha256']} actual={curr_main_git['status_sha256']}"
        )

    wt_git = git_snapshot(WORKTREE_ROOT)
    gitignore_check = verify_tmp_gitignored(WORKTREE_ROOT)
    if not gitignore_check["gitignored"]:
        raise RuntimeError(f"tmp/ is not gitignored in worktree: {gitignore_check}")

    # Verify immutable prior run dirs exist untouched
    prior_dirs_present = {
        name: (V3_OUTPUT_ROOT / name).is_dir() and (V3_OUTPUT_ROOT / name / "SHA256.txt").is_file()
        for name in IMMUTABLE_PRIOR_RUN_DIRS
    }

    core: dict[str, Any] = {
        "protocol_version": "xtai_fm_v3_2_paper_grade_frozen_v1",
        "parent_v30_v31_protocol_sha256": v30_proto_sha,
        "parent_commits": {
            "v3_0": V30_COMMIT_SHA,
            "v3_1": V31_COMMIT_SHA,
        },
        "study_nature": "EXPLORATORY_HISTORICAL_PAPER_GRADE_RESEARCH_ONLY",
        "prospective_holdout_sealed": True,
        "sealed_holdout_after_date": SEALED_HOLDOUT_AFTER_DATE,
        "sealed_holdout_policy": (
            "Dates strictly > 2026-09-24 are SEALED. ZERO return/label inspection, ZERO feature fitting, "
            "and ZERO model inference may execute on dates > 2026-09-24 during V3.2. Only metadata-only "
            "(code, date) availability checks are permitted for drafting NEXT_HOLDOUT_V3_PROTOCOL.md."
        ),
        "immutable_prior_run_dirs": list(IMMUTABLE_PRIOR_RUN_DIRS),
        "immutable_prior_dirs_verified": prior_dirs_present,
        "output_layout": {
            "v32_root": str(out_dir),
            "baselines_and_kronos_rank": str(out_dir / "baselines_and_kronos_rank"),
            "models": str(out_dir / "models"),
            "report_md": str(out_dir / "REPORT_V3_2.md"),
            "manifest_json": str(out_dir / "manifest_v3_2.json"),
        },
        "forecast_contract": {
            "clock": "Post-close of trading session t (<= 15:30 Asia/Shanghai), strictly before open of t+1.",
            "horizon": HORIZON,
            "lookback_default": LOOKBACK_DEFAULT,
            "primary_target": "h5_actual_close_log_relative = log(C[t+5] / C[t])",
            "secondary_open_target": "from_next_open = log(C[t+5] / O[t+1])",
            "primary_metric": "daily_equal_weight_spearman_rank_ic_h5_close",
            "score_column": "score_primary",
            "min_stocks_per_day": MIN_STOCKS_PER_DAY,
            "ties": "average_rank",
            "include_flat_returns": True,
            "constant_score_handling": "counted_and_excluded_never_zero_filled",
            "canonical_prediction_schema_cols": 63,
        },
        "strict_causality_invariants_v32": [
            "Day-t cross-sectional percentile ranks, demeaned indicators, Market Temperature, and within-date attention MUST be computed over the as-of-t eligible universe ONLY—NEVER filtered by future t+5 label availability.",
            "Setting any stock's future t+1..t+5 prices or targets to NaN MUST leave day-t cross-sectional features, market temperature, and model outputs bit-identical.",
            "Within-date cross-sectional attention MUST be strictly masked by date_id: perturbing stock j on date t2 != t1 MUST NOT change stock i's representation/prediction on date t1.",
            "Within-date cross-sectional attention MUST be permutation-equivariant with respect to stock ordering inside each date.",
            "No historical 2024/2025 industry/concept snapshots (unverified PIT before 2026-02-22) enter Track A or V3.2 exploratory 2024-2026 training.",
            "Kronos-base zero-shot and Kronos-Rank fine-tune NEVER copy quantile or prediction columns from any other model.",
        ],
        "cross_sectional_and_temperature_features": {
            "cs_indicators": list(V32_CS_FEATURE_INDICATORS),
            "cs_transforms": ["within_date_asof_percentile_rank_scaled_minus1_to_1", "within_date_asof_demeaned"],
            "market_temperature_vector": list(V32_MARKET_TEMPERATURE_FEATURES),
            "available_at": "15:05-15:30 Asia/Shanghai on session t (same daily OHLCVA source -> Track A_ohlcva).",
        },
        "universes": {
            "panel_96_v2": {
                "path": str(MF_PANEL_96_PATH),
                "sha256": sha256_file(MF_PANEL_96_PATH),
                "applicable_folds": ["fold_2026"],
            },
            "panel_512_fixed": {
                "path": str(PANEL_512_PATH),
                "sha256": sha256_file(PANEL_512_PATH),
                "applicable_folds": ["fold_2024", "fold_2025", "fold_2026"],
            },
            "expanded_1500_asof": {
                **EXPANDED_1500_SPEC,
                "sha256": sha256_file(DAILY_FULL_PATH),
            },
        },
        "folds": list(FROZEN_FOLDS),
        "seeds_and_ensemble": {
            "train_seeds": list(TRAIN_SEEDS),
            "single_model_score_aggregation": "3-seed equal-weight arithmetic mean of score_primary across seeds [7, 19, 37] (per-seed reported separately).",
            "post_hoc_best_seed_forbidden": True,
        },
        "models": V32_MODEL_SPECS,
        "upstream_kronos_identity": {
            "code_dir": str(KRONOS_CODE_DIR),
            "weights_dir": str(KRONOS_WEIGHTS_DIR),
            "tokenizer_dir": str(KRONOS_TOKENIZER_DIR),
            "weights_safetensors_sha256": sha256_file(KRONOS_WEIGHTS_DIR / "model.safetensors"),
            "tokenizer_safetensors_sha256": sha256_file(KRONOS_TOKENIZER_DIR / "model.safetensors"),
        },
        "statistical_testing": {
            "paired_bootstrap": {
                "unit": "Complete daily cross-section differences on exact common keys",
                "method": "Contiguous moving date-block percentile bootstrap, STRICTLY PER FOLD",
                "primary_block_days": BOOTSTRAP_PRIMARY_BLOCK,
                "sensitivity_block_days": list(BOOTSTRAP_SENSITIVITY_BLOCKS),
                "draws": BOOTSTRAP_DRAWS,
                "seed": BOOTSTRAP_SEED,
            },
            "primary_contrasts": list(V32_PRIMARY_CONTRASTS),
            "component_ablation_contrasts": list(V32_COMPONENT_ABLATION_CONTRASTS),
            "holm_bonferroni_secondary_family": {
                "alpha": 0.05,
                "contrasts": list(V32_HOLM_FAMILY_CONTRASTS),
            },
            "separate_ensemble_diagnostic_contrasts": {
                "separated_from_single_model_claims": True,
                "contrasts": list(V32_ENSEMBLE_DIAGNOSTIC_CONTRASTS),
            },
        },
        "stopping_and_governance": [
            "All V3.2 anti-leakage and Reverse-RED unit tests (tests/daily_k_forecast_v3/test_v32_cross_sectional_and_kronos_rank.py) MUST pass BEFORE full GPU Slot #5 training.",
            "GPU usage MUST respect single-owner slot handoff and verify RTX 4070 8GB headroom via nvidia-smi.",
            "Negative or null results MUST be reported verbatim with full CIs and Holm p-values; never swap test sets, metrics, or seeds.",
            "Implementation agents NEVER self-declare independent audit pass; V3.2 ends at PENDING_INDEPENDENT_AUDIT with 2026-09-25+ holdout still SEALED.",
        ],
        "workspace_integrity": {
            "expected_branch": EXPECTED_BRANCH,
            "worktree_git": wt_git,
            "main_repo_git": curr_main_git,
            "main_repo_matches_v30_baseline": True,
            "tmp_gitignore": gitignore_check,
            "env": env_snapshot(),
        },
    }

    v32_sha = sha256_json(core)
    payload = {"v32_protocol_sha256": v32_sha, **core}
    file_sha = write_json(out_dir / V32_PROTOCOL_PATH.name, payload)
    payload["_file_sha256"] = file_sha
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze XTAI-FM V3.2 paper-grade protocol.")
    parser.add_argument("--out-dir", type=Path, default=V32_OUTPUT_DIR)
    args = parser.parse_args(argv)
    payload = build_and_freeze_v32_protocol(out_dir=args.out_dir)
    summary = {
        "v32_protocol_json": str(args.out_dir / V32_PROTOCOL_PATH.name),
        "v32_protocol_sha256": payload["v32_protocol_sha256"],
        "parent_v30_v31_protocol_sha256": payload["parent_v30_v31_protocol_sha256"],
        "prospective_holdout_sealed": payload["prospective_holdout_sealed"],
        "sealed_holdout_after_date": payload["sealed_holdout_after_date"],
        "models_registered": list(payload["models"].keys()),
        "main_repo_matches_v30_baseline": payload["workspace_integrity"]["main_repo_matches_v30_baseline"],
        "immutable_prior_dirs_verified": payload["immutable_prior_dirs_verified"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
