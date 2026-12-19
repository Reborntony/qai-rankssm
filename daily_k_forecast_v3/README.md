# XTAI-FM V3.0 / V3.1 / V3.2 — A-Share Multi-Scale Cross-Sectional Forecasting Research

> **Research Scope & Boundaries**: Offline, isolated research package inside Git worktree `local_workspace` (branch `codex/xtai-fm-v3-research`). Main repository `local_data` is strictly read-only. Zero edits to `daily_k_forecast_v1/`, `daily_k_forecast_v2/`, `kronos_paper/`, live_execution_engine, or live configs. Zero network, QMT, broker, or live account access. All exploratory research dates are strictly capped at `<= 2026-09-24`; post-`2026-09-24` data remains **completely sealed** pending independent Auditor sign-off (see `NEXT_HOLDOUT_V3_PROTOCOL.md`).

## Architecture & Module Map

| Module | Owner | Responsibility |
|---|---|---|
| `config.py` | Data & Protocol | Read-only main repo paths, canonical 63-column Prediction Parquet schema, SHA-256 hashing, git/env snapshots, write-boundary guards |
| `p0_repro.py` | Data & Protocol | Independent P0 frozen reproduction on `mf_h5_20261120` (`<= 0.0001` anchor tolerance) |
| `data_audit.py` | Data & Protocol | Comprehensive audit of 96-stock, 512-stock, full daily archive, 1-min archive, upstream Kronos hashes, and V3.2 data availability |
| `protocol.py` | Data & Protocol | Frozen 3-fold chronological protocol (`fold_2024`, `fold_2025`, `fold_2026`) and `split_audit.json` |
| `metrics.py` | Eval & Baselines | Unified scoring engine: integrity/anti-copy validators, coverage accounting, daily Spearman RankIC, `from_next_open`, partial RankIC, paired contiguous date-block bootstrap (10/5/20d, 5,000 draws, seed 739), Holm-Bonferroni |
| `baselines.py` | Eval & Baselines | Strictly causal Track A baselines: `prev_close_flat`, `reversal1/5/20`, `lowvol20`, Ridge, LightGBM (`reg`/`huber`/`ranker`, seeds `7/19/37` + ensemble + validation-only selection) |
| `kronos_eval.py` | Eval & Baselines | Offline Kronos-base evaluator (zero column copying from V2!), fair validation grid selection (`{32, 120} x {5, 30}` on common valid keys), LoRA fine-tuning feasibility & runner |
| `dataset.py` | Model & Training | Strictly causal daily panel builder (halt-split segments, as-of-t eligibility without future-tradable filter, left-join missing-tolerant minute sidecar, train-only standardization & token binning, `DateBatchSampler` & `RandomWindowSampler`) |
| `oof_residual.py` | Model & Training | Chronological expanding-window OOF Ridge base predictor (`label_end_date < block_start_date` hard guard), uniform warmup exclusion, exact residual reconstruction |
| `model.py` | Model & Training | `SpatialSequenceForecasterV3` (V2 SSM width=32 backbone, B0/B1/B2/B3 modes with exact 0.0 all-missing minute contribution and numerical-invariant B3 mask-only branch) + within-date permutation-invariant pairwise logistic ranking loss |
| `train.py` | Model & Training | Deterministic multi-seed (`7, 19, 37`) + equal-weight 3-seed ensemble training, validation-only selection, config-hash safe checkpointing/resume, equal-steps & equal-epochs B0 vs B1 budget tracking, V3.0 P1 & V3.1 2x2 orchestration |
| `report.py` | Model & Training | Unified suite scoring wrapper, ablation tables, paired contrast tables, `manifest.json`, `SHA256.txt`, and Chinese `REPORT.md` |
| `v32_protocol.py` | Data & Protocol | Frozen V3.2 paper-grade protocol (`v3_2_protocol.json`), registered V3.2 models & contrasts, and hard `assert_holdout_sealed(dates)` guard (`<= 2026-09-24`) |
| `public_data_builder.py` | Data & Protocol | Offline zero-network public A-share OHLCVA converter (AkShare / Baostock / Tushare / canonical CSV/Parquet) and deterministic synthetic CI panel generator |
| `v32_cross_sectional.py` | Model & Training | V3.2 strictly causal as-of-`t` cross-sectional context (`C1: v32_cs_context`), permutation-equivariant `O(N_t)` within-date cross-sectional attention + Market-Temperature FiLM regime gating (`C2: v32_cs_attn`), open-to-close / multi-horizon ranking regularization (`C3: v32_full`), separately-labeled `v32_lgbm_orthogonal_fusion` diagnostic, and `REPORT_V3_2.md` builder |
| `kronos_rank.py` | Eval & Baselines | Equal-objective `kronos_rank_ft` (Kronos-base bf16 + LoRA rank=8 with single-pass encoder pooling + identical `DateBatchSampler` & cross-sectional pairwise ranking loss) and full-512 zero-shot `kronos_zs_32d_5s_full512` (zero subsampling) |
| `academic_baselines.py` | Eval & Baselines | Standard Track A deep sequence baselines (`dlinear_rank`, `patchtst_rank`) trained under identical `DateBatchSampler` + pairwise ranking loss + seeds `(7, 19, 37)` |
| `NEXT_HOLDOUT_V3_PROTOCOL.md` | Data & Protocol | Pre-registered prospective holdout protocol draft (`> 2026-09-24`), strictly `PENDING` human & independent Auditor approval |
| `cli.py` | Model & Training | Reproducible command-line interface (`python -m daily_k_forecast_v3.cli ...`) covering V3.0, V3.1, and V3.2 |

## Anti-Leakage & Protocol Invariants

1. **Forecast Origin & Calendar**: Forecast at post-close of exchange session `t` (`<= 15:30 Asia/Shanghai`), strictly before `t+1` open. Horizon `t+h` is the `h`-th exchange session, not the stock's `h`-th bar.
2. **As-Of-t Admission**: Future suspension or delisting after `t` NEVER excludes origin `t` from as-of eligible prediction sets (`*_asof_indices`). Label-evaluable subsets and missing labels are explicitly accounted for without filling NaNs with zero.
3. **Strict Split Boundary Isolation**: `train` requires `label_end_date <= train_end`; `valid` requires `origin_date > train_end` and `label_end_date <= valid_end`; `test` requires `origin_date > valid_end` and `label_end_date <= test_end`.
4. **Train-Only Transforms & OOF Residuals**: Standardizers, quantile token edges, target/residual scales fit ONLY on `train_indices` lookback windows. Every OOF Ridge block `k` fits strictly on `label_end_date < block_start_date` (zero in-sample fit, zero future labels). Warmup rows are excluded identically across R0, R1, R2, R3, and the random-sampler control.
5. **Two Tracks Kept Strictly Separate**:
   - **Track A (`A_ohlcva`)**: Daily OHLCVA only (simple factors, Ridge, LightGBM, B0, B1, R0–R3, Kronos-base).
   - **Track B (`B_extra`)**: Daily OHLCVA + aligned intraday minutes (`B2` missing-tolerant minute values, `B3` binary availability mask only) strictly on `panel_96`, never copied to uncovered stocks.
6. **V3.2 Cross-Sectional & Sealed Holdout Invariants**:
   - Day-`t` cross-sectional percentile ranks (`[-1, +1]`), demeaned robust z-scores, and 15-dim daily Market Temperature are computed strictly over the as-of-`t` eligible universe (`<= t` OHLCVA only) — NEVER filtered by future `t+5` target availability.
   - `WithinDateCrossSectionalAttention` executes strictly per `date_id` with `float64` cross-stock pooling (`0.0` cross-date leak, `< 1e-5` permutation equivariance in FP32, single-stock safe) and date-shared dropout.
   - `DateBatchSampler` groups complete as-of-`t` dates during train, valid, AND test inference; NaN future targets are masked ONLY inside `combined_v32_loss`.
   - `assert_holdout_sealed(dates)` refuses any exploratory V3.2 run touching dates `> 2026-09-24`.
   - `v32_lgbm_orthogonal_fusion` is strictly separated from single-model comparisons (`is_ensemble_diagnostic=True`) and locks blend weights exclusively on validation.

## Reproducible Commands (Windows PowerShell, `one_v3` env)

Run all commands from the isolated worktree `local_workspace`:

```powershell
$PY = "python"
Set-Location local_workspace

# 1. P0 Frozen Reproduction (must match anchors within <= 0.0001)
& $PY -B -m daily_k_forecast_v3.cli p0

# 2. Full Data & V3.2 Availability Audit
& $PY -B -m daily_k_forecast_v3.cli audit

# 3. Freeze 3-Fold Protocol & Split Audit
& $PY -B -m daily_k_forecast_v3.cli protocol

# 4. Fast End-to-End Real-Data Smoke Run (< 60s)
& $PY -B -m daily_k_forecast_v3.cli smoke --run-id v3_smoke

# 5. Track A Baselines (Simple Factors, Ridge, LightGBM seeds 7/19/37 + ensemble)
& $PY -B -m daily_k_forecast_v3.cli baselines --run-id v3_0_full --universe panel96 --folds fold_2026
& $PY -B -m daily_k_forecast_v3.cli baselines --run-id v3_0_full --universe panel512 --folds fold_2024 fold_2025 fold_2026

# 6. V3.0 P1 Experiments (B0, B1-eqsteps, B1-eqepochs, B2, B3 on panel96; B1 daily on panel512 & expanded)
& $PY -B -m daily_k_forecast_v3.cli train-v30 --run-id v3_0_v3_1_official --universe panel96 --epochs 4 --seeds 7 19 37
& $PY -B -m daily_k_forecast_v3.cli train-v30 --run-id v3_0_v3_1_official --universe panel512 --folds fold_2024 fold_2025 fold_2026 --epochs 3 --batch-size 2048 --seeds 7 19 37
& $PY -B -m daily_k_forecast_v3.cli train-v30 --run-id v3_0_v3_1_official --universe expanded --max-stocks 1500 --folds fold_2024 fold_2025 fold_2026 --epochs 3 --batch-size 3072 --seeds 7 19 37

# 7. V3.1 2x2 Ablation (R0, R1, R2, R3 + R0 random-sampler control + OOF base Ridge)
& $PY -B -m daily_k_forecast_v3.cli train-v31 --run-id v3_0_v3_1_official --universe panel96 --folds fold_2026 --epochs 4 --batch-size 256 --seeds 7 19 37
& $PY -B -m daily_k_forecast_v3.cli train-v31 --run-id v3_0_v3_1_official --universe panel512 --folds fold_2024 fold_2025 fold_2026 --epochs 3 --batch-size 2048 --seeds 7 19 37
& $PY -B -m daily_k_forecast_v3.cli train-v31 --run-id v3_0_v3_1_official --universe expanded --max-stocks 1500 --folds fold_2024 fold_2025 fold_2026 --epochs 3 --batch-size 3072 --seeds 7 19 37

# 8. Kronos-base Offline Fair Evaluation & Supervised Fine-Tuning Assessment
& $PY -B -m daily_k_forecast_v3.cli kronos --run-id v3_0_full --universe panel96 --fold fold_2026 --mode finetune-assess
& $PY -B -m daily_k_forecast_v3.cli kronos --run-id v3_0_full --universe panel96 --fold fold_2026 --mode val-select

# 9. Unified Independent Rescoring & Final Chinese Report + Manifest + SHA256
& $PY -B -m daily_k_forecast_v3.cli report --run-id v3_0_full

# 10. V3.2 Paper-Grade Cross-Sectional & Regime Ablations (writes strictly under tmp/daily_k_forecast_v3/v3_2_paper_grade/)
& $PY -B -m daily_k_forecast_v3.cli protocol-v32
& $PY -B -m daily_k_forecast_v3.cli train-v32 --run-id v3_2_paper_grade --universe panel512 --folds fold_2024 fold_2025 fold_2026 --epochs 3 --batch-size 2048 --seeds 7 19 37
& $PY -B -m daily_k_forecast_v3.cli train-v32 --run-id v3_2_paper_grade --universe panel96 --folds fold_2026 --epochs 4 --batch-size 256 --seeds 7 19 37
& $PY -B -m daily_k_forecast_v3.cli report-v32 --run-id v3_2_paper_grade

# 11. External / Zero-Private-Data Reproduction via Public A-Share Data or Synthetic Panel
& $PY -B -m daily_k_forecast_v3.public_data_builder synthetic --out tmp/daily_k_forecast_v3/public_demo/synthetic_panel.parquet --n-stocks 64 --n-sessions 420 --start-date 2023-01-03 --seed 42
& $PY -B -m daily_k_forecast_v3.public_data_builder validate --panel tmp/daily_k_forecast_v3/public_demo/synthetic_panel.parquet
# Convert public AkShare / Baostock / Tushare / canonical CSV or Parquet exports offline:
# & $PY -B -m daily_k_forecast_v3.public_data_builder convert --source <path_or_dir> --out <out.parquet> --schema auto --max-date 20260924

# 12. Automated Anti-Leakage & End-to-End Verification Suite
& $PY -B -m pytest tests/daily_k_forecast_v3 -v
```

## Safe Resuming & Outputs

- Every run writes strictly under `local_workspace\tmp\daily_k_forecast_v3\<run_id>\` (verified gitignored).
- Checkpoints embed a SHA-256 `config_hash` covering data fingerprint, fold boundaries, architecture, objective, and seed. `--resume` only reuses checkpoints whose `config_hash` matches identically and whose Parquet outputs pass strict schema validation.
- Each completed run directory contains `protocol.json`, `manifest.json`, `data_audit.json`, `split_audit.json`, canonical prediction Parquets, `ablation_summary.{csv,json}`, `paired_contrasts.{csv,json}`, `monthly_metrics.csv`, `per_seed_metrics.{csv,json}`, `REPORT.md`, and `SHA256.txt`.

## Rollback

All V3 code resides solely in `daily_k_forecast_v3/` and `tests/daily_k_forecast_v3/` inside the isolated worktree. Main repository `local_data` is never modified. To discard this worktree cleanly, remove the worktree or reset branch `codex/xtai-fm-v3-research` to base commit `dca721cd575dce145a6165eefd05f0dbfdd564d5`.
