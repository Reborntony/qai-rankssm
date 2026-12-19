# Changelog

All notable releases of **qAi-RankSSM** (*qAi.OS Research*) are documented in this file.

## [0.1.0] - 2026-12-19

Initial public arXiv preprint and Apache-2.0 open-source research release of **qAi-RankSSM**.

### Public-to-Internal Lineage Mapping

For full cryptographic traceability against frozen internal research artifacts and pre-unseal
holdout lock bundles, this public `v0.1.0` release corresponds to internal research milestones
**`XTAI-FM V3.0` -> `V3.1` -> `V3.2` + `Tier 1 Sealed Holdout`** (development commits
`495697e`, `9364391`, `1921b17`, `75472b8`; pre-unseal Tier 1 cryptographic lock bundle
`0b53945efc79761e67d390d2b1bff530173e9677ffc47232ddd62d1de7d2592d`).

The Python package module path `daily_k_forecast_v3` is intentionally preserved untouched so
every script, import, test suite, and aggregate result reproduces bit-identically against
the frozen lock hashes.

| Public Model / Artifact Name | Internal Code / CSV Identifier | Parameter Count | Description |
|---|---|---:|---|
| **`qAi-RankSSM-Base`** | `r1_date_ranking` (V3.1 `R1`) | 37,968 (38.0K) | Single-stock dilated causal Conv + Gated SSM trained with `DateBatchSampler` + pairwise cross-sectional ranking loss |
| **`qAi-RankSSM-Base+OOF`** | `r3_date_ranking_residual` (V3.1 `R3`) | 37,968 (38.0K) | `qAi-RankSSM-Base` + chronological OOF linear residual anchor (decayed in 2026; dropped in V3.2) |
| **`qAi-RankSSM-Ctx`** | `v32_cs_context` (V3.2 `C1`) | 50,544 (50.5K) | `qAi-RankSSM-Base` + strictly causal as-of-`t` within-date cross-sectional ranks/z-scores + 15-dim Market Temperature |
| **`qAi-RankSSM-CS`** *(val-locked winner)* | `v32_cs_attn` (V3.2 `C2`) | 72,462 (72.5K) | `C1` + permutation-equivariant `O(N_t)` Within-Date Cross-Sectional Attention + Market-Temperature FiLM gating |
| **`qAi-RankSSM-CS+Reg`** | `v32_full` (V3.2 `C3`) | 72,462 (72.5K) | `C2` + multi-horizon / open-to-close-aware auxiliary ranking regularization |
| **`Kronos-Rank-FT`** | `kronos_rank_ft` | 103.0M (664K LoRA+head) | Pretrained `Kronos-base` (`102,974,224` total / `664,464` trainable) aligned to `DateBatchSampler` + pairwise ranking objective |
| **`DLinear-Rank`** / **`PatchTST-Rank`** | `dlinear_rank` / `patchtst_rank` | 95.1K / 64.5K | Standard academic sequence baselines (`95,086` / `64,470` params) trained under the identical ranking objective |
| **CS+LGBM Fusion (Diag. Only)** *(separate)* | `v32_lgbm_orthogonal_fusion` | Blend | Validation-locked rank blend of `qAi-RankSSM-CS` + `LightGBM` (explicitly separated from single-model claims) |

### Included in `v0.1.0`
- **V3.0 Foundation (`495697e`)**: Independent P0 frozen reproduction (`max_diff = 4.66e-5 <= 0.0001`), multi-universe data & V3.2 availability audits, frozen 3-fold expanding chronological protocol (`2024/2025/2026`, `<= 2026-09-24`), Track A simple/tabular baselines (`Ridge`, `LightGBM`), and clean Kronos evaluation without V2 copied-quantile leakage.
- **V3.1 Ranking & Residual Ablation (`9364391`)**: Coverage-restored daily SSM (`7.81x` train coverage recovery on 96-stock panel), missing-tolerant minute ablations (`B0/B1/B2/B3`), within-date pairwise logistic ranking loss (`R1 - R0 > 0` on 7/7 universe-fold pairs), and strictly chronological OOF residual ablation (`R2/R3`, documenting 2026 linear residual decay).
- **V3.2 Causal Cross-Sectional & Equal-Objective Comparisons (`1921b17`)**: Strictly as-of-`t` cross-sectional context, `O(N_t)` within-date attention, Market-Temperature FiLM gating, equal-objective `Kronos-Rank-FT` (`+0.0517` rescue over zero-shot Kronos), `DLinear-Rank`, `PatchTST-Rank`, public A-share converters (AkShare/Baostock/Tushare), and zero-data synthetic CI generator.
- **Option B Tier 1 Blind Holdout & arXiv Preprint (`75472b8`)**: Pre-locked one-shot zero-retuning evaluation on 49 H5 origins (`2026-09-28 .. 2026-12-10`, honest non-pass of Tier 1 primary promotion gate during Q4 2026 low-vol shift), dual arXiv preprint PDFs (`main_named.pdf` & `main_anonymous.pdf`), and 64-test anti-leakage / Reverse-RED suite (`59 passed, 5 optional-archive skipped` standalone).
- **Tier 2 Prospective Holdout Status**: Strictly **SEALED** (`120` future exchange sessions `> 2026-12-17`).
