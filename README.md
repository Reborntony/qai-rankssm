# qAi-RankSSM: Objective Alignment and Causal Cross-Sectional State-Space Ranking for Equity Return Prediction

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release: v0.1.1](https://img.shields.io/badge/Release-v0.1.1-green.svg)](https://github.com/Reborntony/qai-rankssm/releases/tag/v0.1.1)
[![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25411979.svg)](https://doi.org/10.5281/zenodo.25411979)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25412665.svg)](https://doi.org/10.5281/zenodo.25412665)
[![Research: qAi.OS Research](https://img.shields.io/badge/Project-qAi.OS%20Research-informational.svg)](NOTICE)

**Part of qAi.OS Research** — Release **`v0.1.1`** (code archive) / **`v0.1.0`** (preprint PDF)  
**Repository:** https://github.com/Reborntony/qai-rankssm  
**Preprint DOI (Zenodo):** https://doi.org/10.5281/zenodo.25411979 (all versions: https://doi.org/10.5281/zenodo.25411978)  
**SSRN Preprint:** https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7847259 (`Abstract ID 7847259`, submitted Dec 20, 2026)  
**Software DOI (Zenodo):** https://doi.org/10.5281/zenodo.25412665 (all versions: https://doi.org/10.5281/zenodo.25412664)  
**Authors (equal contribution):**
- **VeryVale Hu** (Corresponding Author, ORCID: [`0009-0005-5303-1251`](https://orcid.org/0009-0005-5303-1251)) — FutuData Company, Hangzhou, China (`veryvale@gmail.com`)
- **Ge Husen** — iFLYTEK, Hangzhou, China (`2431199848@qq.com`)
- **Wang xiaolong** — FutuData Company, Hangzhou, China (`wxl@outlook.com`)

> **qAi.OS Open-Research vs Private-Execution Firewall:** This repository is a strictly offline scientific research release under **qAi.OS Research** (Apache-2.0). It provides daily OHLCVA research models, anti-leakage & Reverse-RED verification tests, public-data converters, synthetic CI data generators, aggregate benchmark CSV/JSONs, figures, and arXiv preprint sources/PDFs ONLY. It is strictly firewalled from private trading systems, live broker/execution code, proprietary market-data archives, and capital-management engines. **Zero** proprietary raw data, per-security prediction dumps, or model weights are redistributed, and **no** claim of tradable live-market alpha is made without a separate transaction-cost and execution-replay study.

---

## Model Naming & Lineage Mapping (`v0.1.0`)

To keep academic nomenclature precise while preserving exact bit-level reproducibility with frozen lock hashes (`0b53945efc79...`), the Python package module path `daily_k_forecast_v3` is retained verbatim. See [`CHANGELOG.md`](CHANGELOG.md) for the full milestone audit trail (`XTAI-FM V3.0` -> `V3.1` -> `V3.2` + `Tier 1 Sealed Holdout`, commits `495697e` -> `75472b8`).

| Public Model Name | Internal CSV / Code Key | Params | Summary |
|---|---|---:|---|
| **`qAi-RankSSM-Base`** | `r1_date_ranking` | 38.0K | Single-stock dilated causal Conv + Gated SSM with `DateBatchSampler` + pairwise ranking loss |
| **`qAi-RankSSM-Base+OOF`** | `r3_date_ranking_residual` | 38.0K | `qAi-RankSSM-Base` + chronological OOF linear residual anchor (decayed in 2026; dropped in V3.2) |
| **`qAi-RankSSM-Ctx`** | `v32_cs_context` | 50.5K | `qAi-RankSSM-Base` + strictly causal as-of-`t` cross-sectional ranks/z-scores + 15-dim Market Temperature |
| **`qAi-RankSSM-CS`** *(val-locked)* | `v32_cs_attn` | 72.5K | `C1` + permutation-equivariant `O(N_t)` Within-Date Cross-Sectional Attention + Market-Temperature FiLM |
| **`qAi-RankSSM-CS+Reg`** | `v32_full` | 72.5K | `C2` + multi-horizon / open-to-close-aware auxiliary ranking regularization |

---

## Key Empirical Highlights (`H=5` Daily Equal-Weight Cross-Sectional RankIC)

### 1. Exploratory 3-Fold Expanding Benchmark (`panel_512_fixed`, `<= 2026-09-24`, seeds `7, 19, 37`)

| Model (Track A OHLCVA) | `fold_2024` | `fold_2025` | `fold_2026` | 3-Fold Mean |
|---|---:|---:|---:|---:|
| `qAi-RankSSM-CS` (`v32_cs_attn`) | +0.1231 | +0.1473 | +0.1105 | +0.1270 |
| `qAi-RankSSM-Ctx` (`v32_cs_context`) | +0.1258 | +0.1446 | +0.1073 | +0.1259 |
| `qAi-RankSSM-CS+Reg` (`v32_full`) | +0.1192 | +0.1462 | +0.1086 | +0.1247 |
| `qAi-RankSSM-Base` (`r1_date_ranking`) | +0.1038 | +0.1149 | +0.0874 | +0.1020 |
| `LightGBM` (`lgbm_selected`) | +0.1075 | +0.1099 | +0.0781 | +0.0985 |
| `PatchTST-Rank` (`patchtst_rank`) | +0.0970 | +0.1033 | +0.0881 | +0.0961 |
| `DLinear-Rank` (`dlinear_rank`) | +0.0905 | +0.1070 | +0.0868 | +0.0947 |
| `Kronos-Rank-FT` (`kronos_rank_ft`) | +0.0820 | +0.1033 | +0.0934 | +0.0929 |
| `Kronos-ZeroShot` (`kronos_zs_32d_5s_full512`) | — | — | +0.0417 | — |
| `reversal20` | +0.0661 | +0.0846 | +0.0413 | +0.0640 |

### 2. Pre-Locked One-Shot Tier 1 Holdout (`2026-09-28 .. 2026-12-10`, 49 H5 origins, ZERO retuning)

#### `panel_512_fixed` (Tier 1: `2026-09-28..2026-12-10`, 49 H5 origins, zero retuning)

| Model | Close RankIC | Next-Open RankIC | Partial RankIC | H5 MAE (pp) |
|---|---:|---:|---:|---:|
| `qAi-RankSSM-CS` (`v32_cs_attn`) | +0.1198 | +0.0891 | +0.0246 | 5.28 |
| `qAi-RankSSM-Ctx` (`v32_cs_context`) | +0.1292 | +0.0987 | +0.0245 | 5.26 |
| `qAi-RankSSM-CS+Reg` (`v32_full`) | +0.1191 | +0.0909 | +0.0243 | 5.29 |
| `qAi-RankSSM-Base` (`r1_date_ranking`) | +0.1395 | +0.1117 | +0.0438 | 5.31 |
| `LightGBM` (`lgbm_selected`) | +0.0969 | +0.0785 | +0.0223 | — |
| `ridge` | +0.0008 | -0.0017 | +0.0257 | 5.32 |
| `DLinear-Rank` (`dlinear_rank`) | +0.1461 | +0.1193 | +0.0573 | 5.29 |
| `PatchTST-Rank` (`patchtst_rank`) | +0.1115 | +0.0831 | +0.0022 | 5.31 |
| `Kronos-Rank-FT` (`kronos_rank_ft`) | +0.0774 | +0.0506 | +0.0331 | 5.32 |
| `Kronos-ZeroShot` (`kronos_zs_32d_5s`) | +0.0870 | +0.0841 | +0.0374 | 5.54 |
| `reversal20` | +0.0161 | +0.0095 | +0.0004 | — |
| `reversal5` | +0.0905 | +0.0928 | +0.0705 | — |
| `reversal1` | +0.0315 | +0.0355 | +0.0391 | — |
| `lowvol20` | +0.1369 | +0.1131 | -0.0005 | — |
| `prev_close_flat` | N/A | N/A | N/A | 5.36 |
| `CS+LGBM Fusion (Diag. Only)` (`v32_lgbm_orthogonal_fusion`) | +0.1195 | +0.0902 | +0.0228 | — |

#### `expanded_1500_asof` (Tier 1: `2026-09-28..2026-12-10`, 49 H5 origins, zero retuning)

| Model | Close RankIC | Next-Open RankIC | Partial RankIC | H5 MAE (pp) |
|---|---:|---:|---:|---:|
| `qAi-RankSSM-CS` (`v32_cs_attn`) | +0.1600 | +0.1307 | +0.0355 | 5.78 |
| `qAi-RankSSM-Base` (`r1_date_ranking`) | +0.1793 | +0.1553 | +0.0589 | 5.80 |
| `LightGBM` (`lgbm_selected`) | +0.1646 | +0.1446 | +0.0421 | — |
| `ridge` | +0.0268 | +0.0269 | +0.0445 | 5.84 |
| `reversal20` | +0.0449 | +0.0383 | +0.0000 | — |
| `reversal5` | +0.0993 | +0.1004 | +0.0717 | — |
| `reversal1` | +0.0160 | +0.0167 | +0.0195 | — |
| `lowvol20` | +0.1443 | +0.1239 | -0.0006 | — |
| `prev_close_flat` | N/A | N/A | N/A | 5.87 |
| `CS+LGBM Fusion (Diag. Only)` (`v32_lgbm_orthogonal_fusion`) | +0.1600 | +0.1307 | +0.0355 | — |

### Key Honest Takeaways (Including Null / Negative Findings)
1. **Objective alignment dominates architecture in zero-shot vs supervised comparisons:** Aligning pretrained `Kronos-base` to the exact same `DateBatchSampler` + pairwise ranking objective (`kronos_rank_ft`) lifts 2026 full-512 RankIC by **`+0.0517`** (`p_holm = 0.0480` across the full fold family; `0.0150` in the 6-contrast secondary family) over zero-shot `Kronos-base`, transforming a weak zero-shot baseline into a strong competitor.
2. **Strictly causal cross-sectional context + within-date attention (`qAi-RankSSM-CS` / `v32_cs_attn`)** lifts 3-fold mean `panel_512_fixed` RankIC from `+0.1020` (`qAi-RankSSM-Base`) to **`+0.1270`** (`+0.0250`), outperforming `LightGBM` (`+0.0985`), `PatchTST-Rank` (`+0.0961`), `DLinear-Rank` (`+0.0947`), and equal-objective `Kronos-Rank-FT` (`+0.0929`) with only `72.5K` (`72,462`) parameters.
3. **Honest negative/null findings reported verbatim:** (a) Minute-bar numerical branch (`B2`) underperformed daily-only `B1` on the 96-stock panel (`-0.0082`); (b) static linear OOF residual anchoring (`R3 - R1`) decayed in 2026 (`-0.0080` on 512, `-0.0107` on 1,500) and was dropped in `qAi-RankSSM-CS`; (c) cross-sectional attention benefits require broader `512–1,500`-stock universes (on 96 stocks `qAi-RankSSM-Ctx` leads `qAi-RankSSM-CS`); (d) `expanded_1500_asof` had a `-0.0077` deficit vs `LightGBM` in 2024 before leading strongly in 2025–2026; (e) in the pre-locked 49-day Q4 2026 **Tier 1 blind holdout** (strong low-vol regime where `reversal20` and `ridge` collapsed to `+0.001..+0.045`), all compact neural rankers remained strongly positive (`+0.11..+0.18` close IC, decisively beating `reversal20`, `ridge`, and `Kronos-Rank-FT`), **but the Primary Promotion Gate (`qAi-RankSSM-CS > qAi-RankSSM-Base` with 10d 95% CI > 0) did NOT pass** (`qAi-RankSSM-Base`, `DLinear-Rank`, and `qAi-RankSSM-Ctx` edged `qAi-RankSSM-CS` on point estimate); (f) Kronos 2024/2025 folds carry unverified pretraining-overlap caveats and are never claimed strict out-of-sample. **Tier 2 (`> 2026-12-17`, 120 future sessions)** remains strictly sealed with zero retuning.

---

## Repository Structure

```text
qai-rankssm/
├── daily_k_forecast_v3/          # Core package (preserved path for lock parity): data, SSM, CS attention, baselines, Kronos-Rank, converters
├── daily_k_forecast_v2/          # Clean read-only causal pattern/target/token helper subset imported by V3
├── tests/daily_k_forecast_v3/    # 64-test anti-leakage, Reverse-RED, permutation equivariance, OHLC, Tier-1 & synthetic E2E suite
├── results/
│   ├── v3_0/                     # P0 frozen reproduction, protocol, split audit, data & availability audits
│   ├── v3_1/                     # V3.0/V3.1 ablation summaries, paired CIs, monthly & per-seed metrics
│   ├── v3_2/                     # V3.2 protocol, val-locked winner, ablation & Holm-Bonferroni tables
│   └── tier1/                    # Pre-unseal Tier 1 lock bundle & zero-retuning Tier 1 holdout aggregates
├── figures/                      # Vector PDF & 300-DPI PNG paper figures
├── paper/                        # arXiv LaTeX sources (main_named.tex, main_anonymous.tex), tables, scripts, compiled PDFs
├── CHANGELOG.md                  # Release v0.1.0 changelog & public-to-internal lineage mapping
├── LICENSE                       # Apache License 2.0
├── NOTICE                        # Author, firewall & third-party notices
├── CITATION.cff                  # Citation metadata
├── pyproject.toml                # Package metadata & pytest configuration
└── .github/workflows/ci.yml      # Zero-private-data GitHub Actions CI
```

---

## Quickstart (Zero Private Data Required)

```bash
git clone https://github.com/Reborntony/qai-rankssm.git
cd qai-rankssm
pip install -r requirements.txt

# 1. Generate and validate a deterministic synthetic A-share OHLCVA panel
python -B -m daily_k_forecast_v3.public_data_builder synthetic \
  --out tmp/synthetic_panel.parquet --n-stocks 48 --n-sessions 320 --seed 42
python -B -m daily_k_forecast_v3.public_data_builder validate \
  --panel tmp/synthetic_panel.parquet

# 2. Run the full anti-leakage, Reverse-RED, and synthetic E2E test suite
python -B -m pytest tests/daily_k_forecast_v3 -v
```

### Converting Public A-Share Data (AkShare / Baostock / Tushare)

```bash
python -B -m daily_k_forecast_v3.public_data_builder convert \
  --source /path/to/public_daily_csv_or_dir \
  --out tmp/my_public_panel.parquet \
  --schema auto \
  --max-date 20260924
```

See `daily_k_forecast_v3/README.md` for full CLI flags and `daily_k_forecast_v3/NEXT_HOLDOUT_V3_PROTOCOL.md` for the preregistered Option B Tier 1 / Tier 2 prospective validation protocol.

---

## Citation

```bibtex
@misc{hu2026qairankssm,
  title={qAi-RankSSM: Objective Alignment and Causal Cross-Sectional State-Space Ranking for Equity Return Prediction},
  author={Hu, VeryVale and Ge, Husen and Wang, xiaolong},
  year={2026},
  doi={10.5281/zenodo.25411979},
  url={https://doi.org/10.5281/zenodo.25411979},
  note={Zenodo Preprint v0.1.0 (concept DOI: 10.5281/zenodo.25411978); SSRN Abstract ID 7847259 (https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7847259); Software archive v0.1.1 (DOI: 10.5281/zenodo.25412665, concept DOI: 10.5281/zenodo.25412664). qAi.OS Research (FutuData Company and iFLYTEK, Hangzhou, China). Equal contributions.}
}
```
