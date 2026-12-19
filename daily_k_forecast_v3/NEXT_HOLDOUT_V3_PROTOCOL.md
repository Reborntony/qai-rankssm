# XTAI-FM V3 Prospective Validation Protocol (Option B Approved — Tier 1 Unsealed Once; Tier 2 Sealed)

> **STATUS (UPDATED 2026-12-19): OPTION B APPROVED BY HUMAN SPONSOR.**
> - **Tier 1 (Sealed Archive Window: `2026-09-28 .. 2026-12-10`, 49 H5 origins, realized through `2026-12-17`)**: Cryptographically locked prior to unsealing (`tier1_lock_bundle_sha256 = 0b53945efc79761e67d390d2b1bff530173e9677ffc47232ddd62d1de7d2592d`, `locked_at_utc = 2026-12-19T02:48:41.680534+00:00`) and authorized for **one-shot, zero-retuning evaluation** using frozen `fold_2026` checkpoints.
> - **Tier 2 (Pure Live Forward Window: 120 consecutive eligible exchange sessions strictly after `2026-12-17`)**: Remains **STRICTLY SEALED** pending future accumulation and separate unsealing sign-off. No model weights or hyperparameters may be re-tuned between Tier 1 and Tier 2.
>
> **SEPARATION NOTICE:** This protocol governs **5-day cross-sectional ranking (`XTAI-FM V3`, horizon `H=5`)** exclusively. It is registered separately from `kronos_paper/reproducibility/NEXT_HOLDOUT.md`, which governs the T+1 date-shared masking study; the two protocols and their holdout statistics must never be pooled or conflated.

---

## 1. Pre-Lock Requirements (Must Complete Before Breaking the Seal)

Before reading any OHLC, return, or label column on sessions `> 2026-09-24`, the author and independent Auditor must jointly approve and commit an immutable lock bundle containing:

1. **Code & Protocol Identity:** Exact git commit SHA on `codex/xtai-fm-v3-research` (or release tag), `v3_2_protocol.json` SHA-256 (`fdd55396a56c531be4aecb3adbc5eb1441e994f54790c4d5fa56a91c4e853623`), and this signed protocol file SHA-256.
2. **Frozen Model Weights & Preprocessing Artifacts:** Exact SHA-256 hashes of all trained checkpoints (`.pt` / `.txt` / `.safetensors`), train-only feature standardizers, quantile bin edges, target scalers, Kronos-base/Tokenizer weights, and (for the separately-labeled ensemble diagnostic only) validation-locked blend weights.
3. **Frozen Candidate Roster (Fixed Prior to Unsealing):**
   - **Primary single-model candidate (Track `A_ohlcva`):** Validation-locked `v32_winner` (3-seed equal-weight mean over seeds `7, 19, 37`; individual seed forecasts also archived).
   - **Pre-registered comparators (all Track `A_ohlcva`):**
     - `r1_date_ranking` (V3.1 single-stock SSM with pairwise ranking loss, 3-seed mean)
     - `lgbm_selected` (validation-locked LightGBM strong tabular baseline, 3-seed mean)
     - `kronos_rank_ft` (equal-objective Kronos-base LoRA `r=8` ranking fine-tune, 3-seed mean)
     - `kronos_zs_32d_5s` (zero-shot Kronos-base, 32-bar lookback, 5 samples; genuine multi-sample paths only — zero copied quantiles)
     - `dlinear_rank` and `patchtst_rank` (equal-objective standard academic sequence baselines, 3-seed mean)
     - Simple causal anchors: `reversal20`, `lowvol20`, `reversal1`, `reversal5`, and `prev_close_flat` (error baseline only; explicitly flagged no valid RankIC)
   - **Separately-labeled ensemble diagnostic (NEVER counted as a single-model win):** `v32_lgbm_orthogonal_fusion` (validation-locked convex blend weight).
4. **Frozen Universe Membership:** Fixed strictly as-of the pre-holdout anchor (`<= 2026-09-24`) with zero lookahead or post-holdout survivorship filtering:
   - Primary reproducible panel: `panel_512_fixed` (`universe_as_of = 2019-12-31`, 475 active stocks at `2026-09-24`)
   - Expanded A-share panel: `expanded_1500_asof` (`universe_as_of = 2022-12-30`, seed 83) and/or full point-in-time A-share (`00/30/60/68`) universe observable on or before `2026-09-24`.

---

## 2. Metadata-Only Local Availability Inventory (Post-`2026-09-24`)

The table below was produced strictly from `(code, date)` metadata columns on `2026-12-18` with **zero price/return/label reads**:

| Local Archive Path (Read-Only Main Repo) | Post-`2026-09-24` Date Span | Exchange Sessions | Realizable `H=5` Origins | Unique Codes | Post-`2026-09-24` Rows | Notes |
|---|---|---:|---:|---:|---:|---|
| `tmp/daily_prepared_full_20261016_adjusted_consistent.parquet` | `2026-09-28 .. 2026-10-16` | 10 | 5 | 5,571 | 55,602 | Ends `2026-10-16` (too short alone; QFQ snapshot `2026-10-16`) |
| `tmp/daily_k_forecast_v2/history_2016_20261016_512_sample.parquet` | `2026-09-28 .. 2026-10-16` | 10 | 5 | 475 | 4,739 | Subset of 512 fixed universe through `2026-10-16` |
| `data/run03_rolling_inputs/through_20261119/daily_history.parquet` | `2026-09-28 .. 2026-11-19` | 34 | 29 | 5,225 | 177,324 | Includes native `upper_limit_raw` / `lower_limit_raw` from `2026-10-08` |
| `data/run03_rolling_inputs/through_20261217/daily_history.parquet` | `2026-09-28 .. 2026-12-17` | 54 | 49 | 5,227 | 281,696 | Latest local rolling daily snapshot (`2026-04-01 .. 2026-12-17`) |

**Key Data-Continuity & Window Observations:**

- **Single Consistent Feed Requirement:** Because `daily_prepared_full_20261016` and `rolling_daily_history` carry different QFQ snapshot dates (460 overlapping rows differed by `> 10 bp` in our V3.0 data audit due to Oct–Nov corporate actions), the prospective holdout run MUST read a single consistent rolling daily history (e.g., `rolling_daily_history` starting `2026-04-01`, which already supplies `> 120` warm-up trading sessions before `2026-09-28` for both `lookback=32` and `lookback=120`) rather than splicing two differently adjusted snapshots mid-window.
- **120-Session Sample-Size Requirement:** As of `2026-12-17`, only **49** `H=5` origins (`2026-09-28 .. 2026-12-10`) exist on local disk. Reaching the preregistered **120 consecutive eligible exchange sessions** target requires **71 additional future exchange sessions** beyond `2026-12-17`. Before unsealing, the human approver must explicitly choose ONE option:
  - **Option A (Recommended — Single 120-Session Lock):** Keep `2026-09-28 .. 2026-12-17` sealed until 120 consecutive `H=5` origins (`125` exchange sessions post-`2026-09-24`) are accumulated, then run one single unsealing evaluation with zero interim peeks.
  - **Option B (Two-Tier Sealed Lock):** Pre-register both **Tier 1 (Sealed Archive Window: 49 H5 origins `2026-09-28 .. 2026-12-10`)** as an immediate out-of-time check AND **Tier 2 (Pure Live Forward Window: 120 consecutive sessions starting strictly after lock approval)**, evaluated separately without re-tuning any model weights between Tier 1 and Tier 2.

---

## 3. Forecast Clock, As-Of Admission, and Missing-Data Rules

1. **Issuance Clock:** Every forecast for origin session `t` is generated strictly after the close of session `t` (`<= 15:30 Asia/Shanghai`, after daily OHLCVA consolidation) and strictly before the open of session `t+1`. Issuance timestamp, input file SHA-256, and canonical prediction Parquet SHA-256 are logged before `t+1` opens (for live forward Tier 2) or strictly from `<= t` archived slices (for sealed Tier 1).
2. **Strictly As-Of-`t` Admission:** Eligibility at origin `t` depends exclusively on `<= t` data (valid bar at `t`, `segment_age >= lookback - 1`, zero cross-halt lookback windows). Subsequent suspension, delisting, or corporate action during `t+1 .. t+5` MUST NOT retroactively filter origin `t`.
3. **Explicit Coverage & Failure Accounting:** Always retain and report:
   - Total `as_of_t_eligible_rows`
   - `label_evaluable_rows` (consecutive valid exchange sessions `t+1 .. t+5`)
   - `missing_future_label_rows` (halts/delistings/end-of-window)
   - `missing_prediction_rows`, `constant_score_days`, and `days_below_min_stocks_30`
   - Never fill NaN with `0`, never retroactively patch failed forecasts, and never silently drop rows.
4. **Adjustment Revision Audit:** Record both `raw_close` and `price_factor` at issuance (`t`) and realization (`t+5`) so any ex-dividend/split corporate action within `[t, t+5]` is explicitly audited.

---

## 4. Primary Estimand, Confirmatory Contrasts, and Stopping Rule

1. **Unique Primary Metric:** Daily cross-sectional Spearman RankIC between fixed `score_primary` (`h5_pred_close_log_relative`) and realized 5-session close log-return `log(C[t+5] / C[t])` on the unified exchange calendar, averaged equally across all eligible dates (`min_stocks_per_day >= 30`, average-rank ties, flat returns included).
2. **Secondary Metrics (Descriptive & Diagnostic):**
   - `from_next_open = log(C[t+5] / O[t+1])` evaluated using the **exact same fixed `score_primary`** (diagnoses overnight-gap dependence)
   - `h1 .. h4` cumulative close RankIC
   - Direction probability (`h5_p_up`) RankIC and non-flat balanced accuracy (flat return count reported separately)
   - Close MAE / RMSE (pp), OHLC path MAE (pp), per-window OHLC path RankIC
   - Genuine 80% prediction interval coverage and width (pp) (NaN if a model does not emit genuine quantiles)
   - Daily partial rank correlation controlling for `reversal20` and `lowvol20` ranks
   - Monthly breakdown and per-seed `(7, 19, 37)` dispersion
3. **Pre-Registered Confirmatory Contrasts:**
   - **Primary Contrast 1:** `v32_winner - r1_date_ranking` (V3.2 cross-sectional/regime architecture vs V3.1 ranking SSM)
   - **Primary Contrast 2:** `v32_winner - lgbm_selected` (V3.2 single neural model vs strong tabular LightGBM)
   - **Primary Contrast 3:** `v32_winner - kronos_rank_ft` (equal-objective architecture vs ranking-finetuned Kronos-base)
   - **Secondary Holm-Bonferroni Family (`alpha = 0.05`):** `v32_winner` minus `{dlinear_rank, patchtst_rank, kronos_zs_32d_5s, reversal20, lowvol20}`.
   - **Ensemble Diagnostic (Separate Section Only):** `v32_lgbm_orthogonal_fusion` vs `v32_winner` and vs `lgbm_selected`.
4. **Paired Statistical Inference:** Complete daily cross-sections paired on exact common keys; contiguous moving date-block percentile bootstrap with **primary block = 10 sessions**, sensitivity blocks = **5 and 20 sessions**, **5,000 resamples**, **seed = 739**. Never concatenate non-contiguous intervals.
5. **Fixed Stopping Rule:** Run strictly for the preregistered horizon (**120 consecutive eligible exchange sessions** under Option A, or exact fixed Tier 1 + Tier 2 counts under Option B). Early stopping upon favorable interim RankIC or post-hoc extension upon unfavorable RankIC is strictly prohibited.

---

## 5. Promotion Gate & Execution-Replay Prerequisite

- **Statistical Holdout Gate:** The prospective holdout is deemed encouraging only if:
  1. The primary contrast (`v32_winner` vs pre-registered comparator) achieves a positive 95% 10-day moving-block CI lower bound (`> 0`),
  2. `from_next_open` RankIC remains positive and materially aligned with close-to-close RankIC (not purely an unexecutable overnight jump), and
  3. No catastrophic cross-month or single-seed collapse occurs relative to `reversal20`, `lowvol20`, or `lgbm_selected`.
- **Mandatory Execution-Replay Gate (Separate Authorization Required):** Even upon passing the statistical prospective holdout, **zero live capital deployment, broker integration, or model promotion** is allowed. Any trading evaluation must be commissioned as a separate phase incorporating native limit-up/limit-down unfillability (`upper_limit_raw` / `lower_limit_raw`), trading halts, T+1 settlement, turnover, stamp duty, commissions, and two-way tick/L1 slippage replay.
- **Negative/Null Outcome Rule:** If the prospective holdout yields null or negative incremental RankIC, publish the exact failure numbers verbatim and halt or redesign the modeling direction—never re-tune hyperparameters on the holdout window or dismiss negative evidence as an ad-hoc "regime shift."

---

## 6. Sign-Off Block

- **Author / Sponsor Approval (Option B — Tier 1 Only):** `APPROVED (2026-12-19) — One-shot zero-retuning evaluation of Tier 1 (2026-09-28 .. 2026-12-10, 49 H5 origins); Tier 2 (120 future sessions > 2026-12-17) strictly SEALED.`
- **Independent Auditor Sign-Off:** `V3.0/V3.1/V3.2 internal automated audit PASSED (55/55 pytest, 0 issues); External/Human Independent Auditor final review PENDING.`
- **Chosen Option (`Option A` vs `Option B`):** `Option B (Two-Tier Sealed Lock: Tier 1 = 49 H5 origins 2026-09-28..2026-12-10; Tier 2 = 120 future sessions > 2026-12-17, SEALED)`
- **Locked Milestone Commits (`codex/xtai-fm-v3-research`):**
  - `V3.0`: `495697ee685afba3a1b42f0a717b36959497282a`
  - `V3.1`: `9364391a797da903b3e1f5cba2ad036a6ffd2af5`
  - `V3.2`: `1921b17579afef350f94c499ff8650d30dda61bb`
- **Pre-Unseal Cryptographic Lock Digest (`locked_at_utc = 2026-12-19T02:48:41.680534+00:00`, `80` locked files, zero `>2026-09-24` OHLC/return reads):**
  - `tier1_lock_bundle_sha256`: `0b53945efc79761e67d390d2b1bff530173e9677ffc47232ddd62d1de7d2592d`
  - `tier1_lock_bundle.json` file SHA-256: `c7c11ff8cffe8bb24d75da10d7acab1a761d130cb829fe43c2dcc3883b1b7fd0`
  - Locked `v32_val_locked_winner`: `v32_cs_attn` (`panel_512_fixed` 3-fold val mean `0.117670`)
  - Locked `fold_2026` orthogonal fusion diagnostic weights (separate from single-model claims): `panel_512_fixed = (0.70 V3.2 / 0.30 LGBM)`, `expanded_1500_asof = (1.00 V3.2 / 0.00 LGBM)`
- **Tier 2 Unsealing Approval (`> 2026-12-17`, 120 sessions):** `SEALED — PENDING FUTURE ACCUMULATION & SEPARATE WRITTEN APPROVAL`
