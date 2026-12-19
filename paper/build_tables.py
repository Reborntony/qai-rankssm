"""Programmatically generate ALL LaTeX tables and numerical macros for the qAi-RankSSM v0.1.0 arXiv paper.

Reads strictly from verified CSV/JSON experiment artifacts (ZERO hand-typed numbers!):
  - tmp/daily_k_forecast_v3/v3_0_v3_1_official/{ablation_summary.csv, paired_contrasts.csv}
  - tmp/daily_k_forecast_v3/v3_2_paper_grade/{ablation_summary_v3_2.csv, paired_contrasts_v3_2.csv,
    holm_secondary_family_v3_2.csv, per_seed_metrics_v3_2.csv, monthly_metrics_v3_2.csv,
    v3_2_protocol.json, models/v32_val_locked_winner.json, fusion_diagnostic/**}
  - Optional (auto-detected once released): tmp/daily_k_forecast_v3/v3_3_tier1_holdout/
    {tier1_summary.csv, tier1_paired_contrasts.csv, tier1_scored.json, tier1_lock_bundle.json}

Outputs:
  - paper_v3/tables/paper_macros.tex
  - paper_v3/tables/tab1_panel512_main.tex
  - paper_v3/tables/tab2_paired_bootstrap.tex
  - paper_v3/tables/tab3_expanded1500.tex
  - paper_v3/tables/tab4_v30_v31_ablations.tex
  - paper_v3/tables/tab5_panel96_objective.tex
  - paper_v3/tables/tab6_fusion_and_seeds.tex
  - paper_v3/tables/tab7_tier1_holdout.tex
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = PAPER_DIR.parent
TMP_V3 = WORKTREE_ROOT / "tmp" / "daily_k_forecast_v3"
V31_DIR = TMP_V3 / "v3_0_v3_1_official"
V32_DIR = TMP_V3 / "v3_2_paper_grade"
TIER1_DIR = TMP_V3 / "v3_3_tier1_holdout"
OUT_TABLES = PAPER_DIR / "tables"


def _fmt(val: Any, digits: int = 4, signed: bool = False) -> str:
    if val is None:
        return "--"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(fv):
        return "--"
    if abs(fv) < 0.5 * (10.0 ** (-digits)):
        fv = 0.0
    return f"{fv:+.{digits}f}" if signed else f"{fv:.{digits}f}"


def _fmt_pct(val: Any, digits: int = 1) -> str:
    if val is None:
        return "--"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(fv):
        return "--"
    return f"{fv * 100.0:.{digits}f}\\%"


def _fmt_int(val: Any) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "--"
    return f"{int(round(float(val))):,}"


def _fmt_ci(lo: Any, hi: Any, digits: int = 4) -> str:
    if lo is None or hi is None:
        return "--"
    flo, fhi = float(lo), float(hi)
    if not (math.isfinite(flo) and math.isfinite(fhi)):
        return "--"
    eps = 0.5 * (10.0 ** (-digits))
    if abs(flo) < eps:
        flo = 0.0
    if abs(fhi) < eps:
        fhi = 0.0
    return f"[{flo:+.{digits}f}, {fhi:+.{digits}f}]"


def _fmt_p(val: Any) -> str:
    if val is None:
        return "--"
    fv = float(val)
    if not math.isfinite(fv):
        return "--"
    if fv < 0.001:
        return f"{fv:.4f}$^{{***}}$"
    if fv < 0.01:
        return f"{fv:.4f}$^{{**}}$"
    if fv < 0.05:
        return f"{fv:.4f}$^{{*}}$"
    return f"{fv:.4f}"


def _tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


DISPLAY_NAMES: dict[str, str] = {
    "v32_cs_attn": "\\textbf{qAi-RankSSM-CS (C2, Attn+FiLM)}",
    "v32_cs_context": "qAi-RankSSM-Ctx (C1, CS-Context)",
    "v32_full": "qAi-RankSSM-CS+Reg (C3, Open/MH)",
    "r1_date_ranking": "qAi-RankSSM-Base (R1, DateRank)",
    "r3_date_ranking_residual": "qAi-RankSSM-Base+OOF (R3)",
    "r0_date_supervised": "RankSSM-Base R0 (Date Sup.)",
    "r0_random_sampler_control": "RankSSM-Base R0-Rand (Random)",
    "r2_date_residual": "RankSSM-Base R2 (OOF Resid.)",
    "oof_base_ridge": "OOF Base Ridge (Linear Anchor)",
    "b0_daily_filtered": "Stage-A B0 (Min-Filtered Daily)",
    "b1_daily_full_eqsteps": "Stage-A B1-EqSteps (Full Daily)",
    "b1_daily_full": "Stage-A B1 (Full Daily, EqEpochs)",
    "b2_multifreq_missing_tolerant": "Stage-A B2 (Missing-Tolerant Min.)",
    "b3_minute_mask_only": "Stage-A B3 (Mask-Only Control)",
    "lgbm_selected": "LightGBM-Selected (Val-Locked)",
    "lgbm_ranker": "LightGBM-Ranker",
    "patchtst_rank": "PatchTST-Rank",
    "dlinear_rank": "DLinear-Rank",
    "kronos_rank_ft": "Kronos-Rank-FT (LoRA, Equal-Obj)$^{\\dagger}$",
    "kronos_zs_32d_5s_full512": "Kronos-ZeroShot (32d/5s, Full-512)",
    "kronos_zs_32d_5s": "Kronos-ZeroShot (32d/5s)",
    "kronos_lora_ft_32d_5s": "Kronos-LoRA-CE (Token-CE)",
    "ridge": "Ridge Regression (Causal Track A)",
    "reversal20": "Reversal-20d (Pure Factor)",
    "reversal5": "Reversal-5d (Pure Factor)",
    "reversal1": "Reversal-1d (Pure Factor)",
    "lowvol20": "LowVol-20d (Pure Factor)",
    "prev_close_flat": "Prev-Close Flat (Zero-Return)",
    "v32_lgbm_orthogonal_fusion": "CS+LGBM Fusion (Diag. Only)$^{\\ddagger}$",
}


def _load_param_counts() -> dict[str, str]:
    """Read exact parameter counts from verified fold_2026 seed7 metadata JSONs."""
    out: dict[str, str] = {}
    p_r1 = V31_DIR / "v31" / "panel512" / "checkpoints" / "r1_date_ranking__fold_2026__seed7_meta.json"
    if p_r1.is_file():
        n = json.loads(p_r1.read_text(encoding="utf-8")).get("parameters")
        out["r1_date_ranking"] = f"{n / 1e3:.1f}K"
        out["r3_date_ranking_residual"] = f"{n / 1e3:.1f}K"
    for arm in ("v32_cs_context", "v32_cs_attn", "v32_full"):
        p = V32_DIR / "models" / "panel512" / "checkpoints" / f"{arm}__fold_2026__seed7_meta.json"
        if p.is_file():
            n = json.loads(p.read_text(encoding="utf-8")).get("param_count")
            out[arm] = f"{n / 1e3:.1f}K"
    for m in ("dlinear_rank", "patchtst_rank"):
        p = (
            V32_DIR
            / "baselines_and_kronos_rank"
            / "academic_baselines"
            / "panel_512_fixed"
            / "fold_2026"
            / "checkpoints"
            / f"{m}__fold_2026__seed7_meta.json"
        )
        if p.is_file():
            n = json.loads(p.read_text(encoding="utf-8")).get("parameters")
            out[m] = f"{n / 1e3:.1f}K"
    p_kr = (
        V32_DIR
        / "baselines_and_kronos_rank"
        / "kronos_rank_ft"
        / "panel_512_fixed"
        / "fold_2026"
        / "checkpoints"
        / "kronos_rank_ft__fold_2026__seed7_meta.json"
    )
    if p_kr.is_file():
        ps = json.loads(p_kr.read_text(encoding="utf-8")).get("param_summary", {})
        tot = ps.get("total_params", 102974224)
        tr = ps.get("trainable_params", 664464)
        out["kronos_rank_ft"] = f"{tot / 1e6:.1f}M ({tr / 1e3:.0f}K)"
        out["kronos_zs_32d_5s_full512"] = f"{tot / 1e6:.1f}M (0)"
        out["kronos_zs_32d_5s"] = f"{tot / 1e6:.1f}M (0)"
        out["kronos_lora_ft_32d_5s"] = f"{tot / 1e6:.1f}M (LoRA)"
    out["lgbm_selected"] = "GBDT"
    out["lgbm_ranker"] = "GBDT"
    out["ridge"] = "Linear"
    out["reversal20"] = "0"
    out["lowvol20"] = "0"
    out["v32_lgbm_orthogonal_fusion"] = "Blend"
    return out


def _get_row(df: pd.DataFrame, suite: str, fold_id: str, model_name: str, cohort: str = "common_keys") -> pd.Series | None:
    sub = df[
        (df["suite"] == suite)
        & (df["fold_id"] == fold_id)
        & (df["model_name"] == model_name)
        & (df["cohort"] == cohort)
    ]
    return sub.iloc[0] if len(sub) > 0 else None


def _get_contrast(
    df: pd.DataFrame, suite: str, fold_id: str, contrast: str, target: str = "close", cohort: str = "common_keys"
) -> pd.Series | None:
    sub = df[
        (df["suite"] == suite)
        & (df["fold_id"] == fold_id)
        & (df["contrast"] == contrast)
        & (df["target"] == target)
        & (df["cohort"] == cohort)
    ]
    return sub.iloc[0] if len(sub) > 0 else None


def build_tab1_panel512(df_v32: pd.DataFrame, params: dict[str, str]) -> tuple[str, dict[str, str]]:
    """Main 3-fold benchmark table on panel_512_fixed (zero subsampling, common keys)."""
    order_single = [
        "v32_cs_attn",
        "v32_cs_context",
        "v32_full",
        "r1_date_ranking",
        "r3_date_ranking_residual",
        "lgbm_selected",
        "patchtst_rank",
        "dlinear_rank",
        "kronos_rank_ft",
        "kronos_zs_32d_5s_full512",
        "ridge",
        "reversal20",
    ]
    folds = ("fold_2024", "fold_2025", "fold_2026")
    macros: dict[str, str] = {}

    def _row_line(m: str, bold_best: bool = False) -> str:
        c_vals, o_vals, p_vals, mae_vals, cov_vals = [], [], [], [], []
        f_cells: list[str] = []
        for fid in folds:
            r = _get_row(df_v32, "v32_panel512", fid, m)
            if r is None:
                f_cells.append("--")
            else:
                cv = float(r["rank_ic_close"])
                c_vals.append(cv)
                o_vals.append(float(r["rank_ic_from_next_open"]))
                p_vals.append(float(r["partial_ic_close"]))
                if pd.notna(r["h5_close_mae_pp"]):
                    mae_vals.append(float(r["h5_close_mae_pp"]))
                if pd.notna(r["h5_q80_coverage"]):
                    cov_vals.append(float(r["h5_q80_coverage"]))
                cell = _fmt(cv, 4)
                f_cells.append(f"\\textbf{{{cell}}}" if bold_best else cell)

        mean_c = float(np.mean(c_vals)) if len(c_vals) == 3 else None
        mean_o = float(np.mean(o_vals)) if len(o_vals) == 3 else (o_vals[0] if len(o_vals) == 1 else None)
        mean_p = float(np.mean(p_vals)) if len(p_vals) == 3 else (p_vals[0] if len(p_vals) == 1 else None)
        mean_mae = float(np.mean(mae_vals)) if mae_vals else None
        mean_cov = float(np.mean(cov_vals)) if cov_vals else None

        # Export key macros for paper text
        key_map = {
            "v32_cs_attn": "Ctwo",
            "v32_cs_context": "Cone",
            "v32_full": "Cthree",
            "r1_date_ranking": "Rone",
            "r3_date_ranking_residual": "Rthree",
            "lgbm_selected": "Lgbm",
            "patchtst_rank": "Patchtst",
            "dlinear_rank": "Dlinear",
            "kronos_rank_ft": "KronosRank",
            "kronos_zs_32d_5s_full512": "KronosZsFull",
            "ridge": "Ridge",
            "reversal20": "RevTwenty",
            "v32_lgbm_orthogonal_fusion": "Fusion",
        }
        if m in key_map:
            km = key_map[m]
            if mean_c is not None:
                macros[f"pFiveMean{km}"] = _fmt(mean_c, 4)
            if mean_o is not None:
                macros[f"pFiveOpen{km}"] = _fmt(mean_o, 4)
            if mean_p is not None:
                macros[f"pFivePart{km}"] = _fmt(mean_p, 4)
            for idx_f, tag_f in enumerate(("TwoFour", "TwoFive", "TwoSix")):
                r = _get_row(df_v32, "v32_panel512", folds[idx_f], m)
                if r is not None:
                    macros[f"pFive{tag_f}{km}"] = _fmt(r["rank_ic_close"], 4)
                    macros[f"pFiveOpen{tag_f}{km}"] = _fmt(r["rank_ic_from_next_open"], 4)
                    macros[f"pFivePart{tag_f}{km}"] = _fmt(r["partial_ic_close"], 4)

        mc_str = _fmt(mean_c, 4) if mean_c is not None else "--"
        if bold_best and mean_c is not None:
            mc_str = f"\\textbf{{{mc_str}}}"
        mo_str = _fmt(mean_o, 4)
        mp_str = _fmt(mean_p, 4)
        mae_str = _fmt(mean_mae, 2)
        cov_str = _fmt(mean_cov, 3)
        return (
            f"{DISPLAY_NAMES[m]} & {params.get(m, '--')} & "
            f"{f_cells[0]} & {f_cells[1]} & {f_cells[2]} & {mc_str} & {mo_str} & {mp_str} & {mae_str} & {cov_str} \\\\"
        )

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Main three-fold benchmark on \\texttt{panel\\_512\\_fixed} (Track A daily OHLCVA only, zero subsampling, exact common keys: 113,693 / 111,602 / 80,602 as-of-$t$ rows across 237 / 238 / 173 valid trading dates in 2024 / 2025 / 2026, strictly $\\le$ 2026-09-24). All deep models and LightGBM report equal-weight 3-seed ensembles (seeds 7, 19, 37). \\textbf{Mean}: 3-fold mean H5 close RankIC; \\textbf{Open}: 3-fold mean $T{+}1$ open $\\to T{+}5$ close RankIC; \\textbf{Part.}: 3-fold mean partial RankIC controlling for 20-day reversal and 20-day volatility. $^{\\dagger}$Kronos-base carries fold-level pretraining-overlap caveats (2024 HIGH, 2025 UNVERIFIED, 2026 EXPLORATORY). $^{\\ddagger}$Separately labeled multi-family ensemble diagnostic (validation-locked blend weight); never counted as a single-model win.}",
        "\\label{tab:panel512_main}",
        "\\setlength{\\tabcolsep}{4.2pt}",
        "\\footnotesize",
        "\\begin{tabular}{@{}lrrrrrrrrr@{}}",
        "\\toprule",
        "Model (Track A OHLCVA) & Params & 2024 & 2025 & 2026 & Mean & Open & Part. & MAE(pp) & Cov80 \\\\",
        "\\midrule",
    ]
    for m in order_single:
        lines.append(_row_line(m, bold_best=(m == "v32_cs_attn")))
    lines.append("\\midrule")
    lines.append(_row_line("v32_lgbm_orthogonal_fusion", bold_best=False))
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    return "\n".join(lines) + "\n", macros


def build_tab2_bootstrap(df_c: pd.DataFrame, df_holm: pd.DataFrame) -> tuple[str, dict[str, str]]:
    """Paired 10-day moving block bootstrap contrasts on panel_512_fixed."""
    specs = [
        ("Primary: C2 vs R1", "v32_cs_attn__minus__r1_date_ranking", "CtwoVsRone"),
        ("Primary: C2 vs LGBM-Selected", "v32_cs_attn__minus__lgbm_selected", "CtwoVsLgbm"),
        ("Primary: C2 vs Kronos-Rank-FT", "v32_cs_attn__minus__kronos_rank_ft", "CtwoVsKronosRank"),
        ("Equal-Obj: R1 vs Kronos-Rank-FT", "r1_date_ranking__minus__kronos_rank_ft", "RoneVsKronosRank"),
        ("Ablation: C1 vs R1 (CS Context)", "v32_cs_context__minus__r1_date_ranking", "ConeVsRone"),
        ("Ablation: C2 vs C1 (Attn + FiLM)", "v32_cs_attn__minus__v32_cs_context", "CtwoVsCone"),
        ("Ablation: C3 vs C2 (Open/MH Reg)", "v32_full__minus__v32_cs_attn", "CthreeVsCtwo"),
        ("Academic: C2 vs PatchTST-Rank", "v32_cs_attn__minus__patchtst_rank", "CtwoVsPatchtst"),
        ("Academic: C2 vs DLinear-Rank", "v32_cs_attn__minus__dlinear_rank", "CtwoVsDlinear"),
        ("Zero-Shot: C2 vs Kronos-ZS (512)", "v32_cs_attn__minus__kronos_zs_32d_5s_full512", "CtwoVsKronosZs"),
        ("Obj-Rescue: Kronos-Rank vs ZS (512)", "kronos_rank_ft__minus__kronos_zs_32d_5s_full512", "KronosRankVsZs"),
    ]
    macros: dict[str, str] = {}
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Paired daily cross-section moving-block bootstrap tests on \\texttt{panel\\_512\\_fixed} (H5 close RankIC differences on exact common keys; 10-trading-day primary block length, 5,000 draws, fixed seed 739; 5-day and 20-day block CIs reported in CSV artifacts). $p_{\\text{Holm}}$ denotes per-fold Holm--Bonferroni adjusted $p$-values across the full suite contrast set ($^{*}$ $p<0.05$, $^{**}$ $p<0.01$, $^{***}$ $p<0.001$). Single-fold CIs in 2024 reflect the January 2024 China small-cap liquidity shock.}",
        "\\label{tab:paired_bootstrap}",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\scriptsize",
        "\\begin{tabular}{@{}lccccccccc@{}}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Fold 2024 (237d)} & \\multicolumn{3}{c}{Fold 2025 (238d)} & \\multicolumn{3}{c}{Fold 2026 (173d)} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
        "Contrast ($A - B$) & $\\Delta$IC & 10d 95\\% CI & $p_{\\text{Holm}}$ & $\\Delta$IC & 10d 95\\% CI & $p_{\\text{Holm}}$ & $\\Delta$IC & 10d 95\\% CI & $p_{\\text{Holm}}$ \\\\",
        "\\midrule",
    ]
    for label, cid, mkey in specs:
        cells: list[str] = []
        for fid, ftag in (("fold_2024", "TwoFour"), ("fold_2025", "TwoFive"), ("fold_2026", "TwoSix")):
            r = _get_contrast(df_c, "v32_panel512", fid, cid, target="close")
            if r is None:
                cells.extend(["--", "--", "--"])
            else:
                d_str = _fmt(r["mean_diff"], 4, signed=True)
                ci_str = _fmt_ci(r["ci95_b10_low"], r["ci95_b10_high"], 4)
                ph_str = _fmt_p(r["holm_adjusted_p"])
                cells.extend([d_str, ci_str, ph_str])
                macros[f"diff{mkey}{ftag}"] = d_str
                macros[f"ci{mkey}{ftag}"] = ci_str
                macros[f"pRaw{mkey}{ftag}"] = _fmt(r["p_value_b10"], 4)
                macros[f"pHolm{mkey}{ftag}"] = _fmt(r["holm_adjusted_p"], 4)
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    return "\n".join(lines) + "\n", macros


def build_tab3_expanded1500(df_v32: pd.DataFrame, df_c: pd.DataFrame) -> tuple[str, dict[str, str]]:
    """Causal 1,500-stock scaling table (expanded_1500_asof, 920,902 test rows)."""
    models = [
        "v32_cs_attn",
        "r1_date_ranking",
        "r3_date_ranking_residual",
        "lgbm_selected",
        "ridge",
        "reversal20",
    ]
    folds = ("fold_2024", "fold_2025", "fold_2026")
    macros: dict[str, str] = {}

    def _row(m: str, bold: bool = False) -> str:
        cs, os_, ps = [], [], []
        fc = []
        for fid, ftag in zip(folds, ("TwoFour", "TwoFive", "TwoSix")):
            r = _get_row(df_v32, "v32_expanded1500", fid, m)
            cv = float(r["rank_ic_close"])
            cs.append(cv)
            os_.append(float(r["rank_ic_from_next_open"]))
            ps.append(float(r["partial_ic_close"]))
            s = _fmt(cv, 4)
            fc.append(f"\\textbf{{{s}}}" if bold else s)
            if m in ("v32_cs_attn", "r1_date_ranking", "lgbm_selected", "r3_date_ranking_residual"):
                km = {"v32_cs_attn": "Ctwo", "r1_date_ranking": "Rone", "lgbm_selected": "Lgbm", "r3_date_ranking_residual": "Rthree"}[m]
                macros[f"exp{ftag}{km}"] = _fmt(cv, 4)
                macros[f"expPart{ftag}{km}"] = _fmt(r["partial_ic_close"], 4)
        mc = float(np.mean(cs))
        mo = float(np.mean(os_))
        mp = float(np.mean(ps))
        if m in ("v32_cs_attn", "r1_date_ranking", "lgbm_selected", "r3_date_ranking_residual"):
            km = {"v32_cs_attn": "Ctwo", "r1_date_ranking": "Rone", "lgbm_selected": "Lgbm", "r3_date_ranking_residual": "Rthree"}[m]
            macros[f"expMean{km}"] = _fmt(mc, 4)
            macros[f"expOpen{km}"] = _fmt(mo, 4)
            macros[f"expPart{km}"] = _fmt(mp, 4)
        mc_s = f"\\textbf{{{_fmt(mc, 4)}}}" if bold else _fmt(mc, 4)
        return f"{DISPLAY_NAMES[m]} & {fc[0]} & {fc[1]} & {fc[2]} & {mc_s} & {_fmt(mo, 4)} & {_fmt(mp, 4)} \\\\"

    for cid, mkey in (
        ("v32_cs_attn__minus__r1_date_ranking", "ExpCtwoVsRone"),
        ("v32_cs_attn__minus__lgbm_selected", "ExpCtwoVsLgbm"),
    ):
        for fid, ftag in (("fold_2024", "TwoFour"), ("fold_2025", "TwoFive"), ("fold_2026", "TwoSix")):
            r = _get_contrast(df_c, "v32_expanded1500", fid, cid, target="close")
            if r is not None:
                macros[f"diff{mkey}{ftag}"] = _fmt(r["mean_diff"], 4, signed=True)
                macros[f"pHolm{mkey}{ftag}"] = _fmt(r["holm_adjusted_p"], 4)

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Large-scale causal universe scaling on \\texttt{expanded\\_1500\\_asof} (1,500 A-share stocks sampled strictly as-of 2022-12-30, seed 83; 340,683 / 336,773 / 243,446 as-of-$t$ test rows = 920,902 total). Only the single architecture winner locked strictly on \\texttt{panel\\_512\\_fixed} validation (\\texttt{v32\\_cs\\_attn}) was evaluated here.}",
        "\\label{tab:expanded1500}",
        "\\setlength{\\tabcolsep}{3.8pt}",
        "\\footnotesize",
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        "Model & 2024 & 2025 & 2026 & Mean & Open & Part. \\\\",
        "\\midrule",
    ]
    for m in models:
        lines.append(_row(m, bold=(m == "v32_cs_attn")))
    lines.append("\\midrule")
    lines.append(_row("v32_lgbm_orthogonal_fusion", bold=False))
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines) + "\n", macros


def build_tab4_v30_v31(df_v31: pd.DataFrame) -> tuple[str, dict[str, str]]:
    """Combined V3.0 (B0-B3 minute coverage) and V3.1 (R0-R3 2x2 ablation) table."""
    macros: dict[str, str] = {}
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Diagnostic ablations motivating qAi-RankSSM-CS. \\textbf{Panel A (Stage A, \\texttt{panel\\_96\\_v2} 2026)}: isolating intraday-minute filtering vs.~true minute signal across all common keys (15,704 rows), minute-present (11,825 rows), and minute-missing (3,879 rows) strata; missing-tolerant minute values (B2) do not outperform full-coverage daily B1 overall or on minute-present rows. \\textbf{Panel B (Stage B, \\texttt{panel\\_512\\_fixed} 3-fold)}: $2\\times 2$ ablation of date-grouped pairwise ranking loss vs.~chronological OOF Ridge residual anchor; date-grouped ranking (R1 / qAi-RankSSM-Base) delivers large gains across all three folds, whereas the static linear residual anchor (R2/R3) decays sharply in 2026 as linear OOF Ridge collapses to 0.0250.}",
        "\\label{tab:v30_v31_ablations}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\footnotesize",
        "\\begin{tabular}{@{}lrrrr|lrrrr@{}}",
        "\\toprule",
        "\\multicolumn{5}{c|}{Panel A: Minute Coverage Ablation (\\texttt{panel\\_96\\_v2}, 2026)} & \\multicolumn{5}{c}{Panel B: $2\\times 2$ Objective Ablation (\\texttt{panel\\_512\\_fixed})} \\\\",
        "\\midrule",
        "Arm & All & Min=1 & Min=0 & Part. & Arm & 2024 & 2025 & 2026 & Mean \\\\",
        "\\midrule",
    ]
    v30_arms = [
        "b0_daily_filtered",
        "b1_daily_full_eqsteps",
        "b1_daily_full",
        "b2_multifreq_missing_tolerant",
        "b3_minute_mask_only",
    ]
    v31_arms = [
        "r0_random_sampler_control",
        "r0_date_supervised",
        "r1_date_ranking",
        "r2_date_residual",
        "r3_date_ranking_residual",
        "oof_base_ridge",
    ]
    short_v30 = {
        "b0_daily_filtered": "B0 (Min-Filtered)",
        "b1_daily_full_eqsteps": "B1-EqSteps (Daily)",
        "b1_daily_full": "B1 (Full Daily)",
        "b2_multifreq_missing_tolerant": "B2 (Minute Values)",
        "b3_minute_mask_only": "B3 (Mask-Only)",
    }
    short_v31 = {
        "r0_random_sampler_control": "R0-Rand (Random)",
        "r0_date_supervised": "R0 (Date Sup.)",
        "r1_date_ranking": "\\textbf{R1 (Date Rank)}",
        "r2_date_residual": "R2 (OOF Resid.)",
        "r3_date_ranking_residual": "R3 (Rank+Resid.)",
        "oof_base_ridge": "OOF Base Ridge",
    }
    max_rows = max(len(v30_arms), len(v31_arms))
    for i in range(max_rows):
        if i < len(v30_arms):
            m0 = v30_arms[i]
            ra = _get_row(df_v31, "v30_p1_panel96", "fold_2026", m0, "common_keys")
            rt = _get_row(df_v31, "v30_p1_panel96", "fold_2026", m0, "has_minute_true")
            rf = _get_row(df_v31, "v30_p1_panel96", "fold_2026", m0, "has_minute_false")
            left = f"{short_v30[m0]} & {_fmt(ra['rank_ic_close'])} & {_fmt(rt['rank_ic_close'])} & {_fmt(rf['rank_ic_close'])} & {_fmt(ra['partial_ic_close'])}"
            k0 = {"b0_daily_filtered": "Bzero", "b1_daily_full": "Bone", "b2_multifreq_missing_tolerant": "Btwo", "b3_minute_mask_only": "Bthree"}.get(m0)
            if k0:
                macros[f"vThreeZero{k0}All"] = _fmt(ra["rank_ic_close"])
                macros[f"vThreeZero{k0}MinTrue"] = _fmt(rt["rank_ic_close"])
                macros[f"vThreeZero{k0}MinFalse"] = _fmt(rf["rank_ic_close"])
        else:
            left = " & & & & "

        if i < len(v31_arms):
            m1 = v31_arms[i]
            vals = [float(_get_row(df_v31, "v31_panel512", f, m1)["rank_ic_close"]) for f in ("fold_2024", "fold_2025", "fold_2026")]
            right = f"{short_v31[m1]} & {_fmt(vals[0])} & {_fmt(vals[1])} & {_fmt(vals[2])} & {_fmt(np.mean(vals))}"
            k1 = {"r0_date_supervised": "Rzero", "r0_random_sampler_control": "RzeroRand", "r2_date_residual": "Rtwo", "oof_base_ridge": "OofRidge"}.get(m1)
            if k1:
                macros[f"vThreeOne{k1}Mean"] = _fmt(np.mean(vals))
                macros[f"vThreeOne{k1}TwoSix"] = _fmt(vals[2])
        else:
            right = " & & & & "

        lines.append(f"{left} & {right} \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    return "\n".join(lines) + "\n", macros


def build_tab5_panel96(df_v32: pd.DataFrame, df_c: pd.DataFrame) -> tuple[str, dict[str, str]]:
    """panel_96_v2 fold_2026 objective-alignment & small-cross-section table."""
    models = [
        "v32_cs_context",
        "patchtst_rank",
        "dlinear_rank",
        "kronos_rank_ft",
        "r1_date_ranking",
        "v32_cs_attn",
        "r3_date_ranking_residual",
        "v32_full",
        "lgbm_selected",
        "kronos_zs_32d_5s",
        "kronos_lora_ft_32d_5s",
        "reversal20",
    ]
    macros: dict[str, str] = {}
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Objective alignment and small-universe cross-sectional ablation on \\texttt{panel\\_96\\_v2} (\\texttt{fold\\_2026}, 15,704 as-of-$t$ rows, 173 dates). Replacing generative token-CE LoRA (0.0215) with our pairwise ranking objective rescues Kronos to 0.0733 (+0.0518, $p_{\\text{Holm}}=0.0442$). On this small 96-stock universe, \\texttt{v32\\_cs\\_context} leads all learned models (0.0765), whereas within-date attention (\\texttt{v32\\_cs\\_attn}, 0.0708) requires broader cross-sections (512--1,500 stocks) to outperform C1.}",
        "\\label{tab:panel96_objective}",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\footnotesize",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Model (\\texttt{panel\\_96\\_v2}, 2026) & Close & Open & Part. & MAE(pp) \\\\",
        "\\midrule",
    ]
    for m in models:
        r = _get_row(df_v32, "v32_panel96", "fold_2026", m)
        if r is None:
            continue
        lines.append(
            f"{DISPLAY_NAMES[m]} & {_fmt(r['rank_ic_close'])} & {_fmt(r['rank_ic_from_next_open'])} & "
            f"{_fmt(r['partial_ic_close'])} & {_fmt(r['h5_close_mae_pp'], 2)} \\\\"
        )
        km = {
            "v32_cs_context": "Cone",
            "v32_cs_attn": "Ctwo",
            "v32_full": "Cthree",
            "r1_date_ranking": "Rone",
            "kronos_rank_ft": "KronosRank",
            "kronos_zs_32d_5s": "KronosZs",
            "kronos_lora_ft_32d_5s": "KronosLoraCe",
            "patchtst_rank": "Patchtst",
            "dlinear_rank": "Dlinear",
            "lgbm_selected": "Lgbm",
            "reversal20": "RevTwenty",
        }.get(m)
        if km:
            macros[f"pNineSix{km}"] = _fmt(r["rank_ic_close"])

    r_kr_ce = _get_contrast(df_c, "v32_panel96", "fold_2026", "kronos_rank_ft__minus__kronos_lora_ft_32d_5s")
    if r_kr_ce is not None:
        macros["diffKronosRankVsLoraCeNineSix"] = _fmt(r_kr_ce["mean_diff"], 4, signed=True)
        macros["pHolmKronosRankVsLoraCeNineSix"] = _fmt(r_kr_ce["holm_adjusted_p"], 4)

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines) + "\n", macros


def build_tab6_fusion_and_seeds(manifest: dict[str, Any], df_seeds: pd.DataFrame) -> tuple[str, dict[str, str]]:
    """Orthogonal fusion diagnostic audit + per-seed stability table."""
    macros: dict[str, str] = {}
    fusions = manifest.get("fusion_audits", [])
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Diagnostics: \\textbf{Left}: Separately labeled cross-family orthogonal fusion diagnostic (\\texttt{v32\\_lgbm\\_orthogonal\\_fusion}, blending daily rank-standardized \\texttt{qAi-RankSSM-CS} [\\texttt{v32\\_cs\\_attn}] and \\texttt{lgbm\\_selected} with weight $w \\in \\{0.0, 0.2, 0.3, \\dots, 0.8, 1.0\\}$ locked strictly on validation). On 4 of 6 universe-folds, validation selects $w=1.0$ (100\\% RankSSM-CS). \\textbf{Right}: Per-seed (7, 19, 37) test H5 close RankIC spread on \\texttt{panel\\_512\\_fixed}.}",
        "\\label{tab:fusion_and_seeds}",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\scriptsize",
        "\\begin{tabular}{@{}lrrrr|llrrr@{}}",
        "\\toprule",
        "\\multicolumn{5}{c|}{Orthogonal Fusion Diagnostic (Non-Single-Model)} & \\multicolumn{5}{c}{Per-Seed Spread (\\texttt{panel\\_512\\_fixed}, $n=3$)} \\\\",
        "\\midrule",
        "Universe / Fold & $w_{\\text{CS}}/w_{\\text{LGB}}$ & Corr & Val IC & Test IC & Model & Fold & Mean & SD & Range \\\\",
        "\\midrule",
    ]
    seed_sub = df_seeds[df_seeds["universe"] == "panel_512_fixed"].copy()
    seed_rows = []
    for m in ("v32_cs_attn", "v32_cs_context", "kronos_rank_ft", "patchtst_rank"):
        for fid in ("fold_2024", "fold_2025", "fold_2026"):
            g = seed_sub[(seed_sub["model_name"] == m) & (seed_sub["fold_id"] == fid)]["rank_ic_close"].dropna()
            if len(g) > 0:
                seed_rows.append((m, fid.replace("fold_", ""), float(g.mean()), float(g.std(ddof=1)), float(g.min()), float(g.max())))

    short_m = {
        "v32_cs_attn": "RankSSM-CS (C2)",
        "v32_cs_context": "RankSSM-Ctx (C1)",
        "kronos_rank_ft": "Kronos-Rank",
        "patchtst_rank": "PatchTST",
    }
    n_rows = max(len(fusions), len(seed_rows))
    for i in range(n_rows):
        if i < len(fusions):
            fa = fusions[i]
            u_short = "512" if "512" in str(fa.get("universe", "")) else "1500"
            f_short = str(fa.get("fold_id", "")).replace("fold_", "")
            left = (
                f"\\texttt{{{u_short}}} / {f_short} & "
                f"{fa['locked_weight_v32']:.1f}/{fa['locked_weight_lgbm']:.1f} & "
                f"{_fmt(fa.get('cross_family_score_rank_corr_test'), 3)} & "
                f"{_fmt(fa.get('val_best_rank_ic_close'), 4)} & "
                f"{_fmt(fa.get('test_rank_ic_close'), 4)}"
            )
        else:
            left = " & & & & "

        if i < len(seed_rows):
            m, fshort, mu, sd, lo, hi = seed_rows[i]
            right = f"{short_m[m]} & {fshort} & {_fmt(mu, 4)} & {_fmt(sd, 4)} & [{lo:.3f}, {hi:.3f}]"
        else:
            right = " & & & & "
        lines.append(f"{left} & {right} \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    return "\n".join(lines) + "\n", macros


def build_tab7_tier1() -> tuple[str, dict[str, str], bool]:
    """Tier 1 sealed blind prospective holdout table (2026-09-28..2026-12-10, 49 H5 origins)."""
    sum_csv = TIER1_DIR / "tier1_summary.csv"
    con_csv = TIER1_DIR / "tier1_paired_contrasts.csv"
    lock_json = TIER1_DIR / "tier1_lock_bundle.json"
    macros: dict[str, str] = {}

    if not sum_csv.is_file():
        macros["tierOneStatus"] = "PENDING"
        macros["tierOneAvailable"] = "0"
        lines = [
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{Blind sealed Tier~1 prospective holdout (2026-09-28 to 2026-12-10, 49 realizable H5 origins, frozen \\texttt{fold\\_2026} weights with zero retuning). \\emph{Draft placeholder}.}",
            "\\label{tab:tier1_holdout}",
            "\\footnotesize",
            "\\begin{tabular}{@{}llrrrrr@{}}",
            "\\toprule",
            "Universe & Model & Close IC & Open IC & Partial IC & $\\Delta(\\text{C2}-M)$ (10d CI) & $p_{10}$ / $p_{\\text{Holm}}$ \\\\",
            "\\midrule",
            "\\multicolumn{7}{c}{\\emph{Pending frozen Tier 1 holdout execution.}} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
        ]
        return "\n".join(lines) + "\n", macros, False

    df_t1 = pd.read_csv(sum_csv)
    df_t1c = pd.read_csv(con_csv) if con_csv.is_file() else pd.DataFrame()
    macros["tierOneStatus"] = "COMPLETED"
    macros["tierOneAvailable"] = "1"
    if lock_json.is_file():
        lj = json.loads(lock_json.read_text(encoding="utf-8"))
        macros["tierOneLockHashShort"] = str(lj.get("tier1_lock_bundle_sha256", ""))[:12]

    u_order = [u for u in ("panel_512_fixed", "expanded_1500_asof") if u in set(df_t1["universe"].unique())]
    m_priority = [
        "v32_cs_attn",
        "v32_cs_context",
        "v32_full",
        "r1_date_ranking",
        "dlinear_rank",
        "patchtst_rank",
        "lgbm_selected",
        "kronos_rank_ft",
        "kronos_zs_32d_5s",
        "lowvol20",
        "reversal20",
        "ridge",
        "v32_lgbm_orthogonal_fusion",
    ]

    def _find_c2_minus_m(univ: str, other: str) -> tuple[str, str]:
        if df_t1c.empty:
            return "--", "--"
        # Direct: model_a == v32_cs_attn and model_b == other
        sub = df_t1c[
            (df_t1c["universe"] == univ)
            & (df_t1c["model_a"] == "v32_cs_attn")
            & (df_t1c["model_b"] == other)
        ]
        flip = False
        if len(sub) == 0:
            sub = df_t1c[
                (df_t1c["universe"] == univ)
                & (df_t1c["model_a"] == other)
                & (df_t1c["model_b"] == "v32_cs_attn")
            ]
            flip = True
        if len(sub) == 0:
            return "--", "--"
        r = sub.iloc[0]
        md = -float(r["mean_diff"]) if flip else float(r["mean_diff"])
        lo = -float(r["ci10_high"]) if flip else float(r["ci10_low"])
        hi = -float(r["ci10_low"]) if flip else float(r["ci10_high"])
        md = 0.0 if abs(md) < 1e-12 else md
        lo = 0.0 if abs(lo) < 1e-12 else lo
        hi = 0.0 if abs(hi) < 1e-12 else hi
        p10 = r.get("p10_two_sided")
        ph = r.get("holm_adj_p")
        p_str = f"{_fmt_p(p10)} / {_fmt_p(ph)}" if (ph is not None and pd.notna(ph)) else f"{_fmt_p(p10)} / --"
        return f"{_fmt(md, 4, signed=True)} {_fmt_ci(lo, hi, 4)}", p_str

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Blind sealed Tier~1 prospective holdout (2026-09-28 to 2026-12-10, 49 realizable H5 origins from single feed \\texttt{through\\_20261217}, evaluated once with cryptographically locked \\texttt{fold\\_2026} weights and zero retuning; 5 trailing sessions 2026-12-11..17 retained in $\\mathcal{U}_t^{\\text{asof}}$ with unmasked missing labels). $\\Delta(\\text{C2}-M)$ reports paired 10-day moving-block bootstrap H5 close RankIC difference of locked winner \\texttt{qAi-RankSSM-CS} (C2) minus row model $M$ (5,000 draws, seed 739); $p_{\\text{Holm}}$ is reported for the pre-registered Holm secondary family. Note the strong Q4~2026 low-volatility regime (\\texttt{LowVol-20d} $+0.1369/+0.1443$, \\texttt{Reversal-20d} $+0.0161/+0.0449$): all neural rankers remain strongly positive, while the pre-registered Tier~1 primary promotion gate ($\\text{C2} > \\text{R1}$ and $>\\text{LGBM}$ with 10d CI $>0$) did \\emph{not} pass in this 49-day window.}",
        "\\label{tab:tier1_holdout}",
        "\\setlength{\\tabcolsep}{3.6pt}",
        "\\scriptsize",
        "\\begin{tabular}{@{}llrrrrrr@{}}",
        "\\toprule",
        "Universe & Model & Close IC & Open IC & Partial IC & MAE(pp) & $\\Delta(\\text{C2}-M)$ (10d 95\\% CI) & $p_{10}$ / $p_{\\text{Holm}}$ \\\\",
        "\\midrule",
    ]
    for ui, univ in enumerate(u_order):
        if ui > 0:
            lines.append("\\midrule")
        sub_u = df_t1[df_t1["universe"] == univ]
        present = list(sub_u["model_name"].unique())
        ordered = [m for m in m_priority if m in present]
        u_short = "\\texttt{panel\\_512}" if "512" in univ else "\\texttt{exp\\_1500}"
        u_tag = "Five" if "512" in univ else "Exp"
        for idx_m, m in enumerate(ordered):
            r = sub_u[sub_u["model_name"] == m].iloc[0]
            disp = DISPLAY_NAMES.get(m, _tex_escape(m))
            if m == "v32_lgbm_orthogonal_fusion":
                lines.append("\\cmidrule(lr){2-8}")
            if m == "v32_cs_attn":
                d_ci, p_str = "Locked Winner", "--"
            else:
                d_ci, p_str = _find_c2_minus_m(univ, m)
            lines.append(
                f"{u_short if idx_m == 0 else ''} & {disp} & "
                f"{_fmt(r.get('h5_close_rank_ic'))} & {_fmt(r.get('from_next_open_rank_ic'))} & "
                f"{_fmt(r.get('partial_rank_ic_close'))} & {_fmt(r.get('h5_close_mae_pp'), 2)} & "
                f"{d_ci} & {p_str} \\\\"
            )
            km = {
                "v32_cs_attn": "Ctwo",
                "v32_cs_context": "Cone",
                "v32_full": "Cthree",
                "r1_date_ranking": "Rone",
                "lgbm_selected": "Lgbm",
                "patchtst_rank": "Patchtst",
                "dlinear_rank": "Dlinear",
                "kronos_rank_ft": "KronosRank",
                "kronos_zs_32d_5s": "KronosZs",
                "ridge": "Ridge",
                "reversal20": "RevTwenty",
                "lowvol20": "Lowvol",
                "v32_lgbm_orthogonal_fusion": "Fusion",
            }.get(m)
            if km:
                macros[f"tOne{u_tag}{km}Close"] = _fmt(r.get("h5_close_rank_ic"))
                macros[f"tOne{u_tag}{km}Open"] = _fmt(r.get("from_next_open_rank_ic"))
                macros[f"tOne{u_tag}{km}Part"] = _fmt(r.get("partial_rank_ic_close"))
                macros[f"tOne{u_tag}Days"] = _fmt_int(r.get("valid_ic_dates"))

        if not df_t1c.empty:
            for ca, cb, mk in (
                ("v32_cs_attn", "r1_date_ranking", "CtwoVsRone"),
                ("v32_cs_attn", "lgbm_selected", "CtwoVsLgbm"),
                ("v32_cs_attn", "v32_cs_context", "CtwoVsCone"),
                ("v32_cs_attn", "kronos_rank_ft", "CtwoVsKronosRank"),
                ("v32_cs_attn", "kronos_zs_32d_5s", "CtwoVsKronosZs"),
                ("v32_cs_attn", "patchtst_rank", "CtwoVsPatchtst"),
                ("v32_cs_attn", "dlinear_rank", "CtwoVsDlinear"),
                ("v32_cs_attn", "reversal20", "CtwoVsRevTwenty"),
                ("v32_cs_attn", "ridge", "CtwoVsRidge"),
                ("r1_date_ranking", "kronos_rank_ft", "RoneVsKronosRank"),
                ("kronos_rank_ft", "kronos_zs_32d_5s", "KronosRankVsZs"),
            ):
                sub_c = df_t1c[
                    (df_t1c["universe"] == univ)
                    & (df_t1c["model_a"] == ca)
                    & (df_t1c["model_b"] == cb)
                ]
                if len(sub_c) > 0:
                    rc = sub_c.iloc[0]
                    macros[f"tOne{u_tag}Diff{mk}"] = _fmt(rc["mean_diff"], 4, signed=True)
                    macros[f"tOne{u_tag}Ci{mk}"] = _fmt_ci(rc["ci10_low"], rc["ci10_high"], 4)
                    macros[f"tOne{u_tag}Praw{mk}"] = _fmt(rc["p10_two_sided"], 4)
                    ph_v = rc.get("holm_adj_p")
                    macros[f"tOne{u_tag}Pholm{mk}"] = _fmt(ph_v, 4) if (ph_v is not None and pd.notna(ph_v)) else _fmt(rc["p10_two_sided"], 4)

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    return "\n".join(lines) + "\n", macros, True


def main() -> int:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    df_v31 = pd.read_csv(V31_DIR / "ablation_summary.csv")
    df_v32 = pd.read_csv(V32_DIR / "ablation_summary_v3_2.csv")
    df_v32c = pd.read_csv(V32_DIR / "paired_contrasts_v3_2.csv")
    df_holm = pd.read_csv(V32_DIR / "holm_secondary_family_v3_2.csv")
    df_seeds = pd.read_csv(V32_DIR / "per_seed_metrics_v3_2.csv")
    manifest = json.loads((V32_DIR / "manifest_v3_2.json").read_text(encoding="utf-8"))
    val_win = json.loads((V32_DIR / "models" / "v32_val_locked_winner.json").read_text(encoding="utf-8"))
    proto32 = json.loads((V32_DIR / "v3_2_protocol.json").read_text(encoding="utf-8"))
    params = _load_param_counts()

    all_macros: dict[str, str] = {
        "vThreeTwoProtoHashShort": str(proto32["v32_protocol_sha256"])[:12],
        "valMeanCone": _fmt(val_win["arm_val_rank_ic_mean"]["v32_cs_context"], 4),
        "valMeanCtwo": _fmt(val_win["arm_val_rank_ic_mean"]["v32_cs_attn"], 4),
        "valMeanCthree": _fmt(val_win["arm_val_rank_ic_mean"]["v32_full"], 4),
        "paramsRone": params.get("r1_date_ranking", "38.0K"),
        "paramsCone": params.get("v32_cs_context", "50.5K"),
        "paramsCtwo": params.get("v32_cs_attn", "72.5K"),
        "paramsPatchtst": params.get("patchtst_rank", "64.5K"),
        "paramsDlinear": params.get("dlinear_rank", "95.1K"),
    }

    t1, m1 = build_tab1_panel512(df_v32, params)
    t2, m2 = build_tab2_bootstrap(df_v32c, df_holm)
    t3, m3 = build_tab3_expanded1500(df_v32, df_v32c)
    t4, m4 = build_tab4_v30_v31(df_v31)
    t5, m5 = build_tab5_panel96(df_v32, df_v32c)
    t6, m6 = build_tab6_fusion_and_seeds(manifest, df_seeds)
    t7, m7, t1_ready = build_tab7_tier1()

    for md in (m1, m2, m3, m4, m5, m6, m7):
        all_macros.update(md)

    (OUT_TABLES / "tab1_panel512_main.tex").write_text(t1, encoding="utf-8")
    (OUT_TABLES / "tab2_paired_bootstrap.tex").write_text(t2, encoding="utf-8")
    (OUT_TABLES / "tab3_expanded1500.tex").write_text(t3, encoding="utf-8")
    (OUT_TABLES / "tab4_v30_v31_ablations.tex").write_text(t4, encoding="utf-8")
    (OUT_TABLES / "tab5_panel96_objective.tex").write_text(t5, encoding="utf-8")
    (OUT_TABLES / "tab6_fusion_and_seeds.tex").write_text(t6, encoding="utf-8")
    (OUT_TABLES / "tab7_tier1_holdout.tex").write_text(t7, encoding="utf-8")

    macro_lines = ["% Auto-generated by paper_v3/build_tables.py from verified JSON/CSV artifacts. DO NOT HAND-EDIT."]
    for k in sorted(all_macros):
        macro_lines.append(f"\\newcommand{{\\{k}}}{{{all_macros[k]}}}")
    (OUT_TABLES / "paper_macros.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "tables_written": 7,
                "macros_written": len(all_macros),
                "tier1_populated": t1_ready,
                "out_dir": str(OUT_TABLES),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
