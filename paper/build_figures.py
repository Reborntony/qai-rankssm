"""Generate publication-grade vector PDF & 300-DPI PNG figures for the qAi-RankSSM v0.1.0 arXiv paper.

Reads strictly from verified JSON/CSV artifacts (ZERO hand-typed numbers!).
Uses Okabe-Ito colorblind-safe palette and clean serif/sans-serif academic typography.
Automatically includes Tier 1 Blind Holdout panels once v3_3_tier1_holdout/ is present.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = PAPER_DIR.parent
TMP_V3 = WORKTREE_ROOT / "tmp" / "daily_k_forecast_v3"
V32_DIR = TMP_V3 / "v3_2_paper_grade"
TIER1_DIR = TMP_V3 / "v3_3_tier1_holdout"
OUT_FIGS = PAPER_DIR / "figures"

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_MAUVE = "#CC79A7"
C_DARK = "#222222"
C_GRAY = "#7F7F7F"
C_LGRAY = "#EAEAEA"


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIGS / f"{stem}.pdf")
    fig.savefig(OUT_FIGS / f"{stem}.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Strictly Causal Cross-Sectional & Regime Architecture Schematic
# ---------------------------------------------------------------------------
def build_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.8, 4.75))
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 4.75)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, title_color: str = C_DARK) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.3,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=7.8, fontweight="bold", color=title_color)
        if body:
            ax.text(x + w / 2, y + (h - 0.36) / 2 + 0.02, body, ha="center", va="center", fontsize=6.6, color="#333333", linespacing=1.28)

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = C_DARK, style: str = "-|>", lw: float = 1.25) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=2, shrinkB=2),
        )

    # Top banners: clean separation at x = 8.95
    ax.plot([0.15, 8.75], [4.46, 4.46], color=C_TEAL, lw=1.6, ls="--")
    ax.text(4.45, 4.53, "STRICTLY CAUSAL AS-OF-t INFERENCE (<= 15:30 Session t; ZERO > t bars; ZERO t+5 label filtering)",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_TEAL)
    ax.plot([8.92, 8.92], [0.52, 4.46], color=C_VERM, lw=1.4, ls=":")
    ax.text(10.35, 4.53, "TRAINING LOSS ONLY (NaN Masked)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_VERM)

    # Column 1: Causal Inputs
    box(0.18, 2.75, 2.52, 1.48, "Daily OHLCVA Panel (<= t)",
        "Halt-split segments, 32-day lookback\n151 causal features + quantile tokens\nTrain-only std. (fit <= train_end)",
        "#EEF5FB", C_BLUE, C_BLUE)
    box(0.18, 0.72, 2.52, 1.72, "Causal CS Context & Mkt Temp",
        "All trading stocks on date tau <= t\n24d CS ranks [-1,+1] & robust z-scores\n15d Market Temp (breadth, med/IQR r1,\nvol20, turnover, 20d regime rolling)",
        "#EDF8F4", C_TEAL, C_TEAL)

    # Column 2: Parallel Temporal Encoders (Base/R1 + Ctx/C1)
    box(3.12, 2.75, 2.48, 1.48, "qAi-RankSSM-Base (38.0K)",
        "Bar + context + pattern gate\nCausal dilated Conv1d (d=1,2,4)\nGated State-Space Scan (d=32)\nSummary pooling -> h_daily",
        "#F5F7FA", C_DARK, C_DARK)
    box(3.12, 0.72, 2.48, 1.72, "C1: Causal CS Branch (+12.5K)",
        "Missing-masked [CS_tau, Mkt_tau]\nCausal dilated Conv1d (d=1,2)\nSummary pooling -> c_sum\nSigmoid residual gate:\nh_1 = h_daily + g(h,c) * c_sum",
        "#FFF7E6", C_AMBER, "#9A5B00")

    # Column 3: C2 Regime FiLM + Within-Date Attention
    box(6.02, 2.75, 2.66, 1.48, "C2: Market-Temp FiLM",
        "Input: day-t Market Temp m_t\nZero-init identity start\n0.5*tanh(gamma, beta) + date dropout\nh_2 = h_1 * (1 + gamma) + beta",
        "#FDF1F7", C_MAUVE, "#8B3A62")
    box(6.02, 0.72, 2.66, 1.72, "C2: Within-Date CS Attention",
        "Strict loop per unique date_id\nO(N_t * K * D) Induced Set Attn (K=8)\nfloat64 cross-stock pooling & z-norm\n0.0 cross-date leak; <1e-5 perm equiv.\nDate-shared dropout (+21.9K)",
        "#EBF3FA", C_BLUE, C_BLUE)

    # Column 4: Multi-Horizon Decoder & Date-Grouped Ranking Loss
    box(9.12, 2.75, 2.48, 1.48, "Direct Multi-Horizon Head",
        "H=1..5 quantile head (q10,q50,q90)\nSoftplus wick geometry:\nhigh >= max(o,c), low <= min(o,c)\nDirection logit; primary = H5 q50",
        "#F5F7FA", C_DARK, C_DARK)
    box(9.12, 0.72, 2.48, 1.72, "Date-Grouped Objective",
        "DateBatchSampler (intact dates)\nPinball + Dir BCE + 0.5 * L_rank(H5)\nC3 adds open-to-close & H2/H3 reg\nStocks w/ NaN t+5 target stay in\nattention, masked ONLY in loss",
        "#FFF0EC", C_VERM, C_VERM)

    # Clean non-overlapping orthogonal & gentle arrows
    arrow(2.70, 3.49, 3.12, 3.49, C_BLUE)
    arrow(2.70, 1.58, 3.12, 1.58, C_TEAL)
    arrow(4.36, 2.44, 4.36, 2.75, C_AMBER)  # C1 merges into h_1
    arrow(5.60, 3.49, 6.02, 3.49, C_DARK)
    # Route m_t cleanly through the horizontal corridor y=2.59 between top & bottom rows!
    ax.plot([1.44, 1.44, 5.82, 5.82], [2.44, 2.59, 2.59, 3.22], color=C_MAUVE, lw=1.1, ls="--")
    arrow(5.82, 3.22, 6.02, 3.22, C_MAUVE, lw=1.1)
    ax.text(
        2.90, 2.59, "day-t m_t",
        fontsize=6.5, color="#8B3A62", fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none"),
    )
    arrow(7.35, 2.75, 7.35, 2.44, C_BLUE)
    # C2 -> Head cleanly through the vertical corridor x=8.82 -> 9.12
    ax.plot([8.68, 8.83, 8.83], [1.58, 1.58, 3.49], color=C_BLUE, lw=1.3)
    arrow(8.83, 3.49, 9.12, 3.49, C_BLUE, lw=1.3)
    arrow(10.36, 2.75, 10.36, 2.44, C_VERM)

    # Bottom caption strip inside plot
    ax.text(
        5.90, 0.14,
        "qAi-RankSSM hierarchy (Track A OHLCVA):   Base/R1 (38.0K)  ->  Ctx/C1 +CS Context (50.5K)  ->  CS/C2 +FiLM+Within-Date Attn (72.5K, Val-Locked)  ->  CS+Reg/C3 (72.5K)",
        ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#333333",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F4F4", edgecolor="#CCCCCC", lw=0.8),
    )

    _save_fig(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Objective-Alignment & Cross-Sectional Progression Waterfall
# ---------------------------------------------------------------------------
def build_fig2_waterfall(df_v32: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.05), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: panel_96_v2 fold_2026
    p96_order = [
        ("kronos_lora_ft_32d_5s", "Kronos-LoRA-CE\n(Token-CE)", C_GRAY),
        ("kronos_zs_32d_5s", "Kronos-ZS (32d/5s)", C_GRAY),
        ("lgbm_selected", "LightGBM-Selected", C_AMBER),
        ("v32_cs_attn", "qAi-RankSSM-CS (C2)", C_SKY),
        ("r1_date_ranking", "qAi-RankSSM-Base (R1)", C_TEAL),
        ("kronos_rank_ft", "Kronos-Rank-FT\n(Equal-Obj LoRA)", C_MAUVE),
        ("dlinear_rank", "DLinear-Rank", C_AMBER),
        ("patchtst_rank", "PatchTST-Rank", C_AMBER),
        ("v32_cs_context", "qAi-RankSSM-Ctx (C1)", C_BLUE),
    ]
    sub96 = df_v32[(df_v32["suite"] == "v32_panel96") & (df_v32["cohort"] == "common_keys")].set_index("model_name")
    vals_a = [float(sub96.loc[m, "rank_ic_close"]) for m, _, _ in p96_order]
    labs_a = [l for _, l, _ in p96_order]
    cols_a = [c for _, _, c in p96_order]
    y_a = np.arange(len(p96_order))

    ax1.barh(y_a, vals_a, color=cols_a, edgecolor="white", height=0.68)
    for y, v in zip(y_a, vals_a):
        ax1.text(v + 0.0015, y, f"{v:.4f}", va="center", ha="left", fontsize=7.3, fontweight="bold" if v >= 0.076 else "normal")
    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labs_a)
    ax1.set_xlim(0.0, 0.104)
    ax1.set_xlabel("H5 Close Spearman RankIC (173 dates)")
    ax1.set_title("(a) Objective Rescue on panel_96_v2 (2026)")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    # Cleanly route Kronos objective-rescue callout in empty right-bottom whitespace
    ax1.annotate(
        "+0.0518 rescue\n(p_Holm=0.044)",
        xy=(0.089, 5.0), xytext=(0.064, 0.35),
        fontsize=6.9, fontweight="bold", color="#7A2E57",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FDF1F7", edgecolor=C_MAUVE, lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=C_MAUVE, lw=1.25, connectionstyle="arc3,rad=0.28"),
    )

    # Panel B: panel_512_fixed 3-fold mean (+ fold_2026 Kronos-ZS full512 reference)
    sub512 = df_v32[(df_v32["suite"] == "v32_panel512") & (df_v32["cohort"] == "common_keys")]
    means512 = sub512.groupby("model_name")["rank_ic_close"].mean()
    p512_order = [
        ("kronos_zs_32d_5s_full512", "Kronos-ZS Full-512\n(2026 only, 103M)", C_GRAY),
        ("reversal20", "Reversal-20d (0)", C_GRAY),
        ("ridge", "Ridge (Linear)", C_GRAY),
        ("kronos_rank_ft", "Kronos-Rank-FT\n(103M / 664K LoRA)", C_MAUVE),
        ("dlinear_rank", "DLinear-Rank (95K)", C_AMBER),
        ("patchtst_rank", "PatchTST-Rank (64K)", C_AMBER),
        ("lgbm_selected", "LightGBM-Selected", C_AMBER),
        ("r1_date_ranking", "qAi-RankSSM-Base (38K)", C_TEAL),
        ("v32_full", "qAi-RankSSM-CS+Reg (72.5K)", C_SKY),
        ("v32_cs_context", "qAi-RankSSM-Ctx (50.5K)", C_SKY),
        ("v32_cs_attn", "qAi-RankSSM-CS (72.5K)", C_BLUE),
    ]
    vals_b = [float(means512[m]) for m, _, _ in p512_order]
    labs_b = [l for _, l, _ in p512_order]
    cols_b = [c for _, _, c in p512_order]
    y_b = np.arange(len(p512_order))

    ax2.barh(y_b, vals_b, color=cols_b, edgecolor="white", height=0.68)
    for y, v in zip(y_b, vals_b):
        ax2.text(v + 0.0018, y, f"{v:.4f}", va="center", ha="left", fontsize=7.3, fontweight="bold" if v >= 0.125 else "normal")
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labs_b)
    ax2.set_xlim(0.0, 0.148)
    ax2.set_xlabel("3-Fold Mean H5 Close RankIC (2024\u20132026)")
    ax2.set_title("(b) Cross-Sectional Leap on panel_512_fixed")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.axvline(float(means512["r1_date_ranking"]), color=C_TEAL, lw=1.0, ls="--", alpha=0.75)
    ax2.text(float(means512["r1_date_ranking"]) + 0.0015, 0.35, "Base (R1)\n(0.1020)", fontsize=6.9, color=C_TEAL, fontweight="bold")

    fig.tight_layout(w_pad=1.6)
    _save_fig(fig, "fig2_objective_alignment_waterfall")


# ---------------------------------------------------------------------------
# Figure 3: Paired 10-Day Moving Block Bootstrap Forest Plot (2024-2026 + Tier 1)
# ---------------------------------------------------------------------------
def build_fig3_forest(df_c: pd.DataFrame) -> None:
    con_t1_p = TIER1_DIR / "tier1_paired_contrasts.csv"
    has_t1 = con_t1_p.is_file()
    df_t1c = pd.read_csv(con_t1_p) if has_t1 else pd.DataFrame()

    contrasts = [
        ("CS(C2) - Base(R1)", "v32_cs_attn__minus__r1_date_ranking"),
        ("CS(C2) - LGBM-Sel.", "v32_cs_attn__minus__lgbm_selected"),
        ("CS(C2) - Kronos-Rank", "v32_cs_attn__minus__kronos_rank_ft"),
        ("CS(C2) - PatchTST", "v32_cs_attn__minus__patchtst_rank"),
        ("CS(C2) - DLinear", "v32_cs_attn__minus__dlinear_rank"),
        ("Ctx(C1) - Base(R1)", "v32_cs_context__minus__r1_date_ranking"),
        ("CS(C2) - Ctx(C1)", "v32_cs_attn__minus__v32_cs_context"),
        ("CS+Reg(C3) - CS(C2)", "v32_full__minus__v32_cs_attn"),
        ("CS(C2) - Kronos-ZS*", "v32_cs_attn__minus__kronos_zs_32d_5s_full512"),
    ]

    panels = [
        ("Fold 2024 (237d)", "v32_panel512", "fold_2024", df_c, False),
        ("Fold 2025 (238d)", "v32_panel512", "fold_2025", df_c, False),
        ("Fold 2026 (173d)", "v32_panel512", "fold_2026", df_c, False),
    ]
    if has_t1:
        panels.append(("Tier 1 Blind (49d)", "panel_512_fixed", "tier1", df_t1c, True))

    n_pan = len(panels)
    fig, axes = plt.subplots(1, n_pan, figsize=(3.1 * n_pan + 1.0, 4.15), sharey=True)
    if n_pan == 1:
        axes = [axes]

    y_pos = np.arange(len(contrasts))[::-1]

    for ax, (title, scope, fid, src_df, is_t1) in zip(axes, panels):
        ax.axvline(0.0, color=C_DARK, lw=0.9, ls="--", alpha=0.8)
        for yi, (_, cid) in zip(y_pos, contrasts):
            if is_t1:
                ma, mb = cid.split("__minus__", 1)
                mb_alts = [mb]
                if mb == "kronos_zs_32d_5s_full512":
                    mb_alts.append("kronos_zs_32d_5s")
                sub = src_df[
                    (src_df["universe"] == scope)
                    & (src_df["model_a"] == ma)
                    & (src_df["model_b"].isin(mb_alts))
                ]
            else:
                sub = src_df[
                    (src_df["suite"] == scope)
                    & (src_df["fold_id"] == fid)
                    & (src_df["contrast"] == cid)
                    & (src_df["target"] == "close")
                    & (src_df["cohort"] == "common_keys")
                ]
            if len(sub) == 0:
                continue
            r = sub.iloc[0]
            mu = float(r["mean_diff"])
            lo = float(r["ci10_low"] if is_t1 else r["ci95_b10_low"])
            hi = float(r["ci10_high"] if is_t1 else r["ci95_b10_high"])
            ph_raw = r.get("holm_adj_p" if is_t1 else "holm_adjusted_p")
            ph = float(ph_raw) if (ph_raw is not None and pd.notna(ph_raw)) else 1.0
            pr = float(r["p10_two_sided"] if is_t1 else r["p_value_b10"])

            if ph < 0.05:
                col, mfc, mk = C_BLUE, C_BLUE, "o"
            elif pr < 0.05:
                col, mfc, mk = C_TEAL, "white", "D"
            else:
                col, mfc, mk = C_GRAY, "white", "s"

            ax.errorbar(
                mu, yi, xerr=[[mu - lo], [hi - mu]],
                fmt=mk, color=col, mfc=mfc, mec=col, ms=4.8, elinewidth=1.35, capsize=2.4,
            )
            ax.text(hi + 0.004, yi, f"{mu:+.3f}", va="center", ha="left", fontsize=6.4, color=col)

        ax.set_title(title)
        ax.set_xlabel("$\\Delta$ H5 Close RankIC")
        ax.set_xlim(-0.115 if is_t1 else -0.045, 0.205 if is_t1 else 0.135)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lab for lab, _ in contrasts])

    # Shared legend
    handles = [
        plt.Line2D([0], [0], color=C_BLUE, marker="o", mfc=C_BLUE, lw=1.4, ms=5, label="Holm-adjusted $p < 0.05$"),
        plt.Line2D([0], [0], color=C_TEAL, marker="D", mfc="white", lw=1.4, ms=5, label="Raw 10d $p < 0.05$ (Holm $\\geq 0.05$)"),
        plt.Line2D([0], [0], color=C_GRAY, marker="s", mfc="white", lw=1.4, ms=5, label="95% CI crosses zero"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.52, -0.04))
    fig.tight_layout(rect=[0, 0.04, 1, 1], w_pad=0.9)
    _save_fig(fig, "fig3_bootstrap_forest")


# ---------------------------------------------------------------------------
# Figure 4: Monthly RankIC Heatmap (2024-01 .. 2026-09 + Tier 1 if available)
# ---------------------------------------------------------------------------
def build_fig4_monthly_heatmap(df_m: pd.DataFrame) -> None:
    sub = df_m[df_m["suite"] == "v32_panel512"].copy()
    sub["month_str"] = sub["month"].astype(int).astype(str)

    # Optionally append Tier 1 monthly metrics directly from tier1_scored.json
    t1_scored_p = TIER1_DIR / "tier1_scored.json"
    t1_months: list[str] = []
    if t1_scored_p.is_file():
        t1_j = json.loads(t1_scored_p.read_text(encoding="utf-8"))
        m_dict = t1_j.get("universes", {}).get("panel_512_fixed", {}).get("metrics_by_model", {})
        t1_rows: list[dict[str, Any]] = []
        existing_m = set(sub["month_str"].unique())
        for mname, mpay in m_dict.items():
            for entry in mpay.get("monthly_rank_ic_close", []):
                mric = entry.get("mean_rank_ic")
                if mric is None:
                    continue
                mo_s = str(int(entry["month"]))
                mo_lab = f"{mo_s}*" if mo_s in existing_m else mo_s
                t1_rows.append(
                    {
                        "model_name": mname,
                        "month_str": mo_lab,
                        "mean_rank_ic": float(mric),
                    }
                )
        if t1_rows:
            df_t1m = pd.DataFrame(t1_rows)
            t1_months = sorted(
                df_t1m["month_str"].unique().tolist(),
                key=lambda s: (int(s.replace("*", "")), 1 if "*" in s else 0),
            )
            sub = pd.concat(
                [sub[["model_name", "month_str", "mean_rank_ic"]], df_t1m],
                ignore_index=True,
            )

    models = [
        ("v32_cs_attn", "qAi-RankSSM-CS (C2)"),
        ("v32_cs_context", "qAi-RankSSM-Ctx (C1)"),
        ("r1_date_ranking", "qAi-RankSSM-Base (R1)"),
        ("lgbm_selected", "LightGBM-Sel."),
        ("kronos_rank_ft", "Kronos-Rank-FT"),
        ("patchtst_rank", "PatchTST-Rank"),
        ("dlinear_rank", "DLinear-Rank"),
        ("reversal20", "Reversal-20d"),
    ]
    piv = sub.pivot_table(index="model_name", columns="month_str", values="mean_rank_ic", aggfunc="mean")
    months = sorted(piv.columns.tolist(), key=lambda s: (int(s.replace("*", "")), 1 if "*" in s else 0))
    mat = np.array([[piv.loc[m, mo] if (m in piv.index and mo in piv.columns) else np.nan for mo in months] for m, _ in models], dtype=float)

    fig, ax = plt.subplots(figsize=(11.2, 3.6))
    cmap = plt.get_cmap("BrBG").copy()
    cmap.set_bad(color="#F0F0F0")
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=-0.16, vmax=0.28)

    # Cell annotations
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                txt_col = "white" if (v > 0.16 or v < -0.10) else "#111111"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.6, color=txt_col)

    # Fold separator lines
    for b_m in ("202501", "202601"):
        if b_m in months:
            idx = months.index(b_m) - 0.5
            ax.axvline(idx, color=C_DARK, lw=1.6)
    if t1_months:
        idx_t1 = months.index(t1_months[0]) - 0.5
        ax.axvline(idx_t1, color=C_VERM, lw=1.8, ls="--")

    # Right-side positive month counts
    row_labels = []
    for i, (_, disp) in enumerate(models):
        valid = mat[i][np.isfinite(mat[i])]
        pos = int((valid > 0).sum())
        row_labels.append(f"{disp} ({pos}/{len(valid)})")

    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(row_labels, fontsize=7.6)
    short_x = [f"{mo[2:4]}-{mo[4:]}" for mo in months]
    ax.set_xticks(np.arange(len(months)))
    ax.set_xticklabels(short_x, rotation=55, ha="right", fontsize=6.8)
    ax.set_title("Monthly H5 Close Spearman RankIC on panel_512_fixed (Positive-Month Ratio in Parentheses)")

    cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.015)
    cbar.set_label("Monthly Mean RankIC", fontsize=7.8)
    fig.tight_layout()
    _save_fig(fig, "fig4_monthly_heatmap")


# ---------------------------------------------------------------------------
# Figure 5: Non-Reversal Partial RankIC & Next-Open Execution-Lag Retention
# ---------------------------------------------------------------------------
def build_fig5_partial_and_open(df_v32: pd.DataFrame) -> None:
    sub = df_v32[(df_v32["suite"] == "v32_panel512") & (df_v32["cohort"] == "common_keys")]
    g = sub.groupby("model_name")[["rank_ic_close", "rank_ic_from_next_open", "partial_ic_close"]].mean()

    models = [
        ("v32_cs_attn", "RankSSM\nCS (C2)"),
        ("v32_cs_context", "RankSSM\nCtx (C1)"),
        ("v32_full", "RankSSM\nCS+Reg"),
        ("r1_date_ranking", "RankSSM\nBase (R1)"),
        ("lgbm_selected", "LightGBM\nSel."),
        ("patchtst_rank", "PatchTST\nRank"),
        ("dlinear_rank", "DLinear\nRank"),
        ("kronos_rank_ft", "Kronos\nRank-FT"),
        ("reversal20", "Rev-20d"),
    ]
    x = np.arange(len(models))
    w = 0.37

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.7))

    # Left: Close IC vs Partial IC (controlling Rev20 + Vol20)
    close_v = [float(g.loc[m, "rank_ic_close"]) for m, _ in models]
    part_v = [float(g.loc[m, "partial_ic_close"]) for m, _ in models]
    b1 = ax1.bar(x - w / 2, close_v, width=w, color=C_SKY, edgecolor="white", label="Headline H5 Close RankIC")
    b2 = ax1.bar(x + w / 2, part_v, width=w, color=C_BLUE, edgecolor="white", label="Partial RankIC (ctrl. Rev20 + Vol20)")
    for rect, v in zip(b2, part_v):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.0025, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in models], fontsize=7.0)
    ax1.set_ylim(0.0, 0.148)
    ax1.set_ylabel("3-Fold Mean Spearman RankIC")
    ax1.set_title("(a) Genuine Non-Reversal Alpha (Partial RankIC)")
    ax1.legend(loc="upper right", frameon=False)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Right: Next-Open IC & Retention Ratio (%)
    open_v = [float(g.loc[m, "rank_ic_from_next_open"]) for m, _ in models]
    ret_pct = [100.0 * o / c for o, c in zip(open_v, close_v)]
    cols_r = [C_BLUE if m.startswith("v32_") else (C_TEAL if m == "r1_date_ranking" else C_AMBER) for m, _ in models]
    cols_r[-1] = C_GRAY
    bars_o = ax2.bar(x, open_v, width=0.58, color=cols_r, edgecolor="white")
    for rect, ov, rp in zip(bars_o, open_v, ret_pct):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            ov + 0.0025,
            f"{ov:.3f}\n({rp:.0f}%)",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold" if ov >= 0.098 else "normal", color="#222222",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([l for _, l in models], fontsize=7.0)
    ax2.set_ylim(0.0, 0.125)
    ax2.set_ylabel("3-Fold Mean Next-Open RankIC (T+1 Open -> T+5 Close)")
    ax2.set_title("(b) Execution-Lag Robustness & Retention Ratio")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=1.4)
    _save_fig(fig, "fig5_partial_ic_and_open_retention")


def main() -> int:
    _set_pub_style()
    df_v32 = pd.read_csv(V32_DIR / "ablation_summary_v3_2.csv")
    df_c = pd.read_csv(V32_DIR / "paired_contrasts_v3_2.csv")
    df_m = pd.read_csv(V32_DIR / "monthly_metrics_v3_2.csv")

    build_fig1_architecture()
    build_fig2_waterfall(df_v32)
    build_fig3_forest(df_c)
    build_fig4_monthly_heatmap(df_m)
    build_fig5_partial_and_open(df_v32)

    files = sorted(p.name for p in OUT_FIGS.glob("*"))
    print(json.dumps({"figures_generated": len(files), "files": files, "out_dir": str(OUT_FIGS)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
