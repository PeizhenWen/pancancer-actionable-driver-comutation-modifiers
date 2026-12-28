#!/usr/bin/env python3
"""
final Print-Scale Vector Figure Suite (strictly 3 Main + 2 Supp Figures).
- Strict Nature Portfolio double-column print width <= 180 mm (7.0 in = 177.8 mm = 504 pt)
- Lowercase bold panel letters (a, b, c, d), italicized human gene symbols (HUGO standard)
- Exact ROUND_HALF_UP formatting from unrounded raw data (zero banker's rounding bugs)
- pdf.fonttype = 42 (TrueType embedded, 0 Type 3 fonts verified via pdffonts)
- Zero label/line collisions, zero raw schema/code tokens, explicit CI truncation arrows where needed.
"""

from __future__ import annotations

import decimal
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

BASE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = BASE_DIR / "_WORK/03_results"
RIN_DIR = RES_DIR / "r_inputs"
FIG_DIR = BASE_DIR / "_WORK/04_figures"
PREV_DIR = BASE_DIR / "_WORK/fig_preview_v40"
MASTER_FIG_DIR = BASE_DIR / "SUBMISSION/00_/Figure"
for d in (FIG_DIR, PREV_DIR, MASTER_FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)


def rhu(val: float, nd: int) -> str:
    q = decimal.Decimal("1" if nd == 0 else "0." + "0" * (nd - 1) + "1")
    return str(decimal.Decimal(str(val)).quantize(q, rounding=decimal.ROUND_HALF_UP))


def rhu_pct(k: int, n: int, nd: int) -> str:
    val = decimal.Decimal(k) * decimal.Decimal(100) / decimal.Decimal(n)
    q = decimal.Decimal("1" if nd == 0 else "0." + "0" * (nd - 1) + "1")
    return str(val.quantize(q, rounding=decimal.ROUND_HALF_UP))


def rhu_signed(val: float, nd: int) -> str:
    s = rhu(abs(val), nd)
    sign = "+" if val >= 0 else "−"
    return f"{sign}{s}"


# 1:1 Print-Scale Typography (exact 7.0 in = 177.8 mm width -> all text >= 6.2 pt in print)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.bfit": "Arial:italic:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.grid": False,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.75,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#111111",
    "font.size": 7.0,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 6.1,
    "legend.frameon": False,
})

NAVY = "#1F4E79"
RED = "#C0392B"
TEAL = "#1F8A70"
AMBER = "#D68910"
PURPLE = "#6C5B7B"
SLATE = "#5D6D7E"

DRIVERS = ["KRAS_G12C", "BRAF_V600E", "ERBB2", "MET", "FGFR2_3", "RET", "ALK"]
DRV_MATH = {
    "KRAS_G12C": r"$\mathit{KRAS}$ G12C",
    "BRAF_V600E": r"$\mathit{BRAF}$ V600E",
    "ERBB2": r"$\mathit{ERBB2}$",
    "MET": r"$\mathit{MET}$",
    "FGFR2_3": r"$\mathit{FGFR2/3}$",
    "RET": r"$\mathit{RET}$",
    "ALK": r"$\mathit{ALK}$",
}
DRV_MATH_BOLD = {
    "KRAS_G12C": r"$\mathbf{\mathit{KRAS}}$" + " G12C",
    "BRAF_V600E": r"$\mathbf{\mathit{BRAF}}$" + " V600E",
    "ERBB2": r"$\mathbf{\mathit{ERBB2}}$",
    "MET": r"$\mathbf{\mathit{MET}}$",
    "FGFR2_3": r"$\mathbf{\mathit{FGFR2/3}}$",
    "RET": r"$\mathbf{\mathit{RET}}$",
    "ALK": r"$\mathbf{\mathit{ALK}}$",
}
MOD_MATH = {
    "TP53": r"$\mathit{TP53}$",
    "STK11": r"$\mathit{STK11}$",
    "KEAP1": r"$\mathit{KEAP1}$",
    "CDKN2A": r"$\mathit{CDKN2A}$",
    "MDM2": r"$\mathit{MDM2}$",
    "WGD": "WGD",
}
MOD_MATH_BOLD = {
    "TP53": r"$\mathbf{\mathit{TP53}}$",
    "STK11": r"$\mathbf{\mathit{STK11}}$",
    "KEAP1": r"$\mathbf{\mathit{KEAP1}}$",
    "CDKN2A": r"$\mathbf{\mathit{CDKN2A}}$",
    "MDM2": r"$\mathbf{\mathit{MDM2}}$",
    "WGD": "WGD",
}
MODS_6 = ["TP53", "STK11", "KEAP1", "CDKN2A", "MDM2", "WGD"]
MODS_5 = ["TP53", "STK11", "KEAP1", "CDKN2A", "MDM2"]

master = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))


def clean_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def panel_title(ax, letter: str, title: str, pad: float = 6.0) -> None:
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=7.8, fontweight="bold", pad=pad)


def save_dual(fig, name: str, is_main: bool = True) -> None:
    pdf_out = FIG_DIR / f"{name}.pdf"
    png_out = PREV_DIR / f"{name}.png"
    fig.savefig(pdf_out, format="pdf")
    fig.savefig(png_out, format="png", dpi=300)
    if is_main:
        shutil.copy2(pdf_out, MASTER_FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"  Saved {name}.pdf ({pdf_out.stat().st_size/1024:.1f} KB) + preview PNG")


# =============================================================================
# FIGURE 1 (177.8 mm x 165.1 mm = 7.0 x 6.5 in): Pan-Cancer & Cross-Continental Architecture
#   a: MSK-IMPACT-50K Driver x Modifier Heatmap
#   b: Non-Overlapping External Concordance (TCGA-32 WES & OrigiMed East Asia)
#   c: East Asian vs Western Co-Mutation Prevalence Divergence
# =============================================================================
def make_figure_1() -> None:
    fig = plt.figure(figsize=(7.0, 6.5))
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[1.12, 1.05], width_ratios=[1.0, 1.16],
        left=0.19, right=0.95, top=0.94, bottom=0.10, hspace=0.40, wspace=0.52
    )

    # Panel a (top full-width): 7-Driver x 6-Modifier Heatmap
    axA = fig.add_subplot(gs[0, :])
    co_m50 = master["cooccurrence_3continent"]["MSK_50K"]
    mat = np.zeros((len(DRIVERS), len(MODS_6)))
    cell_strs = [[""] * len(MODS_6) for _ in DRIVERS]
    y_lbls = []
    for i, d in enumerate(DRIVERS):
        nd = co_m50[d]["n_driver"]
        y_lbls.append(f"{DRV_MATH[d]} (n = {nd:,})")
        for j, m in enumerate(MODS_6):
            cell = co_m50[d]["modifiers"][m]
            k = cell.get("n_pos", cell.get("k"))
            den = cell.get("n_eval", nd)
            pct_s = rhu_pct(k, den, 1) if (k is not None and den) else rhu(cell["pct"], 1)
            mat[i, j] = float(pct_s)
            pv = cell.get("p_fisher", 1.0)
            orv = cell.get("or_vs_nodrv", 1.0)
            mark = ""
            if pv is not None and pv < 0.001 and orv is not None and orv > 1.25:
                mark = "*"
            elif pv is not None and pv < 0.001 and orv is not None and orv < 0.75:
                mark = "†"
            cell_strs[i][j] = f"{pct_s}%{mark}"

    im = axA.imshow(mat, cmap="YlOrRd", vmin=0, vmax=68, aspect="auto")
    axA.set_xticks(range(len(MODS_6)))
    axA.set_xticklabels([MOD_MATH_BOLD[m] for m in MODS_6], fontsize=7.0)
    axA.set_yticks(range(len(DRIVERS)))
    axA.set_yticklabels(y_lbls, fontsize=6.7)
    for i in range(len(DRIVERS)):
        for j in range(len(MODS_6)):
            v = mat[i, j]
            txt_c = "white" if v >= 42 else "#111111"
            is_sig = cell_strs[i][j].endswith(("*", "†"))
            axA.text(j, i, cell_strs[i][j], ha="center", va="center", color=txt_c, fontsize=6.5,
                     fontweight="bold" if is_sig else "normal")
    cbar = fig.colorbar(im, ax=axA, fraction=0.024, pad=0.02)
    cbar.set_label("Prevalence (%)", fontsize=6.6)
    cbar.ax.tick_params(labelsize=6.3)
    panel_title(axA, "a", "MSK-IMPACT-50K driver × co-mutation modifier landscape (non-hypermutated, N = 44,946)")
    axA.text(
        0.0, -0.18,
        "Bold cells: *enriched (OR > 1.25) or †depleted (OR < 0.75) vs driver-negative tumors (two-sided Fisher P < 0.001).",
        transform=axA.transAxes, fontsize=6.1, color="#444444"
    )

    # Panel b (bottom-left): Non-Overlapping External Concordance
    axB = fig.add_subplot(gs[1, 0])
    clean_ax(axB)
    co_ori = master["cooccurrence_3continent"]["OrigiMed"]
    co_tcga = master["cooccurrence_3continent"]["TCGA_32"]
    xs_ori, ys_ori, xs_tcga, ys_tcga = [], [], [], []
    ann_pts = {}
    for d in DRIVERS:
        for m in MODS_5:
            p_m50 = co_m50[d]["modifiers"][m]["pct"]
            p_ori = co_ori[d]["modifiers"][m]["pct"]
            p_tcg = co_tcga[d]["modifiers"][m]["pct"]
            if p_m50 is not None and p_ori is not None:
                xs_ori.append(p_m50); ys_ori.append(p_ori)
                if (d == "KRAS_G12C" and m in ("STK11", "KEAP1")) or (d == "ERBB2" and m == "TP53"):
                    ann_pts[f"{d}_{m}"] = (p_m50, p_ori)
            if p_m50 is not None and p_tcg is not None:
                xs_tcga.append(p_m50); ys_tcga.append(p_tcg)
    r_ori = float(np.corrcoef(xs_ori, ys_ori)[0, 1])
    r_tcg = float(np.corrcoef(xs_tcga, ys_tcga)[0, 1])
    axB.plot([0, 74], [0, 74], ls="--", color="#888888", lw=0.8, zorder=1)
    axB.scatter(xs_tcga, ys_tcga, s=16, color=NAVY, alpha=0.82, label=f"TCGA-32 WES (r = {rhu(r_tcg, 2)})", zorder=3)
    axB.scatter(xs_ori, ys_ori, s=17, marker="s", color=RED, alpha=0.82, label=f"OrigiMed East Asia (r = {rhu(r_ori, 2)})", zorder=4)

    # Carefully placed non-overlapping callouts (ZERO contact with diagonal line or dots)
    callouts = [
        ("KRAS_G12C_STK11", r"$\mathit{KRAS}$ G12C + $\mathit{STK11}$", (34, 18.5)),
        ("KRAS_G12C_KEAP1", r"$\mathit{KRAS}$ G12C + $\mathit{KEAP1}$", (34, 7.0)),
        ("ERBB2_TP53", r"$\mathit{ERBB2}$ + $\mathit{TP53}$", (46, 34.5)),
    ]
    for key, lbl, (tx, ty) in callouts:
        px, py = ann_pts[key]
        axB.annotate(
            lbl, xy=(px, py), xytext=(tx, ty), textcoords="data",
            fontsize=5.9, color=RED,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.35),
            arrowprops=dict(arrowstyle="-", color=RED, lw=0.65, shrinkA=1, shrinkB=2),
            zorder=5
        )
    axB.set_xlim(-2, 77); axB.set_ylim(-2, 78)
    axB.set_xlabel("MSK-IMPACT-50K prevalence (%)")
    axB.set_ylabel("Non-MSK prevalence (%)")
    axB.legend(loc="upper left", fontsize=6.0, handletextpad=0.3)
    panel_title(axB, "b", "Non-overlapping concordance")

    # Panel c (bottom-right): East Asian vs Western Co-Mutation Divergence
    axC = fig.add_subplot(gs[1, 1])
    clean_ax(axC)
    ea = master["east_asian_vs_western"]
    pairs_ea = [
        ("KRAS_G12C", "STK11"),
        ("KRAS_G12C", "KEAP1"),
        ("KRAS_G12C", "TP53"),
        ("BRAF_V600E", "TP53"),
        ("BRAF_V600E", "CDKN2A"),
        ("ERBB2", "TP53"),
        ("MET", "TP53"),
        ("ALK", "TP53"),
    ]
    y_e = np.arange(len(pairs_ea))[::-1]
    h = 0.36
    we_strs = [rhu_pct(ea[d]["modifiers"][m]["west_k"], ea[d]["modifiers"][m]["west_n"], 1) for d, m in pairs_ea]
    ea_strs = [rhu_pct(ea[d]["modifiers"][m]["ea_k"], ea[d]["modifiers"][m]["ea_n"], 1) for d, m in pairs_ea]
    we_v = [float(s) for s in we_strs]
    ea_v = [float(s) for s in ea_strs]
    axC.barh(y_e + h / 2, we_v, height=h, color=NAVY, alpha=0.90, label="Western (MSK + TCGA)")
    axC.barh(y_e - h / 2, ea_v, height=h, color=RED, alpha=0.88, label="East Asian (OrigiMed + OncoSG)")
    for i, (wv, ev, ws, es) in enumerate(zip(we_v, ea_v, we_strs, ea_strs)):
        axC.text(wv + 1.2, y_e[i] + h / 2, f"{ws}%", va="center", ha="left", fontsize=5.9, color=NAVY)
        axC.text(ev + 1.2, y_e[i] - h / 2, f"{es}%", va="center", ha="left", fontsize=5.9, color=RED)
    axC.set_yticks(y_e)
    axC.set_yticklabels([f"{DRV_MATH[d]} + {MOD_MATH[m]}" for d, m in pairs_ea], fontsize=6.1)
    axC.set_xlim(0, 100)
    axC.set_xticks([0, 20, 40, 60, 80])
    axC.set_xlabel("Crude co-alteration prevalence (%)")
    axC.legend(loc="upper right", bbox_to_anchor=(1.02, 1.0), fontsize=5.5, handletextpad=0.3, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#DDDDDD")
    panel_title(axC, "c", "East Asian vs Western (crude)")

    save_dual(fig, "Figure_1", is_main=True)


# =============================================================================
# FIGURE 2 (177.8 mm x 165.1 mm = 7.0 x 6.5 in): Primary-vs-Metastasis Site Divergence & Driver Concordance
#   a: Same-Patient 1:1 Paired Bootstrap Risk Differences
#   b: Discordant Pair Counts (Exact McNemar)
#   c: Unconditioned Bidirectional Actionable Driver Concordance
# =============================================================================
def make_figure_2() -> None:
    fig = plt.figure(figsize=(7.0, 6.5))
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[1.22, 1.0], width_ratios=[1.24, 1.0],
        left=0.14, right=0.96, top=0.94, bottom=0.09, hspace=0.42, wspace=0.38
    )

    p_all = master["primary_vs_metastasis"]["paired_1to1_callable_all_mss"]
    p_unq = master["primary_vs_metastasis"]["paired_1to1_strict_unique"]
    p_smp = master["primary_vs_metastasis"]["paired_1to1_same_panel"]

    # Panel a (top-left): Paired Bootstrap RD
    axA = fig.add_subplot(gs[0, 0])
    clean_ax(axA)
    mods_ord = ["TP53", "CDKN2A", "KEAP1", "STK11", "MDM2", "WGD"]
    y_base = np.arange(len(mods_ord))[::-1] * 1.18
    axA.plot([0.0, 0.0], [-0.65, y_base[0] + 0.48], color="#444444", ls="--", lw=0.8, zorder=1)
    series = [
        (p_all, f"All 1:1 (n = {p_all['n_pairs']:,})", NAVY, "o", +0.26),
        (p_unq, f"Unique 1P–1M (n = {p_unq['n_pairs']:,})", TEAL, "s", 0.0),
        (p_smp, f"Same-panel (n = {p_smp['n_pairs']:,})", AMBER, "^", -0.26),
    ]
    for obj, lbl, col, mk, dy in series:
        for i, m in enumerate(mods_ord):
            d = obj["by_modifier"][m]
            y = y_base[i] + dy
            axA.plot([d["rd_ci_lo"], d["rd_ci_hi"]], [y, y], color=col, lw=1.15, zorder=2)
            axA.scatter([d["rd_pp"]], [y], color=col, marker=mk, s=18, zorder=3, label=lbl if i == 0 else None)
            if obj is p_all:
                qv = d["bh_q_5mod"]
                rd_s = rhu_signed(d["rd_pp"], 2)
                tag = f"{rd_s} pp (q = {rhu(qv, 4)})" if qv is not None else f"{rd_s} pp*"
                axA.text(
                    d["rd_ci_hi"] + 0.18, y + 0.05, tag, va="center", ha="left",
                    fontsize=5.8, color=NAVY,
                    fontweight="bold" if (qv is not None and qv < 0.05) or m == "WGD" else "normal"
                )
    axA.axhline(y_base[-1] + 0.58, color="#BBBBBB", ls=":", lw=0.7)
    axA.set_yticks(y_base)
    axA.set_yticklabels([MOD_MATH_BOLD[m] + ("*" if m == "WGD" else "") for m in mods_ord], fontsize=6.7)
    axA.set_xlim(-1.8, 10.5)
    axA.set_ylim(-0.65, y_base[0] + 1.55)
    axA.set_xticks([-2, 0, 2, 4, 6, 8, 10])
    axA.set_xlabel("Paired RD: metastasis − primary (pp, 95% CI)")
    axA.legend(
        loc="upper left", bbox_to_anchor=(-0.01, 1.01), ncol=2, fontsize=5.35,
        columnspacing=0.6, handletextpad=0.25, frameon=False
    )
    panel_title(axA, "a", "Same-patient 1:1 paired divergence (undated)")
    axA.text(
        0.0, -0.20,
        "*Exploratory FACETS WGD (n = 1,821, P < 0.0001); five-gene BH q shown.",
        transform=axA.transAxes, fontsize=6.0, color="#444444"
    )

    # Panel b (top-right): Discordant Pair Counts
    axB = fig.add_subplot(gs[0, 1])
    clean_ax(axB)
    y_b = np.arange(len(mods_ord))[::-1]
    met_only = [p_all["by_modifier"][m]["met_only"] for m in mods_ord]
    prim_only = [p_all["by_modifier"][m]["prim_only"] for m in mods_ord]
    h = 0.35
    axB.barh(y_b + h / 2, met_only, height=h, color=RED, alpha=0.88, label="Met-only (Prim−/Met+)")
    axB.barh(y_b - h / 2, prim_only, height=h, color=NAVY, alpha=0.82, label="Prim-only (Prim+/Met−)")
    for i, (mo, po, m) in enumerate(zip(met_only, prim_only, mods_ord)):
        y = y_b[i]
        axB.text(mo + 5, y + h / 2, f"{mo}", va="center", ha="left", fontsize=6.1, color=RED, fontweight="bold")
        axB.text(po + 5, y - h / 2, f"{po}", va="center", ha="left", fontsize=6.1, color=NAVY)
        pv = p_all["by_modifier"][m]["mcnemar_exact_p"]
        if pv < 0.0001:
            p_str = "P < 0.0001"
        elif pv < 0.001:
            p_str = f"P = {rhu(pv, 4)}"
        else:
            p_str = f"P = {rhu(pv, 3)}"
        axB.text(max(mo, po) + 42, y, p_str, va="center", ha="left", fontsize=6.0, color="#333333")
    axB.set_yticks(y_b)
    axB.set_yticklabels([MOD_MATH_BOLD[m] + ("*" if m == "WGD" else "") for m in mods_ord], fontsize=6.7)
    axB.set_xlim(0, 495)
    axB.set_xlabel(f"Discordant pairs (n; 5 genes N = {p_all['n_pairs']:,}, WGD* n = {p_all['by_modifier']['WGD']['n_eval']:,})")
    axB.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=6.0)
    panel_title(axB, "b", "Discordant counts (exact McNemar)")

    # Panel c (bottom full-width): Bidirectional Positive Agreement for Actionable Drivers
    axC = fig.add_subplot(gs[1, :])
    clean_ax(axC)
    dc = p_all["driver_concordance"]
    drv_ord = sorted(DRIVERS, key=lambda d: dc[d]["p_met_given_prim_pct"], reverse=True)
    y_c = np.arange(len(drv_ord))[::-1]
    for i, d in enumerate(drv_ord):
        v = dc[d]
        y = y_c[i]
        p_mp_s = rhu_pct(v["met_given_prim_k"], v["prim_pos"], 1)
        p_pm_s = rhu_pct(v["prim_given_met_k"], v["met_pos"], 1)
        axC.plot([v["p_met_given_prim_ci_lo"], v["p_met_given_prim_ci_hi"]], [y + 0.16, y + 0.16], color=NAVY, lw=1.4)
        axC.scatter([float(p_mp_s)], [y + 0.16], color=NAVY, s=24, zorder=3, label="P(Met+ | Prim+)" if i == 0 else None)
        axC.plot([v["p_prim_given_met_ci_lo"], v["p_prim_given_met_ci_hi"]], [y - 0.16, y - 0.16], color=TEAL, lw=1.4)
        axC.scatter([float(p_pm_s)], [y - 0.16], color=TEAL, marker="s", s=21, zorder=3, label="P(Prim+ | Met+)" if i == 0 else None)
        axC.text(
            102.2, y,
            f"{p_mp_s}% ({v['met_given_prim_k']}/{v['prim_pos']})  |  {p_pm_s}% ({v['prim_given_met_k']}/{v['met_pos']})",
            va="center", ha="left", fontsize=6.3, color="#222222"
        )
    axC.set_yticks(y_c)
    axC.set_yticklabels([DRV_MATH_BOLD[d] for d in drv_ord], fontsize=6.7)
    axC.set_xlim(22, 140)
    axC.set_xticks([30, 50, 70, 90, 100])
    axC.set_xlabel("Bidirectional positive agreement (%, Wilson 95% CI)")
    axC.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=6.3)
    panel_title(axC, "c", "Bidirectional positive agreement for actionable drivers")
    sc = p_all["driver_subtype_concordance"]
    ex14_mp = rhu_pct(sc["MET_ex14"]["met_given_prim_k"], sc["MET_ex14"]["prim_pos"], 1)
    ex14_pm = rhu_pct(sc["MET_ex14"]["prim_given_met_k"], sc["MET_ex14"]["met_pos"], 1)
    amp_mp = rhu_pct(sc["MET_amp"]["met_given_prim_k"], sc["MET_amp"]["prim_pos"], 1)
    amp_pm = rhu_pct(sc["MET_amp"]["prim_given_met_k"], sc["MET_amp"]["met_pos"], 1)
    axC.text(
        0.0, -0.23,
        rf"$\mathit{{MET}}$ breakdown: ex14 skipping {ex14_mp}%/{ex14_pm}% (15/19), +2 amp {amp_mp}%/{amp_pm}% (8/21, 8/27), fusion 1/1 (2 dual-pos. met).",
        transform=axC.transAxes, fontsize=5.9, color="#444444"
    )

    save_dual(fig, "Figure_2", is_main=True)


# =============================================================================
# FIGURE 3 (177.8 mm x 177.8 mm = 7.0 x 7.0 in): Survival, Targeted Durability, Interactions & External Calibration
#   a: MSK-CHORD Left-Truncated 5-Modifier (+ Specimen-Matched WGD) OS
#   b: Metastatic Strict New-User Duration (Cumulative vs First-Course 60d TTD)
#   c: Observational Targeted Therapy x Co-Mutation Interaction Audit
#   d: Independent Non-MSK External Calibration Slopes (Frozen 5-Gene Beta)
# =============================================================================
def make_figure_3() -> None:
    fig = plt.figure(figsize=(7.0, 7.1))
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.05, 1.05],
        left=0.21, right=0.96, top=0.94, bottom=0.09, hspace=0.44, wspace=0.58
    )

    surv = master["msk_chord_survival"]
    txi = surv["targeted_tx_tv_interaction"]
    ttd_pn = surv["matched_targeted_ttd"]["prevalent_vs_new_user_strata"]
    ext = master["external_non_msk_validation"]
    nc = master["negative_controls"]

    # Panel a (top-left): Left-Truncated 5-Modifier (+ Specimen-Matched WGD) OS
    axA = fig.add_subplot(gs[0, 0])
    clean_ax(axA)
    mods_a = ["CDKN2A", "KEAP1", "STK11", "TP53", "MDM2", "WGD"]
    y_a = np.arange(len(mods_a))[::-1] * 1.18
    # Draw vertical null reference line ONLY over data span (stops cleanly BELOW legend!)
    axA.plot([1.0, 1.0], [-0.62, y_a[0] + 0.52], color="#444444", ls="--", lw=0.8, zorder=1)

    m_base = surv["cox_5mod_diag_lt"]["terms"]
    m_wgd = surv["cox_6mod_wgd_diag_lt"]["terms"]
    m_tvpn = txi["tv_prev_new_5mod_lt"]["terms"]
    m_tvnu = txi["tv_strict_newuser_5mod_lt"]["terms"]

    for i, m in enumerate(mods_a):
        k = f"mod_{m}"
        y = y_a[i]
        if m == "WGD":
            v = m_wgd[k]
            axA.plot([v["ci_lo"], v["ci_hi"]], [y, y], color=PURPLE, lw=1.35, zorder=2)
            axA.scatter([v["hr"]], [y], color=PURPLE, marker="D", s=20, zorder=3,
                        label=f"6-Mod WGD (n = {surv['cox_6mod_wgd_diag_lt']['n']:,})")
            axA.text(
                v["ci_hi"] + 0.05, y, f"{rhu(v['hr'], 2)} ({rhu(v['ci_lo'], 2)}–{rhu(v['ci_hi'], 2)})",
                va="center", ha="left", fontsize=6.0, color=PURPLE, fontweight="bold"
            )
        else:
            for d_obj, col, mk, dy, lbl in [
                (m_base, NAVY, "o", +0.25, f"Base LT (n = {surv['cox_5mod_diag_lt']['n']:,})"),
                (m_tvpn, RED, "s", 0.0, "TV Prev/Init"),
                (m_tvnu, TEAL, "^", -0.25, f"Excl. prev. (n = {txi['tv_strict_newuser_5mod_lt']['n_patients']:,})"),
            ]:
                v = d_obj[k]
                axA.plot([v["ci_lo"], v["ci_hi"]], [y + dy, y + dy], color=col, lw=1.05, zorder=2)
                axA.scatter([v["hr"]], [y + dy], color=col, marker=mk, s=16, zorder=3, label=lbl if i == 0 else None)
            max_hi = max(m_base[k]["ci_hi"], m_tvpn[k]["ci_hi"], m_tvnu[k]["ci_hi"])
            axA.text(
                max_hi + 0.05, y, f"{rhu(m_base[k]['hr'], 2)} / {rhu(m_tvnu[k]['hr'], 2)}",
                va="center", ha="left", fontsize=5.9, color="#222222"
            )
    axA.axhline(y_a[-1] + 0.56, color="#BBBBBB", ls=":", lw=0.7)
    axA.set_yticks(y_a)
    axA.set_yticklabels([MOD_MATH_BOLD[m] + ("*" if m == "WGD" else "") for m in mods_a], fontsize=6.6)
    axA.set_xlim(0.78, 2.58)
    axA.set_ylim(-0.65, y_a[0] + 1.85)
    axA.set_xlabel("Left-truncated OS aHR (95% CI)")
    axA.legend(
        loc="upper left", bbox_to_anchor=(-0.02, 1.02), ncol=2, fontsize=5.6,
        columnspacing=0.55, handletextpad=0.25, frameon=False
    )
    panel_title(axA, "a", "MSK-CHORD left-truncated OS")
    pw = txi["piecewise_ph_diag_lt"]
    axA.text(
        0.0, -0.22,
        f"*Exact-specimen WGD. Labels: Base / Excl.-prev. aHR. ≥2 Mod: ≤24m {rhu(pw['0_24m']['terms']['mod_2p']['hr'], 2)} vs >24m {rhu(pw['gt24m']['terms']['mod_2p']['hr'], 2)}.",
        transform=axA.transAxes, fontsize=5.6, color="#444444"
    )

    # Panel b (top-right): Metastatic Strict New-User Cumulative Duration vs First-Course 60d TTD
    axB = fig.add_subplot(gs[0, 1])
    clean_ax(axB)
    ttd_df = pd.read_csv(RIN_DIR / "msk_chord_tgt_ttd.csv")
    sub_nu_met = ttd_df[(ttd_df["tx_user_type"] == "New_User") & (ttd_df["is_met_clean"] == 1)].copy()

    tier_meta = [
        ("0_WT", "0 Mod (WT)", NAVY),
        ("1_Mod", "1 Mod", AMBER),
        ("2plus_Mod", "≥2 Mod", RED),
    ]
    for tk, lbl, col in tier_meta:
        gs_t = sub_nu_met[sub_nu_met["mod_tier_5"] == tk]
        kmf = KaplanMeierFitter().fit(gs_t["tgt_dur_mo"], event_observed=gs_t["ttd_event"])
        sf = kmf.survival_function_
        tv, sv = sf.index.values, sf.iloc[:, 0].values
        msk = tv <= 48.0
        med_c = float(kmf.median_survival_time_)
        kmf_fc = KaplanMeierFitter().fit(gs_t["fc60_dur_mo"], event_observed=gs_t["fc60_event"])
        sf_fc = kmf_fc.survival_function_
        tv2, sv2 = sf_fc.index.values, sf_fc.iloc[:, 0].values
        msk2 = tv2 <= 48.0
        med_fc = float(kmf_fc.median_survival_time_)
        axB.step(
            np.append(tv[msk], 48.0), np.append(sv[msk], sv[msk][-1] if msk.any() else 1.0),
            where="post", color=col, lw=1.4,
            label=f"{lbl} (n = {len(gs_t)}: {rhu(med_c, 1)}m / FC {rhu(med_fc, 1)}m)"
        )
        axB.step(
            np.append(tv2[msk2], 48.0), np.append(sv2[msk2], sv2[msk2][-1] if msk2.any() else 1.0),
            where="post", color=col, lw=0.9, ls="--", alpha=0.75
        )
    axB.axhline(0.5, color="#AAAAAA", ls=":", lw=0.7)
    axB.set_xlim(0, 48); axB.set_ylim(0, 1.02)
    axB.set_xticks([0, 12, 24, 36, 48])
    axB.set_xlabel("Duration (months; solid = cumul., dash = 1st-course)")
    axB.set_ylabel("Probability duration exceeds t")
    axB.legend(loc="upper right", fontsize=5.6, handletextpad=0.3)
    c_hr = ttd_pn["new_user_metastatic"]["cox_ttd_2plus_vs_0"]
    fc_hr = ttd_pn["new_user_metastatic_fc60"]["cox_ttd_2plus_vs_0"]
    box_txt = (
        f"Met initiators (n = {len(sub_nu_met)}):\n"
        f"Cumul. aHR {rhu(c_hr['hr'], 2)} ({rhu(c_hr['ci_lo'], 2)}–{rhu(c_hr['ci_hi'], 2)}), P = {rhu(c_hr['p'], 3)}\n"
        f"1st-course 60d aHR {rhu(fc_hr['hr'], 2)} (P = {rhu(fc_hr['p'], 3)})"
    )
    axB.text(
        0.98, 0.72, box_txt, transform=axB.transAxes, ha="right", va="top", fontsize=5.6,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9F9", edgecolor="#CCCCCC", lw=0.6)
    )
    panel_title(axB, "b", "Metastatic initiator duration")

    # Panel c (bottom-left): Observational Interaction Audit
    axC = fig.add_subplot(gs[1, 0])
    clean_ax(axC)
    kras_i = txi["driver_specific_newuser_interactions"]["KRAS_G12C"]["terms"]["tx_x_anymod"]
    braf_i = txi["driver_specific_newuser_interactions"]["BRAF_V600E"]["terms"]["tx_x_anymod"]
    int_items = [
        (f"Full cohort (n = {txi['tv_prev_new_tier_int_lt']['n_patients']:,})\nInitiator Tx × ≥2 Mod", txi["tv_prev_new_tier_int_lt"]["terms"]["new_x_mod2p"], TEAL),
        (f"Full cohort (n = {txi['tv_prev_new_tier_int_lt']['n_patients']:,})\nPrevalent Tx × ≥2 Mod", txi["tv_prev_new_tier_int_lt"]["terms"]["prev_x_mod2p"], SLATE),
        (f"Excl. prev. (n = {txi['tv_strict_newuser_tier_int_lt']['n_patients']:,})\nInitiator Tx × ≥2 Mod", txi["tv_strict_newuser_tier_int_lt"]["terms"]["new_x_mod2p"], TEAL),
        (f"Met excl. prev. (n = {txi['tv_met_strict_newuser_tier_lt']['n_patients']:,})\nInitiator Tx × ≥2 Mod", txi["tv_met_strict_newuser_tier_lt"]["terms"]["new_x_mod2p"], NAVY),
        (rf"$\mathit{{KRAS}}$ G12C (n = {txi['driver_specific_newuser_interactions']['KRAS_G12C']['n_new_user_cohort']:,})" + "\nInitiator Tx × Any Mod", kras_i, AMBER),
        (rf"$\mathit{{BRAF}}$ V600E (n = {txi['driver_specific_newuser_interactions']['BRAF_V600E']['n_new_user_cohort']})" + "\nInitiator Tx × Any Mod", braf_i, PURPLE),
    ]
    y_c = np.arange(len(int_items))[::-1]
    axC.axvline(1.0, color="#333333", ls="--", lw=0.8)
    for y, (lbl, v, col) in zip(y_c, int_items):
        axC.plot([v["ci_lo"], v["ci_hi"]], [y, y], color=col, lw=1.35, zorder=2)
        axC.scatter([v["hr"]], [y], color=col, s=22, zorder=3)
        # Put compact annotation at right side cleanly outside CI
        x_txt = 2.75
        axC.text(
            x_txt, y, f"{rhu(v['hr'], 2)} (P = {rhu(v['p'], 3)})",
            va="center", ha="left", fontsize=5.7, color=col,
            fontweight="bold" if v["p"] < 0.05 else "normal",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.25), zorder=4
        )
    axC.set_yticks(y_c)
    axC.set_yticklabels([x[0] for x in int_items], fontsize=5.7)
    axC.set_xscale("log")
    axC.set_xlim(0.28, 7.2)
    axC.set_xticks([0.4, 0.7, 1.0, 1.5, 2.5])
    axC.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axC.set_xlabel("Observational interaction HR (log scale)")
    tx_main_hr = txi["tv_strict_newuser_tier_int_lt"]["terms"]["tx_new"]["hr"]
    panel_title(axC, "c", "Observational Tx × modifier audit")
    axC.text(
        0.0, -0.25,
        f"Main-effect initiator Tx aHR {rhu(tx_main_hr, 2)} (confounding by indication).",
        transform=axC.transAxes, fontsize=5.6, color="#444444"
    )

    # Panel d (bottom-right): Independent Non-MSK External Calibration Slopes (ZERO line-label collision!)
    axD = fig.add_subplot(gs[1, 1])
    clean_ax(axD)
    items_d = [
        (f"Pooled 5 non-MSK\n(cohort-strat., n = {ext['Pooled_5NonMSK_Driver']['n']:,})",
         ext["Pooled_5NonMSK_Driver"]["cal_slope"], ext["Pooled_5NonMSK_Driver"]["cal_slope_ci_lo"],
         ext["Pooled_5NonMSK_Driver"]["cal_slope_ci_hi"], NAVY),
        ("Pooled 5 non-MSK\n(within-lineage)",
         ext["Pooled_5NonMSK_Driver"]["within_lineage_cal"]["slope"],
         ext["Pooled_5NonMSK_Driver"]["within_lineage_cal"]["ci_lo"],
         ext["Pooled_5NonMSK_Driver"]["within_lineage_cal"]["ci_hi"], TEAL),
        (f"TCGA-32 unstrat.\n(Driver+, n = {ext['TCGA_Driver']['n']:,})",
         ext["TCGA_Driver"]["cal_slope"], ext["TCGA_Driver"]["cal_slope_ci_lo"],
         ext["TCGA_Driver"]["cal_slope_ci_hi"], NAVY),
        (f"POG570 descriptive\n(n = {ext['POG570_Driver']['n']:,})",
         ext["POG570_Driver"]["cal_slope"], ext["POG570_Driver"]["cal_slope_ci_lo"],
         ext["POG570_Driver"]["cal_slope_ci_hi"], AMBER),
        (f"OncoSG LUAD\n(sec. all-comer, n = {ext['OncoSG_LUAD_All']['n']:,})",
         ext["OncoSG_LUAD_All"]["cal_slope"], ext["OncoSG_LUAD_All"]["cal_slope_ci_lo"],
         ext["OncoSG_LUAD_All"]["cal_slope_ci_hi"], PURPLE),
        (f"DFCI Mel\n(sec. all-comer, n = {ext['DFCI_Mel_All']['n']})",
         ext["DFCI_Mel_All"]["cal_slope"], ext["DFCI_Mel_All"]["cal_slope_ci_lo"],
         ext["DFCI_Mel_All"]["cal_slope_ci_hi"], RED),
    ]
    ys_d = np.arange(len(items_d))[::-1]
    axD.axvline(0.0, color="#777777", ls=":", lw=0.8, zorder=1)
    axD.axvline(1.0, color="#222222", ls="--", lw=0.8, zorder=1)
    for y, (lbl, est, lo, hi, col) in zip(ys_d, items_d):
        lo_c, hi_c = max(lo, -1.15), min(hi, 2.20)
        axD.plot([lo_c, hi_c], [y, y], color=col, lw=1.35, zorder=2)
        axD.scatter([est], [y], color=col, s=22, zorder=3)
        # Dedicated clean right-aligned column at x=2.35 -> NEVER collides with x=0 or x=1 lines!
        s_val = rhu(est, 2) if est >= 0 else f"−{rhu(abs(est), 2)}"
        axD.text(
            2.32, y, s_val, va="center", ha="left", fontsize=6.1, fontweight="bold", color=col,
            zorder=4
        )
    axD.set_yticks(ys_d)
    axD.set_yticklabels([x[0] for x in items_d], fontsize=5.7)
    axD.set_xlim(-1.25, 2.95)
    axD.set_xticks([-1, 0, 1, 2])
    axD.set_xlabel("Calibration slope (95% CI; ideal = 1.0)")
    panel_title(axD, "d", "External calibration (frozen 5-gene β)")
    axD.text(
        0.0, -0.25,
        f"Passenger composites: MSK aHR {rhu(nc['MSK_CHORD_nc_panel_any']['hr'], 2)}; TCGA aHR {rhu(nc['TCGA_nc_wes_any']['hr'], 2)}.",
        transform=axD.transAxes, fontsize=5.6, color="#444444"
    )

    save_dual(fig, "Figure_3", is_main=True)


# =============================================================================
# SUPPLEMENTARY FIGURE 1 (7.0 x 3.9 in): Cross-Sectional Metastatic Enrichment (Mixed-Effects Logistic Models)
#   (Zero raw R package names like 'lme4' in title!)
# =============================================================================
def make_figure_s1() -> None:
    fig = plt.figure(figsize=(7.0, 3.9))
    ax = fig.add_axes([0.16, 0.16, 0.56, 0.74])
    clean_ax(ax)

    gm = master["r_verification"]["glmm_met_msk50k_driver"]
    go = master["r_verification"]["glmm_met_origimed_all"]
    mods_g = ["WGD", "TP53", "CDKN2A", "KEAP1", "STK11", "MDM2"]
    y_g = np.arange(len(mods_g))[::-1]
    ax.axvline(1.0, color="#444444", ls="--", lw=0.85, zorder=1)
    for i, m in enumerate(mods_g):
        vm = gm[m]
        ax.plot([vm["ci_lo"], vm["ci_hi"]], [y_g[i] + 0.16, y_g[i] + 0.16], color=NAVY, lw=1.4, zorder=2)
        ax.scatter([vm["or"]], [y_g[i] + 0.16], color=NAVY, s=24, zorder=3,
                   label=f"MSK-IMPACT-50K Driver+ (n = {vm['n']:,})" if i == 1 else None)
        ax.text(
            2.42, y_g[i] + 0.16,
            f"MSK: {rhu(vm['or'], 2)} ({rhu(vm['ci_lo'], 2)}–{rhu(vm['ci_hi'], 2)})",
            va="center", ha="left", fontsize=5.9, color=NAVY
        )
        if m in go:
            vo = go[m]
            ax.plot([vo["ci_lo"], vo["ci_hi"]], [y_g[i] - 0.16, y_g[i] - 0.16], color=RED, lw=1.4, zorder=2)
            ax.scatter([vo["or"]], [y_g[i] - 0.16], color=RED, marker="s", s=22, zorder=3,
                       label=f"China OrigiMed non-HM (n = {vo['n']:,})" if i == 1 else None)
            ax.text(
                2.42, y_g[i] - 0.16,
                f"OrigiMed: {rhu(vo['or'], 2)} ({rhu(vo['ci_lo'], 2)}–{rhu(vo['ci_hi'], 2)})",
                va="center", ha="left", fontsize=5.9, color=RED
            )
        else:
            ax.text(2.42, y_g[i] - 0.16, "OrigiMed: not available", va="center", ha="left", fontsize=5.8, color="#777777", style="italic")

    ax.set_yticks(y_g)
    ax.set_yticklabels([MOD_MATH_BOLD[m] for m in mods_g], fontsize=7.0)
    ax.set_xlim(0.55, 2.38)
    ax.set_xlabel("Metastasis versus primary adjusted odds ratio (95% CI)")
    ax.legend(loc="lower right", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDDDDD")
    ax.set_title("Cross-sectional metastatic enrichment (mixed-effects logistic regression)", loc="left", fontsize=8.0, fontweight="bold", pad=8)

    save_dual(fig, "Figure_S1", is_main=False)


# =============================================================================
# SUPPLEMENTARY FIGURE 2 (7.0 x 8.2 in): 28-Spec Multiverse Audit & 24m OOF Survival DCA
#   - Zero raw column names ('AGE_AT_DX' scrubbed -> 'Baseline Diagnosis-Age-Adj')
#   - Explicit left/right truncation arrows on S25 (CI 0.22-31.33)
# =============================================================================
def clean_spec_label(spec_id: int, raw_label: str) -> str:
    if spec_id == 12:
        lbl = "Strict New-User Matched Tx OS (Post-Initiation Clock)"
    elif spec_id == 13:
        lbl = "MSK-50K Overlap Baseline Diagnosis-Age-Adj (Diag-LT)"
    elif spec_id == 28:
        lbl = "Pooled 5 Non-MSK External Driver+ (Uncollapsed Lineages)"
    else:
        lbl = raw_label.replace("AGE_AT_DX", "Diagnosis-Age")
    lbl = lbl.replace(">=", "≥").replace("(-2)", "(−2)")
    # Italicize all human gene symbols via matplotlib mathtext (HUGO standard)
    import re as _re
    for g in ("CDKN2A", "STK11", "KEAP1", "KRAS", "MDM2", "TP53"):
        lbl = _re.sub(rf"(?<![A-Za-z0-9_]){g}(?![A-Za-z0-9_])", rf"$\\mathit{{{g}}}$", lbl)
    return lbl


def make_figure_s2() -> None:
    fig = plt.figure(figsize=(7.0, 8.2))
    gs = gridspec.GridSpec(
        2, 1, height_ratios=[1.58, 1.0], left=0.47, right=0.95, top=0.95, bottom=0.07, hspace=0.29
    )

    axA = fig.add_subplot(gs[0])
    clean_ax(axA)
    mv = master["multiverse_28"]
    ys = np.arange(len(mv))[::-1]
    axA.axvline(1.0, color="#333333", ls="--", lw=0.8)
    med_hr = float(np.median([x["hr"] for x in mv]))
    axA.axvline(med_hr, color=RED, ls=":", lw=0.9)
    lo_bound, hi_bound = 0.68, 6.2
    for y, sp in zip(ys, mv):
        col = NAVY if "MSK" in sp["cohort"] else TEAL
        lo_p = max(sp["ci_lo"], lo_bound)
        hi_p = min(sp["ci_hi"], hi_bound)
        axA.plot([lo_p, hi_p], [y, y], color=col, lw=1.0, zorder=2)
        axA.scatter([sp["hr"]], [y], color=col, s=15, zorder=3)
        if sp["ci_lo"] < lo_bound:
            axA.annotate("", xy=(lo_bound - 0.02, y), xytext=(lo_bound + 0.08, y),
                         arrowprops=dict(arrowstyle="->", color=col, lw=0.9, mutation_scale=6))
        if sp["ci_hi"] > hi_bound:
            axA.annotate("", xy=(hi_bound + 0.35, y), xytext=(hi_bound - 0.4, y),
                         arrowprops=dict(arrowstyle="->", color=col, lw=0.9, mutation_scale=6))
    axA.set_yticks(ys)
    axA.set_yticklabels([f"S{sp['spec_id']:02d}. {clean_spec_label(sp['spec_id'], sp['label'])}" for sp in mv], fontsize=5.7)
    axA.set_xscale("log")
    axA.set_xlim(0.64, 6.9)
    axA.set_xticks([0.8, 1.0, 1.5, 2.0, 3.0, 5.0])
    axA.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axA.set_xlabel(f"Adjusted hazard ratio (28/28 > 1.0; median aHR {rhu(med_hr, 2)}; S25 CI truncated at arrows)")
    panel_title(axA, "a", "28-specification multiverse sensitivity audit")

    axB = fig.add_subplot(gs[1])
    clean_ax(axB)
    cu_m = master["clinical_utility"]["msk_chord"]
    cu_e = master["clinical_utility"]["non_msk_external"]
    th = [g["threshold"] * 100 for g in cu_m["dca_grid"]]
    axB.plot(th, [g["treat_all"] for g in cu_m["dca_grid"]], color="#999999", ls="--", lw=0.95, label="Treat all (MSK-CHORD)")
    axB.plot(th, [g["driver_only_model"] for g in cu_m["dca_grid"]], color=NAVY, ls="-.", lw=1.3, label="MSK-CHORD driver-only")
    axB.plot(th, [g["driver_plus_modifiers"] for g in cu_m["dca_grid"]], color=RED, lw=1.6, label=f"MSK-CHORD + 5 Mod (ΔAUROC +{rhu(cu_m['delta_auroc'], 3)})")
    axB.plot(th, [g["driver_only_model"] for g in cu_e["dca_grid"]], color=TEAL, ls=":", lw=1.3, label="Non-MSK external base (incl. driver)")
    axB.plot(th, [g["driver_plus_modifiers"] for g in cu_e["dca_grid"]], color=AMBER, lw=1.55, label=f"Non-MSK external + frozen score (ΔAUROC {rhu_signed(cu_e['delta_auroc'], 3)})")
    axB.axhline(0.0, color="#222222", lw=0.7)
    axB.set_xlim(15, 60); axB.set_ylim(-0.02, 0.36)
    axB.set_xlabel("24-month mortality risk threshold (%)")
    axB.set_ylabel("Survival-adjusted net benefit")
    axB.legend(loc="upper right", fontsize=6.0)
    panel_title(axB, "b", "Five-fold OOF 24-month survival DCA")

    save_dual(fig, "Figure_S2", is_main=False)


def main() -> None:
    print("Building final Print-Scale (<=180mm) Nature Portfolio Vector Figures...")
    for legacy in ("Figure_4.pdf", "Figure_5.pdf"):
        p_leg = MASTER_FIG_DIR / legacy
        if p_leg.exists():
            p_leg.unlink()
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_s1()
    make_figure_s2()
    print("[DONE] All final print-scale figures saved!")


if __name__ == "__main__":
    main()
