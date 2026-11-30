"""Step 07 (Major Revision v2): Generate 4 publication-grade multi-panel figures
(exact 6.25 in width, 300 DPI PNG + TrueType-embedded vector PDF, 14 pt Arial Bold
panel labels A-D, >= 6.0 pt minimum regular font size, zero underscores/pipes,
Arial mathtext italics, zero clipped error bars or points) with automated PyMuPDF
vector & typography auditing.

Major Revision v2 fixes:
  - Fig. 1A: Symmetric percolation curve with dashed 40%-30% 3-mer lower-bound band
             and accurate custom-heuristic 'HC' naming (not CD-HIT).
  - Fig. 1B: Expanded y-axis so DRAMP temporal 95% CI (-0.524) is 100% unclipped,
             plus compact R11 fixed-cohort controlled attribution callout.
  - Fig. 1C: Strictly ASSAYED-ONLY primary Track 2 binary tasks (strict HC50<=50 uM
             hemolysis, GRAMPA assayed antibacterial/antifungal <=16 uM, DRAMP assayed
             antifungal <=16 uM, external Hemolytik <50%) — no tag-absence negatives.
  - Fig. 1D: Opportunistic molds taxonomy + v2 symmetric CC80 LOSO / Bact->Fung ML.
  - Fig. 2A-B: Reference self-inclusion removed (E. coli excluded from Gram- dest.),
               displaying BOTH n_paired and n_ref_active denominators + Spearman rho.
  - Fig. 2C-D: Explicitly separates 'Activity-tag annotation prevalence' (C) from
               paired MIC asymmetry (D), showing Plant* (2x sens., n=10, CI spanning 0)
               honestly without overclaiming negative plant inversion.
  - Fig. 3A-D: Observational landscape title (no 'Pareto wall'/'mechanism'), exact vs.
               right-censored HC50 markers (circles vs. open upward triangles), exact-only
               frontier, strict interval-definite MIC bins, and explicit BH-FDR q<0.05
               significance markers (filled vs. open symbols) in Panel D.
  - Fig. 4A-D: Rescued missingness (78.4%/83.7%), foregrounded CC80 cluster-bootstrap
               95% CIs, explicit separation of exact reconciliation vs. direct d=1
               neighborhood hazard (*not direct assay), same-cohort vs. changed-cohort
               PU contrasts, and IID Reference Power Benchmark (0/111 meet n=29 or 59).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_bootstrap import bootstrap_runtime

ROOT = bootstrap_runtime()
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Arial",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 7.3,
    "axes.titlesize": 7.9,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 6.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

# Colorblind-safe Okabe-Ito + publication palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#666666"
C_DARK = "#222222"
C_RED = "#B2182B"


def add_panel_label(fig: plt.Figure, ax: plt.Axes, letter: str, dx: float = -0.085, dy: float = 0.022) -> None:
    bbox = ax.get_position()
    x_pos = max(0.010, bbox.x0 + dx)
    y_pos = min(0.988, bbox.y1 + dy)
    fig.text(
        x_pos, y_pos, letter,
        fontsize=14, fontweight="bold", fontfamily="Arial",
        va="bottom", ha="left", color="#000000",
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGURES / f"{stem}.pdf", format="pdf")
    fig.savefig(FIGURES / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)
    print(f"[07-v2] Saved {stem}.pdf & {stem}.png")


# ---------------------------------------------------------------------------
# Figure 1: Symmetric Homology Percolation, R11 Attribution & Assayed-Only ML
# ---------------------------------------------------------------------------

def make_figure1() -> None:
    perc = pd.read_csv(RESULTS / "homology_percolation_curve.csv").sort_values("identity_threshold", ascending=False)
    t1 = pd.read_csv(RESULTS / "ml_track1_mic_benchmarks.csv")
    t2 = pd.read_csv(RESULTS / "ml_track2_peptide_benchmarks.csv")
    loso = pd.read_csv(RESULTS / "ml_track1_loso_cross_kingdom.csv")
    r11 = pd.read_csv(RESULTS / "ml_matched_cohort_attribution.csv").set_index("intervention_arm")

    fig = plt.figure(figsize=(6.25, 7.10))
    gs_top = fig.add_gridspec(1, 2, left=0.10, right=0.97, top=0.87, bottom=0.54, wspace=0.35)
    gs_bot = fig.add_gridspec(1, 2, left=0.12, right=0.97, top=0.39, bottom=0.09, wspace=0.39)

    # Panel A: Symmetric All-Pairs Percolation (>=40% exact; 30% 3-mer lower bound)
    axA = fig.add_subplot(gs_top[0, 0])
    exact_df = perc.loc[perc["graph_completeness"] == "Exact_AllPairs_Eq1"]
    cand_df = perc.loc[perc["identity_threshold"] <= 0.40]

    axA.axvspan(50, 70, color="#FFF2E0", alpha=0.75, zorder=0)
    axA.axvspan(27, 40, color="#F2F2F2", alpha=0.75, zorder=0)
    axA.plot(exact_df["identity_threshold"] * 100.0, exact_df["cc_largest_component_frac"] * 100.0,
             color=C_RED, marker="o", ms=3.4, lw=1.4, label="CC largest (exact)")
    axA.plot(cand_df["identity_threshold"] * 100.0, cand_df["cc_largest_component_frac"] * 100.0,
             color=C_RED, ls=":", marker="o", mfc="#FFFFFF", mec=C_RED, ms=3.4, lw=1.2)
    axA.plot(exact_df["identity_threshold"] * 100.0, exact_df["hc_frac_edges_leaked"] * 100.0,
             color=C_BLUE, marker="s", ms=3.2, lw=1.4, label="Heuristic HC leak")
    axA.plot(cand_df["identity_threshold"] * 100.0, cand_df["hc_frac_edges_leaked"] * 100.0,
             color=C_BLUE, ls=":", marker="s", mfc="#FFFFFF", mec=C_BLUE, ms=3.2, lw=1.2)
    axA.plot(exact_df["identity_threshold"] * 100.0, exact_df["cc_frac_in_multimember"] * 100.0,
             color=C_GRAY, ls="--", lw=1.0, label="≥2-member CC")
    axA.plot([], [], color=C_DARK, ls=":", lw=1.1, label="30% 3-mer bound")

    p50 = perc.set_index("identity_threshold").loc[0.50]
    axA.invert_xaxis()
    axA.set_xlim(97, 27)
    axA.set_ylim(0, 104)
    axA.set_yticks([0, 20, 40, 60, 80, 100])
    axA.set_xlabel("Symmetric NW identity threshold (%)")
    axA.set_ylabel("Percentage (%)")
    axA.set_title("Percolation vs. heuristic leakage", pad=27)
    axA.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.005),
        ncol=2, fontsize=6.0, handlelength=1.4, columnspacing=0.55, labelspacing=0.15, borderpad=0.1,
    )
    axA.text(60, 5, "Percolation\nzone", ha="center", va="bottom", fontsize=6.0, color=C_ORANGE, fontweight="bold")
    axA.annotate(
        f"CC50: {p50['cc_largest_component_frac']*100:.1f}%\nHC50 leak: {p50['hc_frac_edges_leaked']*100:.1f}%",
        xy=(50, float(p50["cc_largest_component_frac"]) * 100.0), xytext=(95, 52),
        fontsize=6.0, color=C_DARK,
        bbox={"boxstyle": "round,pad=0.2", "fc": "#FFFFFF", "ec": "#CCCCCC", "lw": 0.45},
        arrowprops={"arrowstyle": "->", "color": C_DARK, "lw": 0.65},
    )
    add_panel_label(fig, axA, "A", dx=-0.088, dy=0.068)

    # Panel B: Track 1 MIC Regression Decay (UNCLIPPED CIs + R11 Fixed-Cohort Box)
    axB = fig.add_subplot(gs_top[0, 1])
    t1_regs = [
        ("0a_Pair_Random5CV", "Pair\nrand."),
        ("1a_PeptideID_Blocked5CV", "Pep-\nID"),
        ("1b_ED1_Blocked5CV", "ED1\nblk."),
        ("1c_CC80_Blocked5CV", "CC80\ntrans."),
        ("2a_HC50_Greedy5CV", "HC50\nheur.*"),
        ("2b_HC50_ExactMaxID_lt50_EDgt3", "MaxID\n<50%"),
        ("2d_HC40_ExactMaxID_lt40_EDgt3", "MaxID\n<40%"),
    ]
    g_h = t1.loc[(t1["task"] == "GRAMPA_MIC_log10uM") & (t1["model"] == "HistGBM")].set_index("regime")
    d_h = t1.loc[(t1["task"] == "DRAMP5_StrictMIC_log10uM") & (t1["model"] == "HistGBM")].set_index("regime")

    xb = np.arange(len(t1_regs) + 1)
    g_vals = [float(g_h.loc[r, "r2"]) for r, _ in t1_regs] + [np.nan]
    g_lo = [float(g_h.loc[r, "r2"] - g_h.loc[r, "r2_ci_low"]) for r, _ in t1_regs] + [np.nan]
    g_hi = [float(g_h.loc[r, "r2_ci_high"] - g_h.loc[r, "r2"]) for r, _ in t1_regs] + [np.nan]

    d_keys = [r for r, _ in t1_regs] + ["4c_Temporal_2019_2026_MaxID_lt50_EDgt3"]
    d_vals = [float(d_h.loc[r, "r2"]) for r in d_keys]
    d_lo = [float(d_h.loc[r, "r2"] - d_h.loc[r, "r2_ci_low"]) for r in d_keys]
    d_hi = [float(d_h.loc[r, "r2_ci_high"] - d_h.loc[r, "r2"]) for r in d_keys]

    min_ci = min([float(d_h.loc[r, "r2_ci_low"]) for r in d_keys] + [float(g_h.loc[r, "r2_ci_low"]) for r, _ in t1_regs])
    max_ci = max([float(d_h.loc[r, "r2_ci_high"]) for r in d_keys] + [float(g_h.loc[r, "r2_ci_high"]) for r, _ in t1_regs])
    y_bot = min(-0.62, math.floor(min_ci * 10.0) / 10.0 - 0.05)
    y_top = max(0.58, math.ceil(max_ci * 10.0) / 10.0 + 0.05)

    axB.axhline(0.0, color=C_GRAY, ls=":", lw=0.8)
    axB.errorbar(xb[:-1] - 0.12, g_vals[:-1], yerr=[g_lo[:-1], g_hi[:-1]], fmt="o-", color=C_BLUE, ms=3.6, lw=1.15, capsize=1.9, elinewidth=0.75, label="GRAMPA (HistGBM)")
    axB.errorbar(xb + 0.12, d_vals, yerr=[d_lo, d_hi], fmt="s-", color=C_ORANGE, ms=3.4, lw=1.15, capsize=1.9, elinewidth=0.75, label="DRAMP 5.0 (strict)")
    axB.set_xticks(xb)
    axB.set_xticklabels([l for _, l in t1_regs] + ["19–26\n<50%"], fontsize=6.0)
    axB.set_ylabel("MIC regression $\\it{R}^2$ (95% CI)")
    axB.set_ylim(y_bot, y_top)
    axB.set_title("Track 1: MIC regression decay", pad=27)
    axB.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=2, fontsize=6.0, columnspacing=0.6, handletextpad=0.3)

    hc50_leak = float(g_h.loc["2a_HC50_Greedy5CV", "frac_test_ge50_in_train"]) * 100.0
    axB.annotate(
        f"*{hc50_leak:.1f}% leaked",
        xy=(4.0, float(g_h.loc["2a_HC50_Greedy5CV", "r2"]) + 0.05), xytext=(4.2, y_top - 0.10),
        ha="center", fontsize=6.0, color=C_RED, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.65},
    )
    r_ctrl = float(r11.loc["2_SizeMatched_RandomPruned_Control_With_Homologs", "r2"])
    r_prun = float(r11.loc["3_HomologPruned_Zero_ge50pct_or_ED3_In_Train", "r2"])
    axB.text(
        0.025, 0.04,
        f"Fixed test ($\\it{{n}}$=28,020):\nSize-ctrl $\\it{{R}}^2$={r_ctrl:.3f}\nHom-pruned={r_prun:.3f}",
        transform=axB.transAxes, ha="left", va="bottom", fontsize=6.0, color=C_DARK,
        bbox={"boxstyle": "round,pad=0.2", "fc": "#F7F7F7", "ec": "#CCCCCC", "lw": 0.45},
    )
    add_panel_label(fig, axB, "B", dx=-0.088, dy=0.068)

    # Panel C: Track 2 ASSAYED-ONLY Primary Binary Tasks (NO tag-absence negatives!)
    axC = fig.add_subplot(gs_bot[0, 0])
    t2_regs = [
        ("0_UniquePep_Random5CV", "Pep\nrand."),
        ("1b_CC80_Blocked5CV", "CC80\ntrans."),
        ("2a_HC50_Greedy5CV", "HC50\nheur."),
        ("2b_HC50_ExactMaxID_lt50_EDgt3", "MaxID\n<50%"),
        ("2d_HC40_ExactMaxID_lt40_EDgt3", "MaxID\n<40%"),
    ]
    t2_h = t2.loc[t2["model"] == "HistGBM"]
    xc = np.arange(len(t2_regs))
    axC.axhline(0.50, color=C_GRAY, ls="--", lw=0.8)
    for task_k, tlab, col, mk, off in [
        ("AssayedOnly_Hemolysis_StrictHC50_le50uM", "Hemolysis (HC50)", C_RED, "o", -0.18),
        ("AssayedOnly_Antibacterial_MIC16_GRAMPA", "GRAMPA bact.", C_BLUE, "s", -0.06),
        ("AssayedOnly_Antifungal_MIC16_GRAMPA", "GRAMPA fungi", C_TEAL, "^", 0.06),
        ("AssayedOnly_Antifungal_StrictMIC16_DRAMP5", "DRAMP fungi", C_AMBER, "D", 0.18),
    ]:
        sub = t2_h.loc[t2_h["task"] == task_k].set_index("regime")
        ys = [float(sub.loc[r, "auroc"]) if r in sub.index else np.nan for r, _ in t2_regs]
        elo = [float(sub.loc[r, "auroc"] - sub.loc[r, "auroc_ci_low"]) if r in sub.index else np.nan for r, _ in t2_regs]
        ehi = [float(sub.loc[r, "auroc_ci_high"] - sub.loc[r, "auroc"]) if r in sub.index else np.nan for r, _ in t2_regs]
        axC.errorbar(xc + off, ys, yerr=[elo, ehi], fmt=f"{mk}-", color=col, ms=3.3, lw=1.05, capsize=1.6, elinewidth=0.68, label=tlab)

    ext_h = t2_h.loc[
        (t2_h["task"] == "AssayedOnly_Hemolysis_StrictHC50_le50uM")
        & (t2_h["regime"] == "5c_External_Hemolytik_MaxID_lt50_EDgt3")
    ].iloc[0]
    axC.errorbar(
        [4.82], [float(ext_h["auroc"])],
        yerr=[[float(ext_h["auroc"] - ext_h["auroc_ci_low"])], [float(ext_h["auroc_ci_high"] - ext_h["auroc"])]],
        fmt="*", color=C_PURPLE, ms=5.8, capsize=1.8, elinewidth=0.75, label="Ext. Hem. <50%",
    )
    axC.set_xticks(list(xc) + [4.82])
    axC.set_xticklabels([l for _, l in t2_regs] + ["Ext.\n<50%"], fontsize=6.0)
    axC.set_xlim(-0.45, 5.22)
    axC.set_ylim(0.18, 0.99)
    axC.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    axC.set_ylabel("Assayed-only AUROC (95% CI)")
    axC.set_title("Track 2: Assayed-only binary", pad=36)
    axC.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=2, fontsize=6.0, columnspacing=0.45, handletextpad=0.25, labelspacing=0.10)
    add_panel_label(fig, axC, "C", dx=-0.105, dy=0.086)

    # Panel D: Cross-Kingdom Bacteria-Trained -> Fungal-Species & LOSO CC80-Blocked ML
    axD = fig.add_subplot(gs_bot[0, 1])
    loso_specs = [
        ("Target_Group", "Gram_Negative_Bacteria", "LOSO: Gram− bact."),
        ("Target_Group", "Gram_Positive_Bacteria", "LOSO: Gram+ bact."),
        ("Target_Group", "Fungi_Yeast", "LOSO: Yeast"),
        ("Target_Group", "Fungi_Filamentous_Opportunistic", "LOSO: Opport. mold"),
        ("Target_Group", "Fungi_Filamentous_Plant", "LOSO: Plant fungi"),
        ("CrossKingdom_BactTrain_To_FungalSp", "Candida albicans", "Bact→$\\it{C. albicans}$"),
        ("CrossKingdom_BactTrain_To_FungalSp", "Fusarium oxysporum", "Bact→$\\it{F. oxysporum}$"),
        ("CrossKingdom_BactTrain_To_FungalSp", "Botrytis cinerea", "Bact→$\\it{B. cinerea}$"),
        ("CrossKingdom_BactTrain_To_FungalSp", "Aspergillus fumigatus", "Bact→$\\it{A. fumigatus}$"),
        ("CrossKingdom_BactTrain_To_FungalSp", "Cryptococcus neoformans", "Bact→$\\it{C. neoformans}$"),
    ]
    ylabs, r2s, cols_d, aucs = [], [], [], []
    for lv, tg, lab in loso_specs:
        row = loso.loc[(loso["held_out_level"] == lv) & (loso["held_out_target"] == tg)].iloc[0]
        ylabs.append(lab)
        r2s.append(float(row["r2"]))
        aucs.append(float(row["bin16_auroc"]))
        cols_d.append(C_BLUE if lv == "Target_Group" else C_ORANGE)
    yd = np.arange(len(ylabs))
    axD.axvline(0.0, color=C_DARK, lw=0.8)
    axD.barh(yd, r2s, height=0.64, color=cols_d, edgecolor=C_DARK, lw=0.4)
    axD.set_yticks(yd)
    axD.set_yticklabels(ylabs, fontsize=6.0)
    axD.invert_yaxis()
    axD.set_xlim(-0.22, 0.34)
    axD.set_xlabel("Held-out MIC $\\it{R}^2$ (CC80-blocked)")
    axD.set_title("LOSO & cross-kingdom ML", pad=22)
    for i, (rv, av) in enumerate(zip(r2s, aucs)):
        x_t = max(rv, 0.0) + 0.012
        axD.text(x_t, i, f"AUC {av:.2f}", va="center", ha="left", fontsize=6.0, color=C_DARK)
    leg_d = [Patch(fc=C_BLUE, ec=C_DARK, lw=0.4, label="Leave-group-out"), Patch(fc=C_ORANGE, ec=C_DARK, lw=0.4, label="Bacteria→Fungus")]
    axD.legend(handles=leg_d, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.005), ncol=2, fontsize=6.0, columnspacing=0.6, handletextpad=0.3)
    add_panel_label(fig, axD, "D", dx=-0.168, dy=0.062)

    save_fig(fig, "Fig1_analog_percolation_and_ml_leakage")


# ---------------------------------------------------------------------------
# Figure 2: Cross-Kingdom Transfer (No Self-Inclusion) & Origin Annotations vs. Paired MICs
# ---------------------------------------------------------------------------

def make_figure2() -> None:
    tr = pd.read_csv(RESULTS / "cross_kingdom_transfer_matrix.csv")
    ko = pd.read_csv(RESULTS / "origin_kingdom_activity_architecture.csv")
    orig_s = pd.read_csv(RESULTS / "cross_kingdom_origin_modification_sensitivity.csv")
    eb = pd.read_csv(RESULTS / "cross_target_eb_discordance.csv").set_index("min_target_groups")

    fig = plt.figure(figsize=(6.25, 6.85))
    gs_top = fig.add_gridspec(1, 2, left=0.10, right=0.97, top=0.90, bottom=0.55, wspace=0.33)
    gs_bot = fig.add_gridspec(1, 2, left=0.14, right=0.97, top=0.40, bottom=0.09, wspace=0.40)

    groups = [
        ("Gram_Negative_Bacteria", "Other\nGram−"),
        ("Gram_Positive_Bacteria", "Gram+\nbact."),
        ("Fungi_Yeast", "Yeast"),
        ("Fungi_Filamentous_Plant", "Plant\nfungi"),
        ("Fungi_Filamentous_Opportunistic", "Opport.\nmolds"),
    ]
    g_ec = tr.loc[(tr["corpus"] == "GRAMPA_ChemEntity") & (tr["reference_target"] == "Escherichia coli")].set_index("destination_target")
    d_ec = tr.loc[(tr["corpus"] == "DRAMP5_StrictMIC_IntervalDefinite") & (tr["reference_target"] == "Escherichia coli")].set_index("destination_target")

    # Panel A: Potency Loss (Delta log10 MIC among E. coli-potent chemical entities, excl. self)
    axA = fig.add_subplot(gs_top[0, 0])
    xa = np.arange(len(groups))
    w = 0.26
    g_raw = [float(g_ec.loc[k, "active_delta_log10_raw"]) for k, _ in groups]
    g_cc = [float(g_ec.loc[k, "active_delta_log10_cc80_eq"]) for k, _ in groups]
    d_raw = [float(d_ec.loc[k, "active_delta_log10_raw"]) for k, _ in groups]
    axA.bar(xa - w, g_raw, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.4, label="GRAMPA raw")
    axA.bar(xa, g_cc, width=w, color=C_SKY, edgecolor=C_DARK, lw=0.4, label="GRAMPA CC80-eq")
    axA.bar(xa + w, d_raw, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.4, label="DRAMP 5.0")
    axA.set_xticks(xa)
    axA.set_xticklabels([l for _, l in groups], fontsize=6.0)
    axA.set_ylabel("$\\Delta\\log_{10}$ MIC vs. $\\it{E. coli}$ (+ = weaker)")
    axA.set_ylim(0, 1.08)
    axA.set_title("Cross-kingdom potency loss", pad=18)
    axA.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=3, fontsize=6.0, columnspacing=0.45, handletextpad=0.25)
    f_g = float(g_ec.loc["Fungi_Filamentous_Opportunistic", "active_fold_loss_raw"])
    f_d = float(d_ec.loc["Fungi_Filamentous_Opportunistic", "active_fold_loss_raw"])
    axA.text(4.0, max(g_raw[-1], d_raw[-1]) + 0.04, f"{f_g:.1f}–{f_d:.1f}×\nweaker", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_RED)
    add_panel_label(fig, axA, "A", dx=-0.088, dy=0.048)

    # Panel B: Active-to-Active Retention (<= 16 uM) showing BOTH n_paired and n_ref_active
    axB = fig.add_subplot(gs_top[0, 1])
    ret_raw = [float(g_ec.loc[k, "retention16_raw"]) * 100.0 for k, _ in groups]
    ret_lo = [float(g_ec.loc[k, "retention16_raw"] - g_ec.loc[k, "retention16_ci_low"]) * 100.0 for k, _ in groups]
    ret_hi = [float(g_ec.loc[k, "retention16_ci_high"] - g_ec.loc[k, "retention16_raw"]) * 100.0 for k, _ in groups]
    ret_cc = [float(g_ec.loc[k, "retention16_cc80_eq"]) * 100.0 for k, _ in groups]
    ret_sp = [float(g_ec.loc[k, "retention16_species_eq"]) * 100.0 for k, _ in groups]

    axB.errorbar(xa - 0.12, ret_raw, yerr=[ret_lo, ret_hi], fmt="o-", color=C_BLUE, ms=4.0, lw=1.25, capsize=2.1, elinewidth=0.78, label="Raw (95% CI)")
    axB.plot(xa, ret_cc, "s--", color=C_TEAL, ms=3.8, lw=1.1, label="CC80-equal")
    axB.plot(xa + 0.12, ret_sp, "^:", color=C_ORANGE, ms=4.0, lw=1.1, label="Species-equal")
    axB.set_xticks(xa)
    axB.set_xticklabels([l for _, l in groups], fontsize=6.0)
    axB.set_xlim(-0.55, 4.55)
    axB.set_ylabel("Potency retention ≤16 µM (%)")
    axB.set_ylim(8, 102)
    axB.set_yticks([20, 40, 60, 80, 100])
    axB.set_title("Retention (excl. anchor species)", pad=18)
    axB.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=3, fontsize=6.0, columnspacing=0.45, handletextpad=0.25)
    for i, (gk, _) in enumerate(groups):
        rho_v = float(g_ec.loc[gk, "spearman_rho_raw"])
        n_p = int(g_ec.loc[gk, "n_paired_entities"])
        n_a = int(g_ec.loc[gk, "n_ref_active_entities"])
        axB.text(i, 10.5, f"$\\rho$={rho_v:.2f}\n{n_p}/{n_a}", ha="center", va="bottom", fontsize=6.0, color=C_GRAY)
    add_panel_label(fig, axB, "B", dx=-0.088, dy=0.048)

    # Panel C: Activity-Tag Annotation Prevalence (explicitly separated from paired MICs!)
    axC = fig.add_subplot(gs_bot[0, 0])
    ko_idx = ko.set_index("origin_class")
    oc_order = [
        ("Plant", "Plant"),
        ("Arthropod_Insect", "Arthropod"),
        ("Amphibian", "Amphibian"),
        ("Mammal_Vertebrate", "Vertebrate"),
        ("Microbial", "Microbial"),
        ("Synthetic", "Synthetic"),
    ]
    yc = np.arange(len(oc_order))
    af_v = [float(ko_idx.loc[k, "antifungal_tag_rate_cc80_eq"]) * 100.0 for k, _ in oc_order]
    ab_v = [float(ko_idx.loc[k, "antibacterial_tag_rate_cc80_eq"]) * 100.0 for k, _ in oc_order]
    cy_v = [float(ko_idx.loc[k, "cys_rich_seq_proxy_rate"]) * 100.0 for k, _ in oc_order]

    h = 0.36
    axC.barh(yc - h / 2, af_v, height=h, color=C_TEAL, edgecolor=C_DARK, lw=0.4, label="Antifung. tag (CC80)")
    axC.barh(yc + h / 2, ab_v, height=h, color=C_BLUE, edgecolor=C_DARK, lw=0.4, label="Antibact. tag (CC80)")
    axC.scatter(cy_v, yc, marker="D", s=16, facecolors="#FFFFFF", edgecolors=C_ORANGE, lw=0.9, zorder=5, label="Cys-rich proxy (%)")
    axC.set_yticks(yc)
    axC.set_yticklabels([l for _, l in oc_order], fontsize=6.0)
    axC.invert_yaxis()
    axC.set_xlim(0, 102)
    axC.set_xticks([0, 20, 40, 60, 80, 100])
    axC.set_xlabel("Annotated entities (%)")
    axC.set_title("Activity-tag annotation prevalence", pad=28)
    axC.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=2, fontsize=6.0, columnspacing=0.45, handletextpad=0.25, labelspacing=0.14)
    add_panel_label(fig, axC, "C", dx=-0.125, dy=0.068)

    # Panel D: Paired Fungi - Bacteria MIC Shift (Strict Exact + Sparse Plant 2x Sensitivity!)
    axD = fig.add_subplot(gs_bot[0, 1])
    os_ex = orig_s.loc[orig_s["cohort"] == "StrictMIC_ExactPoint"].set_index("stratum")
    os_2x = orig_s.loc[orig_s["cohort"] == "StrictMIC_PointSubst2x_Sens"].set_index("stratum")

    d_specs = [
        (os_2x, "Origin_Plant", f"Plant* ($\\it{{n}}$={int(os_2x.loc['Origin_Plant', 'n_chem_entities'])})", C_AMBER),
        (os_ex, "Origin_Amphibian", f"Amphibian ({int(os_ex.loc['Origin_Amphibian', 'n_chem_entities'])})", C_ORANGE),
        (os_ex, "Origin_Arthropod_Insect", f"Arthropod ({int(os_ex.loc['Origin_Arthropod_Insect', 'n_chem_entities'])})", C_ORANGE),
        (os_ex, "Origin_Synthetic", f"Synthetic ({int(os_ex.loc['Origin_Synthetic', 'n_chem_entities'])})", C_ORANGE),
        (os_ex, "Origin_Mammal_Vertebrate", f"Vertebrate ({int(os_ex.loc['Origin_Mammal_Vertebrate', 'n_chem_entities'])})", C_ORANGE),
        (os_ex, "CysRich_SeqProxy_Only", f"Cys-rich ({int(os_ex.loc['CysRich_SeqProxy_Only', 'n_chem_entities'])})", C_BLUE),
    ]
    yd = np.arange(len(d_specs))
    d_pt, d_lo, d_hi, d_cc, d_cols, d_labs = [], [], [], [], [], []
    for tbl, key, lab, col in d_specs:
        r = tbl.loc[key]
        pt = float(r["mean_delta_fung_minus_bact_raw"])
        d_pt.append(pt)
        d_lo.append(pt - float(r["delta_raw_ci_low"]))
        d_hi.append(float(r["delta_raw_ci_high"]) - pt)
        d_cc.append(float(r["mean_delta_cc80_eq"]))
        d_cols.append(col)
        d_labs.append(lab)

    axD.axvline(0.0, color=C_DARK, lw=0.8)
    axD.barh(yd, d_pt, xerr=[d_lo, d_hi], height=0.56, color=d_cols, alpha=0.85, edgecolor=C_DARK, lw=0.4, capsize=2.0, error_kw={"lw": 0.75}, label="Raw (95% CI)")
    axD.scatter(d_cc, yd, marker="D", s=18, facecolors="#FFFFFF", edgecolors=C_DARK, lw=0.85, zorder=5, label="CC80-equal")
    axD.set_yticks(yd)
    axD.set_yticklabels(d_labs, fontsize=6.0)
    axD.set_ylim(6.75, -0.55)
    axD.set_xlim(-0.22, 0.72)
    axD.set_xlabel("$\\Delta\\log_{10}$ MIC (Fungi − Bacteria)")
    axD.set_title("Paired strict-MIC shift", pad=28)
    axD.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=2, fontsize=6.0, columnspacing=0.6, handletextpad=0.3)

    eb2 = eb.loc[2]
    axD.text(
        0.50, 0.03,
        f"*Plant <10 exact (2× sens.); EB ($\\it{{n}}$={int(eb2['n_chem_entities']):,}): disc. {eb2['within_entity_pairwise_discordance_unweighted']*100:.1f}%",
        transform=axD.transAxes, ha="center", va="bottom", fontsize=6.0,
        bbox={"boxstyle": "round,pad=0.18", "fc": "#F7F7F7", "ec": "#CCCCCC", "lw": 0.45},
    )
    add_panel_label(fig, axD, "D", dx=-0.160, dy=0.068)

    save_fig(fig, "Fig2_cross_kingdom_activity_barrier")


# ---------------------------------------------------------------------------
# Figure 3: Observed Strict Potency-Selectivity Landscape & BH-FDR Biophysical Correlates
# ---------------------------------------------------------------------------

def make_figure3() -> None:
    pts = pd.read_csv(RESULTS / "pareto_dramp5_points.csv")
    bins = pd.read_csv(RESULTS / "pareto_hemolysis_by_mic_bin.csv")
    qsum = pd.read_csv(RESULTS / "pareto_potency_toxicity_summary.csv").set_index("subset")
    breg = pd.read_csv(RESULTS / "pareto_biophysical_regressions.csv")

    fig = plt.figure(figsize=(6.25, 7.05))
    gs_top = fig.add_gridspec(1, 2, left=0.10, right=0.97, top=0.87, bottom=0.54, wspace=0.33)
    gs_bot = fig.add_gridspec(1, 2, left=0.11, right=0.97, top=0.39, bottom=0.09, wspace=0.43)

    # Panel A: Observed Strict MIC vs. Strict HC50 (Distinguishing Exact vs. Right-Censored!)
    axA = fig.add_subplot(gs_top[0, 0])
    xg = np.linspace(-2.6, 3.1, 120)
    for ti_val, ls_s in [(1, ":"), (10, "--"), (100, "-.")]:
        yg = xg + math.log10(ti_val)
        axA.plot(xg, yg, color="#BBBBBB", ls=ls_s, lw=0.72, zorder=1)
    axA.text(2.18, 2.38, "TI=1", fontsize=6.0, color=C_GRAY, rotation=32)
    axA.text(1.78, 3.00, "TI=10", fontsize=6.0, color=C_GRAY, rotation=32)
    axA.text(0.85, 3.10, "TI=100", fontsize=6.0, color=C_GRAY, rotation=32)

    ex_bact_only = pts.loc[(pts["is_exact_strict_hc50"] == 1) & (pts["dramp_fung_mic_exact_uM"].isna())]
    ex_fung_meas = pts.loc[(pts["is_exact_strict_hc50"] == 1) & (pts["dramp_fung_mic_exact_uM"].notna())]
    rc_all = pts.loc[pts["hem_strict_hc50_right_censored"] == 1]
    par_p = pts.loc[pts["is_pareto_frontier_exact_only"] == 1].sort_values("log10_mic")

    axA.scatter(ex_bact_only["log10_mic"], ex_bact_only["log10_hc50"], s=11, c=C_BLUE, alpha=0.45, edgecolors="none", zorder=2, label=f"Bact.-only MIC ({len(ex_bact_only)})")
    axA.scatter(ex_fung_meas["log10_mic"], ex_fung_meas["log10_hc50"], s=13, c=C_ORANGE, alpha=0.65, edgecolors="none", zorder=3, label=f"Fungal MIC ({len(ex_fung_meas)})")
    axA.scatter(rc_all["log10_mic"], rc_all["log10_hc50"], s=14, marker="^", facecolors="none", edgecolors=C_GRAY, lw=0.65, alpha=0.75, zorder=2, label=f"HC50> bound ({len(rc_all)})")
    axA.step(par_p["log10_mic"], par_p["log10_hc50"], where="post", color=C_RED, lw=1.25, zorder=4, label=f"Exact front ({len(par_p)})")
    axA.scatter(par_p["log10_mic"], par_p["log10_hc50"], s=20, facecolors=C_RED, edgecolors=C_DARK, lw=0.4, zorder=5)

    axA.set_xlim(-2.65, 3.10)
    axA.set_ylim(-0.45, 4.10)
    axA.set_xlabel("$\\log_{10}$ median exact MIC (µM; all targets)")
    axA.set_ylabel("$\\log_{10}$ strict HC50 (µM; higher = safer)")
    axA.set_title("Observed strict potency–HC50", pad=27)
    axA.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=2, fontsize=6.0, columnspacing=0.35, handletextpad=0.22, labelspacing=0.14)
    add_panel_label(fig, axA, "A", dx=-0.090, dy=0.068)

    # Panel B: Interval-Definite Binary Hemolysis Escalation across Strict MIC Bins
    axB = fig.add_subplot(gs_top[0, 1])
    bin_order = [">64 uM (Weak)", "16-64 uM (Moderate)", "4-16 uM (Potent)", "<=4 uM (Very potent)"]
    bin_lbls = [">64\nµM", "16–64\nµM", "4–16\nµM", "≤4\nµM"]
    xb = np.arange(len(bin_order))

    for cname, kind, col, ls_s, mk, lab, off in [
        ("DRAMP5_StrictIntervalDefinite", "Fungi", C_RED, "-", "o", "DRAMP Fungi", -0.09),
        ("GRAMPAxHemolytik_ChemEntity", "Fungi", C_ORANGE, "--", "^", "GR×Hem Fungi", -0.03),
        ("DRAMP5_StrictIntervalDefinite", "Bacteria", C_BLUE, "-", "s", "DRAMP Bact.", 0.03),
        ("GRAMPAxHemolytik_ChemEntity", "Bacteria", C_SKY, "--", "D", "GR×Hem Bact.", 0.09),
    ]:
        sub = bins.loc[(bins["corpus"] == cname) & (bins["kingdom"] == kind)].set_index("mic_bin").reindex(bin_order)
        v = sub["hemolysis_rate_raw"].to_numpy() * 100.0
        lo = (sub["hemolysis_rate_raw"] - sub["ci_low"]).to_numpy() * 100.0
        hi = (sub["ci_high"] - sub["hemolysis_rate_raw"]).to_numpy() * 100.0
        axB.errorbar(xb + off, v, yerr=[lo, hi], fmt=f"{mk}{ls_s}", color=col, ms=3.5, lw=1.15, capsize=1.8, elinewidth=0.68, label=lab)
    axB.set_xticks(xb)
    axB.set_xticklabels(bin_lbls, fontsize=6.0)
    axB.set_ylim(-2, 86)
    axB.set_yticks([0, 20, 40, 60, 80])
    axB.set_xlabel("Interval-definite MIC bin")
    axB.set_ylabel("Strict HC50 ≤50 µM (%)")
    axB.set_title("Hemolysis across MIC bins", pad=27)
    axB.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=2, fontsize=6.0, columnspacing=0.45, handletextpad=0.25, labelspacing=0.14)
    add_panel_label(fig, axB, "B", dx=-0.088, dy=0.068)

    # Panel C: Strict Exact HC50 Potent-and-Selective Fraction (Raw & CC80-eq)
    axC = fig.add_subplot(gs_bot[0, 0])
    c_specs = [
        ("DRAMP5_Bacteria_StrictExactMIC_vs_StrictExactHC50", "DRAMP\nBact.", C_BLUE),
        ("DRAMP5_Fungi_StrictExactMIC_vs_StrictExactHC50", "DRAMP\nFungi", C_ORANGE),
        ("GRAMPAxHemolytik_ChemEntity_Bacteria_StrictExactHC50", "GR×Hem\nBact.", C_SKY),
        ("GRAMPAxHemolytik_ChemEntity_Fungi_StrictExactHC50", "GR×Hem\nFungi", C_RED),
    ]
    xc = np.arange(len(c_specs))
    w = 0.36
    raw_sel = [float(qsum.loc[k, "frac_potent16_and_ti_ge10_raw"]) * 100.0 for k, _, _ in c_specs]
    cc_sel = [float(qsum.loc[k, "frac_potent16_and_ti_ge10_cc80_eq"]) * 100.0 for k, _, _ in c_specs]
    raw_lo = [float(qsum.loc[k, "frac_potent16_and_ti_ge10_raw"] - qsum.loc[k, "frac_potent16_and_ti_ge10_ci_low"]) * 100.0 for k, _, _ in c_specs]
    raw_hi = [float(qsum.loc[k, "frac_potent16_and_ti_ge10_ci_high"] - qsum.loc[k, "frac_potent16_and_ti_ge10_raw"]) * 100.0 for k, _, _ in c_specs]

    axC.bar(xc - w / 2, raw_sel, width=w, yerr=[raw_lo, raw_hi], color=[c for _, _, c in c_specs], edgecolor=C_DARK, lw=0.4, capsize=2.0, error_kw={"lw": 0.75}, label="Raw (95% CI)")
    axC.bar(xc + w / 2, cc_sel, width=w, color=[c for _, _, c in c_specs], alpha=0.45, edgecolor=C_DARK, lw=0.4, hatch="///", label="CC80-equal")
    axC.set_xticks(xc)
    axC.set_xticklabels([l for _, l, _ in c_specs], fontsize=6.0)
    axC.set_ylim(0, 68)
    axC.set_ylabel("Strict MIC ≤16 µM & TI ≥10 (%)")
    axC.set_title("Exact-HC50 selectivity gap", pad=18)
    axC.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=2, fontsize=6.0, columnspacing=0.6)
    for i, (k, _, _) in enumerate(c_specs):
        ti_m = float(qsum.loc[k, "median_ti_raw"])
        n_e = int(qsum.loc[k, "n_entities"])
        axC.text(i, max(raw_sel[i] + raw_hi[i], cc_sel[i]) + 1.5, f"TI={ti_m:.1f}\n($\\it{{n}}$={n_e})", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_DARK)
    add_panel_label(fig, axC, "C", dx=-0.098, dy=0.048)

    # Panel D: Biophysical Correlates with Explicit BH-FDR q < 0.05 Marking (Filled vs Open!)
    axD = fig.add_subplot(gs_bot[0, 1])
    terms = [
        ("z_eisenberg_hydro", "Hydrophobicity (SD)"),
        ("z_mu_h_alpha", "Helical $\\mu_H$ (SD)"),
        ("z_net_charge_ph74", "Net charge pH 7.4"),
        ("z_log_seq_len", "Log length (SD)"),
        ("z_trp_frac", "Trp fraction (SD)"),
        ("is_c_amidated", "C-term amidation"),
        ("is_cys_rich_disulfide", "Cys-rich proxy"),
    ]
    pot_m = breg.loc[breg["model_weighting"] == "Potency_ExactStrictHC50_WLS_CC80_EqualWt"].set_index("term")
    hem_m = breg.loc[breg["model_weighting"] == "Hemolysis_Logit_CC80_EqualWt"].set_index("term")
    ti_m = breg.loc[breg["model_weighting"] == "Log10TI_ExactStrictHC50_WLS_CC80_EqualWt"].set_index("term")

    yd = np.arange(len(terms))
    axD.axvline(0.0, color=C_DARK, lw=0.8)
    for off, mod_df, col, mk, lab in [
        (-0.22, pot_m, C_BLUE, "o", "Potency (−log MIC)"),
        (0.0, ti_m, C_TEAL, "s", "Exact $\\log_{10}$ TI"),
        (0.22, hem_m, C_RED, "^", "Hem. (log OR/2)"),
    ]:
        scale = 0.5 if "OR/2" in lab else 1.0
        for j_i, (t, _) in enumerate(terms):
            val = float(mod_df.loc[t, "coef_or_logOR"]) * scale
            lo = (float(mod_df.loc[t, "coef_or_logOR"]) - float(mod_df.loc[t, "ci_low"])) * scale
            hi = (float(mod_df.loc[t, "ci_high"]) - float(mod_df.loc[t, "coef_or_logOR"])) * scale
            q_val = float(mod_df.loc[t, "q_bh_within_model"])
            is_sig = q_val < 0.05
            axD.errorbar(
                [val], [j_i + off], xerr=[[lo], [hi]],
                fmt=mk, color=col, mfc=(col if is_sig else "#FFFFFF"), mec=col,
                ms=3.7, capsize=1.5, elinewidth=0.72,
            )
    leg_d3 = [
        Line2D([0], [0], marker="o", ls="none", color=C_BLUE, mfc=C_BLUE, ms=3.8, label="Potency (−log MIC)"),
        Line2D([0], [0], marker="s", ls="none", color=C_TEAL, mfc=C_TEAL, ms=3.8, label="Exact $\\log_{10}$ TI"),
        Line2D([0], [0], marker="^", ls="none", color=C_RED, mfc=C_RED, ms=3.8, label="Hem. (log OR/2)"),
        Line2D([0], [0], marker="o", ls="none", color=C_DARK, mfc=C_DARK, ms=3.5, label="Filled: BH $\\it{q}$<0.05"),
    ]
    axD.set_yticks(yd)
    axD.set_yticklabels([l for _, l in terms], fontsize=6.0)
    axD.invert_yaxis()
    axD.set_xlim(-0.85, 1.38)
    axD.set_xlabel("CC80-equal effect (95% CI)")
    axD.set_title("Biophysical correlates (BH-FDR)", pad=27)
    axD.legend(handles=leg_d3, frameon=False, loc="lower center", bbox_to_anchor=(0.42, 1.005), ncol=2, fontsize=6.0, columnspacing=0.4, handletextpad=0.22, labelspacing=0.14)
    add_panel_label(fig, axD, "D", dx=-0.168, dy=0.068)

    save_fig(fig, "Fig3_activity_toxicity_pareto_wall")


# ---------------------------------------------------------------------------
# Figure 4: Assay-Missingness, Conditional Reconciliation (Cluster CIs), PU & IID Power
# ---------------------------------------------------------------------------

def make_figure4() -> None:
    miss = pd.read_csv(RESULTS / "missingness_architecture_dramp5.csv").set_index("stratum")
    rec = pd.read_csv(RESULTS / "missingness_cross_db_reconciliation.csv").set_index("reconciliation")
    pu = pd.read_csv(RESULTS / "missingness_pu_ml_distortion.csv")
    fam = pd.read_csv(RESULTS / "family_safety_power_eb_surveillance.csv")
    a4 = json.loads((RESULTS / "analysis4_missingness_power_summary.json").read_text(encoding="utf-8"))
    p4 = a4["power_and_eb_audit"]
    puc = a4["pu_contrasts_histgbm"]

    fig = plt.figure(figsize=(6.25, 7.10))
    gs_top = fig.add_gridspec(1, 2, left=0.16, right=0.97, top=0.88, bottom=0.55, wspace=0.38)
    gs_bot = fig.add_gridspec(1, 2, left=0.11, right=0.97, top=0.39, bottom=0.09, wspace=0.36)

    # Panel A: DRAMP 5.0 Assay-Missingness Architecture (x strictly 0-100%)
    axA = fig.add_subplot(gs_top[0, 0])
    m_specs = [
        ("All_DRAMP5_General_Records", "All DRAMP 5.0"),
        ("Natural_Origin", "Natural origin"),
        ("Synthetic_Origin", "Synthetic"),
        ("Origin_Plant", "Plant origin"),
        ("Apparent_Antibacterial_Only", "Antibact.-only"),
        ("Apparent_Antifungal_Only", "Antifungal-only"),
    ]
    ya = np.arange(len(m_specs))
    h = 0.36
    hem_m = [float(miss.loc[k, "frac_hemolysis_untested"]) * 100.0 for k, _ in m_specs]
    cyt_m = [float(miss.loc[k, "frac_cytotoxicity_untested"]) * 100.0 for k, _ in m_specs]
    axA.barh(ya - h / 2, hem_m, height=h, color=C_ORANGE, edgecolor=C_DARK, lw=0.4, label="No hemolysis rec.")
    axA.barh(ya + h / 2, cyt_m, height=h, color=C_BLUE, edgecolor=C_DARK, lw=0.4, label="No cytotoxicity rec.")
    axA.set_yticks(ya)
    axA.set_yticklabels([l for _, l in m_specs], fontsize=6.0)
    axA.invert_yaxis()
    axA.set_xlim(0, 100)
    axA.set_xticks([0, 20, 40, 60, 80, 100])
    axA.set_xlabel("Entries lacking DRAMP record (%)")
    axA.set_title("DRAMP 5.0 unrecorded assays", pad=18)
    axA.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.005), ncol=2, fontsize=6.0, columnspacing=0.4, handletextpad=0.22)
    for i, hv in enumerate(hem_m):
        axA.text(max(hv - 2.0, 14.0), i - h / 2, f"{hv:.1f}%", va="center", ha="right", fontsize=6.0, color="#FFFFFF", fontweight="bold")
    add_panel_label(fig, axA, "A", dx=-0.145, dy=0.048)

    # Panel B: Conditional Cross-DB Reconciliation (Foregrounding CC80 Cluster-Bootstrap CIs!)
    axB = fig.add_subplot(gs_top[0, 1])
    hm4 = a4["headline_missingness"]
    r_seq = rec.loc["DRAMP_HemUntested_SeqOnly_in_Hemolytik_Sensitivity"]
    r_chm = rec.loc["DRAMP_HemUntested_ExactChemEntity_KnownState_in_Hemolytik"]
    r_ed1 = rec.loc["DRAMP_HemUntested_DirectED1_NeighborHazard_in_Hemolytik"]
    r_fng = rec.loc["DRAMP_AntibactOnly_SeqOnly_in_GRAMPAExclDRAMP_Fungi16"]

    base_r = float(hm4["dramp_assayed_baseline_seq_rate"]) * 100.0
    base_lo = (float(hm4["dramp_assayed_baseline_seq_rate"]) - float(hm4["dramp_assayed_baseline_seq_ci_low"])) * 100.0
    base_hi = (float(hm4["dramp_assayed_baseline_seq_ci_high"]) - float(hm4["dramp_assayed_baseline_seq_rate"])) * 100.0

    b_items = [
        ("DRAMP\nseq base", base_r, base_lo, base_hi, C_GRAY, None, None),
        (f"Hem. seq\n($\\it{{n}}$={int(r_seq['n_audited'])})", float(r_seq["raw_positive_rate"]) * 100.0,
         float(r_seq["raw_positive_rate"] - r_seq["cluster_boot_ci_low"]) * 100.0,
         float(r_seq["cluster_boot_ci_high"] - r_seq["raw_positive_rate"]) * 100.0,
         C_RED, float(r_seq["cc80_equal_weighted_rate"]) * 100.0, None),
        (f"Hem. cat.\n($\\it{{n}}$={int(r_chm['n_audited'])})", float(r_chm["raw_positive_rate"]) * 100.0,
         float(r_chm["raw_positive_rate"] - r_chm["cluster_boot_ci_low"]) * 100.0,
         float(r_chm["cluster_boot_ci_high"] - r_chm["raw_positive_rate"]) * 100.0,
         C_ORANGE, float(r_chm["cc80_equal_weighted_rate"]) * 100.0, None),
        (f"Direct\nED1*\n($\\it{{n}}$={int(r_ed1['n_audited'])})", float(r_ed1["raw_positive_rate"]) * 100.0,
         float(r_ed1["raw_positive_rate"] - r_ed1["cluster_boot_ci_low"]) * 100.0,
         float(r_ed1["cluster_boot_ci_high"] - r_ed1["raw_positive_rate"]) * 100.0,
         C_AMBER, float(r_ed1["cc80_equal_weighted_rate"]) * 100.0, "///"),
        (f"Bact.→\nFungi\n($\\it{{n}}$={int(r_fng['n_audited'])})", float(r_fng["raw_positive_rate"]) * 100.0,
         float(r_fng["raw_positive_rate"] - r_fng["cluster_boot_ci_low"]) * 100.0,
         float(r_fng["cluster_boot_ci_high"] - r_fng["raw_positive_rate"]) * 100.0,
         C_TEAL, float(r_fng["cc80_equal_weighted_rate"]) * 100.0, None),
    ]
    xb = np.arange(len(b_items))
    for i, (lbl, val, lo, hi, col, cc_r, ht) in enumerate(b_items):
        axB.bar([i], [val], width=0.62, yerr=[[lo], [hi]], color=col, edgecolor=C_DARK, lw=0.45,
                hatch=ht, capsize=2.0, error_kw={"lw": 0.72})
        if cc_r is not None:
            axB.scatter([i], [cc_r], marker="D", s=20, facecolors="#FFFFFF", edgecolors=C_DARK, lw=0.85, zorder=5)
        axB.text(i, val + hi + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_DARK)
    axB.set_xticks(xb)
    axB.set_xticklabels([it[0] for it in b_items], fontsize=6.0)
    axB.set_ylim(0, 74)
    axB.set_yticks([0, 20, 40, 60])
    axB.set_ylabel("Conditional overlap rate (%)")
    axB.set_title("Cross-DB audit (cluster 95% CI)", pad=18)
    leg_b = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#FFFFFF", markeredgecolor=C_DARK, ms=4.2, label="CC80-equal"),
        Patch(fc=C_AMBER, ec=C_DARK, hatch="///", lw=0.4, label="*Neighbor hazard"),
    ]
    axB.legend(handles=leg_b, frameon=False, loc="upper left", fontsize=6.0, handletextpad=0.3, borderpad=0.1)
    add_panel_label(fig, axB, "B", dx=-0.095, dy=0.048)

    # Panel C: PU Negative-Imputation Distortion (Same-Cohort vs. Changed-Cohort Clearly Separated!)
    axC = fig.add_subplot(gs_bot[0, 0])
    pu_h = pu.loc[pu["model"] == "HistGBM"].set_index("evaluation_scheme")
    c_rows = [
        ("Naive_PU_Evaluated_on_Contaminated_Untested0_Labels", "Naive PU\n(all, n=10k)"),
        ("Naive_PU_Evaluated_on_True_Assayed_Labels", "Naive PU\n(assayed)"),
        ("Proper_AssayedOnly_Evaluated_on_True_Assayed_Labels", "Assayed-only\n(assayed)"),
    ]
    xc = np.arange(len(c_rows))
    w = 0.25
    aucs_c = [float(pu_h.loc[k, "auroc"]) * 100.0 for k, _ in c_rows]
    ece_c = [float(pu_h.loc[k, "ece"]) * 100.0 for k, _ in c_rows]
    fsr_c = [float(pu_h.loc[k, "false_safety_rate_p_lt_020_among_toxic"]) * 100.0 for k, _ in c_rows]

    axC.bar(xc - w, aucs_c, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.4, label="AUROC (×100)")
    axC.bar(xc, fsr_c, width=w, color=C_RED, edgecolor=C_DARK, lw=0.4, label="False-safe ($\\it{P}$<0.2)")
    axC.bar(xc + w, ece_c, width=w, color=C_AMBER, edgecolor=C_DARK, lw=0.4, label="ECE (×100)")
    axC.set_xticks(xc)
    axC.set_xticklabels([l for _, l in c_rows], fontsize=6.0)
    axC.set_ylim(0, 114)
    axC.set_yticks([0, 20, 40, 60, 80, 100])
    axC.set_ylabel("Percentage / scaled score (%)")
    axC.set_title("PU negative-imputation distortion", pad=27)
    axC.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=2, fontsize=6.0, columnspacing=0.45, handletextpad=0.25, labelspacing=0.14)
    for i in range(len(c_rows)):
        axC.text(i - w, aucs_c[i] + 1.4, f"{aucs_c[i]/100:.2f}", ha="center", va="bottom", fontsize=6.0, color=C_BLUE, fontweight="bold")
        axC.text(i, fsr_c[i] + 1.4, f"{fsr_c[i]:.0f}%", ha="center", va="bottom", fontsize=6.0, color=C_RED, fontweight="bold")
    # Bracket clearly noting same-cohort ECE ratio (bars 1 vs 2)
    axC.plot([1.0, 2.0], [104, 104], color=C_DARK, lw=0.8)
    axC.plot([1.0, 1.0], [101, 104], color=C_DARK, lw=0.8)
    axC.plot([2.0, 2.0], [101, 104], color=C_DARK, lw=0.8)
    axC.text(1.5, 105.5, f"Same cohort: {puc['same_cohort_ece_ratio_naive_over_proper']:.1f}× ECE", ha="center", va="bottom", fontsize=6.0, color=C_DARK, fontweight="bold")
    add_panel_label(fig, axC, "C", dx=-0.095, dy=0.068)

    # Panel D: IID Bernoulli Reference Power Frontier (163 CC80 families >= 2 assayed)
    axD = fig.add_subplot(gs_bot[0, 1])
    z_f = fam.loc[fam["k_toxic"] == 0]
    al_f = fam.loc[fam["q_excess_tox_bh"] < 0.05]
    ot_f = fam.loc[(fam["k_toxic"] > 0) & (fam["q_excess_tox_bh"] >= 0.05)]

    ng = np.linspace(2, 65, 200)
    u_curve = (1.0 - (0.05 ** (1.0 / ng))) * 100.0
    axD.plot(ng, u_curve, color=C_TEAL, lw=1.1, alpha=0.8, label="$\\it{k}$=0 IID curve")
    axD.scatter(ot_f["n_assayed"], ot_f["iid_clopper_pearson_u95"] * 100.0, s=12, c="#BBBBBB", alpha=0.65, edgecolors="none", label=f"Other ({len(ot_f)})")
    axD.scatter(z_f["n_assayed"], z_f["iid_clopper_pearson_u95"] * 100.0, s=18, c=C_TEAL, alpha=0.85, edgecolors=C_DARK, lw=0.35, label=f"0-toxic ({len(z_f)})")
    axD.scatter(al_f["n_assayed"], al_f["iid_clopper_pearson_u95"] * 100.0, s=26, marker="^", c=C_RED, edgecolors=C_DARK, lw=0.4, zorder=5, label=f"FDR<0.05 ({len(al_f)})")

    axD.axvline(29, color=C_ORANGE, ls="--", lw=0.85)
    axD.axvline(59, color=C_DARK, ls="--", lw=0.85)
    axD.axhline(10.0, color=C_ORANGE, ls=":", lw=0.7)
    axD.text(28.0, 52, "$\\it{n}$=29\n(10%)", ha="right", va="top", fontsize=6.0, color=C_ORANGE, fontweight="bold")
    axD.text(58.0, 52, "$\\it{n}$=59\n(5%)", ha="right", va="top", fontsize=6.0, color=C_DARK, fontweight="bold")
    max_n0 = int(p4["max_n_assayed_zero_toxic_family"])
    min_u0 = float(p4["min_iid_u95_zero_toxic_families"]) * 100.0
    axD.annotate(
        f"Max 0-toxic:\n$\\it{{n}}$={max_n0}, U95={min_u0:.1f}%",
        xy=(max_n0, min_u0), xytext=(33, 25),
        fontsize=6.0, color=C_TEAL, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 0.7},
    )
    axD.set_xlim(0, 64)
    axD.set_ylim(0, 104)
    axD.set_yticks([0, 20, 40, 60, 80, 100])
    axD.set_xlabel("Assayed peptides per CC80 family")
    axD.set_ylabel("IID 95% upper bound (%)")
    axD.set_title(f"IID power (0/{len(z_f)} meet ≤10%)", pad=27)
    axD.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=2, fontsize=6.0, columnspacing=0.45, handletextpad=0.25, labelspacing=0.14)
    add_panel_label(fig, axD, "D", dx=-0.095, dy=0.068)

    save_fig(fig, "Fig4_assay_missingness_and_power_limits")


# ---------------------------------------------------------------------------
# Automated PyMuPDF Vector, Font-Size, Panel-Label & Hygiene Audit
# ---------------------------------------------------------------------------

def audit_figure_pdfs() -> dict[str, Any]:
    audit: dict[str, Any] = {"figures": {}, "all_passed": True}
    for pdf_path in sorted(FIGURES.glob("Fig*.pdf")):
        doc = fitz.open(pdf_path)
        page = doc[0]
        w_in = page.rect.width / 72.0
        h_in = page.rect.height / 72.0
        d = page.get_text("dict")
        sizes = []
        panel_letters: dict[str, dict[str, Any]] = {}
        bad_tokens: list[str] = []
        for blk in d.get("blocks", []):
            for line in blk.get("lines", []):
                for span in line.get("spans", []):
                    txt = span.get("text", "").strip()
                    sz = float(span.get("size", 0.0))
                    font = str(span.get("font", ""))
                    if not txt:
                        continue
                    sizes.append((sz, txt, font))
                    if txt in {"A", "B", "C", "D"} and sz >= 12.0:
                        panel_letters[txt] = {"size": round(sz, 2), "font": font}
                    if "_" in txt or "|" in txt:
                        bad_tokens.append(txt)
        doc.close()
        min_sz = min((s[0] for s in sizes), default=0.0)
        width_ok = w_in <= 6.30
        panels_ok = (
            set(panel_letters.keys()) == {"A", "B", "C", "D"}
            and all(abs(v["size"] - 14.0) <= 0.25 and "Bold" in v["font"] for v in panel_letters.values())
        )
        non_script_sizes = [s[0] for s in sizes if s[1] not in {"2", "10", "H", "−", "+"}]
        min_regular_sz = min(non_script_sizes, default=0.0)
        min_font_ok = min_regular_sz >= 5.95
        hygiene_ok = len(bad_tokens) == 0
        passed = bool(width_ok and panels_ok and min_font_ok and hygiene_ok)
        if not passed:
            audit["all_passed"] = False
        audit["figures"][pdf_path.name] = {
            "width_in": round(w_in, 3),
            "height_in": round(h_in, 3),
            "min_all_span_pt": round(min_sz, 2),
            "min_font_pt": round(min_regular_sz, 2),
            "panel_letters": panel_letters,
            "code_artifact_tokens": bad_tokens,
            "width_ok": width_ok,
            "panels_ok": panels_ok,
            "min_font_ok": min_font_ok,
            "hygiene_ok": hygiene_ok,
            "passed": passed,
        }
    (FIGURES / "FIGURE_PDF_AUDIT.json").write_bytes(
        (json.dumps(audit, indent=2) + "\n").encode("utf-8")
    )
    print("[07-v2] PyMuPDF Figure Audit:")
    print(json.dumps(audit, indent=2))
    return audit


def main() -> None:
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()
    audit = audit_figure_pdfs()
    if not audit["all_passed"]:
        raise SystemExit("[07-v2] ERROR: Figure PDF audit failed!")


if __name__ == "__main__":
    main()
