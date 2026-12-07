"""Step 05 (Analysis 3): Observed potency-selectivity landscape and correlates.

Evaluates uncensored MIC vs. uncensored HC50 therapeutic-index distributions
and non-dominated frontiers across DRAMP 5.0 and GRAMPA x Hemolytik (including
DRAMP-excluded GRAMPA and sequence-only sensitivities), verifies the algebraic
paired-TI identity on shared HC50 records, tests kingdom-by-potency
interactions with Holm-Bonferroni control, fits CC80-equal biophysical models
with within-model (9-predictor) and combined (27-test) Benjamini-Hochberg FDR
control, and summarizes interval-definite MIC bins and clinical stages.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_bootstrap import bootstrap_runtime
from amp_stats_lib import (
    bh_fdr,
    cluster_bootstrap_ci,
    fast_cluster_bootstrap_mean_ci,
    fast_cluster_bootstrap_spearman_ci,
    holm_bonferroni,
    pareto_frontier_mask,
)

ROOT = bootstrap_runtime()
DATA_CURATED = ROOT / "data_curated"
DATA_RAW = ROOT / "data_raw"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 20261130


def _wmean(vals: np.ndarray, weights: np.ndarray) -> float:
    m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
    return float(np.sum(vals[m] * weights[m]) / np.sum(weights[m])) if np.any(m) else float("nan")


def _wmedian(vals: np.ndarray, weights: np.ndarray) -> float:
    m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
    if not np.any(m):
        return float("nan")
    v, w = vals[m], weights[m]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.cumsum(w) / np.sum(w)
    return float(v[np.searchsorted(cw, 0.5)])


def assign_interval_definite_mic_bin(
    lo_uM: float, hi_uM: float, is_lc: int, is_rc: int, is_app: int = 0
) -> str:
    """Assign MIC to one of 4 bins ONLY if the entire observed interval falls inside that bin."""
    if not (math.isfinite(lo_uM) and math.isfinite(hi_uM)) or lo_uM <= 0 or hi_uM <= 0 or is_app == 1:
        return "Indeterminate"
    if is_rc == 1:
        return ">64 uM (Weak)" if lo_uM >= 64.0 else "Indeterminate"
    if is_lc == 1:
        return "<=4 uM (Very potent)" if hi_uM <= 4.0 else "Indeterminate"
    if hi_uM <= 4.0:
        return "<=4 uM (Very potent)"
    if lo_uM > 4.0 and hi_uM <= 16.0:
        return "4-16 uM (Potent)"
    if lo_uM > 16.0 and hi_uM <= 64.0:
        return "16-64 uM (Moderate)"
    if lo_uM > 64.0:
        return ">64 uM (Weak)"
    return "Indeterminate"


def summarize_potency_toxicity_pair(
    df: pd.DataFrame,
    mic_col: str,
    tox_col: str,
    label: str,
    endpoint_tier: str,
    cens_flag_col: str | None = None,
) -> dict[str, Any]:
    sub = df.dropna(subset=[mic_col, tox_col]).copy()
    sub = sub.loc[(sub[mic_col] > 0) & (sub[tox_col] > 0)].copy()
    if len(sub) < 12:
        return {"subset": label, "endpoint_tier": endpoint_tier, "n_entities": int(len(sub))}
    sub["log10_mic"] = np.log10(sub[mic_col])
    sub["log10_tox"] = np.log10(sub[tox_col])
    sub["log10_ti"] = sub["log10_tox"] - sub["log10_mic"]
    sub["ti_ge10"] = (sub["log10_ti"] >= 1.0).astype(float)
    sub["ti_ge30"] = (sub["log10_ti"] >= math.log10(30.0)).astype(float)
    sub["potent_and_selective"] = ((sub[mic_col] <= 16.0) & (sub["log10_ti"] >= 1.0)).astype(float)

    w_cc = (1.0 / sub["cc80_cluster"].map(sub["cc80_cluster"].value_counts())).to_numpy()
    w_hc = (1.0 / sub["hc50_cluster"].map(sub["hc50_cluster"].value_counts())).to_numpy()

    rho_res = spearmanr(sub["log10_mic"], sub["log10_tox"])
    bt_rho = fast_cluster_bootstrap_spearman_ci(
        sub["log10_mic"].to_numpy(), sub["log10_tox"].to_numpy(), sub["cc80_cluster"].to_numpy(), n_boot=1000, seed=SEED
    )
    bt_ti = cluster_bootstrap_ci(
        sub, "cc80_cluster", lambda d: float(d["log10_ti"].median()), n_boot=1000, seed=SEED + 1
    )
    bt_sel = fast_cluster_bootstrap_mean_ci(
        sub["potent_and_selective"].to_numpy(), sub["cc80_cluster"].to_numpy(), equal_cluster_weight=False, n_boot=1000, seed=SEED + 2
    )
    bt_sel_cc = fast_cluster_bootstrap_mean_ci(
        sub["potent_and_selective"].to_numpy(), sub["cc80_cluster"].to_numpy(), equal_cluster_weight=True, n_boot=1000, seed=SEED + 3
    )
    frac_rc = float(sub[cens_flag_col].mean()) if (cens_flag_col and cens_flag_col in sub.columns) else 0.0
    return {
        "subset": label,
        "endpoint_tier": endpoint_tier,
        "n_entities": int(len(sub)),
        "n_cc80_clusters": int(sub["cc80_cluster"].nunique()),
        "n_hc50_clusters": int(sub["hc50_cluster"].nunique()),
        "frac_tox_right_censored": round(frac_rc, 6),
        "median_mic_uM": round(float(sub[mic_col].median()), 4),
        "median_tox_uM": round(float(sub[tox_col].median()), 4),
        "median_ti_raw": round(float(10.0 ** sub["log10_ti"].median()), 4),
        "median_ti_arithmetic": round(float((sub[tox_col] / sub[mic_col]).median()), 4),
        "median_log10_ti_raw": round(float(bt_ti["point"]), 6),
        "median_log10_ti_ci_low": round(float(bt_ti["ci_low"]), 6),
        "median_log10_ti_ci_high": round(float(bt_ti["ci_high"]), 6),
        "median_log10_ti_cc80_eq": round(_wmedian(sub["log10_ti"].to_numpy(), w_cc), 6),
        "median_log10_ti_hc50_eq": round(_wmedian(sub["log10_ti"].to_numpy(), w_hc), 6),
        "spearman_mic_vs_tox": round(float(rho_res.statistic), 6),
        "spearman_ci_low": round(float(bt_rho["ci_low"]), 6),
        "spearman_ci_high": round(float(bt_rho["ci_high"]), 6),
        "spearman_p": float(rho_res.pvalue),
        "frac_ti_ge10_raw": round(float(sub["ti_ge10"].mean()), 6),
        "frac_ti_ge10_cc80_eq": round(_wmean(sub["ti_ge10"].to_numpy(), w_cc), 6),
        "frac_ti_ge30_raw": round(float(sub["ti_ge30"].mean()), 6),
        "frac_potent16_and_ti_ge10_raw": round(float(bt_sel["point"]), 6),
        "frac_potent16_and_ti_ge10_ci_low": round(float(bt_sel["ci_low"]), 6),
        "frac_potent16_and_ti_ge10_ci_high": round(float(bt_sel["ci_high"]), 6),
        "frac_potent16_and_ti_ge10_cc80_eq": round(float(bt_sel_cc["point"]), 6),
        "frac_potent16_and_ti_ge10_cc80_ci_low": round(float(bt_sel_cc["ci_low"]), 6),
        "frac_potent16_and_ti_ge10_cc80_ci_high": round(float(bt_sel_cc["ci_high"]), 6),
    }


def main() -> None:
    t0 = time.time()
    cl_df = pd.read_parquet(DATA_CURATED / "peptide_homology_clusters.parquet")
    feat_df = pd.read_parquet(DATA_CURATED / "unique_peptide_features.parquet")
    pep_df = pd.read_parquet(DATA_CURATED / "dramp5_peptides.parquet")
    dramp_assays = pd.read_parquet(DATA_CURATED / "dramp5_target_assays.parquet")
    grampa_df = pd.read_parquet(DATA_CURATED / "grampa_mic_assays.parquet")
    hem_ext = pd.read_parquet(DATA_CURATED / "hemolytik_assays.parquet")

    seq_meta = feat_df.merge(cl_df[["sequence", "cc80_cluster", "hc50_cluster", "hc40_cluster"]], on="sequence", how="inner")

    # -----------------------------------------------------------------------
    # 1. DRAMP 5.0 Chemical-Entity Potency x Strict Toxicity Master Table
    # -----------------------------------------------------------------------
    p_can = pep_df.loc[pep_df["is_canonical_20aa"] == 1].copy()

    def _agg_tox_entity(g: pd.DataFrame) -> pd.Series:
        hc_strict = g.loc[(g["hem_state"] == "Tested_Strict_HC50") & (g["hem_strict_hc50_uM"].notna())]
        hc_exact = hc_strict.loc[hc_strict["hem_strict_hc50_is_exact_point"] == 1]
        mhc_only = g.loc[g["hem_mhc_hc10_uM"].notna()]
        cyt_all = g.loc[g["cyt_cc50_uM"].notna()]
        cyt_exact = cyt_all.loc[cyt_all["cyt_cc50_is_exact_point"] == 1]
        b_vals = g["hem_binary_hc50_50uM"].dropna().unique()
        # Require consensus binary label if multiple rows share chem_entity_key (conservative)
        b_hem = float(b_vals[0]) if len(b_vals) == 1 else float("nan")
        b_cyt_vals = g["cyt_binary_cc50_50uM"].dropna().unique()
        b_cyt = float(b_cyt_vals[0]) if len(b_cyt_vals) == 1 else float("nan")
        return pd.Series({
            "sequence": g["sequence"].iloc[0],
            "is_known_chem_state": int(g["is_known_chem_state"].max()),
            "origin_class": g["origin_class"].iloc[0],
            "is_synthetic": int(g["is_synthetic"].max()),
            "is_c_amidated": int(g["is_c_amidated"].max()),
            "is_n_acetylated": int(g["is_n_acetylated"].max()),
            "is_cyclic": int(g["is_cyclic"].max()),
            "has_d_aa": int(g["has_d_aa"].max()),
            "flag_antifungal": int(g["flag_antifungal"].max()),
            "flag_antibacterial": int(g["flag_antibacterial"].max()),
            "hem_tested": int(g["hem_tested"].max()),
            "hem_binary_hc50_50uM": b_hem,
            "hem_strict_hc50_all_uM": float(hc_strict["hem_strict_hc50_uM"].median()) if len(hc_strict) > 0 else float("nan"),
            "hem_strict_hc50_exact_uM": float(hc_exact["hem_strict_hc50_uM"].median()) if len(hc_exact) > 0 else float("nan"),
            "hem_strict_hc50_right_censored": int((hc_strict["hem_strict_hc50_right_censored"] == 1).all()) if len(hc_strict) > 0 else 0,
            "hem_mhc_hc10_uM": float(mhc_only["hem_mhc_hc10_uM"].median()) if len(mhc_only) > 0 else float("nan"),
            "cyt_tested": int(g["cyt_tested"].max()),
            "cyt_binary_cc50_50uM": b_cyt,
            "cyt_cc50_all_uM": float(cyt_all["cyt_cc50_uM"].median()) if len(cyt_all) > 0 else float("nan"),
            "cyt_cc50_exact_uM": float(cyt_exact["cyt_cc50_uM"].median()) if len(cyt_exact) > 0 else float("nan"),
        })

    d_ent = p_can.groupby("chem_entity_key", sort=True).apply(_agg_tox_entity, include_groups=False).reset_index()

    # DRAMP quantitative STRICT MIC ONLY (is_mic_metric == 1, Bacteria/Fungi only)
    da_mic = dramp_assays.loc[
        (dramp_assays["is_canonical_20aa"] == 1)
        & (dramp_assays["is_mic_metric"] == 1)
        & (dramp_assays["target_kingdom"].isin(["Bacteria", "Fungi"]))
    ].copy()
    da_mic["mic_bin_def"] = [
        assign_interval_definite_mic_bin(lo, hi, lc, rc, ap)
        for lo, hi, lc, rc, ap in zip(
            da_mic["val_low_uM"], da_mic["val_high_uM"],
            da_mic["is_left_censored"], da_mic["is_right_censored"], da_mic["is_approx"],
        )
    ]
    da_ex = da_mic.loc[da_mic["is_exact_uncensored"] == 1].copy()

    # Point-substitution 2x sensitivity ONLY for explicitly labeled sensitivity rows
    adj = da_mic["value_uM"].to_numpy(dtype=float).copy()
    adj[da_mic["is_right_censored"].to_numpy() == 1] *= 2.0
    adj[da_mic["is_left_censored"].to_numpy() == 1] *= 0.5
    da_mic["val_subst2x_uM"] = adj

    d_mic_bact_ex = da_ex.loc[da_ex["target_kingdom"] == "Bacteria"].groupby("chem_entity_key")["value_uM"].median().rename("dramp_bact_mic_exact_uM")
    d_mic_fung_ex = da_ex.loc[da_ex["target_kingdom"] == "Fungi"].groupby("chem_entity_key")["value_uM"].median().rename("dramp_fung_mic_exact_uM")
    d_mic_any_ex = da_ex.groupby("chem_entity_key")["value_uM"].median().rename("dramp_any_mic_exact_uM")
    d_mic_bact_sub = da_mic.loc[da_mic["target_kingdom"] == "Bacteria"].groupby("chem_entity_key")["val_subst2x_uM"].median().rename("dramp_bact_mic_subst2x_uM")
    d_mic_fung_sub = da_mic.loc[da_mic["target_kingdom"] == "Fungi"].groupby("chem_entity_key")["val_subst2x_uM"].median().rename("dramp_fung_mic_subst2x_uM")

    # Interval-definite entity-level bin (requires consistent definite bin or median of exact values)
    def _entity_def_bin(sub_a: pd.DataFrame, col_name: str) -> pd.Series:
        def _resolve(g: pd.DataFrame) -> str:
            # If all rows are exact points, bin the entity median exact MIC
            if (g["is_exact_uncensored"] == 1).all():
                med = float(g["value_uM"].median())
                return assign_interval_definite_mic_bin(med, med, 0, 0, 0)
            # Otherwise require unambiguous agreement across interval-definite bins
            uniq = [b for b in g["mic_bin_def"].unique() if b != "Indeterminate"]
            if len(uniq) == 1 and (g["mic_bin_def"] != "Indeterminate").all():
                return uniq[0]
            # Or if min(low) > 64 -> >64; if max(high) <= 4 and no right-censoring -> <=4
            if (g["is_right_censored"] == 0).all() and float(g["val_high_uM"].max()) <= 4.0:
                return "<=4 uM (Very potent)"
            if (g["is_left_censored"] == 0).all() and float(g["val_low_uM"].min()) >= 64.0 and (g["is_right_censored"] == 1).all():
                return ">64 uM (Weak)"
            return "Indeterminate"
        return sub_a.groupby("chem_entity_key").apply(_resolve, include_groups=False).rename(col_name)

    d_bin_bact = _entity_def_bin(da_mic.loc[da_mic["target_kingdom"] == "Bacteria"], "dramp_bact_mic_bin_def")
    d_bin_fung = _entity_def_bin(da_mic.loc[da_mic["target_kingdom"] == "Fungi"], "dramp_fung_mic_bin_def")

    d_master = (
        d_ent.merge(seq_meta, on="sequence", how="inner")
        .merge(d_mic_bact_ex, on="chem_entity_key", how="left")
        .merge(d_mic_fung_ex, on="chem_entity_key", how="left")
        .merge(d_mic_any_ex, on="chem_entity_key", how="left")
        .merge(d_mic_bact_sub, on="chem_entity_key", how="left")
        .merge(d_mic_fung_sub, on="chem_entity_key", how="left")
        .merge(d_bin_bact, on="chem_entity_key", how="left")
        .merge(d_bin_fung, on="chem_entity_key", how="left")
    )

    # -----------------------------------------------------------------------
    # 2. Cross-Database Corroboration: GRAMPA x Hemolytik (ChemEntity + Excl-DRAMP)
    # -----------------------------------------------------------------------
    def _build_gh(g_source: pd.DataFrame, match_key: str) -> pd.DataFrame:
        gb = g_source.loc[g_source["target_kingdom"] == "Bacteria"].groupby(match_key)["value_uM"].median().rename("grampa_bact_mic_uM")
        gf = g_source.loc[g_source["target_kingdom"] == "Fungi"].groupby(match_key)["value_uM"].median().rename("grampa_fung_mic_uM")
        ga = g_source.groupby(match_key)["value_uM"].median().rename("grampa_any_mic_uM")
        hs = hem_ext.loc[(hem_ext["hem_state"] == "Tested_Strict_HC50") & (hem_ext["hem_strict_hc50_uM"].notna())]
        he = hs.loc[hs["hem_strict_hc50_is_exact_point"] == 1]

        def _cons_bin(s: pd.Series) -> float:
            u = s.dropna().unique()
            return float(u[0]) if len(u) == 1 else float("nan")

        agg_h: dict[str, Any] = {"hemolytik_binary_hc50_50uM": ("hem_binary_hc50_50uM", _cons_bin)}
        if match_key != "sequence":
            agg_h["sequence"] = ("sequence", "first")
        h_agg = hem_ext.groupby(match_key, as_index=False).agg(**agg_h)
        h_agg = (
            h_agg.merge(hs.groupby(match_key)["hem_strict_hc50_uM"].median().rename("hemolytik_hc50_strict_all_uM"), on=match_key, how="left")
            .merge(he.groupby(match_key)["hem_strict_hc50_uM"].median().rename("hemolytik_hc50_strict_exact_uM"), on=match_key, how="left")
            .merge(hs.groupby(match_key)["hem_strict_hc50_right_censored"].min().rename("hemolytik_hc50_all_rc"), on=match_key, how="left")
        )
        out = (
            h_agg.merge(seq_meta, on="sequence", how="inner")
            .merge(gb, on=match_key, how="left")
            .merge(gf, on=match_key, how="left")
            .merge(ga, on=match_key, how="left")
        )
        return out

    gh_chem = _build_gh(grampa_df, "chem_entity_key")
    gh_chem_nodramp = _build_gh(grampa_df.loc[grampa_df["is_from_dramp"] == 0], "chem_entity_key")
    gh_seq = _build_gh(grampa_df, "sequence")

    # -----------------------------------------------------------------------
    # 3. Quantitative Potency vs. Toxicity Summary Table (Primary = Strict Exact HC50 & Strict MIC)
    # -----------------------------------------------------------------------
    quant_rows = [
        # PRIMARY: Strict Exact Uncensored HC50 vs Strict Exact MIC on chem_entity_key
        summarize_potency_toxicity_pair(d_master, "dramp_bact_mic_exact_uM", "hem_strict_hc50_exact_uM", "DRAMP5_Bacteria_StrictExactMIC_vs_StrictExactHC50", "Primary_StrictExact"),
        summarize_potency_toxicity_pair(d_master, "dramp_fung_mic_exact_uM", "hem_strict_hc50_exact_uM", "DRAMP5_Fungi_StrictExactMIC_vs_StrictExactHC50", "Primary_StrictExact"),
        # PRIMARY WITH CENSORED STRICT HC50 (disclosing exact censoring share)
        summarize_potency_toxicity_pair(d_master, "dramp_bact_mic_exact_uM", "hem_strict_hc50_all_uM", "DRAMP5_Bacteria_StrictMIC_vs_StrictHC50_InclCens", "Primary_StrictHC50_InclCens", "hem_strict_hc50_right_censored"),
        summarize_potency_toxicity_pair(d_master, "dramp_fung_mic_exact_uM", "hem_strict_hc50_all_uM", "DRAMP5_Fungi_StrictMIC_vs_StrictHC50_InclCens", "Primary_StrictHC50_InclCens", "hem_strict_hc50_right_censored"),
        # SECONDARY: MHC/HC10 separate endpoint + Cytotoxicity CC50 exact
        summarize_potency_toxicity_pair(d_master, "dramp_bact_mic_exact_uM", "hem_mhc_hc10_uM", "DRAMP5_Bacteria_StrictMIC_vs_MHC_HC10_Secondary", "Secondary_MHC_HC10"),
        summarize_potency_toxicity_pair(d_master, "dramp_fung_mic_exact_uM", "hem_mhc_hc10_uM", "DRAMP5_Fungi_StrictMIC_vs_MHC_HC10_Secondary", "Secondary_MHC_HC10"),
        summarize_potency_toxicity_pair(d_master, "dramp_bact_mic_exact_uM", "cyt_cc50_exact_uM", "DRAMP5_Bacteria_StrictMIC_vs_CytCC50_Exact", "Primary_Cytotoxicity_Exact"),
        summarize_potency_toxicity_pair(d_master, "dramp_fung_mic_exact_uM", "cyt_cc50_exact_uM", "DRAMP5_Fungi_StrictMIC_vs_CytCC50_Exact", "Primary_Cytotoxicity_Exact"),
        # CROSS-DB CORROBORATION: GRAMPA x Hemolytik (ChemEntity, Excl-DRAMP, & Sequence sensitivity — BOTH Bacteria & Fungi Exact HC50)
        summarize_potency_toxicity_pair(gh_chem, "grampa_bact_mic_uM", "hemolytik_hc50_strict_exact_uM", "GRAMPAxHemolytik_ChemEntity_Bacteria_StrictExactHC50", "Corroboration_ChemEntity_Exact"),
        summarize_potency_toxicity_pair(gh_chem, "grampa_fung_mic_uM", "hemolytik_hc50_strict_exact_uM", "GRAMPAxHemolytik_ChemEntity_Fungi_StrictExactHC50", "Corroboration_ChemEntity_Exact"),
        summarize_potency_toxicity_pair(gh_chem_nodramp, "grampa_bact_mic_uM", "hemolytik_hc50_strict_exact_uM", "GRAMPAExclDRAMPxHemolytik_ChemEntity_Bacteria_StrictExactHC50", "Corroboration_ExclDRAMP_Exact"),
        summarize_potency_toxicity_pair(gh_chem_nodramp, "grampa_fung_mic_uM", "hemolytik_hc50_strict_exact_uM", "GRAMPAExclDRAMPxHemolytik_ChemEntity_Fungi_StrictExactHC50", "Corroboration_ExclDRAMP_Exact"),
        summarize_potency_toxicity_pair(gh_seq, "grampa_bact_mic_uM", "hemolytik_hc50_strict_exact_uM", "GRAMPAxHemolytik_SeqOnly_Bacteria_StrictExactHC50", "Sensitivity_SeqOnly_Exact"),
        summarize_potency_toxicity_pair(gh_seq, "grampa_fung_mic_uM", "hemolytik_hc50_strict_exact_uM", "GRAMPAxHemolytik_SeqOnly_Fungi_StrictExactHC50", "Sensitivity_SeqOnly_Exact"),
        summarize_potency_toxicity_pair(gh_chem, "grampa_bact_mic_uM", "hemolytik_hc50_strict_all_uM", "GRAMPAxHemolytik_ChemEntity_Bacteria_StrictHC50_InclCens", "Corroboration_StrictHC50_InclCens", "hemolytik_hc50_all_rc"),
        summarize_potency_toxicity_pair(gh_chem, "grampa_fung_mic_uM", "hemolytik_hc50_strict_all_uM", "GRAMPAxHemolytik_ChemEntity_Fungi_StrictHC50_InclCens", "Corroboration_StrictHC50_InclCens", "hemolytik_hc50_all_rc"),
    ]
    quant_df = pd.DataFrame(quant_rows)

    # Paired within-entity selectivity index contrast (explicitly verify and record algebraic identity)
    def _paired_ti(df_in: pd.DataFrame, b_col: str, f_col: str, h_col: str) -> dict[str, Any]:
        tri = df_in.dropna(subset=[b_col, f_col, h_col]).copy()
        tri = tri.loc[(tri[b_col] > 0) & (tri[f_col] > 0) & (tri[h_col] > 0)].copy()
        if len(tri) < 10:
            return {"n_entities": int(len(tri))}
        tri["log10_ti_bact"] = np.log10(tri[h_col]) - np.log10(tri[b_col])
        tri["log10_ti_fung"] = np.log10(tri[h_col]) - np.log10(tri[f_col])
        tri["ti_gap"] = tri["log10_ti_bact"] - tri["log10_ti_fung"]
        tri["mic_gap"] = np.log10(tri[f_col]) - np.log10(tri[b_col])
        max_id_err = float(np.max(np.abs(tri["ti_gap"] - tri["mic_gap"])))
        bt = fast_cluster_bootstrap_mean_ci(tri["ti_gap"].to_numpy(), tri["cc80_cluster"].to_numpy(), equal_cluster_weight=False, n_boot=1000, seed=SEED)
        bt_cc = fast_cluster_bootstrap_mean_ci(tri["ti_gap"].to_numpy(), tri["cc80_cluster"].to_numpy(), equal_cluster_weight=True, n_boot=1000, seed=SEED + 1)
        return {
            "n_entities": int(len(tri)),
            "n_cc80": int(tri["cc80_cluster"].nunique()),
            "median_ti_bact": round(float(10.0 ** tri["log10_ti_bact"].median()), 4),
            "median_ti_fung": round(float(10.0 ** tri["log10_ti_fung"].median()), 4),
            "mean_log10_ti_gap_bact_minus_fung": round(float(bt["point"]), 6),
            "ci_low": round(float(bt["ci_low"]), 6),
            "ci_high": round(float(bt["ci_high"]), 6),
            "cc80_eq_gap": round(float(bt_cc["point"]), 6),
            "cc80_eq_ci_low": round(float(bt_cc["ci_low"]), 6),
            "cc80_eq_ci_high": round(float(bt_cc["ci_high"]), 6),
            "algebraic_identity_max_abs_err": max_id_err,
            "note_R6": "Algebraically identical to log10(MIC_fungi) - log10(MIC_bacteria) because shared HC50 cancels; reflects paired selectivity shift, not independent toxicity-coupling proof.",
        }

    paired_ti_dict = {
        "dramp5_strict_exact_hc50": _paired_ti(d_master, "dramp_bact_mic_exact_uM", "dramp_fung_mic_exact_uM", "hem_strict_hc50_exact_uM"),
        "dramp5_strict_all_hc50": _paired_ti(d_master, "dramp_bact_mic_exact_uM", "dramp_fung_mic_exact_uM", "hem_strict_hc50_all_uM"),
        "grampa_x_hemolytik_chementity_exact": _paired_ti(gh_chem, "grampa_bact_mic_uM", "grampa_fung_mic_uM", "hemolytik_hc50_strict_exact_uM"),
        "grampa_x_hemolytik_chementity_allstrict": _paired_ti(gh_chem, "grampa_bact_mic_uM", "grampa_fung_mic_uM", "hemolytik_hc50_strict_all_uM"),
    }

    # -----------------------------------------------------------------------
    # 4. Direct Kingdom x Potency Interaction Tests (+ Holm-Bonferroni)
    # -----------------------------------------------------------------------
    inter_rows: list[dict[str, Any]] = []
    # (a) Continuous slope interaction: log10(strict exact HC50) ~ log10(strict exact MIC) * is_fungi
    b_sub = d_master.dropna(subset=["dramp_bact_mic_exact_uM", "hem_strict_hc50_exact_uM"])[["chem_entity_key", "cc80_cluster", "dramp_bact_mic_exact_uM", "hem_strict_hc50_exact_uM"]].rename(columns={"dramp_bact_mic_exact_uM": "mic_uM"})
    b_sub["is_fungi"] = 0
    f_sub = d_master.dropna(subset=["dramp_fung_mic_exact_uM", "hem_strict_hc50_exact_uM"])[["chem_entity_key", "cc80_cluster", "dramp_fung_mic_exact_uM", "hem_strict_hc50_exact_uM"]].rename(columns={"dramp_fung_mic_exact_uM": "mic_uM"})
    f_sub["is_fungi"] = 1
    bf_hc = pd.concat([b_sub, f_sub], ignore_index=True)
    bf_hc["log10_mic"] = np.log10(bf_hc["mic_uM"])
    bf_hc["log10_hc50"] = np.log10(bf_hc["hem_strict_hc50_exact_uM"])
    bf_hc["w_cc80"] = 1.0 / bf_hc["cc80_cluster"].map(bf_hc["cc80_cluster"].value_counts())

    for wlab, use_w in [("RowClustered_OLS", False), ("CC80_EqualWt_WLS", True)]:
        mod = (
            smf.wls("log10_hc50 ~ log10_mic * is_fungi", data=bf_hc, weights=bf_hc["w_cc80"]).fit(cov_type="cluster", cov_kwds={"groups": bf_hc["cc80_cluster"]})
            if use_w
            else smf.ols("log10_hc50 ~ log10_mic * is_fungi", data=bf_hc).fit(cov_type="cluster", cov_kwds={"groups": bf_hc["cc80_cluster"]})
        )
        ci = mod.conf_int()
        for t in ["log10_mic", "is_fungi", "log10_mic:is_fungi"]:
            inter_rows.append({
                "model": f"DRAMP5_StrictExactHC50_Slope_{wlab}",
                "term": t,
                "coef": round(float(mod.params[t]), 6),
                "ci_low": round(float(ci.loc[t, 0]), 6),
                "ci_high": round(float(ci.loc[t, 1]), 6),
                "p_value": float(mod.pvalues[t]),
                "n_rows": int(len(bf_hc)),
                "n_cc80_clusters": int(bf_hc["cc80_cluster"].nunique()),
            })

    # (b) Binary hemolysis logit interaction: hem_binary_hc50_50uM ~ neg_log10_mic * is_fungi
    bb_sub = d_master.dropna(subset=["dramp_bact_mic_exact_uM", "hem_binary_hc50_50uM"])[["chem_entity_key", "cc80_cluster", "dramp_bact_mic_exact_uM", "hem_binary_hc50_50uM"]].rename(columns={"dramp_bact_mic_exact_uM": "mic_uM"})
    bb_sub["is_fungi"] = 0
    fb_sub = d_master.dropna(subset=["dramp_fung_mic_exact_uM", "hem_binary_hc50_50uM"])[["chem_entity_key", "cc80_cluster", "dramp_fung_mic_exact_uM", "hem_binary_hc50_50uM"]].rename(columns={"dramp_fung_mic_exact_uM": "mic_uM"})
    fb_sub["is_fungi"] = 1
    bf_bin = pd.concat([bb_sub, fb_sub], ignore_index=True)
    bf_bin["neg_log10_mic"] = -np.log10(bf_bin["mic_uM"])
    bf_bin["w_cc80"] = 1.0 / bf_bin["cc80_cluster"].map(bf_bin["cc80_cluster"].value_counts())
    for wlab, use_w in [("RowClustered_Logit", False), ("CC80_EqualWt_Logit", True)]:
        mod = (
            smf.glm("hem_binary_hc50_50uM ~ neg_log10_mic * is_fungi", data=bf_bin, family=sm.families.Binomial(), freq_weights=bf_bin["w_cc80"]).fit(cov_type="cluster", cov_kwds={"groups": bf_bin["cc80_cluster"]})
            if use_w
            else smf.glm("hem_binary_hc50_50uM ~ neg_log10_mic * is_fungi", data=bf_bin, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": bf_bin["cc80_cluster"]})
        )
        ci = mod.conf_int()
        for t in ["neg_log10_mic", "is_fungi", "neg_log10_mic:is_fungi"]:
            inter_rows.append({
                "model": f"DRAMP5_BinaryHem50_Interaction_{wlab}",
                "term": t,
                "coef": round(float(mod.params[t]), 6),
                "ci_low": round(float(ci.loc[t, 0]), 6),
                "ci_high": round(float(ci.loc[t, 1]), 6),
                "p_value": float(mod.pvalues[t]),
                "n_rows": int(len(bf_bin)),
                "n_cc80_clusters": int(bf_bin["cc80_cluster"].nunique()),
            })

    inter_df = pd.DataFrame(inter_rows)
    # Apply Holm-Bonferroni across the 4 primary interaction terms
    m_it = inter_df["term"].str.contains(":")
    inter_df["p_holm_interaction_family"] = float("nan")
    inter_df.loc[m_it, "p_holm_interaction_family"] = holm_bonferroni(inter_df.loc[m_it, "p_value"].to_numpy())

    # -----------------------------------------------------------------------
    # 5. Strict Interval-Definite Binary Hemolysis Across Potency Bins
    # -----------------------------------------------------------------------
    bin_order = ["<=4 uM (Very potent)", "4-16 uM (Potent)", "16-64 uM (Moderate)", ">64 uM (Weak)"]
    bin_rows: list[dict[str, Any]] = []

    # DRAMP 5.0 uses strictly interval-definite MIC bin + strict hem_binary_hc50_50uM
    for kind, b_col in [("Bacteria", "dramp_bact_mic_bin_def"), ("Fungi", "dramp_fung_mic_bin_def")]:
        sub_all = d_master.dropna(subset=[b_col, "hem_binary_hc50_50uM"]).copy()
        n_indet = int((sub_all[b_col] == "Indeterminate").sum())
        for blab in bin_order:
            m_bin = sub_all.loc[sub_all[b_col] == blab].copy()
            if len(m_bin) < 5:
                continue
            cl_b = m_bin["cc80_cluster"].to_numpy()
            bt_r = fast_cluster_bootstrap_mean_ci(m_bin["hem_binary_hc50_50uM"].to_numpy(), cl_b, equal_cluster_weight=False, n_boot=1000, seed=SEED)
            bt_cc = fast_cluster_bootstrap_mean_ci(m_bin["hem_binary_hc50_50uM"].to_numpy(), cl_b, equal_cluster_weight=True, n_boot=1000, seed=SEED + 1)
            w_hc = (1.0 / m_bin["hc50_cluster"].map(m_bin["hc50_cluster"].value_counts())).to_numpy()
            bin_rows.append({
                "corpus": "DRAMP5_StrictIntervalDefinite",
                "kingdom": kind,
                "mic_bin": blab,
                "n_entities": int(len(m_bin)),
                "n_indeterminate_excluded": n_indet,
                "n_cc80_clusters": int(m_bin["cc80_cluster"].nunique()),
                "n_toxic": int(m_bin["hem_binary_hc50_50uM"].sum()),
                "hemolysis_rate_raw": round(bt_r["point"], 6),
                "ci_low": round(bt_r["ci_low"], 6),
                "ci_high": round(bt_r["ci_high"], 6),
                "hemolysis_rate_cc80_eq": round(bt_cc["point"], 6),
                "cc80_ci_low": round(bt_cc["ci_low"], 6),
                "cc80_ci_high": round(bt_cc["ci_high"], 6),
                "hemolysis_rate_hc50_eq": round(_wmean(m_bin["hem_binary_hc50_50uM"].to_numpy(), w_hc), 6),
            })

    # GRAMPA x Hemolytik corroboration (GRAMPA values are uncensored log10 uM points, matched on chem_entity_key)
    for cname, src_df in [("GRAMPAxHemolytik_ChemEntity", gh_chem), ("GRAMPAxHemolytik_SeqOnly", gh_seq)]:
        for kind, mic_c in [("Bacteria", "grampa_bact_mic_uM"), ("Fungi", "grampa_fung_mic_uM")]:
            sub_g = src_df.dropna(subset=[mic_c, "hemolytik_binary_hc50_50uM"]).copy()
            sub_g["g_bin"] = [assign_interval_definite_mic_bin(v, v, 0, 0, 0) for v in sub_g[mic_c]]
            for blab in bin_order:
                m_bin = sub_g.loc[sub_g["g_bin"] == blab].copy()
                if len(m_bin) < 5:
                    continue
                cl_b = m_bin["cc80_cluster"].to_numpy()
                bt_r = fast_cluster_bootstrap_mean_ci(m_bin["hemolytik_binary_hc50_50uM"].to_numpy(), cl_b, equal_cluster_weight=False, n_boot=1000, seed=SEED)
                bt_cc = fast_cluster_bootstrap_mean_ci(m_bin["hemolytik_binary_hc50_50uM"].to_numpy(), cl_b, equal_cluster_weight=True, n_boot=1000, seed=SEED + 1)
                w_hc = (1.0 / m_bin["hc50_cluster"].map(m_bin["hc50_cluster"].value_counts())).to_numpy()
                bin_rows.append({
                    "corpus": cname,
                    "kingdom": kind,
                    "mic_bin": blab,
                    "n_entities": int(len(m_bin)),
                    "n_indeterminate_excluded": 0,
                    "n_cc80_clusters": int(m_bin["cc80_cluster"].nunique()),
                    "n_toxic": int(m_bin["hemolytik_binary_hc50_50uM"].sum()),
                    "hemolysis_rate_raw": round(bt_r["point"], 6),
                    "ci_low": round(bt_r["ci_low"], 6),
                    "ci_high": round(bt_r["ci_high"], 6),
                    "hemolysis_rate_cc80_eq": round(bt_cc["point"], 6),
                    "cc80_ci_low": round(bt_cc["ci_low"], 6),
                    "cc80_ci_high": round(bt_cc["ci_high"], 6),
                    "hemolysis_rate_hc50_eq": round(_wmean(m_bin["hemolytik_binary_hc50_50uM"].to_numpy(), w_hc), 6),
                })
    bin_df = pd.DataFrame(bin_rows)

    # -----------------------------------------------------------------------
    # 6. Observed Potency-Selectivity Landscape Points (Strict MIC + Strict HC50 ONLY)
    # -----------------------------------------------------------------------
    p_df = d_master.dropna(subset=["dramp_any_mic_exact_uM", "hem_strict_hc50_all_uM"]).copy()
    p_df["is_exact_strict_hc50"] = p_df["hem_strict_hc50_exact_uM"].notna().astype(int)
    p_df["hc50_plot_uM"] = np.where(
        p_df["is_exact_strict_hc50"] == 1, p_df["hem_strict_hc50_exact_uM"], p_df["hem_strict_hc50_all_uM"]
    )
    p_df["log10_mic"] = np.log10(p_df["dramp_any_mic_exact_uM"])
    p_df["log10_hc50"] = np.log10(p_df["hc50_plot_uM"])
    p_df["log10_ti"] = p_df["log10_hc50"] - p_df["log10_mic"]

    # Non-dominated frontier computed STRICTLY on exact uncensored HC50 points
    p_df["is_pareto_frontier_exact_only"] = 0
    ex_mask = p_df["is_exact_strict_hc50"] == 1
    if int(ex_mask.sum()) > 0:
        pf_ex = pareto_frontier_mask(p_df.loc[ex_mask, "log10_mic"].to_numpy(), p_df.loc[ex_mask, "log10_hc50"].to_numpy())
        p_df.loc[ex_mask, "is_pareto_frontier_exact_only"] = pf_ex.astype(int)
    p_df["is_high_ti_ge10"] = ((p_df["log10_ti"] >= 1.0) & (p_df["dramp_any_mic_exact_uM"] <= 16.0)).astype(int)

    p_df[[
        "chem_entity_key", "sequence", "is_known_chem_state", "cc80_cluster", "hc50_cluster",
        "origin_class", "is_synthetic", "is_c_amidated", "is_cyclic", "is_cys_rich_disulfide",
        "flag_antifungal", "flag_antibacterial", "seq_len", "net_charge_ph74", "eisenberg_hydro",
        "mu_h_alpha", "arg_lys_ratio", "trp_frac", "boman_index", "dramp_any_mic_exact_uM",
        "dramp_bact_mic_exact_uM", "dramp_fung_mic_exact_uM", "hc50_plot_uM",
        "is_exact_strict_hc50", "hem_strict_hc50_right_censored",
        "log10_mic", "log10_hc50", "log10_ti", "is_pareto_frontier_exact_only", "is_high_ti_ge10",
    ]].to_csv(RESULTS / "pareto_dramp5_points.csv", index=False)

    # Origin & Architectural Regimes (strict hem_binary_hc50_50uM & strict exact HC50 TI)
    d_hem_bin = d_master.dropna(subset=["hem_binary_hc50_50uM"]).copy()
    p_df_exact = p_df.loc[p_df["is_exact_strict_hc50"] == 1].copy()
    for _df in (d_hem_bin, p_df_exact):
        _df["is_explicit_free_cterm"] = _df["chem_entity_key"].str.contains(r"\|C:Free\|", regex=True).astype(int)
        _df["is_explicit_linear_topo"] = _df["chem_entity_key"].str.endswith("|T:Linear").astype(int)
    regime_rows: list[dict[str, Any]] = []
    strata_defs = [
        ("Origin_Plant", "origin_class == 'Plant'"),
        ("Origin_Arthropod_Insect", "origin_class == 'Arthropod_Insect'"),
        ("Origin_Microbial", "origin_class == 'Microbial'"),
        ("Origin_Mammal_Vertebrate", "origin_class == 'Mammal_Vertebrate'"),
        ("Origin_Amphibian", "origin_class == 'Amphibian'"),
        ("Origin_Synthetic", "origin_class == 'Synthetic'"),
        ("Arch_CysRich_SeqProxy", "is_cys_rich_disulfide == 1"),
        ("Arch_Explicit_Linear_NonCysRich", "is_cys_rich_disulfide == 0 and is_explicit_linear_topo == 1"),
        ("Arch_Not_Annotated_Cyclic_NonCysRich", "is_cys_rich_disulfide == 0 and is_cyclic == 0"),
        ("Arch_Cyclic_Any", "is_cyclic == 1"),
        ("Mod_C_Amidated", "is_c_amidated == 1"),
        ("Mod_Explicit_Free_CTerm", "is_explicit_free_cterm == 1"),
        ("Mod_Not_Annotated_C_Amidated", "is_c_amidated == 0"),
    ]
    for s_lab, expr in strata_defs:
        sb = d_hem_bin.query(expr)
        sp = p_df_exact.query(expr)
        if len(sb) < 10:
            continue
        cl_b = sb["cc80_cluster"].to_numpy()
        bt_b = fast_cluster_bootstrap_mean_ci(sb["hem_binary_hc50_50uM"].to_numpy(), cl_b, equal_cluster_weight=False, n_boot=1000, seed=SEED)
        bt_bcc = fast_cluster_bootstrap_mean_ci(sb["hem_binary_hc50_50uM"].to_numpy(), cl_b, equal_cluster_weight=True, n_boot=1000, seed=SEED + 1)
        w_hc_b = (1.0 / sb["hc50_cluster"].map(sb["hc50_cluster"].value_counts())).to_numpy()
        w_cc_p = (1.0 / sp["cc80_cluster"].map(sp["cc80_cluster"].value_counts())).to_numpy() if len(sp) > 0 else np.array([])
        regime_rows.append({
            "regime": s_lab,
            "n_hem_assayed": int(len(sb)),
            "n_hem_cc80": int(sb["cc80_cluster"].nunique()),
            "hem_toxic_rate_raw": round(bt_b["point"], 6),
            "hem_toxic_ci_low": round(bt_b["ci_low"], 6),
            "hem_toxic_ci_high": round(bt_b["ci_high"], 6),
            "hem_toxic_rate_cc80_eq": round(bt_bcc["point"], 6),
            "hem_toxic_rate_hc50_eq": round(_wmean(sb["hem_binary_hc50_50uM"].to_numpy(), w_hc_b), 6),
            "n_quant_exact_hc50_ti": int(len(sp)),
            "median_mic_uM": round(float(sp["dramp_any_mic_exact_uM"].median()), 4) if len(sp) >= 5 else float("nan"),
            "median_exact_hc50_uM": round(float(sp["hc50_plot_uM"].median()), 4) if len(sp) >= 5 else float("nan"),
            "median_log10_ti_raw": round(float(sp["log10_ti"].median()), 6) if len(sp) >= 5 else float("nan"),
            "median_log10_ti_cc80_eq": round(_wmedian(sp["log10_ti"].to_numpy(), w_cc_p), 6) if len(sp) >= 5 else float("nan"),
            "frac_potent16_ti_ge10": round(float(sp["is_high_ti_ge10"].mean()), 6) if len(sp) >= 5 else float("nan"),
        })
    regime_df = pd.DataFrame(regime_rows)

    # -----------------------------------------------------------------------
    # 7. Biophysical Multivariable Regressions WITH Explicit Holm & BH-FDR
    # -----------------------------------------------------------------------
    cont_cols = ["net_charge_ph74", "eisenberg_hydro", "mu_h_alpha", "arg_lys_ratio", "trp_frac", "boman_index", "log_seq_len"]
    predictors = (
        "z_eisenberg_hydro + z_mu_h_alpha + z_net_charge_ph74 + "
        "z_arg_lys_ratio + z_trp_frac + z_log_seq_len + is_cys_rich_disulfide + is_c_amidated + is_synthetic"
    )

    def _prep_reg(df_in: pd.DataFrame) -> pd.DataFrame:
        d = df_in.copy()
        for c in cont_cols:
            sd = float(d[c].std())
            d[f"z_{c}"] = (d[c] - float(d[c].mean())) / (sd if sd > 1e-9 else 1.0)
        d["w_cc80"] = 1.0 / d["cc80_cluster"].map(d["cc80_cluster"].value_counts())
        d["w_hc50"] = 1.0 / d["hc50_cluster"].map(d["hc50_cluster"].value_counts())
        return d

    reg_hem = _prep_reg(d_hem_bin)
    reg_ti_ex = _prep_reg(p_df_exact)
    reg_ti_ex["neg_log10_mic"] = -reg_ti_ex["log10_mic"]
    reg_ti_all = _prep_reg(p_df)
    reg_ti_all["neg_log10_mic"] = -reg_ti_all["log10_mic"]

    biophys_rows: list[dict[str, Any]] = []

    def _record_model(mod: Any, outcome: str, m_lab: str, n_obs: int, n_cl: int, is_logit: bool, is_primary_27: bool) -> None:
        ci = mod.conf_int()
        non_int = [t for t in mod.params.index if t != "Intercept"]
        p_ni = np.array([float(mod.pvalues[t]) for t in non_int], dtype=float)
        ph_map = dict(zip(non_int, holm_bonferroni(p_ni)))
        qb_map = dict(zip(non_int, bh_fdr(p_ni)))
        for term in mod.params.index:
            coef = float(mod.params[term])
            biophys_rows.append({
                "outcome": outcome,
                "model_weighting": m_lab,
                "is_primary_family": int(is_primary_27 and term != "Intercept"),
                "term": term,
                "coef_or_logOR": round(coef, 6),
                "or_if_logit": round(math.exp(max(-15, min(15, coef))), 6) if is_logit else float("nan"),
                "ci_low": round(float(ci.loc[term, 0]), 6),
                "ci_high": round(float(ci.loc[term, 1]), 6),
                "p_value": float(mod.pvalues[term]),
                "p_holm_within_model": float(ph_map.get(term, float("nan"))),
                "q_bh_within_model": float(qb_map.get(term, float("nan"))),
                "n_entities": n_obs,
                "n_clusters": n_cl,
            })

    # Model 1: Strict Binary Hemolysis HC50 <= 50 uM (Note: freq_weights avoids statsmodels var_weights+cluster warning)
    for m_lab, w_col, cl_col, is_p in [
        ("Hemolysis_Logit_RowClustered", None, "cc80_cluster", False),
        ("Hemolysis_Logit_CC80_EqualWt", "w_cc80", "cc80_cluster", True),
        ("Hemolysis_Logit_HC50_EqualWt", "w_hc50", "hc50_cluster", False),
    ]:
        if w_col is None:
            mod = smf.glm(f"hem_binary_hc50_50uM ~ {predictors}", data=reg_hem, family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": reg_hem[cl_col]}
            )
        else:
            mod = smf.glm(
                f"hem_binary_hc50_50uM ~ {predictors}", data=reg_hem, family=sm.families.Binomial(), freq_weights=reg_hem[w_col]
            ).fit(cov_type="cluster", cov_kwds={"groups": reg_hem[cl_col]})
        _record_model(mod, "Hemolysis_StrictHC50_le50uM", m_lab, len(reg_hem), int(reg_hem[cl_col].nunique()), True, is_p)

    # Model 2: Strict Exact HC50 log10 TI (PRIMARY) + All-Strict-HC50 Sensitivity
    for tag, rdat, is_main in [("ExactStrictHC50", reg_ti_ex, True), ("AllStrictHC50_InclCens", reg_ti_all, False)]:
        for m_lab, w_col, cl_col, is_p in [
            (f"Log10TI_{tag}_OLS_RowClustered", None, "cc80_cluster", False),
            (f"Log10TI_{tag}_WLS_CC80_EqualWt", "w_cc80", "cc80_cluster", is_main),
            (f"Log10TI_{tag}_WLS_HC50_EqualWt", "w_hc50", "hc50_cluster", False),
        ]:
            mod = (
                smf.ols(f"log10_ti ~ {predictors}", data=rdat).fit(cov_type="cluster", cov_kwds={"groups": rdat[cl_col]})
                if w_col is None
                else smf.wls(f"log10_ti ~ {predictors}", data=rdat, weights=rdat[w_col]).fit(cov_type="cluster", cov_kwds={"groups": rdat[cl_col]})
            )
            _record_model(mod, f"Log10_TI_{tag}", m_lab, len(rdat), int(rdat[cl_col].nunique()), False, is_p)

    # Model 3: Strict Exact MIC Potency (-log10 MIC) on Exact-HC50 cohort (PRIMARY) + All-Strict cohort
    for tag, rdat, is_main in [("ExactStrictHC50", reg_ti_ex, True), ("AllStrictHC50_InclCens", reg_ti_all, False)]:
        for m_lab, w_col, cl_col, is_p in [
            (f"Potency_{tag}_OLS_RowClustered", None, "cc80_cluster", False),
            (f"Potency_{tag}_WLS_CC80_EqualWt", "w_cc80", "cc80_cluster", is_main),
        ]:
            mod = (
                smf.ols(f"neg_log10_mic ~ {predictors}", data=rdat).fit(cov_type="cluster", cov_kwds={"groups": rdat[cl_col]})
                if w_col is None
                else smf.wls(f"neg_log10_mic ~ {predictors}", data=rdat, weights=rdat[w_col]).fit(cov_type="cluster", cov_kwds={"groups": rdat[cl_col]})
            )
            _record_model(mod, f"Potency_NegLog10MIC_{tag}", m_lab, len(rdat), int(rdat[cl_col].nunique()), False, is_p)

    biophys_mod_df = pd.DataFrame(biophys_rows)
    # Cross-model 27-test BH-FDR across the 3 primary CC80-equal models
    m27 = biophys_mod_df["is_primary_family"] == 1
    biophys_mod_df["q_bh_all_27_primary"] = float("nan")
    biophys_mod_df.loc[m27, "q_bh_all_27_primary"] = bh_fdr(biophys_mod_df.loc[m27, "p_value"].to_numpy())

    # -----------------------------------------------------------------------
    # 8. Mutually Exclusive Clinical Catalog Audit (DRAMP 5.0 clinical_amps.xlsx)
    # -----------------------------------------------------------------------
    harm_audit = json.loads((DATA_CURATED / "harmonization_audit.json").read_text(encoding="utf-8"))
    clin_audit = harm_audit["dramp5"]["dramp5_clinical_catalog"]

    # Export all CSVs
    quant_df.to_csv(RESULTS / "pareto_potency_toxicity_summary.csv", index=False)
    bin_df.to_csv(RESULTS / "pareto_hemolysis_by_mic_bin.csv", index=False)
    regime_df.to_csv(RESULTS / "pareto_origin_architecture_regimes.csv", index=False)
    biophys_mod_df.to_csv(RESULTS / "pareto_biophysical_regressions.csv", index=False)
    inter_df.to_csv(RESULTS / "pareto_kingdom_interaction_tests.csv", index=False)

    # Primary-paper audit sensitivity for Fig. 3A frontier points:
    # Primary curated tables already incorporate protocol/primary_source_corrections.json:
    #   - Conlon et al. 2009 (PMID 19379837): DRAMP01890/01891 corrected to left-censored LC50 <= 8 uM (excluded from exact HC50, toxic=1);
    #     DRAMP01892/01893 quarantined as unresolved pending full table.
    #   - Frecer et al. 2004 (PMID 15328096, Tables 1-2): DRAMP04064 V1 sequence & mods corrected (merging with DRAMP31610);
    #     DRAMP04064-04070 comparators (17 <=, 3 >=) and V6 Salmonella 518 nM restored.
    # Below we ALSO run an exclusion sensitivity removing all Frecer V1-V7 (+ Conlon) entries entirely.
    key_to_ids = p_can.groupby("chem_entity_key")["dramp_id"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    p_ex_aud = p_df_exact.copy()
    p_ex_aud["dramp_id_list"] = p_ex_aud["chem_entity_key"].map(lambda k: key_to_ids.get(k, []))

    def _audit_sub(drop_ids: set[str]) -> dict[str, Any]:
        sub = p_ex_aud.loc[~p_ex_aud["dramp_id_list"].map(lambda lst: any(i in drop_ids for i in lst))].copy()
        pf_m = pareto_frontier_mask(sub["log10_mic"].to_numpy(), sub["log10_hc50"].to_numpy())
        fr = sub.loc[pf_m].sort_values("dramp_any_mic_exact_uM")
        b_s = sub.dropna(subset=["dramp_bact_mic_exact_uM"]).copy()
        f_s = sub.dropna(subset=["dramp_fung_mic_exact_uM"]).copy()
        bt_b_rho = fast_cluster_bootstrap_spearman_ci(
            np.log10(b_s["dramp_bact_mic_exact_uM"].to_numpy()),
            np.log10(b_s["hc50_plot_uM"].to_numpy()),
            b_s["cc80_cluster"].to_numpy(),
            n_boot=1000,
            seed=SEED,
        )
        return {
            "n_exact_pool": int(len(sub)),
            "n_frontier": int(len(fr)),
            "frontier_dramp_ids": [",".join(x) for x in fr["dramp_id_list"].tolist()],
            "n_bacteria": int(len(b_s)),
            "bacteria_median_ti_geom": round(float(10.0 ** np.log10(b_s["hc50_plot_uM"] / b_s["dramp_bact_mic_exact_uM"]).median()), 4),
            "bacteria_median_ti_arith": round(float((b_s["hc50_plot_uM"] / b_s["dramp_bact_mic_exact_uM"]).median()), 4),
            "bacteria_spearman_rho": round(float(spearmanr(np.log10(b_s["dramp_bact_mic_exact_uM"]), np.log10(b_s["hc50_plot_uM"])).statistic), 4),
            "bacteria_spearman_ci_low": round(float(bt_b_rho["ci_low"]), 4),
            "bacteria_spearman_ci_high": round(float(bt_b_rho["ci_high"]), 4),
            "n_fungi": int(len(f_s)),
            "fungi_median_ti_geom": round(float(10.0 ** np.log10(f_s["hc50_plot_uM"] / f_s["dramp_fung_mic_exact_uM"]).median()), 4),
            "fungi_median_ti_arith": round(float((f_s["hc50_plot_uM"] / f_s["dramp_fung_mic_exact_uM"]).median()), 4),
        }

    conlon_ids = {"DRAMP01890", "DRAMP01891", "DRAMP01892", "DRAMP01893"}
    frecer_ids = {"DRAMP04064", "DRAMP04065", "DRAMP04066", "DRAMP04067", "DRAMP04068", "DRAMP04069", "DRAMP04070", "DRAMP31610"}
    frontier_audit_sens = {
        "primary_source_corrected_cohort": _audit_sub(set()),
        "excl_all_frecer2004_and_conlon2009_entries": _audit_sub(conlon_ids | frecer_ids),
    }

    summary = {
        "schema_version": "2.1_strict_hc50_mic_chementity_fdr_frontier_audit",
        "elapsed_seconds": round(time.time() - t0, 2),
        "quant_couplings": quant_rows,
        "paired_bact_vs_fung_ti_gap": paired_ti_dict,
        "kingdom_interaction_tests": inter_df.to_dict(orient="records"),
        "n_pareto_frontier_exact_strict_hc50": int(p_df["is_pareto_frontier_exact_only"].sum()),
        "n_exact_strict_hc50_pool_dramp5": int(len(p_df_exact)),
        "n_all_strict_hc50_pool_dramp5": int(len(p_df)),
        "frac_all_strict_hc50_right_censored": round(float(p_df["hem_strict_hc50_right_censored"].mean()), 6) if len(p_df) > 0 else 0.0,
        "primary_paper_frontier_audit_sensitivity": frontier_audit_sens,
        "clinical_amps_audit": clin_audit,
    }
    (RESULTS / "analysis3_pareto_summary.json").write_bytes(
        (json.dumps(summary, indent=2) + "\n").encode("utf-8")
    )

    print("\n=== Potency vs. Toxicity (Strict Exact HC50 & Corroboration) ===")
    print(quant_df[["subset", "n_entities", "frac_tox_right_censored", "median_ti_raw", "spearman_mic_vs_tox", "spearman_ci_low", "spearman_ci_high", "frac_potent16_and_ti_ge10_cc80_eq"]].to_string(index=False))
    print("\n=== Kingdom x Potency Interaction Tests (Holm-Bonferroni) ===")
    print(inter_df.to_string(index=False))
    print("\n=== Biophysical Primary CC80-Equal Models (Raw P, Within-9 BH q, All-27 BH q) ===")
    print(biophys_mod_df.loc[biophys_mod_df["is_primary_family"] == 1, ["outcome", "term", "coef_or_logOR", "p_value", "q_bh_within_model", "q_bh_all_27_primary"]].to_string(index=False))
    print(f"\n[05] Analysis 3 complete in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
