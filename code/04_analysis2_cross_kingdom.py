"""Step 04 (Major Revision v2 — Analysis 2): Cross-Kingdom Activity Transfer Audit
(Gram-Negative <-> Gram-Positive <-> Yeast <-> Opportunistic Molds <-> Plant Filamentous Fungi)
across GRAMPA (incl. DRAMP-excluded corroboration) and DRAMP 5.0 (strict MIC endpoints).

Major Revision v2 fixes:
  - R4: Explicitly excludes the anchor species (e.g., E. coli or S. aureus) from destination
        groups in species-to-group transfer and requires >=1 distinct destination species.
  - R8: Strict interval-definite binary retention (definite <=16 / <=32 uM vs >cutoff,
        counting indeterminate entries) alongside clearly labeled 2x/0.5x point-substitution sensitivity.
  - R12a: Primary paired comparisons keyed on 5-part `chem_entity_key` (with sequence-only and
        GRAMPA-excluding-DRAMP sensitivities) and strict `is_mic_metric == 1` in DRAMP 5.0.
  - R5 & R7: Separates annotation-tag prevalence from paired bacteria-vs-fungi MIC cohorts,
        exports BOTH unweighted and CC80-equal cluster-bootstrap CIs, adds direct adjusted
        origin contrasts vs. Plant, and computes explicit Holm-Bonferroni & BH-FDR q-values.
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
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_bootstrap import bootstrap_runtime
from amp_stats_lib import (
    bh_fdr,
    fast_cluster_bootstrap_mean_ci,
    fast_cluster_bootstrap_spearman_ci,
    fit_beta_binomial_and_logit_normal_eb,
    holm_bonferroni,
)

ROOT = bootstrap_runtime()
DATA_CURATED = ROOT / "data_curated"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 20261130

TARGET_GROUP_ORDER = [
    "Gram_Negative_Bacteria",
    "Gram_Positive_Bacteria",
    "Fungi_Yeast",
    "Fungi_Filamentous_Opportunistic",
    "Fungi_Filamentous_Plant",
]


def _weighted_mean(vals: np.ndarray, weights: np.ndarray) -> float:
    m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
    if not np.any(m):
        return float("nan")
    return float(np.sum(vals[m] * weights[m]) / np.sum(weights[m]))


def compute_paired_transfer(
    pair_df: pd.DataFrame,
    ref_filter_col: str,
    ref_val: str,
    target_col: str,
    target_vals: list[str],
    corpus_name: str,
    potency_thresh_uM: float = 16.0,
    entity_col: str = "chem_entity_key",
    use_interval_definite: bool = False,
) -> list[dict[str, Any]]:
    """Quantify potency transfer from reference target to each destination target.

    R4 guarantee: when ref_filter_col == 'target_species' and target_col == 'target_group',
    the anchor species `ref_val` is ALWAYS excluded from destination rows so within-group
    transfer measures ONLY distinct destination species (returns [] if only anchor exists).
    """
    log_cut = math.log10(potency_thresh_uM)
    log_cut32 = math.log10(32.0)

    ref_rows = pair_df.loc[pair_df[ref_filter_col] == ref_val]
    if len(ref_rows) == 0:
        return []

    def _agg_def(s: pd.Series) -> float:
        vals = s.dropna().unique()
        if len(vals) == 1:
            return float(vals[0])
        return float("nan")

    agg_ref: dict[str, Any] = {
        "ref_log10_mic": ("log10_mic_uM", "median"),
        "cc80_cluster": ("cc80_cluster", "first"),
        "hc50_cluster": ("hc50_cluster", "first"),
        "is_c_amidated": ("is_c_amidated", "max"),
    }
    if use_interval_definite and "definite_active_16uM" in ref_rows.columns:
        agg_ref["ref_def16"] = ("definite_active_16uM", _agg_def)
    ref_sub = ref_rows.groupby(entity_col, as_index=False).agg(**agg_ref)

    rows: list[dict[str, Any]] = []
    for tv in target_vals:
        if ref_filter_col == target_col and tv == ref_val:
            continue

        dst_rows = pair_df.loc[pair_df[target_col] == tv]
        # R4 FIX: Explicitly exclude the anchor species itself from destination target groups!
        if ref_filter_col == "target_species" and "target_species" in dst_rows.columns:
            dst_rows = dst_rows.loc[dst_rows["target_species"] != ref_val]
        if len(dst_rows) == 0 or ("target_species" in dst_rows.columns and dst_rows["target_species"].nunique() == 0):
            continue

        agg_dst_sp: dict[str, Any] = {"dst_sp_log10_mic": ("log10_mic_uM", "median")}
        if use_interval_definite and "definite_active_16uM" in dst_rows.columns:
            agg_dst_sp["dst_sp_def16"] = ("definite_active_16uM", _agg_def)
            agg_dst_sp["dst_sp_def32"] = ("definite_active_32uM", _agg_def)

        dst_sub = dst_rows.groupby([entity_col, "target_species"], as_index=False).agg(**agg_dst_sp)
        agg_dst_pep: dict[str, Any] = {
            "dst_log10_mic": ("dst_sp_log10_mic", "median"),
            "n_dst_sp_for_pep": ("target_species", "nunique"),
        }
        if use_interval_definite and "dst_sp_def16" in dst_sub.columns:
            agg_dst_pep["dst_def16"] = ("dst_sp_def16", lambda s: float(s.max()) if s.notna().any() else float("nan"))
            agg_dst_pep["dst_def32"] = ("dst_sp_def32", lambda s: float(s.max()) if s.notna().any() else float("nan"))
        dst_pep = dst_sub.groupby(entity_col, as_index=False).agg(**agg_dst_pep)

        m = ref_sub.merge(dst_pep, on=entity_col, how="inner")
        if len(m) < 15:
            continue
        m["delta_log10"] = m["dst_log10_mic"] - m["ref_log10_mic"]

        if use_interval_definite and "ref_def16" in m.columns and "dst_def16" in m.columns:
            m["ref_active"] = m["ref_def16"]
            m["dst_active"] = m["dst_def16"]
            m["dst_active32"] = m["dst_def32"]
        else:
            m["ref_active"] = (m["ref_log10_mic"] <= log_cut).astype(float)
            m["dst_active"] = (m["dst_log10_mic"] <= log_cut).astype(float)
            m["dst_active32"] = (m["dst_log10_mic"] <= log_cut32).astype(float)

        n_indet_ref = int(m["ref_active"].isna().sum())
        n_indet_dst = int(m["dst_active"].isna().sum())

        cc_cnt = m["cc80_cluster"].map(m["cc80_cluster"].value_counts())
        hc_cnt = m["hc50_cluster"].map(m["hc50_cluster"].value_counts())
        m["w_cc80"] = 1.0 / cc_cnt
        m["w_hc50"] = 1.0 / hc_cnt

        rho_raw = float(spearmanr(m["ref_log10_mic"], m["dst_log10_mic"]).statistic)
        cl_m = m["cc80_cluster"].to_numpy()
        boot_delta = fast_cluster_bootstrap_mean_ci(m["delta_log10"].to_numpy(), cl_m, equal_cluster_weight=False, n_boot=1000, seed=SEED)
        boot_delta_cc = fast_cluster_bootstrap_mean_ci(m["delta_log10"].to_numpy(), cl_m, equal_cluster_weight=True, n_boot=1000, seed=SEED + 1)
        boot_rho = fast_cluster_bootstrap_spearman_ci(m["ref_log10_mic"].to_numpy(), m["dst_log10_mic"].to_numpy(), cl_m, n_boot=1000, seed=SEED + 2)

        # Active-at-reference retention & delta (strictly definite binary endpoints when interval-definite!)
        act_m = m.loc[(m["ref_active"] == 1.0) & (m["dst_active"].notna())].copy()
        n_act = int(len(act_m))
        if n_act >= 10:
            ret16_raw = float(act_m["dst_active"].mean())
            act32_m = m.loc[(m["ref_active"] == 1.0) & (m["dst_active32"].notna())]
            ret32_raw = float(act32_m["dst_active32"].mean()) if len(act32_m) >= 5 else float("nan")
            a_cc_w = (1.0 / act_m["cc80_cluster"].map(act_m["cc80_cluster"].value_counts())).to_numpy()
            a_hc_w = (1.0 / act_m["hc50_cluster"].map(act_m["hc50_cluster"].value_counts())).to_numpy()
            ret16_cc = _weighted_mean(act_m["dst_active"].to_numpy(dtype=float), a_cc_w)
            ret16_hc = _weighted_mean(act_m["dst_active"].to_numpy(dtype=float), a_hc_w)
            ret32_cc = (
                _weighted_mean(
                    act32_m["dst_active32"].to_numpy(dtype=float),
                    (1.0 / act32_m["cc80_cluster"].map(act32_m["cc80_cluster"].value_counts())).to_numpy(),
                )
                if len(act32_m) >= 5
                else float("nan")
            )
            cl_a = act_m["cc80_cluster"].to_numpy()
            boot_ret = fast_cluster_bootstrap_mean_ci(act_m["dst_active"].to_numpy(dtype=float), cl_a, equal_cluster_weight=False, n_boot=1000, seed=SEED + 3)
            boot_ret_cc = fast_cluster_bootstrap_mean_ci(act_m["dst_active"].to_numpy(dtype=float), cl_a, equal_cluster_weight=True, n_boot=1000, seed=SEED + 4)
            act_delta_raw = float(act_m["delta_log10"].mean())
            act_delta_cc = _weighted_mean(act_m["delta_log10"].to_numpy(), a_cc_w)
            boot_act_d = fast_cluster_bootstrap_mean_ci(act_m["delta_log10"].to_numpy(), cl_a, equal_cluster_weight=False, n_boot=1000, seed=SEED + 5)

            sp_m = act_m[[entity_col, "ref_log10_mic", "cc80_cluster"]].merge(dst_sub, on=entity_col, how="inner")
            if use_interval_definite and "dst_sp_def16" in sp_m.columns:
                sp_m_bin = sp_m.dropna(subset=["dst_sp_def16"])
                sp_rates = sp_m_bin.groupby("target_species").apply(
                    lambda g: float(g["dst_sp_def16"].mean()) if len(g) >= 5 else float("nan"),
                    include_groups=False,
                ).dropna()
            else:
                sp_rates = sp_m.groupby("target_species").apply(
                    lambda g: float((g["dst_sp_log10_mic"] <= log_cut).mean()) if len(g) >= 5 else float("nan"),
                    include_groups=False,
                ).dropna()
            ret16_speq = float(sp_rates.mean()) if len(sp_rates) > 0 else float("nan")
            sp_deltas = sp_m.groupby("target_species").apply(
                lambda g: float((g["dst_sp_log10_mic"] - g["ref_log10_mic"]).mean()) if len(g) >= 5 else float("nan"),
                include_groups=False,
            ).dropna()
            delta_speq = float(sp_deltas.mean()) if len(sp_deltas) > 0 else float("nan")
            n_dst_species = int(len(sp_rates))
            n_dst_species_total = int(dst_sub["target_species"].nunique())
        else:
            ret16_raw = ret32_raw = ret16_cc = ret16_hc = ret32_cc = ret16_speq = delta_speq = float("nan")
            act_delta_raw = act_delta_cc = float("nan")
            boot_ret = {"ci_low": float("nan"), "ci_high": float("nan")}
            boot_ret_cc = {"ci_low": float("nan"), "ci_high": float("nan")}
            boot_act_d = {"ci_low": float("nan"), "ci_high": float("nan")}
            n_dst_species = 0
            n_dst_species_total = int(dst_sub["target_species"].nunique())

        rows.append({
            "corpus": corpus_name,
            "entity_key": entity_col,
            "binary_rule": "Interval_Definite" if use_interval_definite else "Point_Exact_or_Subst",
            "reference_target": ref_val,
            "destination_target": tv,
            "n_paired_entities": int(len(m)),
            "n_cc80_clusters": int(m["cc80_cluster"].nunique()),
            "n_hc50_clusters": int(m["hc50_cluster"].nunique()),
            "n_ref_active_entities": n_act,
            "n_ref_indeterminate": n_indet_ref,
            "n_dst_indeterminate": n_indet_dst,
            "n_dst_species_total": n_dst_species_total,
            "n_dst_species_ge5": n_dst_species,
            "spearman_rho_raw": round(rho_raw, 6),
            "spearman_ci_low": round(boot_rho["ci_low"], 6),
            "spearman_ci_high": round(boot_rho["ci_high"], 6),
            "delta_log10_all_raw": round(boot_delta["point"], 6),
            "delta_log10_all_ci_low": round(boot_delta["ci_low"], 6),
            "delta_log10_all_ci_high": round(boot_delta["ci_high"], 6),
            "delta_log10_all_cc80_eq": round(boot_delta_cc["point"], 6),
            "delta_log10_all_cc80_ci_low": round(boot_delta_cc["ci_low"], 6),
            "delta_log10_all_cc80_ci_high": round(boot_delta_cc["ci_high"], 6),
            "delta_log10_all_hc50_eq": round(_weighted_mean(m["delta_log10"].to_numpy(), m["w_hc50"].to_numpy()), 6),
            "active_delta_log10_raw": round(act_delta_raw, 6) if math.isfinite(act_delta_raw) else float("nan"),
            "active_delta_ci_low": round(boot_act_d["ci_low"], 6) if math.isfinite(boot_act_d["ci_low"]) else float("nan"),
            "active_delta_ci_high": round(boot_act_d["ci_high"], 6) if math.isfinite(boot_act_d["ci_high"]) else float("nan"),
            "active_delta_log10_cc80_eq": round(act_delta_cc, 6) if math.isfinite(act_delta_cc) else float("nan"),
            "active_delta_log10_species_eq": round(delta_speq, 6) if math.isfinite(delta_speq) else float("nan"),
            "active_fold_loss_raw": round(10.0 ** act_delta_raw, 4) if math.isfinite(act_delta_raw) else float("nan"),
            "active_fold_loss_cc80_eq": round(10.0 ** act_delta_cc, 4) if math.isfinite(act_delta_cc) else float("nan"),
            "retention16_raw": round(ret16_raw, 6) if math.isfinite(ret16_raw) else float("nan"),
            "retention16_ci_low": round(boot_ret["ci_low"], 6) if math.isfinite(boot_ret["ci_low"]) else float("nan"),
            "retention16_ci_high": round(boot_ret["ci_high"], 6) if math.isfinite(boot_ret["ci_high"]) else float("nan"),
            "retention16_cc80_eq": round(ret16_cc, 6) if math.isfinite(ret16_cc) else float("nan"),
            "retention16_cc80_ci_low": round(boot_ret_cc["ci_low"], 6) if math.isfinite(boot_ret_cc["ci_low"]) else float("nan"),
            "retention16_cc80_ci_high": round(boot_ret_cc["ci_high"], 6) if math.isfinite(boot_ret_cc["ci_high"]) else float("nan"),
            "retention16_hc50_eq": round(ret16_hc, 6) if math.isfinite(ret16_hc) else float("nan"),
            "retention16_species_eq": round(ret16_speq, 6) if math.isfinite(ret16_speq) else float("nan"),
            "retention32_raw": round(ret32_raw, 6) if math.isfinite(ret32_raw) else float("nan"),
            "retention32_cc80_eq": round(ret32_cc, 6) if math.isfinite(ret32_cc) else float("nan"),
        })
    return rows


def main() -> None:
    t0 = time.time()
    cl_df = pd.read_parquet(DATA_CURATED / "peptide_homology_clusters.parquet")
    feat_df = pd.read_parquet(DATA_CURATED / "unique_peptide_features.parquet")
    pep_df = pd.read_parquet(DATA_CURATED / "dramp5_peptides.parquet")
    dramp_assays = pd.read_parquet(DATA_CURATED / "dramp5_target_assays.parquet")
    grampa_df = pd.read_parquet(DATA_CURATED / "grampa_mic_assays.parquet")

    seq_info = feat_df.merge(cl_df[["sequence", "cc80_cluster", "hc50_cluster", "hc40_cluster"]], on="sequence", how="inner")
    dramp_meta = (
        pep_df.loc[pep_df["is_canonical_20aa"] == 1]
        .groupby("chem_entity_key", as_index=False)
        .agg(
            sequence=("sequence", "first"),
            origin_class=("origin_class", "first"),
            c_term_status=("c_term_status", "first"),
            is_synthetic=("is_synthetic", "max"),
            is_c_amidated_dramp=("is_c_amidated", "max"),
            is_cyclic_dramp=("is_cyclic", "max"),
            is_known_chem_state=("is_known_chem_state", "max"),
            flag_antifungal=("flag_antifungal", "max"),
            flag_antibacterial=("flag_antibacterial", "max"),
        )
    )

    # 1. GRAMPA Cross-Kingdom Transfer Matrix (chem_entity_key primary + GRAMPA excl DRAMP + sequence sensitivity!)
    g_m = grampa_df.merge(seq_info, on="sequence", how="inner")
    g_m_nodramp = g_m.loc[g_m["is_from_dramp"] == 0].copy()

    g_transfer: list[dict[str, Any]] = []
    for cname, gdf, ekey in [
        ("GRAMPA_ChemEntity", g_m, "chem_entity_key"),
        ("GRAMPA_ExclDRAMP_ChemEntity", g_m_nodramp, "chem_entity_key"),
        ("GRAMPA_SeqOnly_Sensitivity", g_m, "sequence"),
    ]:
        for ref_sp in ["Escherichia coli", "Staphylococcus aureus"]:
            g_transfer.extend(
                compute_paired_transfer(gdf, "target_species", ref_sp, "target_group", TARGET_GROUP_ORDER, cname, entity_col=ekey)
            )
    # Full 5x5 target-group matrix on primary GRAMPA_ChemEntity
    for ref_grp in TARGET_GROUP_ORDER:
        g_transfer.extend(
            compute_paired_transfer(g_m, "target_group", ref_grp, "target_group", TARGET_GROUP_ORDER, "GRAMPA_ChemEntity", entity_col="chem_entity_key")
        )

    fung_species_g = [
        "Pseudomonas aeruginosa", "Klebsiella pneumoniae", "Staphylococcus aureus", "Bacillus subtilis",
        "Candida albicans", "Cryptococcus neoformans", "Saccharomyces cerevisiae",
        "Aspergillus fumigatus", "Aspergillus niger",
        "Fusarium oxysporum", "Botrytis cinerea", "Fusarium culmorum", "Rhizoctonia solani", "Fusarium graminearum",
    ]
    g_sp_transfer = compute_paired_transfer(g_m, "target_species", "Escherichia coli", "target_species", fung_species_g, "GRAMPA_Species_ChemEntity", entity_col="chem_entity_key")
    g_sp_transfer.extend(compute_paired_transfer(g_m, "target_species", "Staphylococcus aureus", "target_species", fung_species_g, "GRAMPA_Species_ChemEntity", entity_col="chem_entity_key"))

    # 2. DRAMP 5.0 Cross-Kingdom Transfer (STRICT MIC ONLY, chem_entity_key, Interval-Definite vs Exact Point vs 2x Point-Subst!)
    da_mic = dramp_assays.loc[
        (dramp_assays["is_canonical_20aa"] == 1)
        & (dramp_assays["is_mic_metric"] == 1)
        & (dramp_assays["target_kingdom"].isin(["Bacteria", "Fungi"]))
    ].copy()
    da_mic["is_c_amidated"] = (da_mic["c_term_status"] == "Amidated").astype(int)
    da_mic = da_mic.merge(seq_info, on="sequence", how="inner")

    # (a) Strict Exact-Point MIC only
    da_exact = da_mic.loc[da_mic["is_exact_uncensored"] == 1].copy()
    da_exact["log10_mic_uM"] = da_exact["log10_value_uM"]

    # (b) Interval-Definite binary + midpoint/exact continuous MIC (R8 primary censoring-respecting rule!)
    da_int = da_mic.copy()
    da_int["log10_mic_uM"] = da_int["log10_value_uM"]

    # (c) Labeled 2x/0.5x point-substitution sensitivity (explicitly named sensitivity!)
    da_subst = da_mic.copy()
    adj_val = da_subst["value_uM"].to_numpy(dtype=float).copy()
    adj_val[da_subst["is_right_censored"].to_numpy() == 1] *= 2.0
    adj_val[da_subst["is_left_censored"].to_numpy() == 1] *= 0.5
    da_subst["log10_mic_uM"] = np.log10(np.clip(adj_val, 1e-6, 1e7))

    d_transfer: list[dict[str, Any]] = []
    for cname, dsub, use_int in [
        ("DRAMP5_StrictMIC_IntervalDefinite", da_int, True),
        ("DRAMP5_StrictMIC_ExactPoint", da_exact, False),
        ("DRAMP5_StrictMIC_PointSubst2x_Sensitivity", da_subst, False),
    ]:
        for ref_sp in ["Escherichia coli", "Staphylococcus aureus"]:
            d_transfer.extend(
                compute_paired_transfer(
                    dsub, "target_species", ref_sp, "target_group", TARGET_GROUP_ORDER,
                    cname, entity_col="chem_entity_key", use_interval_definite=use_int,
                )
            )

    # 3. Paired Bacteria-vs-Fungi MIC Cohort (DRAMP 5.0 strict MIC, chem_entity_key) + Direct Adjusted Origin Contrasts (R5 + R7!)
    d_bact = (
        da_exact.loc[da_exact["target_kingdom"] == "Bacteria"]
        .groupby("chem_entity_key", as_index=False)
        .agg(bact_log10_mic=("log10_mic_uM", "median"))
    )
    d_fung = (
        da_exact.loc[da_exact["target_kingdom"] == "Fungi"]
        .groupby("chem_entity_key", as_index=False)
        .agg(fung_log10_mic=("log10_mic_uM", "median"))
    )
    bf_d = (
        d_bact.merge(d_fung, on="chem_entity_key", how="inner")
        .merge(dramp_meta, on="chem_entity_key", how="inner")
        .merge(seq_info, on="sequence", how="inner")
    )
    bf_d["delta_fung_minus_bact"] = bf_d["fung_log10_mic"] - bf_d["bact_log10_mic"]
    bf_d["is_c_amid_any"] = bf_d["is_c_amidated_dramp"].fillna(0).astype(int)
    bf_d["is_cyclic_any"] = bf_d["is_cyclic_dramp"].fillna(0).astype(int)

    # Also build censored-included sensitivity cohort (da_int) for direct comparison
    d_bact_i = da_subst.loc[da_subst["target_kingdom"] == "Bacteria"].groupby("chem_entity_key", as_index=False).agg(bact_log10_mic=("log10_mic_uM", "median"))
    d_fung_i = da_subst.loc[da_subst["target_kingdom"] == "Fungi"].groupby("chem_entity_key", as_index=False).agg(fung_log10_mic=("log10_mic_uM", "median"))
    bf_d_subst = (
        d_bact_i.merge(d_fung_i, on="chem_entity_key", how="inner")
        .merge(dramp_meta, on="chem_entity_key", how="inner")
        .merge(seq_info, on="sequence", how="inner")
    )
    bf_d_subst["delta_fung_minus_bact"] = bf_d_subst["fung_log10_mic"] - bf_d_subst["bact_log10_mic"]
    bf_d_subst["is_c_amid_any"] = bf_d_subst["is_c_amidated_dramp"].fillna(0).astype(int)

    origin_sens_rows: list[dict[str, Any]] = []
    for cohort_tag, bdf in [("StrictMIC_ExactPoint", bf_d), ("StrictMIC_PointSubst2x_Sens", bf_d_subst)]:
        strata_list = [
            ("All_DRAMP5_Paired", bdf),
            ("Known_ChemState_Only", bdf.loc[bdf["is_known_chem_state"] == 1]),
            ("Natural_Only", bdf.loc[bdf["is_synthetic"] == 0]),
            ("Synthetic_Only", bdf.loc[bdf["is_synthetic"] == 1]),
            ("C_Amidated_Only", bdf.loc[bdf["is_c_amid_any"] == 1]),
            ("Explicit_Free_C_Term_Only", bdf.loc[bdf["c_term_status"] == "Free"]),
            ("Not_Annotated_C_Amidated", bdf.loc[bdf["is_c_amid_any"] == 0]),
            ("CysRich_SeqProxy_Only", bdf.loc[bdf["is_cys_rich_disulfide"] == 1]),
            ("NonCysRich_SeqProxy", bdf.loc[bdf["is_cys_rich_disulfide"] == 0]),
        ] + [(f"Origin_{oc}", bdf.loc[bdf["origin_class"] == oc]) for oc in ["Plant", "Amphibian", "Arthropod_Insect", "Mammal_Vertebrate", "Microbial", "Synthetic"]]

        for grp_name, sub_df in strata_list:
            if len(sub_df) < 10:
                continue
            cl_s = sub_df["cc80_cluster"].to_numpy()
            bt_raw = fast_cluster_bootstrap_mean_ci(sub_df["delta_fung_minus_bact"].to_numpy(), cl_s, equal_cluster_weight=False, n_boot=1000, seed=SEED)
            bt_cc = fast_cluster_bootstrap_mean_ci(sub_df["delta_fung_minus_bact"].to_numpy(), cl_s, equal_cluster_weight=True, n_boot=1000, seed=SEED + 1)
            act_b = sub_df.loc[sub_df["bact_log10_mic"] <= math.log10(16.0)]
            ret_f = float((act_b["fung_log10_mic"] <= math.log10(16.0)).mean()) if len(act_b) >= 5 else float("nan")
            origin_sens_rows.append({
                "cohort": cohort_tag,
                "stratum": grp_name,
                "n_chem_entities": int(len(sub_df)),
                "n_cc80_clusters": int(sub_df["cc80_cluster"].nunique()),
                "n_bact_active16": int(len(act_b)),
                "median_bact_mic_uM": round(float(10.0 ** sub_df["bact_log10_mic"].median()), 4),
                "median_fung_mic_uM": round(float(10.0 ** sub_df["fung_log10_mic"].median()), 4),
                "mean_delta_fung_minus_bact_raw": round(bt_raw["point"], 6),
                "delta_raw_ci_low": round(bt_raw["ci_low"], 6),
                "delta_raw_ci_high": round(bt_raw["ci_high"], 6),
                "mean_delta_cc80_eq": round(bt_cc["point"], 6),
                "delta_cc80_ci_low": round(bt_cc["ci_low"], 6),
                "delta_cc80_ci_high": round(bt_cc["ci_high"], 6),
                "bact_active16_to_fung_retention16": round(ret_f, 6) if math.isfinite(ret_f) else float("nan"),
            })

    # Direct Adjusted Origin Contrast & Biophysical Regression WITH Holm-Bonferroni & BH-FDR (R5 + R7!)
    ols_reg_rows: list[dict[str, Any]] = []
    bf_ols = bf_d.dropna(subset=["delta_fung_minus_bact", "net_charge_ph74", "eisenberg_hydro", "mu_h_alpha", "seq_len"]).copy()
    bf_ols["w_cc80"] = 1.0 / bf_ols["cc80_cluster"].map(bf_ols["cc80_cluster"].value_counts())

    # Model A: Direct origin contrast vs Plant (primary origin family -> Holm-Bonferroni!)
    bf_orig = bf_ols.loc[bf_ols["origin_class"].isin(["Plant", "Amphibian", "Arthropod_Insect", "Mammal_Vertebrate", "Microbial", "Synthetic"])].copy()
    bf_orig["w_cc80"] = 1.0 / bf_orig["cc80_cluster"].map(bf_orig["cc80_cluster"].value_counts())
    f_orig = (
        "delta_fung_minus_bact ~ C(origin_class, Treatment('Plant')) + is_c_amid_any + "
        "is_cys_rich_disulfide + net_charge_ph74 + eisenberg_hydro + mu_h_alpha + log_seq_len"
    )
    f_bio = "delta_fung_minus_bact ~ is_synthetic + is_c_amid_any + is_cys_rich_disulfide + net_charge_ph74 + eisenberg_hydro + mu_h_alpha + log_seq_len"

    for m_lab, form, dat, use_w in [
        ("OriginContrast_RowClustered_OLS", f_orig, bf_orig, False),
        ("OriginContrast_CC80_EqualWt_WLS", f_orig, bf_orig, True),
        ("Biophys_RowClustered_OLS", f_bio, bf_ols, False),
        ("Biophys_CC80_EqualWt_WLS", f_bio, bf_ols, True),
    ]:
        if use_w:
            mod = smf.wls(form, data=dat, weights=dat["w_cc80"]).fit(cov_type="cluster", cov_kwds={"groups": dat["cc80_cluster"]})
        else:
            mod = smf.ols(form, data=dat).fit(cov_type="cluster", cov_kwds={"groups": dat["cc80_cluster"]})
        ci_m = mod.conf_int()
        non_int = [t for t in mod.params.index if t != "Intercept"]
        p_raw_ni = np.array([float(mod.pvalues[t]) for t in non_int], dtype=float)
        p_holm_map = dict(zip(non_int, holm_bonferroni(p_raw_ni)))
        q_bh_map = dict(zip(non_int, bh_fdr(p_raw_ni)))
        # Primary origin-contrast family (5 contrasts vs Plant) gets dedicated Holm adjustment too
        orig_terms = [t for t in non_int if "origin_class" in t]
        orig_holm_map = dict(zip(orig_terms, holm_bonferroni(np.array([float(mod.pvalues[t]) for t in orig_terms])))) if orig_terms else {}
        for term in mod.params.index:
            ols_reg_rows.append({
                "model": m_lab,
                "term": term,
                "coef": round(float(mod.params[term]), 6),
                "se": round(float(mod.bse[term]), 6),
                "ci_low": round(float(ci_m.loc[term, 0]), 6),
                "ci_high": round(float(ci_m.loc[term, 1]), 6),
                "p_value": float(mod.pvalues[term]),
                "p_holm_within_model": float(p_holm_map.get(term, float("nan"))),
                "q_bh_within_model": float(q_bh_map.get(term, float("nan"))),
                "p_holm_origin_family": float(orig_holm_map.get(term, float("nan"))),
                "n_entities": int(len(dat)),
                "n_cc80_clusters": int(dat["cc80_cluster"].nunique()),
            })

    # 4. Separate Activity-Tag Annotation Prevalence by Origin (EXPLICITLY labeled Annotation Prevalence, NOT assayed activity!)
    p_can = pep_df.loc[pep_df["is_canonical_20aa"] == 1].merge(
        cl_df[["sequence", "cc80_cluster", "hc50_cluster"]], on="sequence", how="inner"
    )
    king_origin_rows: list[dict[str, Any]] = []
    for oc in ["Plant", "Amphibian", "Arthropod_Insect", "Mammal_Vertebrate", "Microbial", "Synthetic"]:
        sub = p_can.loc[p_can["origin_class"] == oc].drop_duplicates(subset=["chem_entity_key"])
        if len(sub) < 20:
            continue
        cl_s = sub["cc80_cluster"].to_numpy()
        bt_af = fast_cluster_bootstrap_mean_ci(sub["flag_antifungal"].to_numpy(dtype=float), cl_s, equal_cluster_weight=True, n_boot=1000, seed=SEED)
        bt_ab = fast_cluster_bootstrap_mean_ci(sub["flag_antibacterial"].to_numpy(dtype=float), cl_s, equal_cluster_weight=True, n_boot=1000, seed=SEED + 1)
        king_origin_rows.append({
            "origin_class": oc,
            "cohort_type": "DRAMP5_ActivityTag_Annotation_Prevalence",
            "n_unique_chem_entities": int(len(sub)),
            "n_unique_sequences": int(sub["sequence"].nunique()),
            "n_cc80_clusters": int(sub["cc80_cluster"].nunique()),
            "antifungal_tag_rate_raw": round(float(sub["flag_antifungal"].mean()), 6),
            "antifungal_tag_rate_cc80_eq": round(bt_af["point"], 6),
            "antifungal_tag_cc80_ci_low": round(bt_af["ci_low"], 6),
            "antifungal_tag_cc80_ci_high": round(bt_af["ci_high"], 6),
            "antibacterial_tag_rate_raw": round(float(sub["flag_antibacterial"].mean()), 6),
            "antibacterial_tag_rate_cc80_eq": round(bt_ab["point"], 6),
            "antibacterial_tag_cc80_ci_low": round(bt_ab["ci_low"], 6),
            "antibacterial_tag_cc80_ci_high": round(bt_ab["ci_high"], 6),
            "cys_rich_seq_proxy_rate": round(float(sub["is_cys_rich_disulfide"].mean()), 6),
            "median_seq_len": round(float(sub["seq_len"].median()), 2),
        })

    # 5. Matched-Estimand Hierarchical Empirical-Bayes Cross-Target Potency Discordance (GRAMPA chem_entity_key)
    g_grp_lvl = (
        g_m.loc[g_m["target_group"].isin(TARGET_GROUP_ORDER)]
        .groupby(["chem_entity_key", "target_group"], as_index=False)
        .agg(grp_log10_mic=("log10_mic_uM", "median"))
    )
    g_grp_lvl["is_potent16"] = (g_grp_lvl["grp_log10_mic"] <= math.log10(16.0)).astype(int)
    pep_mt = (
        g_grp_lvl.groupby("chem_entity_key", as_index=False)
        .agg(n_groups=("target_group", "count"), k_potent=("is_potent16", "sum"))
    )
    eb_rows: list[dict[str, Any]] = []
    for min_g in [2, 3]:
        sub_mt = pep_mt.loc[pep_mt["n_groups"] >= min_g].copy()
        n_a = sub_mt["n_groups"].to_numpy(dtype=float)
        k_a = sub_mt["k_potent"].to_numpy(dtype=float)
        disc_p = 2.0 * k_a * (n_a - k_a) / (n_a * (n_a - 1.0))
        w_n = n_a / n_a.sum()
        mean_disc_unw = float(np.mean(disc_p))
        mean_disc_w = float(np.sum(w_n * disc_p))
        brier_het = 0.5 * mean_disc_w
        eb = fit_beta_binomial_and_logit_normal_eb(k_a, n_a)

        def _post_auroc(probs: np.ndarray, weights: np.ndarray) -> float:
            pbar = float(np.sum(weights * probs))
            if pbar <= 1e-9 or pbar >= 1.0 - 1e-9:
                return float("nan")
            order = np.argsort(probs)
            ps, ws = probs[order], weights[order]
            pos_w, neg_w = ws * ps, ws * (1.0 - ps)
            _, starts = np.unique(ps, return_index=True)
            ends = np.append(starts[1:], len(ps))
            cum_neg, num = 0.0, 0.0
            for si, ei in zip(starts, ends):
                gp, gn = float(np.sum(pos_w[si:ei])), float(np.sum(neg_w[si:ei]))
                num += gp * (cum_neg + 0.5 * gn)
                cum_neg += gn
            return num / (pbar * (1.0 - pbar))

        eb_rows.append({
            "min_target_groups": min_g,
            "n_chem_entities": int(len(sub_mt)),
            "n_entity_group_cells": int(n_a.sum()),
            "global_potency16_rate": eb["global_rate"],
            "within_entity_pairwise_discordance_unweighted": round(mean_disc_unw, 6),
            "within_entity_pairwise_discordance_weighted": round(mean_disc_w, 6),
            "unbiased_brier_heterogeneity": round(brier_het, 6),
            "bb_mom_M": eb["bb_mom_M"],
            "bb_mle_M": eb["bb_mle_M"],
            "ln_mle_sigma": eb["ln_mle_sigma"],
            "matched_post_auroc_bb_mom": round(_post_auroc(eb["post_mom_arr"], w_n), 6),
            "matched_post_auroc_bb_mle": round(_post_auroc(eb["post_bb_mle_arr"], w_n), 6),
            "matched_post_auroc_ln_mle": round(_post_auroc(eb["post_ln_mle_arr"], w_n), 6),
        })

    # Export all CSVs
    t_all_df = pd.DataFrame(g_transfer + d_transfer)
    sp_df = pd.DataFrame(g_sp_transfer)
    orig_df = pd.DataFrame(origin_sens_rows)
    ols_df = pd.DataFrame(ols_reg_rows)
    ko_df = pd.DataFrame(king_origin_rows)
    eb_df = pd.DataFrame(eb_rows)

    t_all_df.to_csv(RESULTS / "cross_kingdom_transfer_matrix.csv", index=False)
    sp_df.to_csv(RESULTS / "cross_kingdom_species_transfer.csv", index=False)
    orig_df.to_csv(RESULTS / "cross_kingdom_origin_modification_sensitivity.csv", index=False)
    ols_df.to_csv(RESULTS / "cross_kingdom_delta_regression.csv", index=False)
    ko_df.to_csv(RESULTS / "origin_kingdom_activity_architecture.csv", index=False)
    eb_df.to_csv(RESULTS / "cross_target_eb_discordance.csv", index=False)

    def _pick(corpus: str, ref: str, dst: str) -> dict[str, Any]:
        s = t_all_df.loc[
            (t_all_df["corpus"] == corpus)
            & (t_all_df["reference_target"] == ref)
            & (t_all_df["destination_target"] == dst)
        ]
        return s.iloc[0].to_dict() if len(s) > 0 else {}

    # Audit Sec. 5.2 Sensitivity: Literal 'MIC' only (excluding MIC50 / MIC90 from MIC-family)
    mic_family_counts = dramp_assays.loc[dramp_assays["is_mic_metric"] == 1, "metric_type"].value_counts().to_dict()
    da_lit = da_exact.loc[da_exact["metric_type"] == "MIC"].copy()
    lit_b = da_lit.loc[da_lit["target_kingdom"] == "Bacteria"].groupby("chem_entity_key", as_index=False).agg(bact_log10_mic=("log10_mic_uM", "median"))
    lit_f = da_lit.loc[da_lit["target_kingdom"] == "Fungi"].groupby("chem_entity_key", as_index=False).agg(fung_log10_mic=("log10_mic_uM", "median"))
    lit_bf = lit_b.merge(lit_f, on="chem_entity_key", how="inner").merge(dramp_meta, on="chem_entity_key", how="inner")
    lit_bf["delta"] = lit_bf["fung_log10_mic"] - lit_bf["bact_log10_mic"]
    lit_cfree = lit_bf.loc[lit_bf["c_term_status"] == "Free"]
    literal_mic_sens = {
        "dramp5_mic_family_breakdown": {str(k): int(v) for k, v in mic_family_counts.items()},
        "n_paired_exact_all_mic_family": int(len(bf_d)),
        "n_paired_exact_literal_mic_only": int(len(lit_bf)),
        "mean_delta_raw_all_mic_family": round(float(bf_d["delta_fung_minus_bact"].mean()), 6),
        "mean_delta_raw_literal_mic_only": round(float(lit_bf["delta"].mean()), 6),
        "n_explicit_c_free_literal_mic_only": int(len(lit_cfree)),
        "mean_delta_raw_explicit_c_free_literal_mic_only": round(float(lit_cfree["delta"].mean()), 6),
    }

    summary = {
        "schema_version": "4.0_no_self_inclusion_chem_cat_literal_mic_sens",
        "elapsed_seconds": round(time.time() - t0, 2),
        "grampa_ecoli_anchors": {tg: _pick("GRAMPA_ChemEntity", "Escherichia coli", tg) for tg in TARGET_GROUP_ORDER},
        "grampa_excl_dramp_ecoli_anchors": {tg: _pick("GRAMPA_ExclDRAMP_ChemEntity", "Escherichia coli", tg) for tg in TARGET_GROUP_ORDER},
        "grampa_saureus_anchors": {tg: _pick("GRAMPA_ChemEntity", "Staphylococcus aureus", tg) for tg in TARGET_GROUP_ORDER},
        "dramp5_interval_def_ecoli_anchors": {tg: _pick("DRAMP5_StrictMIC_IntervalDefinite", "Escherichia coli", tg) for tg in TARGET_GROUP_ORDER},
        "dramp5_exact_ecoli_anchors": {tg: _pick("DRAMP5_StrictMIC_ExactPoint", "Escherichia coli", tg) for tg in TARGET_GROUP_ORDER},
        "dramp5_subst2x_ecoli_anchors": {tg: _pick("DRAMP5_StrictMIC_PointSubst2x_Sensitivity", "Escherichia coli", tg) for tg in TARGET_GROUP_ORDER},
        "literal_mic_only_sensitivity": literal_mic_sens,
        "origin_kingdom_annotation_prevalence": king_origin_rows,
        "eb_cross_target_discordance": eb_rows,
    }
    (RESULTS / "analysis2_cross_kingdom_summary.json").write_bytes(
        (json.dumps(summary, indent=2) + "\n").encode("utf-8")
    )

    print("\n=== GRAMPA E. coli -> Distinct Other Species/Groups (v2, NO self-inclusion!) ===")
    sub_p = t_all_df.loc[(t_all_df["corpus"] == "GRAMPA_ChemEntity") & (t_all_df["reference_target"] == "Escherichia coli")]
    print(sub_p[["destination_target", "n_paired_entities", "n_ref_active_entities", "spearman_rho_raw", "delta_log10_all_raw", "active_delta_log10_raw", "retention16_raw", "retention16_cc80_eq", "retention16_species_eq"]].to_string(index=False))
    print("\n=== DRAMP 5.0 Strict MIC Interval-Definite E. coli -> Groups ===")
    sub_d = t_all_df.loc[(t_all_df["corpus"] == "DRAMP5_StrictMIC_IntervalDefinite") & (t_all_df["reference_target"] == "Escherichia coli")]
    print(sub_d[["destination_target", "n_paired_entities", "n_ref_active_entities", "n_ref_indeterminate", "n_dst_indeterminate", "retention16_raw", "retention16_cc80_eq"]].to_string(index=False))
    print("\n=== Origin Paired MIC Contrasts (StrictMIC_ExactPoint) ===")
    print(orig_df.loc[orig_df["cohort"] == "StrictMIC_ExactPoint", ["stratum", "n_chem_entities", "n_cc80_clusters", "mean_delta_fung_minus_bact_raw", "delta_raw_ci_low", "delta_raw_ci_high", "mean_delta_cc80_eq", "delta_cc80_ci_low", "delta_cc80_ci_high"]].to_string(index=False))
    print(f"\n[04-v2] Analysis 2 complete in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
