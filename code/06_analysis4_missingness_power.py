"""Step 06 (Major Revision v2 — Analysis 4): Assay-Missingness Audit, Cross-Database
Annotation Reconciliation (DRAMP-Unrecorded Matched in Hemolytik & GRAMPA),
Positive-Unlabeled (PU) Negative-Imputation Distortion, and IID Clopper-Pearson
Reference Power & Empirical-Bayes Family Surveillance.

Major Revision v2 fixes:
  - R1: Uses rescued explicit negatives and strict `hem_binary_hc50_50uM` throughout.
  - R9: Separates TRUE direct d_Lev == 1 neighbors (from exact edge list) from
        transitive ED1 connected components; labels both explicitly as neighborhood
        hazard indicators rather than experimentally measured toxicity of the query.
  - R10: Reframes cross-database overlaps as conditional annotation reconciliation
        (never extrapolating conditional overlap to all unrecorded peptides) and
        foregrounds CC80 cluster-bootstrap 95% CIs on EVERY reconciliation metric.
  - R12a: Evaluates exact chemical-entity matches (known-matched chemistry + all
        chem_entity_key) alongside sequence-only sensitivity and GRAMPA-excl-DRAMP.
  - R13: Separates same-cohort (naive vs proper on true assayed labels) from
        changed-cohort (illusory vs true) PU contrasts; labels U95/n=29/n=59
        explicitly as IID Bernoulli reference benchmarks.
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
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_bootstrap import bootstrap_runtime
from amp_stats_lib import (
    bh_fdr,
    brier_score,
    clopper_pearson_ci,
    clopper_pearson_upper,
    cluster_bootstrap_auroc_ci,
    expected_calibration_error,
    fast_cluster_bootstrap_mean_ci,
    fit_beta_binomial_and_logit_normal_eb,
    load_frozen_cv_folds,
)

ROOT = bootstrap_runtime()
DATA_CURATED = ROOT / "data_curated"
PROTOCOL = ROOT / "protocol"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 20261130


def _wmean(vals: np.ndarray, weights: np.ndarray) -> float:
    m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
    return float(np.sum(vals[m] * weights[m]) / np.sum(weights[m])) if np.any(m) else float("nan")


def _summarize_reconciliation(
    name: str,
    estimand_type: str,
    df_ev: pd.DataFrame,
    y_col: str,
    ref_rate: float,
) -> dict[str, Any]:
    n = int(len(df_ev))
    if n == 0:
        return {"reconciliation": name, "estimand_type": estimand_type, "n_audited": 0}
    y = df_ev[y_col].to_numpy(dtype=float)
    cl = df_ev["cc80_cluster"].to_numpy()
    k = int(y.sum())
    lo_cp, hi_cp = clopper_pearson_ci(k, n)
    bt_raw = fast_cluster_bootstrap_mean_ci(y, cl, equal_cluster_weight=False, n_boot=1000, seed=SEED)
    bt_cc = fast_cluster_bootstrap_mean_ci(y, cl, equal_cluster_weight=True, n_boot=1000, seed=SEED + 1)
    return {
        "reconciliation": name,
        "estimand_type": estimand_type,
        "n_audited": n,
        "n_cc80_clusters": int(df_ev["cc80_cluster"].nunique()),
        "n_positive_events": k,
        "raw_positive_rate": round(k / n, 6),
        "cluster_boot_ci_low": round(bt_raw["ci_low"], 6),
        "cluster_boot_ci_high": round(bt_raw["ci_high"], 6),
        "cc80_equal_weighted_rate": round(bt_cc["point"], 6),
        "cc80_eq_ci_low": round(bt_cc["ci_low"], 6),
        "cc80_eq_ci_high": round(bt_cc["ci_high"], 6),
        "iid_cp_ci_low": round(lo_cp, 6),
        "iid_cp_ci_high": round(hi_cp, 6),
        "reference_rate": round(ref_rate, 6) if math.isfinite(ref_rate) else float("nan"),
    }


def main() -> None:
    t0 = time.time()
    cl_df = pd.read_parquet(DATA_CURATED / "peptide_homology_clusters.parquet")
    feat_df = pd.read_parquet(DATA_CURATED / "unique_peptide_features.parquet")
    pep_df = pd.read_parquet(DATA_CURATED / "dramp5_peptides.parquet")
    grampa_df = pd.read_parquet(DATA_CURATED / "grampa_mic_assays.parquet")
    hem_ext = pd.read_parquet(DATA_CURATED / "hemolytik_assays.parquet")
    npz = np.load(DATA_CURATED / "exact_nw40_ed3_edges.npz")

    seq_meta = feat_df.merge(cl_df.drop(columns=["seq_len"]), on="sequence", how="inner")

    # -----------------------------------------------------------------------
    # PART A: Complete Assay-Missingness Architecture in DRAMP 5.0 General Cohort
    # -----------------------------------------------------------------------
    p_all = pep_df.copy()
    p_all["pub_era"] = pd.cut(
        p_all["pub_year"], bins=[1900, 2009, 2018, 2030],
        labels=["Pre_2010", "2010_2018", "2019_2026"],
    ).astype(str).replace("nan", "Year_Unrecorded")
    p_all["neither_tox_tested"] = ((p_all["hem_tested"] == 0) & (p_all["cyt_tested"] == 0)).astype(int)

    miss_rows: list[dict[str, Any]] = []
    strata = [
        ("All_DRAMP5_General_Records", p_all),
        ("Canonical_20AA_Records", p_all.loc[p_all["is_canonical_20aa"] == 1]),
        ("Antibacterial_Annotated", p_all.loc[p_all["flag_antibacterial"] == 1]),
        ("Antifungal_Annotated", p_all.loc[p_all["flag_antifungal"] == 1]),
        ("Apparent_Antibacterial_Only", p_all.loc[(p_all["flag_antibacterial"] == 1) & (p_all["flag_antifungal"] == 0)]),
        ("Apparent_Antifungal_Only", p_all.loc[(p_all["flag_antifungal"] == 1) & (p_all["flag_antibacterial"] == 0)]),
        ("Natural_Origin", p_all.loc[p_all["is_synthetic"] == 0]),
        ("Synthetic_Origin", p_all.loc[p_all["is_synthetic"] == 1]),
    ] + [(f"Origin_{oc}", p_all.loc[p_all["origin_class"] == oc]) for oc in ["Plant", "Amphibian", "Arthropod_Insect", "Mammal_Vertebrate", "Microbial", "Synthetic"]] + [
        (f"Era_{er}", p_all.loc[p_all["pub_era"] == er]) for er in ["Pre_2010", "2010_2018", "2019_2026"]
    ]
    for lab, sub in strata:
        n = len(sub)
        if n == 0:
            continue
        miss_rows.append({
            "stratum": lab,
            "n_records": int(n),
            "frac_hemolysis_untested": round(float((sub["hem_tested"] == 0).mean()), 6),
            "frac_cytotoxicity_untested": round(float((sub["cyt_tested"] == 0).mean()), 6),
            "frac_neither_toxicity_tested": round(float(sub["neither_tox_tested"].mean()), 6),
            "frac_quant_bacteria_absent": round(float((sub["has_quant_bacteria_assay"] == 0).mean()), 6),
            "frac_quant_fungi_absent": round(float((sub["has_quant_fungi_assay"] == 0).mean()), 6),
            "frac_quant_plant_fungi_absent": round(float((sub["has_quant_plant_fungi_assay"] == 0).mean()), 6),
        })
    miss_df = pd.DataFrame(miss_rows)

    # -----------------------------------------------------------------------
    # PART B: Cross-Database Annotation Reconciliation (ChemEntity + Sequence Sensitivity + Direct ED1 vs Component!)
    # -----------------------------------------------------------------------
    def _cons_bin(s: pd.Series) -> float:
        u = s.dropna().unique()
        return float(u[0]) if len(u) == 1 else float("nan")

    # Chemical-entity level DRAMP table
    u_dramp_chem = (
        p_all.loc[p_all["is_canonical_20aa"] == 1]
        .groupby("chem_entity_key", as_index=False)
        .agg(
            sequence=("sequence", "first"),
            is_known_chem_state=("is_known_chem_state", "max"),
            hem_tested=("hem_tested", "max"),
            hem_binary_hc50_50uM=("hem_binary_hc50_50uM", _cons_bin),
            cyt_tested=("cyt_tested", "max"),
            flag_antibacterial=("flag_antibacterial", "max"),
            flag_antifungal=("flag_antifungal", "max"),
            is_c_amidated=("is_c_amidated", "max"),
            is_n_acetylated=("is_n_acetylated", "max"),
            is_cyclic=("is_cyclic", "max"),
            is_synthetic=("is_synthetic", "max"),
            origin_class=("origin_class", "first"),
        )
        .merge(seq_meta, on="sequence", how="inner")
    )

    # Sequence-level DRAMP table (for sensitivity & PU sequence-level ML)
    u_dramp_seq = (
        p_all.loc[p_all["is_canonical_20aa"] == 1]
        .groupby("sequence", as_index=False)
        .agg(
            hem_tested=("hem_tested", "max"),
            hem_binary_hc50_50uM=("hem_binary_hc50_50uM", _cons_bin),
            hem_endpoint_conflict=("hem_endpoint_conflict", "max"),
            n_finite_hem_unique=("hem_binary_hc50_50uM", lambda s: int(s.dropna().nunique())),
            flag_antibacterial=("flag_antibacterial", "max"),
            flag_antifungal=("flag_antifungal", "max"),
            is_c_amidated=("is_c_amidated", "max"),
            is_n_acetylated=("is_n_acetylated", "max"),
            is_cyclic=("is_cyclic", "max"),
            is_synthetic=("is_synthetic", "max"),
            origin_class=("origin_class", "first"),
        )
        .merge(seq_meta, on="sequence", how="inner")
    )

    # Hemolytik strict HC50 <= 50 uM tables (chem_entity_key & sequence)
    hem_chem = (
        hem_ext.dropna(subset=["hem_binary_hc50_50uM"])
        .groupby("chem_entity_key", as_index=False)
        .agg(
            sequence=("sequence", "first"),
            hem_known_chem=("is_known_chem_state", "max"),
            hemolytik_toxic=("hem_binary_hc50_50uM", _cons_bin),
            n_hemolytik_assays=("hemolytik_id", "count"),
        )
        .dropna(subset=["hemolytik_toxic"])
    )
    hem_chem["hemolytik_toxic"] = hem_chem["hemolytik_toxic"].astype(int)

    hem_seq = (
        hem_ext.dropna(subset=["hem_binary_hc50_50uM"])
        .groupby("sequence", as_index=False)
        .agg(hemolytik_toxic=("hem_binary_hc50_50uM", _cons_bin), n_hemolytik_assays=("hemolytik_id", "count"))
        .dropna(subset=["hemolytik_toxic"])
    )
    hem_seq["hemolytik_toxic"] = hem_seq["hemolytik_toxic"].astype(int)

    # 1) Chemical-Entity Exact Match (known chemistry & all chem_entity_key) + Sequence sensitivity
    dramp_untested_chem = u_dramp_chem.loc[u_dramp_chem["hem_tested"] == 0].copy()
    dramp_tested_chem = u_dramp_chem.loc[u_dramp_chem["hem_binary_hc50_50uM"].notna()].copy()
    ref_tested_rate_chem = float(dramp_tested_chem["hem_binary_hc50_50uM"].mean())
    bt_ref_chem = fast_cluster_bootstrap_mean_ci(
        dramp_tested_chem["hem_binary_hc50_50uM"].to_numpy(dtype=float),
        dramp_tested_chem["cc80_cluster"].to_numpy(),
        equal_cluster_weight=False, n_boot=1000, seed=SEED,
    )

    rec_chem_all = dramp_untested_chem.merge(hem_chem[["chem_entity_key", "hem_known_chem", "hemolytik_toxic"]], on="chem_entity_key", how="inner")
    rec_chem_known = rec_chem_all.loc[(rec_chem_all["is_known_chem_state"] == 1) & (rec_chem_all["hem_known_chem"] == 1)].copy()
    rec_chem_lspec = rec_chem_known.loc[
        rec_chem_known["chem_entity_key"].str.contains("|S:L_only|T:Linear", regex=False)
        & ~rec_chem_known["chem_entity_key"].str.contains(r"D_or_Mixed|Other_Modified|Unannotated", regex=True)
    ].copy()

    dramp_untested_seq = u_dramp_seq.loc[u_dramp_seq["hem_tested"] == 0].copy()
    dramp_tested_seq = u_dramp_seq.loc[u_dramp_seq["hem_binary_hc50_50uM"].notna()].copy()
    ref_tested_rate_seq = float(dramp_tested_seq["hem_binary_hc50_50uM"].mean())
    bt_ref_seq = fast_cluster_bootstrap_mean_ci(
        dramp_tested_seq["hem_binary_hc50_50uM"].to_numpy(dtype=float),
        dramp_tested_seq["cc80_cluster"].to_numpy(),
        equal_cluster_weight=False, n_boot=1000, seed=SEED,
    )
    rec_seq_all = dramp_untested_seq.merge(hem_seq[["sequence", "hemolytik_toxic"]], on="sequence", how="inner")

    # Dual-assayed concordance (both chem_entity_key and sequence!)
    both_chem = dramp_tested_chem.merge(hem_chem[["chem_entity_key", "hemolytik_toxic"]], on="chem_entity_key", how="inner")
    agree_chem = float((both_chem["hem_binary_hc50_50uM"].astype(int) == both_chem["hemolytik_toxic"]).mean()) if len(both_chem) > 0 else float("nan")
    both_seq = dramp_tested_seq.merge(hem_seq[["sequence", "hemolytik_toxic"]], on="sequence", how="inner")
    agree_seq = float((both_seq["hem_binary_hc50_50uM"].astype(int) == both_seq["hemolytik_toxic"]).mean()) if len(both_seq) > 0 else float("nan")

    # 2) R9 FIX: TRUE Direct d_Lev == 1 Edge Neighbors vs. Transitive ED1 Component Hazard!
    u_ed1 = npz["u"][npz["d"] <= 1]
    v_ed1 = npz["v"][npz["d"] <= 1]
    n_tot = len(cl_df)
    adj_direct_ed1: list[list[int]] = [[] for _ in range(n_tot)]
    for a, b in zip(u_ed1.tolist(), v_ed1.tolist()):
        adj_direct_ed1[a].append(b)
        adj_direct_ed1[b].append(a)

    hem_seq_idx = hem_seq.merge(cl_df[["sequence", "seq_idx", "ed1_cluster"]], on="sequence", how="inner")
    hem_tox_by_idx: dict[int, int] = dict(zip(hem_seq_idx["seq_idx"].tolist(), hem_seq_idx["hemolytik_toxic"].tolist()))
    ed1_comp_tox = hem_seq_idx.groupby("ed1_cluster")["hemolytik_toxic"].max()

    untested_nonexact_seq = dramp_untested_seq.loc[~dramp_untested_seq["sequence"].isin(set(hem_seq["sequence"]))].copy()
    direct_ed1_rows = []
    for _, row in untested_nonexact_seq.iterrows():
        sidx = int(row["seq_idx"])
        nb_tox = [hem_tox_by_idx[nb] for nb in adj_direct_ed1[sidx] if nb in hem_tox_by_idx]
        if nb_tox:
            direct_ed1_rows.append({
                "sequence": row["sequence"],
                "cc80_cluster": row["cc80_cluster"],
                "has_toxic_direct_ed1_neighbor": int(max(nb_tox)),
            })
    df_direct_ed1 = pd.DataFrame(direct_ed1_rows)

    df_comp_ed1 = untested_nonexact_seq.loc[untested_nonexact_seq["ed1_cluster"].isin(ed1_comp_tox.index)].copy()
    df_comp_ed1["has_toxic_ed1_component_member"] = df_comp_ed1["ed1_cluster"].map(ed1_comp_tox).astype(int)

    # 3) DRAMP Antibacterial-Only (no antifungal tag) Reconciled Against GRAMPA Fungal MICs (Excl-DRAMP + All + ChemEntity!)
    def _fung_reconcile(g_in: pd.DataFrame, key_col: str, dramp_ab_df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
        gf = (
            g_in.loc[g_in["target_kingdom"] == "Fungi"]
            .groupby(key_col, as_index=False)
            .agg(grampa_fung_mic_uM=("value_uM", "median"))
        )
        gf["is_potent_fung16"] = (gf["grampa_fung_mic_uM"] <= 16.0).astype(int)
        gf["is_potent_fung32"] = (gf["grampa_fung_mic_uM"] <= 32.0).astype(int)
        m = dramp_ab_df.merge(gf, on=key_col, how="inner")
        r32 = float(m["is_potent_fung32"].mean()) if len(m) > 0 else float("nan")
        return m, r32

    dramp_ab_chem = u_dramp_chem.loc[(u_dramp_chem["flag_antibacterial"] == 1) & (u_dramp_chem["flag_antifungal"] == 0)].copy()
    dramp_ab_seq = u_dramp_seq.loc[(u_dramp_seq["flag_antibacterial"] == 1) & (u_dramp_seq["flag_antifungal"] == 0)].copy()
    g_nodramp = grampa_df.loc[grampa_df["is_from_dramp"] == 0]

    rec_fung_chem_nodramp, r32_cn = _fung_reconcile(g_nodramp, "chem_entity_key", dramp_ab_chem)
    rec_fung_seq_nodramp, r32_sn = _fung_reconcile(g_nodramp, "sequence", dramp_ab_seq)
    rec_fung_seq_all, r32_sa = _fung_reconcile(grampa_df, "sequence", dramp_ab_seq)

    nat_exp_rows = [
        _summarize_reconciliation(
            "DRAMP_HemUntested_LSpecificResolved_in_Hemolytik",
            "Conditional_LSpecific_ChemCategory_Reconciliation",
            rec_chem_lspec, "hemolytik_toxic", ref_tested_rate_chem,
        ),
        _summarize_reconciliation(
            "DRAMP_HemUntested_ExactChemEntity_KnownState_in_Hemolytik",
            "Conditional_ChemCategory_Reconciliation",
            rec_chem_known, "hemolytik_toxic", ref_tested_rate_chem,
        ),
        _summarize_reconciliation(
            "DRAMP_HemUntested_ExactChemEntity_All_in_Hemolytik",
            "Conditional_ExactChemEntity_Reconciliation",
            rec_chem_all, "hemolytik_toxic", ref_tested_rate_chem,
        ),
        _summarize_reconciliation(
            "DRAMP_HemUntested_SeqOnly_in_Hemolytik_Sensitivity",
            "Conditional_SequenceOverlap_Sensitivity",
            rec_seq_all, "hemolytik_toxic", ref_tested_rate_seq,
        ),
        _summarize_reconciliation(
            "DRAMP_HemUntested_DirectED1_NeighborHazard_in_Hemolytik",
            "Direct_d1_Neighborhood_Hazard_NotDirectAssay",
            df_direct_ed1, "has_toxic_direct_ed1_neighbor", ref_tested_rate_seq,
        ),
        _summarize_reconciliation(
            "DRAMP_HemUntested_TransitiveED1_ComponentHazard_in_Hemolytik",
            "Transitive_ED1_Component_Hazard_NotDirectAssay",
            df_comp_ed1, "has_toxic_ed1_component_member", ref_tested_rate_seq,
        ),
        _summarize_reconciliation(
            "DRAMP_AntibactOnly_ExactChemEntity_in_GRAMPAExclDRAMP_Fungi16",
            "Conditional_ExactChemEntity_Reconciliation",
            rec_fung_chem_nodramp, "is_potent_fung16", r32_cn,
        ),
        _summarize_reconciliation(
            "DRAMP_AntibactOnly_SeqOnly_in_GRAMPAExclDRAMP_Fungi16",
            "Conditional_SequenceOverlap_ExclDRAMP",
            rec_fung_seq_nodramp, "is_potent_fung16", r32_sn,
        ),
        _summarize_reconciliation(
            "DRAMP_AntibactOnly_SeqOnly_in_GRAMPAAll_Fungi16",
            "Conditional_SequenceOverlap_AllGRAMPA",
            rec_fung_seq_all, "is_potent_fung16", r32_sa,
        ),
    ]
    nat_exp_df = pd.DataFrame(nat_exp_rows)

    # -----------------------------------------------------------------------
    # PART C: PU / Negative-Imputation ("Untested = 0") Distortion Audit (R13 separated contrasts!)
    # -----------------------------------------------------------------------
    biophys_cols = [
        "seq_len", "log_seq_len", "mw_da", "net_charge_ph74", "charge_density",
        "pos_frac", "neg_frac", "arg_lys_ratio", "eisenberg_hydro", "gravy",
        "hydro_frac", "mu_h_alpha", "mu_h_alpha_max11", "mu_h_beta",
        "boman_index", "aliphatic_index", "aromaticity", "trp_frac",
        "pro_frac", "gly_frac", "cys_count", "cys_frac", "is_cys_rich_disulfide",
        "shannon_entropy",
    ] + [c for c in feat_df.columns if c.startswith("aa_")] + ["is_c_amidated", "is_n_acetylated", "is_cyclic"]

    pu_df = u_dramp_seq.copy()
    pu_df["y_pu_naive"] = (pu_df["hem_binary_hc50_50uM"] == 1.0).astype(int)
    pu_df["is_assayed_clean"] = pu_df["hem_binary_hc50_50uM"].notna().astype(int)

    # Exact decomposition of all 10,145 DRAMP sequences in the PU audit (Audit Sec. 5.4!)
    n_pu_def = int(pu_df["is_assayed_clean"].sum())
    n_pu_norec = int(((pu_df["is_assayed_clean"] == 0) & (pu_df["hem_tested"] == 0)).sum())
    n_pu_conf_cross = int(((pu_df["is_assayed_clean"] == 0) & (pu_df["n_finite_hem_unique"] > 1)).sum())
    n_pu_rec_indet = int(((pu_df["is_assayed_clean"] == 0) & (pu_df["hem_tested"] == 1) & (pu_df["n_finite_hem_unique"] <= 1)).sum())
    assert n_pu_def + n_pu_norec + n_pu_rec_indet + n_pu_conf_cross == len(pu_df)
    pu_unlabeled_decomp = {
        "n_total_dramp_canonical_sequences": int(len(pu_df)),
        "n_definite_consistent_strict_hc50": n_pu_def,
        "n_no_hemolysis_record": n_pu_norec,
        "n_recorded_but_threshold_indeterminate": n_pu_rec_indet,
        "n_conflicting_finite_labels_across_records": n_pu_conf_cross,
        "n_total_imputed_negative_in_naive_pu": int(len(pu_df) - n_pu_def),
    }

    X_all = pu_df[biophys_cols].to_numpy(dtype=np.float32)
    y_pu = pu_df["y_pu_naive"].to_numpy(dtype=np.int64)
    y_true_assayed = pu_df["hem_binary_hc50_50uM"].to_numpy(dtype=float)
    is_as = pu_df["is_assayed_clean"].to_numpy(dtype=bool)
    cc80_arr = pu_df["cc80_cluster"].to_numpy()

    pu_folds, used_frozen_pu_folds = load_frozen_cv_folds(
        PROTOCOL,
        "Analysis4_PU_FullCorpus::FullCorpus_CC80_Blocked5CV",
        pu_df["sequence"].tolist(),
        cc80_arr,
        lambda: list(GroupKFold(n_splits=5).split(X_all, y_pu, groups=cc80_arr)),
    )

    nat_seq_tox = set(rec_seq_all.loc[rec_seq_all["hemolytik_toxic"] == 1, "sequence"])
    m_nat_tox = pu_df["sequence"].isin(nat_seq_tox).to_numpy()

    pu_audit_rows: list[dict[str, Any]] = []
    pu_oof_export_df: pd.DataFrame | None = None
    for mname in ["HistGBM", "RandomForest", "L2_Logistic"]:
        oof_prob_proper = np.full(len(pu_df), np.nan, dtype=float)
        oof_prob_naive = np.full(len(pu_df), np.nan, dtype=float)
        fold_ids = np.full(len(pu_df), -1, dtype=int)

        for fi, (tr_i, te_i) in enumerate(pu_folds):
            fold_ids[te_i] = fi
            def _make_m(seed_val: int) -> Any:
                if mname == "HistGBM":
                    return HistGradientBoostingClassifier(
                        max_depth=4, learning_rate=0.05, max_iter=150, min_samples_leaf=20,
                        l2_regularization=2.0, random_state=seed_val,
                    )
                if mname == "RandomForest":
                    return Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("clf", RandomForestClassifier(n_estimators=180, max_depth=12, min_samples_leaf=6, random_state=seed_val, n_jobs=6)),
                    ])
                return Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=0.25, max_iter=500, random_state=seed_val)),
                ])

            tr_as = tr_i[is_as[tr_i]]
            m_prop = _make_m(SEED + fi)
            m_prop.fit(X_all[tr_as], y_true_assayed[tr_as].astype(int))
            oof_prob_proper[te_i] = m_prop.predict_proba(X_all[te_i])[:, 1]

            m_naiv = _make_m(SEED + fi)
            m_naiv.fit(X_all[tr_i], y_pu[tr_i])
            oof_prob_naive[te_i] = m_naiv.predict_proba(X_all[te_i])[:, 1]

        if mname == "HistGBM":
            pu_oof_export_df = pd.DataFrame({
                "sequence": pu_df["sequence"].values,
                "cc80_cluster": cc80_arr,
                "fold_corpus_cc80": fold_ids,
                "is_assayed_strict_hc50": is_as.astype(int),
                "y_true_assayed": np.where(is_as, y_true_assayed, np.nan),
                "prob_naive_pu_histgbm": np.round(oof_prob_naive, 6),
                "prob_proper_assayed_histgbm": np.round(oof_prob_proper, 6),
                "is_reconciled_hidden_toxic": m_nat_tox.astype(int),
            })

        auc_ill, lo_ill, hi_ill = cluster_bootstrap_auroc_ci(y_pu, oof_prob_naive, cc80_arr, n_boot=1000, seed=SEED)
        ya = y_true_assayed[is_as].astype(int)
        ca = cc80_arr[is_as]
        pp = oof_prob_proper[is_as]
        pn = oof_prob_naive[is_as]
        auc_p, lo_p, hi_p = cluster_bootstrap_auroc_ci(ya, pp, ca, n_boot=1000, seed=SEED)
        auc_n, lo_n, hi_n = cluster_bootstrap_auroc_ci(ya, pn, ca, n_boot=1000, seed=SEED)

        for scheme, y_ev, prob_ev, auc_v, lo_v, hi_v in [
            ("Naive_PU_Evaluated_on_Contaminated_Untested0_Labels", y_pu, oof_prob_naive, auc_ill, lo_ill, hi_ill),
            ("Naive_PU_Evaluated_on_True_Assayed_Labels", ya, pn, auc_n, lo_n, hi_n),
            ("Proper_AssayedOnly_Evaluated_on_True_Assayed_Labels", ya, pp, auc_p, lo_p, hi_p),
        ]:
            pos_ev = y_ev == 1
            pu_audit_rows.append({
                "model": mname,
                "evaluation_scheme": scheme,
                "n_eval": int(len(y_ev)),
                "true_prevalence": round(float(np.mean(y_ev)), 6),
                "mean_predicted_prob": round(float(np.mean(prob_ev)), 6),
                "auroc": round(auc_v, 6),
                "auroc_ci_low": round(lo_v, 6),
                "auroc_ci_high": round(hi_v, 6),
                "auprc": round(float(average_precision_score(y_ev, prob_ev)), 6),
                "brier": round(brier_score(y_ev, prob_ev), 6),
                "ece": round(expected_calibration_error(y_ev, prob_ev), 6),
                "sensitivity_at_050": round(float(np.mean(prob_ev[pos_ev] >= 0.50)), 6),
                "false_safety_rate_p_lt_020_among_toxic": round(float(np.mean(prob_ev[pos_ev] < 0.20)), 6),
                "false_safety_rate_p_lt_050_among_toxic": round(float(np.mean(prob_ev[pos_ev] < 0.50)), 6),
                "n_reconciled_hidden_toxic": int(np.sum(m_nat_tox)),
                "reconciled_hidden_toxic_mean_pred_prob": round(float(np.mean(oof_prob_naive[m_nat_tox] if "Naive" in scheme else oof_prob_proper[m_nat_tox])), 6) if np.any(m_nat_tox) else float("nan"),
                "reconciled_hidden_toxic_missed_at_050": round(float(np.mean((oof_prob_naive[m_nat_tox] if "Naive" in scheme else oof_prob_proper[m_nat_tox]) < 0.50)), 6) if np.any(m_nat_tox) else float("nan"),
            })
    pu_audit_df = pd.DataFrame(pu_audit_rows)

    # Compute explicit same-cohort vs changed-cohort PU contrasts for HistGBM (R13!)
    pu_h = pu_audit_df.loc[pu_audit_df["model"] == "HistGBM"].set_index("evaluation_scheme")
    ece_ill = float(pu_h.loc["Naive_PU_Evaluated_on_Contaminated_Untested0_Labels", "ece"])
    ece_tru = float(pu_h.loc["Naive_PU_Evaluated_on_True_Assayed_Labels", "ece"])
    ece_prp = float(pu_h.loc["Proper_AssayedOnly_Evaluated_on_True_Assayed_Labels", "ece"])
    pu_contrasts = {
        "same_cohort_auroc_gain_proper_minus_naive": round(
            float(pu_h.loc["Proper_AssayedOnly_Evaluated_on_True_Assayed_Labels", "auroc"])
            - float(pu_h.loc["Naive_PU_Evaluated_on_True_Assayed_Labels", "auroc"]), 6
        ),
        "same_cohort_ece_ratio_naive_over_proper": round(ece_tru / ece_prp, 3) if ece_prp > 0 else float("nan"),
        "changed_cohort_auroc_drop_illusory_minus_true": round(
            float(pu_h.loc["Naive_PU_Evaluated_on_Contaminated_Untested0_Labels", "auroc"])
            - float(pu_h.loc["Naive_PU_Evaluated_on_True_Assayed_Labels", "auroc"]), 6
        ),
        "changed_cohort_ece_ratio_true_over_illusory": round(ece_tru / ece_ill, 3) if ece_ill > 0 else float("nan"),
    }

    # Audit Sec. 5.3 Sensitivity: exclude the 8 conflict-flagged (hem_endpoint_conflict == 1)
    # sequences from the assayed cohort and refit HistGBM on the exact same frozen folds!
    conf_mask = is_as & (pu_df["hem_endpoint_conflict"].to_numpy() == 1)
    is_as_nc = is_as & (~conf_mask)
    y_pu_nc = np.where(is_as_nc & (y_true_assayed == 1.0), 1, 0).astype(np.int64)
    oof_p_nc = np.full(len(pu_df), np.nan, dtype=float)
    oof_n_nc = np.full(len(pu_df), np.nan, dtype=float)
    for fi, (tr_i, te_i) in enumerate(pu_folds):
        tr_as_nc = tr_i[is_as_nc[tr_i]]
        m_p_nc = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=150, min_samples_leaf=20,
            l2_regularization=2.0, random_state=SEED + fi,
        )
        m_p_nc.fit(X_all[tr_as_nc], y_true_assayed[tr_as_nc].astype(int))
        oof_p_nc[te_i] = m_p_nc.predict_proba(X_all[te_i])[:, 1]

        m_n_nc = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=150, min_samples_leaf=20,
            l2_regularization=2.0, random_state=SEED + fi,
        )
        m_n_nc.fit(X_all[tr_i], y_pu_nc[tr_i])
        oof_n_nc[te_i] = m_n_nc.predict_proba(X_all[te_i])[:, 1]

    ya_nc = y_true_assayed[is_as_nc].astype(int)
    ca_nc = cc80_arr[is_as_nc]
    pp_nc = oof_p_nc[is_as_nc]
    pn_nc = oof_n_nc[is_as_nc]
    auc_p_nc, _, _ = cluster_bootstrap_auroc_ci(ya_nc, pp_nc, ca_nc, n_boot=1000, seed=SEED)
    auc_n_nc, _, _ = cluster_bootstrap_auroc_ci(ya_nc, pn_nc, ca_nc, n_boot=1000, seed=SEED)
    ece_p_nc = expected_calibration_error(ya_nc, pp_nc)
    ece_n_nc = expected_calibration_error(ya_nc, pn_nc)
    conflict_8_sensitivity = {
        "n_conflict_flagged_excluded": int(conf_mask.sum()),
        "n_eval": int(len(ya_nc)),
        "n_positive": int(ya_nc.sum()),
        "proper_auroc": round(float(auc_p_nc), 6),
        "naive_auroc": round(float(auc_n_nc), 6),
        "proper_minus_naive_auroc": round(float(auc_p_nc - auc_n_nc), 6),
        "proper_ece": round(float(ece_p_nc), 6),
        "naive_ece": round(float(ece_n_nc), 6),
        "ece_ratio_naive_over_proper": round(float(ece_n_nc / ece_p_nc), 3) if ece_p_nc > 0 else float("nan"),
        "false_safety_p_lt_020_proper": round(float(np.mean(pp_nc[ya_nc == 1] < 0.20)), 6),
        "false_safety_p_lt_020_naive": round(float(np.mean(pn_nc[ya_nc == 1] < 0.20)), 6),
        "reconciled_hidden_toxic_missed_at_050_proper": round(float(np.mean(oof_p_nc[m_nat_tox] < 0.50)), 6),
        "reconciled_hidden_toxic_missed_at_050_naive": round(float(np.mean(oof_n_nc[m_nat_tox] < 0.50)), 6),
    }

    # -----------------------------------------------------------------------
    # PART D: IID Clopper-Pearson Zero-Event Reference Power & EB Surveillance (R13!)
    # -----------------------------------------------------------------------
    dramp_as_tbl = u_dramp_seq.dropna(subset=["hem_binary_hc50_50uM"])[
        ["sequence", "cc80_cluster", "hc50_cluster", "origin_class", "hem_binary_hc50_50uM"]
    ].rename(columns={"hem_binary_hc50_50uM": "is_toxic"})
    dramp_as_tbl["is_toxic"] = dramp_as_tbl["is_toxic"].astype(int)

    fam_grp = (
        dramp_as_tbl.groupby("cc80_cluster", as_index=False)
        .agg(
            n_assayed=("is_toxic", "count"),
            k_toxic=("is_toxic", "sum"),
            dominant_origin=("origin_class", lambda s: s.value_counts().index[0]),
            rep_sequence=("sequence", "first"),
        )
    )
    fam_ge2 = fam_grp.loc[fam_grp["n_assayed"] >= 2].copy().reset_index(drop=True)
    global_tox_rate = float(fam_ge2["k_toxic"].sum() / fam_ge2["n_assayed"].sum())

    eb_fam = fit_beta_binomial_and_logit_normal_eb(
        fam_ge2["k_toxic"].to_numpy(dtype=float),
        fam_ge2["n_assayed"].to_numpy(dtype=float),
    )
    fam_ge2["raw_toxic_rate"] = fam_ge2["k_toxic"] / fam_ge2["n_assayed"]
    fam_ge2["iid_clopper_pearson_u95"] = [
        clopper_pearson_upper(int(k), int(n), alpha=0.05)
        for k, n in zip(fam_ge2["k_toxic"], fam_ge2["n_assayed"])
    ]
    fam_ge2["eb_post_bb_mom"] = np.round(eb_fam["post_mom_arr"], 6)
    fam_ge2["eb_post_bb_mle"] = np.round(eb_fam["post_bb_mle_arr"], 6)
    fam_ge2["eb_post_ln_mle"] = np.round(eb_fam["post_ln_mle_arr"], 6)
    fam_ge2["p_excess_tox"] = [
        float(binomtest(int(k), int(n), p=global_tox_rate, alternative="greater").pvalue)
        for k, n in zip(fam_ge2["k_toxic"], fam_ge2["n_assayed"])
    ]
    fam_ge2["q_excess_tox_bh"] = bh_fdr(fam_ge2["p_excess_tox"].to_numpy())
    fam_ge2["is_zero_toxic_family"] = (fam_ge2["k_toxic"] == 0).astype(int)

    n_req_5pct = int(math.ceil(math.log(0.05) / math.log(1.0 - 0.05)))   # = 59
    n_req_10pct = int(math.ceil(math.log(0.05) / math.log(1.0 - 0.10)))  # = 29

    zero_fams = fam_ge2.loc[fam_ge2["k_toxic"] == 0].copy().sort_values("n_assayed", ascending=False)
    expected_zero_under_null = float(np.sum((1.0 - global_tox_rate) ** fam_ge2["n_assayed"].to_numpy(dtype=float)))
    n_singleton_zero = int(((fam_grp["n_assayed"] == 1) & (fam_grp["k_toxic"] == 0)).sum())

    power_audit = {
        "benchmark_assumption": "IID Bernoulli reference calculations (not calibrated safety guarantees under non-random analog sampling)",
        "n_cc80_families_ge2_assayed": int(len(fam_ge2)),
        "total_assayed_peptides_in_ge2_families": int(fam_ge2["n_assayed"].sum()),
        "total_toxic_events_in_ge2_families": int(fam_ge2["k_toxic"].sum()),
        "global_hemolytic_rate_in_ge2_families": round(global_tox_rate, 6),
        "n_zero_toxic_families_ge2": int(len(zero_fams)),
        "median_n_assayed_zero_toxic_families": round(float(zero_fams["n_assayed"].median()), 2) if len(zero_fams) > 0 else 0.0,
        "max_n_assayed_zero_toxic_family": int(zero_fams["n_assayed"].max()) if len(zero_fams) > 0 else 0,
        "median_iid_u95_zero_toxic_families": round(float(zero_fams["iid_clopper_pearson_u95"].median()), 6) if len(zero_fams) > 0 else float("nan"),
        "min_iid_u95_zero_toxic_families": round(float(zero_fams["iid_clopper_pearson_u95"].min()), 6) if len(zero_fams) > 0 else float("nan"),
        "n_required_to_exclude_5pct_at_95pct_iid": n_req_5pct,
        "n_required_to_exclude_10pct_at_95pct_iid": n_req_10pct,
        "n_zero_toxic_meeting_5pct_benchmark_n59": int((zero_fams["n_assayed"] >= n_req_5pct).sum()),
        "n_zero_toxic_meeting_10pct_benchmark_n29": int((zero_fams["n_assayed"] >= n_req_10pct).sum()),
        "expected_zero_toxic_families_under_global_null": round(expected_zero_under_null, 2),
        "n_singleton_zero_toxic_families_u95_95pct": n_singleton_zero,
        "n_families_excess_tox_bh_fdr_lt_005": int((fam_ge2["q_excess_tox_bh"] < 0.05).sum()),
        "eb_prior_summary": {
            "bb_mom_M": eb_fam["bb_mom_M"],
            "bb_mle_M": eb_fam["bb_mle_M"],
            "ln_mle_sigma": eb_fam["ln_mle_sigma"],
            "matched_post_mean_bb_mom": eb_fam["post_mom_mean"],
            "matched_post_mean_bb_mle": eb_fam["post_bb_mle_mean"],
            "matched_post_mean_ln_mle": eb_fam["post_ln_mle_mean"],
        },
    }

    # Export CSVs & JSON
    miss_df.to_csv(RESULTS / "missingness_architecture_dramp5.csv", index=False)
    nat_exp_df.to_csv(RESULTS / "missingness_cross_db_reconciliation.csv", index=False)
    pu_audit_df.to_csv(RESULTS / "missingness_pu_ml_distortion.csv", index=False)
    if pu_oof_export_df is not None:
        pu_oof_export_df.to_csv(RESULTS / "pu_ml_oof_predictions.csv", index=False)
    fam_ge2.sort_values(["k_toxic", "n_assayed"], ascending=[True, False]).to_csv(
        RESULTS / "family_safety_power_eb_surveillance.csv", index=False
    )
    # Remove legacy v1 filename if present so zero stale CSVs remain!
    old_nat = RESULTS / "missingness_cross_db_natural_experiments.csv"
    if old_nat.exists():
        old_nat.unlink()

    summary = {
        "schema_version": "4.0_frozen_folds_hemolytik1046_conflict_sens",
        "elapsed_seconds": round(time.time() - t0, 2),
        "used_frozen_cv_folds": bool(used_frozen_pu_folds),
        "headline_missingness": {
            "all_dramp5_hem_untested_frac": round(float((p_all["hem_tested"] == 0).mean()), 6),
            "all_dramp5_cyt_untested_frac": round(float((p_all["cyt_tested"] == 0).mean()), 6),
            "all_dramp5_neither_tox_tested_frac": round(float(p_all["neither_tox_tested"].mean()), 6),
            "dramp_assayed_baseline_seq_rate": round(ref_tested_rate_seq, 6),
            "dramp_assayed_baseline_seq_ci_low": round(bt_ref_seq["ci_low"], 6),
            "dramp_assayed_baseline_seq_ci_high": round(bt_ref_seq["ci_high"], 6),
            "dramp_assayed_baseline_seq_n": int(len(dramp_tested_seq)),
            "dramp_assayed_baseline_chem_rate": round(ref_tested_rate_chem, 6),
            "dramp_assayed_baseline_chem_ci_low": round(bt_ref_chem["ci_low"], 6),
            "dramp_assayed_baseline_chem_ci_high": round(bt_ref_chem["ci_high"], 6),
            "dramp_assayed_baseline_chem_n": int(len(dramp_tested_chem)),
            "cross_db_tested_agreement_chementity": round(agree_chem, 6) if math.isfinite(agree_chem) else float("nan"),
            "n_both_tested_overlap_chementity": int(len(both_chem)),
            "cross_db_tested_agreement_seqonly": round(agree_seq, 6) if math.isfinite(agree_seq) else float("nan"),
            "n_both_tested_overlap_seqonly": int(len(both_seq)),
            "pu_split_design_note": "Full-corpus 10,145-sequence CC80 GroupKFold loaded from protocol/frozen_cv_folds.parquet (47 biophysical/AA/mod features, no dipeptides) so Naive PU and Assayed-Only share identical fold partitions on all 1,432 assayed sequences; distinct from Track 2A task-specific 1,432-sequence CC80 folds with 87 features including fold-internal top-40 dipeptides.",
        },
        "pu_unlabeled_decomposition": pu_unlabeled_decomp,
        "conflict_8_excluded_sensitivity_histgbm": conflict_8_sensitivity,
        "reconciliation_audits": nat_exp_rows,
        "pu_distortion_histgbm": pu_audit_df.loc[pu_audit_df["model"] == "HistGBM"].to_dict(orient="records"),
        "pu_contrasts_histgbm": pu_contrasts,
        "power_and_eb_audit": power_audit,
    }
    (RESULTS / "analysis4_missingness_power_summary.json").write_bytes(
        (json.dumps(summary, indent=2) + "\n").encode("utf-8")
    )

    print("\n=== DRAMP 5.0 Assay Missingness Architecture (v2) ===")
    print(miss_df.head(8).to_string(index=False))
    print("\n=== Cross-Database Annotation Reconciliation (v2, CC80 Cluster CIs) ===")
    print(nat_exp_df[["reconciliation", "n_audited", "n_positive_events", "raw_positive_rate", "cluster_boot_ci_low", "cluster_boot_ci_high", "cc80_equal_weighted_rate"]].to_string(index=False))
    print("\n=== PU Distortion Contrasts (HistGBM) ===")
    print(json.dumps(pu_contrasts, indent=2))
    print("\n=== IID Power & EB Surveillance (Strict HC50 <= 50 uM) ===")
    print(json.dumps(power_audit, indent=2))
    print(f"\n[06-v2] Analysis 4 complete in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
