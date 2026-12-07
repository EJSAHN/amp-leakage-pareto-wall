"""Step 02d: Freeze Exact Cross-Validation Fold Assignments for Cross-Platform Reproducibility.

Extracts and locks the exact 5-fold CV assignments across all Track 1, Track 2,
and Analysis 4 (full-corpus PU) splits into `protocol/frozen_cv_folds.parquet`
with SHA-256 verification and environment provenance in
`protocol/frozen_cv_folds_manifest.json`.

Strictly separates task-specific Track 2A hemolysis folds (n = 1,429) from
Analysis 4 full-corpus PU folds (n = 10,144) and cross-checks 100.0% fold
identity against archived OOF predictions (`results/ml_oof_audit.csv` and
`results/pu_ml_oof_predictions.csv`) before saving.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import numba
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_bootstrap import bootstrap_runtime

ROOT = bootstrap_runtime()
DATA_CURATED = ROOT / "data_curated"
PROTOCOL = ROOT / "protocol"
RESULTS = ROOT / "results"
SEED = 20261130


def _cons_bin(s: pd.Series) -> float:
    u = s.dropna().unique()
    return float(u[0]) if len(u) == 1 else float("nan")


def _record_split(
    records: list[pd.DataFrame],
    meta: dict[str, Any],
    split_key: str,
    sample_keys: list[str],
    y_arr: np.ndarray,
    group_col: str | None,
    group_vals: np.ndarray | None,
    is_regression: bool,
) -> None:
    if group_col is None or group_vals is None:
        if is_regression:
            folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros((len(sample_keys), 1))))
        else:
            folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros((len(sample_keys), 1)), y_arr))
    else:
        folds = list(GroupKFold(n_splits=5).split(np.zeros((len(sample_keys), 1)), y_arr, groups=group_vals))

    fold_ids = np.full(len(sample_keys), -1, dtype=np.int8)
    for fi, (_, te_idx) in enumerate(folds):
        fold_ids[te_idx] = fi
    assert int((fold_ids < 0).sum()) == 0

    # Verify zero cross-fold group leakage on every grouped split
    if group_col is not None and group_vals is not None:
        seen: dict[Any, int] = {}
        for gv, fid in zip(group_vals.tolist(), fold_ids.tolist()):
            prev = seen.get(gv)
            if prev is None:
                seen[gv] = fid
            else:
                assert prev == fid, f"Group leakage in {split_key}: {gv}"

    records.append(pd.DataFrame({
        "split_key": split_key,
        "sample_key": sample_keys,
        "fold_id": fold_ids,
    }))
    meta[split_key] = {
        "n_rows": int(len(sample_keys)),
        "group_col": group_col or "None_Random",
        "fold_counts": [int((fold_ids == fi).sum()) for fi in range(5)],
        "cross_fold_group_leakage": 0,
    }


def main() -> None:
    feat_df = pd.read_parquet(DATA_CURATED / "unique_peptide_features.parquet")
    cl_df = pd.read_parquet(DATA_CURATED / "peptide_homology_clusters.parquet")
    pep_df = pd.read_parquet(DATA_CURATED / "dramp5_peptides.parquet")
    dramp_assays = pd.read_parquet(DATA_CURATED / "dramp5_target_assays.parquet")
    grampa_df = pd.read_parquet(DATA_CURATED / "grampa_mic_assays.parquet")

    seq_meta = feat_df.merge(cl_df.drop(columns=["seq_len"]), on="sequence", how="inner")

    records: list[pd.DataFrame] = []
    split_meta: dict[str, Any] = {}

    # 1. Track 1A: GRAMPA raw assay rows + deduplicated sequence-species pairs
    g_raw = grampa_df.merge(seq_meta, on="sequence", how="inner")
    _record_split(
        records, split_meta,
        "GRAMPA_MIC_log10uM::00_RawAssayRow_Random5CV",
        [str(i) for i in range(len(g_raw))],
        g_raw["log10_mic_uM"].to_numpy(dtype=float),
        None, None, is_regression=True,
    )

    g_pair = (
        grampa_df.groupby(["sequence", "target_species", "target_group", "target_kingdom"], as_index=False)
        .agg(log10_mic_uM=("log10_mic_uM", "median"))
        .merge(seq_meta, on="sequence", how="inner")
    )
    g_keys = [f"{s}||{t}" for s, t in zip(g_pair["sequence"], g_pair["target_species"])]
    t1_splits = [
        ("0a_Pair_Random5CV", None),
        ("1a_PeptideID_Blocked5CV", "sequence"),
        ("1b_ED1_Blocked5CV", "ed1_cluster"),
        ("1c_CC80_Blocked5CV", "cc80_cluster"),
        ("2a_HC50_Greedy5CV", "hc50_cluster"),
        ("2c_HC40_Greedy5CV", "hc40_cluster"),
    ]
    for rname, gcol in t1_splits:
        _record_split(
            records, split_meta,
            f"GRAMPA_MIC_log10uM::{rname}",
            g_keys,
            g_pair["log10_mic_uM"].to_numpy(dtype=float),
            gcol, g_pair[gcol].to_numpy() if gcol else None, is_regression=True,
        )

    # 2. Track 1B: DRAMP 5.0 strict MIC pairs
    da = dramp_assays.loc[
        (dramp_assays["is_canonical_20aa"] == 1)
        & (dramp_assays["is_mic_metric"] == 1)
        & (dramp_assays["is_exact_uncensored"] == 1)
        & (dramp_assays["target_kingdom"].isin(["Bacteria", "Fungi"]))
    ].copy()
    d_pair = (
        da.groupby(["sequence", "target_species", "target_group", "target_kingdom"], as_index=False)
        .agg(log10_mic_uM=("log10_value_uM", "median"))
        .merge(seq_meta, on="sequence", how="inner")
    )
    d_keys = [f"{s}||{t}" for s, t in zip(d_pair["sequence"], d_pair["target_species"])]
    for rname, gcol in t1_splits:
        _record_split(
            records, split_meta,
            f"DRAMP5_StrictMIC_log10uM::{rname}",
            d_keys,
            d_pair["log10_mic_uM"].to_numpy(dtype=float),
            gcol, d_pair[gcol].to_numpy() if gcol else None, is_regression=True,
        )

    # 3. Track 2 (all 7 binary peptide tasks)
    p_can = pep_df.loc[pep_df["is_canonical_20aa"] == 1].copy()
    u_all_pep = (
        p_can.groupby("sequence", as_index=False)
        .agg(
            flag_antifungal=("flag_antifungal", "max"),
            flag_antibacterial=("flag_antibacterial", "max"),
            hem_binary_hc50_50uM=("hem_binary_hc50_50uM", _cons_bin),
        )
        .merge(seq_meta, on="sequence", how="inner")
    )

    def _g_bin(king: str) -> pd.DataFrame:
        sub = (
            grampa_df.loc[grampa_df["target_kingdom"] == king]
            .groupby("sequence", as_index=False)
            .agg(med_log10=("log10_mic_uM", "median"))
            .merge(seq_meta, on="sequence", how="inner")
        )
        sub["y_assayed16"] = (sub["med_log10"] <= math.log10(16.0)).astype(int)
        return sub

    def _d_bin(king: str) -> pd.DataFrame:
        sa = dramp_assays.loc[
            (dramp_assays["is_canonical_20aa"] == 1)
            & (dramp_assays["target_kingdom"] == king)
            & (dramp_assays["is_mic_metric"] == 1)
            & (dramp_assays["definite_active_16uM"].notna())
        ]
        g = (
            sa.groupby("sequence", as_index=False)
            .agg(y_assayed16=("definite_active_16uM", _cons_bin))
            .dropna(subset=["y_assayed16"])
            .merge(seq_meta, on="sequence", how="inner")
        )
        g["y_assayed16"] = g["y_assayed16"].astype(int)
        return g

    t2_splits = [
        ("0_UniquePep_Random5CV", None),
        ("1a_ED1_Blocked5CV", "ed1_cluster"),
        ("1b_CC80_Blocked5CV", "cc80_cluster"),
        ("2a_HC50_Greedy5CV", "hc50_cluster"),
        ("2c_HC40_Greedy5CV", "hc40_cluster"),
    ]
    t2_cohorts = [
        ("AssayedOnly_Hemolysis_StrictHC50_le50uM", "hem_binary_hc50_50uM", u_all_pep.dropna(subset=["hem_binary_hc50_50uM"]).copy()),
        ("AssayedOnly_Antifungal_MIC16_GRAMPA", "y_assayed16", _g_bin("Fungi")),
        ("AssayedOnly_Antibacterial_MIC16_GRAMPA", "y_assayed16", _g_bin("Bacteria")),
        ("AssayedOnly_Antifungal_StrictMIC16_DRAMP5", "y_assayed16", _d_bin("Fungi")),
        ("AssayedOnly_Antibacterial_StrictMIC16_DRAMP5", "y_assayed16", _d_bin("Bacteria")),
        ("AnnotationTag_Antifungal_DRAMP5", "flag_antifungal", u_all_pep),
        ("AnnotationTag_Antibacterial_DRAMP5", "flag_antibacterial", u_all_pep),
    ]
    for task_label, ycol, df_t2 in t2_cohorts:
        y_vec = df_t2[ycol].to_numpy(dtype=np.int64)
        s_keys = df_t2["sequence"].tolist()
        for rname, gcol in t2_splits:
            _record_split(
                records, split_meta,
                f"{task_label}::{rname}",
                s_keys, y_vec,
                gcol, df_t2[gcol].to_numpy() if gcol else None, is_regression=False,
            )

    # 4. Analysis 4 Full-Corpus PU split (10,144 DRAMP sequences, strictly distinct from Track 2A)
    u_pu = (
        p_can.groupby("sequence", as_index=False)
        .agg(hem_binary_hc50_50uM=("hem_binary_hc50_50uM", _cons_bin))
        .merge(seq_meta, on="sequence", how="inner")
    )
    u_pu["y_pu_naive"] = (u_pu["hem_binary_hc50_50uM"] == 1.0).astype(int)
    _record_split(
        records, split_meta,
        "Analysis4_PU_FullCorpus::FullCorpus_CC80_Blocked5CV",
        u_pu["sequence"].tolist(),
        u_pu["y_pu_naive"].to_numpy(dtype=np.int64),
        "cc80_cluster", u_pu["cc80_cluster"].to_numpy(), is_regression=False,
    )

    frozen_df = pd.concat(records, ignore_index=True)

    skip_oof_chk = "--regenerate" in sys.argv

    # Cross-check 100.0% identity against archived OOF predictions BEFORE saving
    pu_oof_path = RESULTS / "pu_ml_oof_predictions.csv"
    if pu_oof_path.exists() and not skip_oof_chk:
        pu_oof = pd.read_csv(pu_oof_path)
        sub_pu = frozen_df.loc[frozen_df["split_key"] == "Analysis4_PU_FullCorpus::FullCorpus_CC80_Blocked5CV"]
        m_pu = pu_oof.merge(sub_pu, left_on="sequence", right_on="sample_key", how="inner")
        assert len(m_pu) == len(pu_oof), "PU OOF sequence mismatch"
        assert int((m_pu["fold_corpus_cc80"] != m_pu["fold_id"]).sum()) == 0, "PU fold mismatch"
        print(f"[02d] Cross-checked PU OOF: {len(m_pu):,}/{len(pu_oof):,} exact fold matches (0 mismatches).")

    ml_oof_path = RESULTS / "ml_oof_audit.csv"
    if ml_oof_path.exists() and not skip_oof_chk:
        ml_oof = pd.read_csv(ml_oof_path, low_memory=False)
        cv_oof = ml_oof.loc[ml_oof["fold"] >= 0].copy()
        total_chk = 0
        for (task, reg), grp in cv_oof.groupby(["task", "regime"]):
            sk = f"{task}::{reg}"
            sub_f = frozen_df.loc[frozen_df["split_key"] == sk]
            assert len(sub_f) > 0, f"Missing frozen split for {sk}"
            if grp["target_species"].notna().any() and (grp["target_species"].astype(str).str.len() > 0).any():
                grp = grp.assign(sample_key=grp["sequence"].astype(str) + "||" + grp["target_species"].astype(str))
            else:
                grp = grp.assign(sample_key=grp["sequence"].astype(str))
            mg = grp.merge(sub_f, on="sample_key", how="inner")
            assert len(mg) == len(grp), f"Row mismatch on {sk}: {len(mg)} vs {len(grp)}"
            n_diff = int((mg["fold"] != mg["fold_id"]).sum())
            assert n_diff == 0, f"Fold mismatch on {sk}: {n_diff} diffs"
            total_chk += len(mg)
        print(f"[02d] Cross-checked ML OOF across all exported CV regimes: {total_chk:,}/{len(cv_oof):,} exact fold matches (0 mismatches).")

    manifest_path = PROTOCOL / "frozen_cv_folds_manifest.json"
    rev_history: list[dict[str, Any]] = []
    if manifest_path.exists():
        try:
            prev_m = json.loads(manifest_path.read_text(encoding="utf-8"))
            rev_history = list(prev_m.get("revision_history", []))
            prev_sha = prev_m.get("frozen_cv_folds_parquet_sha256", "")
            if prev_sha and not any(h.get("frozen_cv_folds_parquet_sha256") == prev_sha for h in rev_history):
                rev_history.append({
                    "frozen_cv_folds_parquet_sha256": prev_sha,
                    "total_fold_rows": prev_m.get("total_fold_rows"),
                    "n_splits_total": prev_m.get("n_splits_total"),
                    "note": "Archived prior frozen fold lock prior to curation/primary-source ledger regeneration.",
                })
        except Exception:
            rev_history = []

    out_pq = PROTOCOL / "frozen_cv_folds.parquet"
    frozen_df.to_parquet(out_pq, index=False, compression="zstd")
    pq_sha = hashlib.sha256(out_pq.read_bytes()).hexdigest()

    proto_lf_sha = hashlib.sha256(
        (PROTOCOL / "preanalysis_protocol.json").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    amendment_lf_sha = hashlib.sha256(
        (PROTOCOL / "protocol_amendment.json").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    corr_p = PROTOCOL / "primary_source_corrections.json"
    corr_lf_sha = hashlib.sha256(corr_p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if corr_p.exists() else ""

    manifest = {
        "schema_version": "1.1_portable_frozen_cv_folds_with_history",
        "seed": SEED,
        "n_splits_total": int(len(split_meta)),
        "total_fold_rows": int(len(frozen_df)),
        "frozen_cv_folds_parquet_sha256": pq_sha,
        "preanalysis_protocol_sha256_lf": proto_lf_sha,
        "protocol_amendment_sha256_lf": amendment_lf_sha,
        "primary_source_corrections_sha256_lf": corr_lf_sha,
        "revision_history": rev_history,
        "generation_environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "statsmodels": statsmodels.__version__,
            "numba": numba.__version__,
        },
        "splits": split_meta,
    }
    manifest_path.write_bytes(
        (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    )
    print(
        f"[02d] Saved {out_pq.name} ({out_pq.stat().st_size/1e6:.2f} MB, {len(split_meta)} splits, "
        f"{len(frozen_df):,} rows, SHA-256={pq_sha[:16]}...)"
    )


if __name__ == "__main__":
    main()
