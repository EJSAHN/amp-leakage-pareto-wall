"""Step 03 (Analysis 1): Homology-leakage benchmarks and fixed-cohort ablation.

Evaluates HistGBM, random forest, and L2 linear models across GRAMPA and
DRAMP 5.0 quantitative MIC regression (Track 1), fixed-test-cohort
homolog-removal ablation (n = 28,038 fixed test pairs), experimentally assayed
binary hemolysis, antibacterial, and antifungal tasks (Track 2A/2B), secondary
activity-tag benchmarks (Track 2C), CC80-blocked LOSO and cross-kingdom
transfer, and retrospective assay-dated <=2018 -> 2019-2026 splits.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_bootstrap import bootstrap_runtime
from amp_stats_lib import (
    brier_score,
    cluster_bootstrap_auroc_ci,
    cluster_bootstrap_regression_ci,
    expected_calibration_error,
    load_frozen_cv_folds,
)

ROOT = bootstrap_runtime()
DATA_CURATED = ROOT / "data_curated"
PROTOCOL = ROOT / "protocol"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 20261130
TEMPORAL_CUTOFF = 2018


class ExactEdgeGraph:
    def __init__(self, n_seqs: int, npz_path: Path) -> None:
        npz = np.load(npz_path)
        assert "symmetric_nw" in npz, "Expected symmetric_nw exact_nw40_ed3_edges.npz"
        u, v, d, ident = npz["u"], npz["v"], npz["d"], npz["ident"]
        u_sub, v_sub = npz["u_sub"], npz["v_sub"]

        self.adj_nw: list[list[tuple[int, float]]] = [[] for _ in range(n_seqs)]
        self.adj_ed3: list[list[int]] = [[] for _ in range(n_seqs)]
        for a, b, dv, iv in zip(u.tolist(), v.tolist(), d.tolist(), ident.tolist()):
            if iv >= 0.40:
                self.adj_nw[a].append((b, float(iv)))
                self.adj_nw[b].append((a, float(iv)))
            if dv <= 3:
                self.adj_ed3[a].append(b)
                self.adj_ed3[b].append(a)
        for a, b in zip(u_sub.tolist(), v_sub.tolist()):
            self.adj_ed3[a].append(b)
            self.adj_ed3[b].append(a)

    def test_train_leakage_stats(
        self,
        test_seq_idxs: np.ndarray,
        train_seq_set: set[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        m = len(test_seq_idxs)
        max_id = np.zeros(m, dtype=np.float32)
        has_ed3 = np.zeros(m, dtype=np.uint8)
        for pos, si in enumerate(test_seq_idxs.tolist()):
            if si in train_seq_set:
                max_id[pos] = 1.0
                has_ed3[pos] = 1
                continue
            best = 0.0
            for nb, iv in self.adj_nw[si]:
                if nb in train_seq_set and iv > best:
                    best = iv
            max_id[pos] = best
            for nb in self.adj_ed3[si]:
                if nb in train_seq_set:
                    has_ed3[pos] = 1
                    break
        return max_id, has_ed3

    def neighbors_ge_thresh_or_ed3(self, seq_idxs: set[int], min_id: float = 0.50) -> set[int]:
        blocked = set(seq_idxs)
        for si in seq_idxs:
            for nb, iv in self.adj_nw[si]:
                if iv >= min_id:
                    blocked.add(nb)
            for nb in self.adj_ed3[si]:
                blocked.add(nb)
        return blocked


def build_dipeptide_matrix(
    train_seqs: list[str],
    test_seqs: list[str],
    top_k: int = 40,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    counts: Counter[str] = Counter()
    for s in train_seqs:
        for i in range(len(s) - 1):
            counts[s[i : i + 2]] += 1
    top_di = [d for d, _ in counts.most_common(top_k)]
    di_idx = {d: j for j, d in enumerate(top_di)}

    def _enc(seq_list: list[str]) -> np.ndarray:
        mat = np.zeros((len(seq_list), len(top_di)), dtype=np.float32)
        for r_i, s in enumerate(seq_list):
            denom = max(1, len(s) - 1)
            for p in range(len(s) - 1):
                j = di_idx.get(s[p : p + 2])
                if j is not None:
                    mat[r_i, j] += 1.0
            mat[r_i] /= denom
        return mat

    return _enc(train_seqs), _enc(test_seqs), top_di


def make_classifiers(seed: int = SEED) -> dict[str, Any]:
    return {
        "HistGBM": HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=150, min_samples_leaf=20,
            l2_regularization=2.0, random_state=seed,
        ),
        "RandomForest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=120, max_depth=12, min_samples_leaf=6,
                class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
            )),
        ]),
        "L2_Logistic": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, max_iter=500, class_weight="balanced", random_state=seed)),
        ]),
    }


def make_regressors(seed: int = SEED) -> dict[str, Any]:
    return {
        "HistGBM": HistGradientBoostingRegressor(
            max_depth=4, learning_rate=0.05, max_iter=160, min_samples_leaf=20,
            l2_regularization=2.0, random_state=seed,
        ),
        "RandomForest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("reg", RandomForestRegressor(
                n_estimators=100, max_depth=10, min_samples_leaf=8,
                random_state=seed, n_jobs=-1,
            )),
        ]),
        "L2_Ridge": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=10.0, random_state=seed)),
        ]),
    }


def _reg_calibration(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """OLS calibration intercept and slope of y_true on y_pred."""
    vp = float(np.var(y_pred))
    if vp < 1e-12 or len(y_true) < 5:
        return (float("nan"), float("nan"))
    slope = float(np.cov(y_pred, y_true, ddof=0)[0, 1] / vp)
    intercept = float(np.mean(y_true) - slope * np.mean(y_pred))
    return (round(intercept, 4), round(slope, 4))


def eval_clf_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    clusters: np.ndarray,
    ci_unit: str,
    seq_lens: np.ndarray | None = None,
) -> dict[str, Any]:
    auc, lo, hi = cluster_bootstrap_auroc_ci(y_true, y_prob, clusters, n_boot=1000, seed=SEED)
    auprc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) >= 2 else float("nan")
    bs = brier_score(y_true, y_prob)
    ece = expected_calibration_error(y_true, y_prob, n_bins=10)
    return {
        "n_test": int(len(y_true)),
        "n_pos": int(np.sum(y_true)),
        "prevalence": round(float(np.mean(y_true)), 6) if len(y_true) > 0 else float("nan"),
        "median_seq_len": round(float(np.median(seq_lens)), 1) if seq_lens is not None and len(seq_lens) > 0 else float("nan"),
        "auroc": round(auc, 6) if math.isfinite(auc) else float("nan"),
        "auroc_ci_low": round(lo, 6) if math.isfinite(lo) else float("nan"),
        "auroc_ci_high": round(hi, 6) if math.isfinite(hi) else float("nan"),
        "auprc": round(auprc, 6) if math.isfinite(auprc) else float("nan"),
        "brier": round(bs, 6),
        "ece": round(ece, 6),
        "ci_cluster_unit": ci_unit,
        "n_ci_clusters": int(pd.Series(clusters).nunique()),
    }


def run_cv_benchmark(
    df: pd.DataFrame,
    base_cols: list[str],
    y_col: str,
    task_name: str,
    track_name: str,
    is_regression: bool,
    split_specs: list[tuple[str, str | None, str]],
    graph: ExactEdgeGraph,
    models_to_run: list[str],
    extra_iso_thresholds: dict[str, list[tuple[str, float, bool]]] | None = None,
    bin_thresh_col: str | None = None,
    export_oof_regimes: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame]:
    results: list[dict[str, Any]] = []
    leak_rows: list[dict[str, Any]] = []
    oof_exports: list[pd.DataFrame] = []

    X_base = df[base_cols].to_numpy(dtype=np.float32)
    y_all = df[y_col].to_numpy(dtype=float if is_regression else np.int64)
    y_bin = df[bin_thresh_col].to_numpy(dtype=np.int64) if bin_thresh_col else None
    seqs_all = df["sequence"].tolist()
    seq_idxs = df["seq_idx"].to_numpy(dtype=np.int32)
    seq_lens = df["seq_len"].to_numpy(dtype=float)

    for regime_name, grp_col, ci_col in split_specs:
        if regime_name == "00_RawAssayRow_Random5CV":
            s_keys = [str(i) for i in range(len(df))]
        elif "target_species" in df.columns:
            s_keys = [f"{s}||{t}" for s, t in zip(df["sequence"], df["target_species"])]
        else:
            s_keys = df["sequence"].tolist()

        def _make_fb(gc: str | None = grp_col) -> list[tuple[np.ndarray, np.ndarray]]:
            if gc is None:
                if is_regression:
                    return list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X_base))
                return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_base, y_all))
            return list(GroupKFold(n_splits=5).split(X_base, y_all, groups=df[gc].to_numpy()))

        folds, _ = load_frozen_cv_folds(
            PROTOCOL,
            f"{task_name}::{regime_name}",
            s_keys,
            df[grp_col].to_numpy() if grp_col is not None else None,
            _make_fb,
        )

        oof_max_id = np.zeros(len(df), dtype=np.float32)
        oof_has_ed3 = np.zeros(len(df), dtype=np.uint8)
        fold_id_arr = np.full(len(df), -1, dtype=np.int8)

        for fi, (tr_idx, te_idx) in enumerate(folds):
            fold_id_arr[te_idx] = fi
            tr_set = set(seq_idxs[tr_idx].tolist())
            mid, hed = graph.test_train_leakage_stats(seq_idxs[te_idx], tr_set)
            oof_max_id[te_idx] = mid
            oof_has_ed3[te_idx] = hed

        if grp_col == "sequence":
            assert int(np.sum(oof_max_id >= 0.9999)) == 0, "Peptide-ID split violated!"
        if grp_col == "cc80_cluster":
            assert int(np.sum(oof_max_id >= 0.80)) == 0, "CC80 transitive split violated!"

        leak_rows.append({
            "track": track_name,
            "task": task_name,
            "regime": regime_name,
            "group_col": grp_col or "None_Random",
            "n_rows": int(len(df)),
            "frac_exact_seq_in_train": round(float(np.mean(oof_max_id >= 0.9999)), 6),
            "frac_ge80_in_train": round(float(np.mean(oof_max_id >= 0.80)), 6),
            "frac_ge50_in_train": round(float(np.mean(oof_max_id >= 0.50)), 6),
            "frac_ge40_in_train": round(float(np.mean(oof_max_id >= 0.40)), 6),
            "frac_ed3_or_sub_in_train": round(float(np.mean(oof_has_ed3 == 1)), 6),
        })

        for mname in models_to_run:
            oof_pred = np.full(len(df), np.nan, dtype=float)
            oof_prob_bin = np.full(len(df), np.nan, dtype=float) if y_bin is not None else None

            for fi, (tr_idx, te_idx) in enumerate(folds):
                di_tr, di_te, _ = build_dipeptide_matrix(
                    [seqs_all[i] for i in tr_idx],
                    [seqs_all[i] for i in te_idx],
                    top_k=40,
                )
                Xtr = np.hstack([X_base[tr_idx], di_tr])
                Xte = np.hstack([X_base[te_idx], di_te])

                if is_regression:
                    reg = make_regressors(SEED + fi)[mname]
                    reg.fit(Xtr, y_all[tr_idx])
                    oof_pred[te_idx] = reg.predict(Xte)
                    if y_bin is not None and oof_prob_bin is not None and mname == "HistGBM":
                        clf_b = make_classifiers(SEED + fi)["HistGBM"]
                        clf_b.fit(Xtr, y_bin[tr_idx])
                        oof_prob_bin[te_idx] = clf_b.predict_proba(Xte)[:, 1]
                else:
                    clf = make_classifiers(SEED + fi)[mname]
                    clf.fit(Xtr, y_all[tr_idx])
                    oof_pred[te_idx] = clf.predict_proba(Xte)[:, 1]

            ci_clusters = df[ci_col].to_numpy()
            if is_regression:
                rm = cluster_bootstrap_regression_ci(y_all, oof_pred, ci_clusters, n_boot=1000, seed=SEED)
                c_int, c_slp = _reg_calibration(y_all, oof_pred)
                row_rec = {
                    "track": track_name,
                    "task": task_name,
                    "regime": regime_name,
                    "model": mname,
                    "n_test": int(len(df)),
                    "median_seq_len": round(float(np.median(seq_lens)), 1),
                    "target_var_y": round(float(np.var(y_all)), 5),
                    "r2": round(rm["r2"], 6),
                    "r2_ci_low": round(rm["r2_ci_low"], 6),
                    "r2_ci_high": round(rm["r2_ci_high"], 6),
                    "rmse": round(rm["rmse"], 6),
                    "calib_intercept": c_int,
                    "calib_slope": c_slp,
                    "spearman": round(rm["spearman"], 6),
                    "spearman_ci_low": round(rm["spearman_ci_low"], 6),
                    "spearman_ci_high": round(rm["spearman_ci_high"], 6),
                    "ci_cluster_unit": ci_col,
                    "n_ci_clusters": int(df[ci_col].nunique()),
                    "frac_test_ge50_in_train": round(float(np.mean(oof_max_id >= 0.50)), 6),
                    "frac_test_ed3_in_train": round(float(np.mean(oof_has_ed3 == 1)), 6),
                }
                if y_bin is not None and oof_prob_bin is not None and mname == "HistGBM":
                    bm = eval_clf_metrics(y_bin, oof_prob_bin, ci_clusters, ci_col, seq_lens)
                    row_rec["bin16_auroc"] = bm["auroc"]
                    row_rec["bin16_auroc_ci_low"] = bm["auroc_ci_low"]
                    row_rec["bin16_auroc_ci_high"] = bm["auroc_ci_high"]
                results.append(row_rec)
            else:
                cm = eval_clf_metrics(y_all, oof_pred, ci_clusters, ci_col, seq_lens)
                results.append({
                    "track": track_name,
                    "task": task_name,
                    "regime": regime_name,
                    "model": mname,
                    **cm,
                    "frac_test_ge50_in_train": round(float(np.mean(oof_max_id >= 0.50)), 6),
                    "frac_test_ed3_in_train": round(float(np.mean(oof_has_ed3 == 1)), 6),
                })

            if extra_iso_thresholds and regime_name in extra_iso_thresholds:
                for iso_label, max_id_cut, req_no_ed3 in extra_iso_thresholds[regime_name]:
                    mask_iso = oof_max_id < max_id_cut
                    if req_no_ed3:
                        mask_iso = mask_iso & (oof_has_ed3 == 0)
                    assert int(np.sum(oof_max_id[mask_iso] >= max_id_cut)) == 0
                    if req_no_ed3:
                        assert int(np.sum(oof_has_ed3[mask_iso] == 1)) == 0
                    if int(mask_iso.sum()) < 35:
                        continue
                    ci_sub = ci_clusters[mask_iso]
                    if is_regression:
                        rm_s = cluster_bootstrap_regression_ci(y_all[mask_iso], oof_pred[mask_iso], ci_sub, n_boot=1000, seed=SEED)
                        ci_i, ci_s = _reg_calibration(y_all[mask_iso], oof_pred[mask_iso])
                        rec_s = {
                            "track": track_name,
                            "task": task_name,
                            "regime": iso_label,
                            "model": mname,
                            "n_test": int(mask_iso.sum()),
                            "median_seq_len": round(float(np.median(seq_lens[mask_iso])), 1),
                            "target_var_y": round(float(np.var(y_all[mask_iso])), 5),
                            "r2": round(rm_s["r2"], 6),
                            "r2_ci_low": round(rm_s["r2_ci_low"], 6),
                            "r2_ci_high": round(rm_s["r2_ci_high"], 6),
                            "rmse": round(rm_s["rmse"], 6),
                            "calib_intercept": ci_i,
                            "calib_slope": ci_s,
                            "spearman": round(rm_s["spearman"], 6),
                            "spearman_ci_low": round(rm_s["spearman_ci_low"], 6),
                            "spearman_ci_high": round(rm_s["spearman_ci_high"], 6),
                            "ci_cluster_unit": ci_col,
                            "n_ci_clusters": int(pd.Series(ci_sub).nunique()),
                            "frac_test_ge50_in_train": 0.0 if max_id_cut <= 0.50 else round(float(np.mean(oof_max_id[mask_iso] >= 0.50)), 6),
                            "frac_test_ed3_in_train": 0.0 if req_no_ed3 else round(float(np.mean(oof_has_ed3[mask_iso] == 1)), 6),
                        }
                        if y_bin is not None and oof_prob_bin is not None and mname == "HistGBM":
                            bm_s = eval_clf_metrics(y_bin[mask_iso], oof_prob_bin[mask_iso], ci_sub, ci_col, seq_lens[mask_iso])
                            rec_s["bin16_auroc"] = bm_s["auroc"]
                            rec_s["bin16_auroc_ci_low"] = bm_s["auroc_ci_low"]
                            rec_s["bin16_auroc_ci_high"] = bm_s["auroc_ci_high"]
                        results.append(rec_s)
                    else:
                        y_sub = y_all[mask_iso]
                        if int(np.sum(y_sub)) < 5 or int(np.sum(1 - y_sub)) < 5:
                            continue
                        cm_s = eval_clf_metrics(y_sub, oof_pred[mask_iso], ci_sub, ci_col, seq_lens[mask_iso])
                        results.append({
                            "track": track_name,
                            "task": task_name,
                            "regime": iso_label,
                            "model": mname,
                            **cm_s,
                            "frac_test_ge50_in_train": 0.0 if max_id_cut <= 0.50 else round(float(np.mean(oof_max_id[mask_iso] >= 0.50)), 6),
                            "frac_test_ed3_in_train": 0.0 if req_no_ed3 else round(float(np.mean(oof_has_ed3[mask_iso] == 1)), 6),
                        })

            if mname == "HistGBM" and export_oof_regimes and regime_name in export_oof_regimes:
                oof_d = {
                    "track": track_name,
                    "task": task_name,
                    "regime": regime_name,
                    "sequence": seqs_all,
                    "target_species": df["target_species"].values if "target_species" in df.columns else "",
                    "fold": fold_id_arr,
                    "cc80_cluster": df["cc80_cluster"].values,
                    "hc50_cluster": df["hc50_cluster"].values,
                    "y_true": np.round(y_all, 5) if is_regression else y_all,
                    "y_pred": np.round(oof_pred, 5),
                    "max_nw_to_train_ge40": np.round(oof_max_id, 4),
                    "has_ed3_in_train": oof_has_ed3,
                }
                oof_exports.append(pd.DataFrame(oof_d))

    oof_df = pd.concat(oof_exports, ignore_index=True) if oof_exports else pd.DataFrame()
    return results, leak_rows, oof_df


def summarize_multiseed_r2_vs_ensemble(
    y_t: np.ndarray,
    pred_list: list[np.ndarray],
    baseline_p: np.ndarray,
    cl: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Separately score each single-model seed, their metric average, and the prediction-averaged ensemble.

    Explicitly separates mean(R^2_s) across single-model runs from R^2(mean(pred_s))
    of the variance-reduced ensemble, with paired CC80 test-cluster bootstrap 95% CIs
    conditional on the fitted models.
    """
    y_arr = np.asarray(y_t, dtype=float)
    b_arr = np.asarray(baseline_p, dtype=float)
    p_mat = np.vstack([np.asarray(p, dtype=float) for p in pred_list])
    n_seeds = p_mat.shape[0]
    sst0 = float(np.sum((y_arr - np.mean(y_arr)) ** 2))

    per_seed_r2: list[float] = []
    per_seed_rmse: list[float] = []
    per_seed_rho: list[float] = []
    per_seed_ci: list[float] = []
    per_seed_cs: list[float] = []
    for s in range(n_seeds):
        ps = p_mat[s]
        sse_s = float(np.sum((y_arr - ps) ** 2))
        per_seed_r2.append(1.0 - sse_s / sst0)
        per_seed_rmse.append(float(np.sqrt(np.mean((y_arr - ps) ** 2))))
        per_seed_rho.append(float(spearmanr(y_arr, ps).statistic))
        ci_i, ci_s = _reg_calibration(y_arr, ps)
        per_seed_ci.append(ci_i)
        per_seed_cs.append(ci_s)

    r2_base = 1.0 - float(np.sum((y_arr - b_arr) ** 2)) / sst0
    mean_single_r2 = float(np.mean(per_seed_r2))
    mean_diff_vs_base = mean_single_r2 - r2_base

    p_ens = np.mean(p_mat, axis=0)
    r2_ens = 1.0 - float(np.sum((y_arr - p_ens) ** 2)) / sst0
    ens_diff_vs_base = r2_ens - r2_base

    # Paired CC80 test-cluster bootstrap conditional on the fitted models
    cl_codes, _ = pd.factorize(cl, sort=True)
    n_cl = int(cl_codes.max()) + 1
    cl_n = np.bincount(cl_codes, minlength=n_cl).astype(float)
    cl_y = np.bincount(cl_codes, weights=y_arr, minlength=n_cl)
    cl_y2 = np.bincount(cl_codes, weights=y_arr * y_arr, minlength=n_cl)
    cl_sb = np.bincount(cl_codes, weights=(y_arr - b_arr) ** 2, minlength=n_cl)
    cl_se = np.bincount(cl_codes, weights=(y_arr - p_ens) ** 2, minlength=n_cl)
    cl_ss = np.vstack([
        np.bincount(cl_codes, weights=(y_arr - p_mat[s]) ** 2, minlength=n_cl)
        for s in range(n_seeds)
    ])

    rng_b = np.random.default_rng(seed)
    boot_mean_r2 = np.empty(n_boot, dtype=float)
    boot_mean_diff = np.empty(n_boot, dtype=float)
    boot_ens_diff = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        m = np.bincount(rng_b.integers(0, n_cl, size=n_cl), minlength=n_cl).astype(float)
        nt = float(np.dot(m, cl_n))
        sy = float(np.dot(m, cl_y))
        sst = float(np.dot(m, cl_y2)) - sy * sy / nt
        r2_b = 1.0 - float(np.dot(m, cl_sb)) / sst
        r2_e = 1.0 - float(np.dot(m, cl_se)) / sst
        r2_s_mean = float(np.mean(1.0 - (cl_ss @ m) / sst))
        boot_mean_r2[b] = r2_s_mean
        boot_mean_diff[b] = r2_s_mean - r2_b
        boot_ens_diff[b] = r2_e - r2_b

    return {
        "n_seeds": n_seeds,
        "per_seed_r2": [round(v, 6) for v in per_seed_r2],
        "mean_single_model_r2": round(mean_single_r2, 6),
        "min_single_model_r2": round(float(np.min(per_seed_r2)), 6),
        "max_single_model_r2": round(float(np.max(per_seed_r2)), 6),
        "mean_single_model_r2_ci_low": round(float(np.percentile(boot_mean_r2, 2.5)), 6),
        "mean_single_model_r2_ci_high": round(float(np.percentile(boot_mean_r2, 97.5)), 6),
        "mean_single_model_rmse": round(float(np.mean(per_seed_rmse)), 6),
        "mean_single_model_spearman": round(float(np.mean(per_seed_rho)), 6),
        "mean_single_model_calib_intercept": round(float(np.mean(per_seed_ci)), 4),
        "mean_single_model_calib_slope": round(float(np.mean(per_seed_cs)), 4),
        "delta_mean_single_minus_baseline": round(mean_diff_vs_base, 6),
        "delta_mean_single_ci_low": round(float(np.percentile(boot_mean_diff, 2.5)), 6),
        "delta_mean_single_ci_high": round(float(np.percentile(boot_mean_diff, 97.5)), 6),
        "pred_ensemble": p_ens,
        "ensemble_r2": round(r2_ens, 6),
        "ensemble_gain_over_single_mean": round(r2_ens - mean_single_r2, 6),
        "delta_ensemble_minus_baseline": round(ens_diff_vs_base, 6),
        "delta_ensemble_ci_low": round(float(np.percentile(boot_ens_diff, 2.5)), 6),
        "delta_ensemble_ci_high": round(float(np.percentile(boot_ens_diff, 97.5)), 6),
    }


def run_matched_cohort_intervention(
    df: pd.DataFrame,
    base_cols: list[str],
    y_col: str,
    graph: ExactEdgeGraph,
    task_label: str = "GRAMPA_MIC_log10uM",
) -> list[dict[str, Any]]:
    """Controlled Attribution: hold the EXACT SAME test cohort fixed across
    three training regimes:
      (1) Full CC80-blocked training set (contains >=50% cross-CC80 homologs)
      (2) Homolog-pruned training set (removes ALL training seqs with >=50% symmetric NW
          identity, edit distance <=3, or length->=8 exact substring containment to test fold)
      (3) Training-size-matched random-pruned control (removes same count of random training seqs)
    Quantifies dependence on nearby training homologs at fixed test cohort and matched training size.
    """
    X_base = df[base_cols].to_numpy(dtype=np.float32)
    y_all = df[y_col].to_numpy(dtype=float)
    seqs_all = df["sequence"].tolist()
    seq_idxs = df["seq_idx"].to_numpy(dtype=np.int32)
    cc80_arr = df["cc80_cluster"].to_numpy()

    s_keys_mc = [f"{s}||{t}" for s, t in zip(df["sequence"], df["target_species"])]
    folds, _ = load_frozen_cv_folds(
        PROTOCOL,
        f"{task_label}::1c_CC80_Blocked5CV",
        s_keys_mc,
        cc80_arr,
        lambda: list(GroupKFold(n_splits=5).split(X_base, y_all, groups=cc80_arr)),
    )
    pred_full = np.full(len(df), np.nan)
    pred_hom_pruned = np.full(len(df), np.nan)
    pred_rand_matched = np.full(len(df), np.nan)
    pred_seq_matched_seeds = [np.full(len(df), np.nan) for _ in range(5)]
    tr_sizes_full, tr_sizes_pruned, tr_sizes_seq_ctrl = [], [], []

    rng = np.random.default_rng(SEED + 99)
    for fi, (tr_idx, te_idx) in enumerate(folds):
        te_seq_set = set(seq_idxs[te_idx].tolist())
        blocked_seqs = graph.neighbors_ge_thresh_or_ed3(te_seq_set, min_id=0.50)

        # Keep ONLY training rows whose sequence is NOT >=50% or ED<=3 to ANY test sequence in this fold
        tr_seq_idxs = seq_idxs[tr_idx]
        keep_mask = np.array([si not in blocked_seqs for si in tr_seq_idxs.tolist()], dtype=bool)
        tr_pruned = tr_idx[keep_mask]
        n_keep = int(len(tr_pruned))
        tr_sizes_full.append(int(len(tr_idx)))
        tr_sizes_pruned.append(n_keep)

        # Verify ZERO >=50% or ED<=3 training neighbors remain in tr_pruned
        mid_chk, hed_chk = graph.test_train_leakage_stats(seq_idxs[te_idx], set(seq_idxs[tr_pruned].tolist()))
        assert int(np.sum(mid_chk >= 0.50)) == 0 and int(np.sum(hed_chk == 1)) == 0

        # Row-level random size-matched control retaining homologs
        tr_rand = rng.choice(tr_idx, size=n_keep, replace=False)

        for tr_sub, out_arr in [
            (tr_idx, pred_full),
            (tr_pruned, pred_hom_pruned),
            (tr_rand, pred_rand_matched),
        ]:
            di_tr, di_te, _ = build_dipeptide_matrix(
                [seqs_all[i] for i in tr_sub], [seqs_all[i] for i in te_idx], top_k=40
            )
            Xtr = np.hstack([X_base[tr_sub], di_tr])
            Xte = np.hstack([X_base[te_idx], di_te])
            reg = make_regressors(SEED + fi)["HistGBM"]
            reg.fit(Xtr, y_all[tr_sub])
            out_arr[te_idx] = reg.predict(Xte)

        # Sequence-level random size-matched control (5 seeds): sample whole unique training sequences until ~n_keep rows
        uniq_tr_seqs = np.unique(tr_seq_idxs)
        seq_to_pos: dict[int, list[int]] = {}
        for idx_i, si_i in zip(tr_idx.tolist(), tr_seq_idxs.tolist()):
            seq_to_pos.setdefault(si_i, []).append(idx_i)
        fold_seq_sizes = []
        for s_rep in range(5):
            rng_s = np.random.default_rng(SEED + 300 + s_rep * 17 + fi)
            perm_seqs = rng_s.permutation(uniq_tr_seqs)
            chosen_rows: list[int] = []
            for si_p in perm_seqs.tolist():
                chosen_rows.extend(seq_to_pos[si_p])
                if len(chosen_rows) >= n_keep:
                    break
            tr_seq_sub = np.array(chosen_rows, dtype=int)
            fold_seq_sizes.append(len(tr_seq_sub))
            di_tr, di_te, _ = build_dipeptide_matrix(
                [seqs_all[i] for i in tr_seq_sub], [seqs_all[i] for i in te_idx], top_k=40
            )
            Xtr = np.hstack([X_base[tr_seq_sub], di_tr])
            Xte = np.hstack([X_base[te_idx], di_te])
            reg_s = make_regressors(SEED + fi)["HistGBM"]
            reg_s.fit(Xtr, y_all[tr_seq_sub])
            pred_seq_matched_seeds[s_rep][te_idx] = reg_s.predict(Xte)
        tr_sizes_seq_ctrl.append(float(np.mean(fold_seq_sizes)))

    ms_seq = summarize_multiseed_r2_vs_ensemble(
        y_all, pred_seq_matched_seeds, pred_hom_pruned, cc80_arr, n_boot=1000, seed=SEED
    )
    pred_seq_matched_ens = ms_seq["pred_ensemble"]

    # Also compute paired CC80-cluster bootstrap CI for single-model differences on the EXACT same test set
    def _pair_diff_r2_ci(y_t: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, cl: np.ndarray) -> tuple[float, float, float]:
        cl_codes, _ = pd.factorize(cl, sort=True)
        n_cl = int(cl_codes.max()) + 1
        cl_n = np.bincount(cl_codes, minlength=n_cl).astype(float)
        cl_y = np.bincount(cl_codes, weights=y_t, minlength=n_cl)
        cl_y2 = np.bincount(cl_codes, weights=y_t * y_t, minlength=n_cl)
        cl_sa = np.bincount(cl_codes, weights=(y_t - p_a) ** 2, minlength=n_cl)
        cl_sb = np.bincount(cl_codes, weights=(y_t - p_b) ** 2, minlength=n_cl)
        sst0 = float(np.sum((y_t - np.mean(y_t)) ** 2))
        pt = (1.0 - float(np.sum((y_t - p_a) ** 2)) / sst0) - (1.0 - float(np.sum((y_t - p_b) ** 2)) / sst0)
        rng_b = np.random.default_rng(SEED)
        diffs = np.empty(1000, dtype=float)
        for b in range(1000):
            m = np.bincount(rng_b.integers(0, n_cl, size=n_cl), minlength=n_cl).astype(float)
            nt = float(np.dot(m, cl_n))
            sy = float(np.dot(m, cl_y))
            sst = float(np.dot(m, cl_y2)) - sy * sy / nt
            r2a = 1.0 - float(np.dot(m, cl_sa)) / sst
            r2b = 1.0 - float(np.dot(m, cl_sb)) / sst
            diffs[b] = r2a - r2b
        return (round(pt, 6), round(float(np.percentile(diffs, 2.5)), 6), round(float(np.percentile(diffs, 97.5)), 6))

    d_full_vs_hom = _pair_diff_r2_ci(y_all, pred_full, pred_hom_pruned, cc80_arr)
    d_hom_vs_rand = _pair_diff_r2_ci(y_all, pred_rand_matched, pred_hom_pruned, cc80_arr)
    d_full_vs_rand = _pair_diff_r2_ci(y_all, pred_full, pred_rand_matched, cc80_arr)

    out_rows = []
    # 1. Full CC80 & 2. Row-level size-matched control
    for arm, agg_type, preds, mean_tr, c_lab, c_d, is_row_ctrl in [
        ("1_Full_CC80_Train_With_50pct_Homologs", "single_model", pred_full, float(np.mean(tr_sizes_full)), "FullCC80_minus_HomPruned", d_full_vs_hom, False),
        ("2_SizeMatched_RandomPruned_Control_With_Homologs", "single_model_row_subsample", pred_rand_matched, float(np.mean(tr_sizes_pruned)), "RowSizeMatchedControl_minus_HomPruned", d_hom_vs_rand, True),
    ]:
        rm = cluster_bootstrap_regression_ci(y_all, preds, cc80_arr, n_boot=1000, seed=SEED)
        ci_i, ci_s = _reg_calibration(y_all, preds)
        out_rows.append({
            "task": task_label,
            "intervention_arm": arm,
            "aggregation_type": agg_type,
            "n_test_fixed": int(len(df)),
            "mean_n_train_per_fold": round(mean_tr, 1),
            "r2": round(rm["r2"], 6),
            "r2_ci_low": round(rm["r2_ci_low"], 6),
            "r2_ci_high": round(rm["r2_ci_high"], 6),
            "per_seed_r2_min": None,
            "per_seed_r2_max": None,
            "per_seed_r2_values": "",
            "rmse": round(rm["rmse"], 6),
            "spearman": round(rm["spearman"], 6),
            "calib_intercept": ci_i,
            "calib_slope": ci_s,
            "delta_contrast_label": c_lab,
            "delta_r2_arm_minus_homPruned": c_d[0],
            "delta_r2_arm_ci_low": c_d[1],
            "delta_r2_arm_ci_high": c_d[2],
            "delta_r2_sizeMatched_minus_homPruned": d_hom_vs_rand[0] if is_row_ctrl else None,
            "delta_r2_hom_ci_low": d_hom_vs_rand[1] if is_row_ctrl else None,
            "delta_r2_hom_ci_high": d_hom_vs_rand[2] if is_row_ctrl else None,
            "delta_r2_full_minus_sizeMatched": d_full_vs_rand[0] if is_row_ctrl else None,
            "delta_r2_size_ci_low": d_full_vs_rand[1] if is_row_ctrl else None,
            "delta_r2_size_ci_high": d_full_vs_rand[2] if is_row_ctrl else None,
        })

    # 2b. Sequence-level size-matched control: MEAN OF FIVE SINGLE-MODEL R^2 (not prediction-averaged ensemble)
    out_rows.append({
        "task": task_label,
        "intervention_arm": "2b_SequenceLevel_SizeMatched_Control_5SeedSingleModelMean",
        "aggregation_type": "mean_of_five_single_model_r2",
        "n_test_fixed": int(len(df)),
        "mean_n_train_per_fold": round(float(np.mean(tr_sizes_seq_ctrl)), 1),
        "r2": ms_seq["mean_single_model_r2"],
        "r2_ci_low": ms_seq["mean_single_model_r2_ci_low"],
        "r2_ci_high": ms_seq["mean_single_model_r2_ci_high"],
        "per_seed_r2_min": ms_seq["min_single_model_r2"],
        "per_seed_r2_max": ms_seq["max_single_model_r2"],
        "per_seed_r2_values": ";".join(f"{v:.6f}" for v in ms_seq["per_seed_r2"]),
        "rmse": ms_seq["mean_single_model_rmse"],
        "spearman": ms_seq["mean_single_model_spearman"],
        "calib_intercept": ms_seq["mean_single_model_calib_intercept"],
        "calib_slope": ms_seq["mean_single_model_calib_slope"],
        "delta_contrast_label": "Seq5SeedSingleModelMean_minus_HomPruned_ConditionalOnFittedModels",
        "delta_r2_arm_minus_homPruned": ms_seq["delta_mean_single_minus_baseline"],
        "delta_r2_arm_ci_low": ms_seq["delta_mean_single_ci_low"],
        "delta_r2_arm_ci_high": ms_seq["delta_mean_single_ci_high"],
        "delta_r2_sizeMatched_minus_homPruned": None,
        "delta_r2_hom_ci_low": None,
        "delta_r2_hom_ci_high": None,
        "delta_r2_full_minus_sizeMatched": None,
        "delta_r2_size_ci_low": None,
        "delta_r2_size_ci_high": None,
    })

    # 2c. Sequence-level 5-model prediction-averaged ensemble (reported separately; variance-reduced)
    rm_ens = cluster_bootstrap_regression_ci(y_all, pred_seq_matched_ens, cc80_arr, n_boot=1000, seed=SEED)
    ci_ie, ci_se = _reg_calibration(y_all, pred_seq_matched_ens)
    out_rows.append({
        "task": task_label,
        "intervention_arm": "2c_SequenceLevel_SizeMatched_Control_5ModelEnsemble",
        "aggregation_type": "five_model_prediction_average_ensemble",
        "n_test_fixed": int(len(df)),
        "mean_n_train_per_fold": round(float(np.mean(tr_sizes_seq_ctrl)), 1),
        "r2": round(rm_ens["r2"], 6),
        "r2_ci_low": round(rm_ens["r2_ci_low"], 6),
        "r2_ci_high": round(rm_ens["r2_ci_high"], 6),
        "per_seed_r2_min": ms_seq["min_single_model_r2"],
        "per_seed_r2_max": ms_seq["max_single_model_r2"],
        "per_seed_r2_values": ";".join(f"{v:.6f}" for v in ms_seq["per_seed_r2"]),
        "rmse": round(rm_ens["rmse"], 6),
        "spearman": round(rm_ens["spearman"], 6),
        "calib_intercept": ci_ie,
        "calib_slope": ci_se,
        "delta_contrast_label": "Seq5ModelEnsemble_minus_HomPruned_VarianceReduced",
        "delta_r2_arm_minus_homPruned": ms_seq["delta_ensemble_minus_baseline"],
        "delta_r2_arm_ci_low": ms_seq["delta_ensemble_ci_low"],
        "delta_r2_arm_ci_high": ms_seq["delta_ensemble_ci_high"],
        "delta_r2_sizeMatched_minus_homPruned": None,
        "delta_r2_hom_ci_low": None,
        "delta_r2_hom_ci_high": None,
        "delta_r2_full_minus_sizeMatched": None,
        "delta_r2_size_ci_low": None,
        "delta_r2_size_ci_high": None,
    })

    # 3. Homolog-pruned reference arm (0 >=50% / ED<=3 / len>=8 substring neighbors in train)
    rm_hp = cluster_bootstrap_regression_ci(y_all, pred_hom_pruned, cc80_arr, n_boot=1000, seed=SEED)
    ci_ih, ci_sh = _reg_calibration(y_all, pred_hom_pruned)
    out_rows.append({
        "task": task_label,
        "intervention_arm": "3_HomologPruned_Zero_ge50pct_or_ED3_In_Train",
        "aggregation_type": "single_model_homolog_pruned_baseline",
        "n_test_fixed": int(len(df)),
        "mean_n_train_per_fold": round(float(np.mean(tr_sizes_pruned)), 1),
        "r2": round(rm_hp["r2"], 6),
        "r2_ci_low": round(rm_hp["r2_ci_low"], 6),
        "r2_ci_high": round(rm_hp["r2_ci_high"], 6),
        "per_seed_r2_min": None,
        "per_seed_r2_max": None,
        "per_seed_r2_values": "",
        "rmse": round(rm_hp["rmse"], 6),
        "spearman": round(rm_hp["spearman"], 6),
        "calib_intercept": ci_ih,
        "calib_slope": ci_sh,
        "delta_contrast_label": "Baseline_Reference_RowControlDeltaInLegacyCols",
        "delta_r2_arm_minus_homPruned": 0.0,
        "delta_r2_arm_ci_low": 0.0,
        "delta_r2_arm_ci_high": 0.0,
        "delta_r2_sizeMatched_minus_homPruned": d_hom_vs_rand[0],
        "delta_r2_hom_ci_low": d_hom_vs_rand[1],
        "delta_r2_hom_ci_high": d_hom_vs_rand[2],
        "delta_r2_full_minus_sizeMatched": d_full_vs_rand[0],
        "delta_r2_size_ci_low": d_full_vs_rand[1],
        "delta_r2_size_ci_high": d_full_vs_rand[2],
    })
    return out_rows


def main() -> None:
    t0 = time.time()
    feat_df = pd.read_parquet(DATA_CURATED / "unique_peptide_features.parquet")
    cl_df = pd.read_parquet(DATA_CURATED / "peptide_homology_clusters.parquet")
    pep_df = pd.read_parquet(DATA_CURATED / "dramp5_peptides.parquet")
    dramp_assays = pd.read_parquet(DATA_CURATED / "dramp5_target_assays.parquet")
    grampa_df = pd.read_parquet(DATA_CURATED / "grampa_mic_assays.parquet")
    hem_ext = pd.read_parquet(DATA_CURATED / "hemolytik_assays.parquet")

    seq_meta = feat_df.merge(cl_df.drop(columns=["seq_len"]), on="sequence", how="inner")
    assert len(seq_meta) == len(cl_df) and len(cl_df) > 14000
    graph = ExactEdgeGraph(len(cl_df), DATA_CURATED / "exact_nw40_ed3_edges.npz")

    biophys_cols = [
        "seq_len", "log_seq_len", "mw_da", "net_charge_ph74", "charge_density",
        "pos_frac", "neg_frac", "arg_lys_ratio", "eisenberg_hydro", "gravy",
        "hydro_frac", "mu_h_alpha", "mu_h_alpha_max11", "mu_h_beta",
        "boman_index", "aliphatic_index", "aromaticity", "trp_frac",
        "pro_frac", "gly_frac", "cys_count", "cys_frac", "is_cys_rich_disulfide",
        "shannon_entropy",
    ] + [c for c in feat_df.columns if c.startswith("aa_")]

    all_reg_results: list[dict[str, Any]] = []
    all_clf_results: list[dict[str, Any]] = []
    all_leak_rows: list[dict[str, Any]] = []
    oof_parts: list[pd.DataFrame] = []

    # =========================================================================
    # TRACK 1A: GRAMPA Quantitative Peptide-Target MIC
    # =========================================================================
    print("[03] Track 1A: GRAMPA Peptide-Target MIC benchmarks ...", flush=True)
    g_pair = (
        grampa_df.groupby(["sequence", "target_species", "target_group", "target_kingdom"], as_index=False)
        .agg(
            log10_mic_uM=("log10_mic_uM", "median"),
            is_c_amidated=("is_c_amidated", "max"),
            is_modified_int=("is_modified_int", "max"),
            n_assays=("value_uM", "count"),
        )
    )
    g_pair["y_potent16"] = (g_pair["log10_mic_uM"] <= math.log10(16.0)).astype(int)
    g_pair = g_pair.merge(seq_meta, on="sequence", how="inner")

    top_sp_g = g_pair["target_species"].value_counts().head(15).index.tolist()
    for sp in top_sp_g:
        g_pair[f"tsp_{sp}"] = (g_pair["target_species"] == sp).astype(np.float32)
    tgrps_g = sorted(g_pair["target_group"].unique())
    for tg in tgrps_g:
        g_pair[f"tgrp_{tg}"] = (g_pair["target_group"] == tg).astype(np.float32)
    g_cols = biophys_cols + ["is_c_amidated", "is_modified_int"] + [f"tsp_{s}" for s in top_sp_g] + [f"tgrp_{t}" for t in tgrps_g]

    g_raw = grampa_df.merge(seq_meta, on="sequence", how="inner")
    for sp in top_sp_g:
        g_raw[f"tsp_{sp}"] = (g_raw["target_species"] == sp).astype(np.float32)
    for tg in tgrps_g:
        g_raw[f"tgrp_{tg}"] = (g_raw["target_group"] == tg).astype(np.float32)
    g_raw["y_potent16"] = (g_raw["log10_mic_uM"] <= math.log10(16.0)).astype(int)
    raw_res, raw_lk, _ = run_cv_benchmark(
        g_raw, g_cols, "log10_mic_uM", "GRAMPA_MIC_log10uM", "Track1_Interaction",
        is_regression=True, split_specs=[("00_RawAssayRow_Random5CV", None, "cc80_cluster")],
        graph=graph, models_to_run=["HistGBM"], bin_thresh_col="y_potent16",
    )
    all_reg_results.extend(raw_res)
    all_leak_rows.extend(raw_lk)

    t1a_splits = [
        ("0a_Pair_Random5CV", None, "cc80_cluster"),
        ("1a_PeptideID_Blocked5CV", "sequence", "cc80_cluster"),
        ("1b_ED1_Blocked5CV", "ed1_cluster", "cc80_cluster"),
        ("1c_CC80_Blocked5CV", "cc80_cluster", "cc80_cluster"),
        ("2a_HC50_Greedy5CV", "hc50_cluster", "hc50_cluster"),
        ("2c_HC40_Greedy5CV", "hc40_cluster", "hc40_cluster"),
    ]
    t1a_iso = {
        "2a_HC50_Greedy5CV": [("2b_HC50_ExactMaxID_lt50_EDgt3", 0.50, True)],
        "2c_HC40_Greedy5CV": [("2d_HC40_ExactMaxID_lt40_EDgt3", 0.40, True)],
    }
    res_1a, lk_1a, oof_1a = run_cv_benchmark(
        g_pair, g_cols, "log10_mic_uM", "GRAMPA_MIC_log10uM", "Track1_Interaction",
        is_regression=True, split_specs=t1a_splits, graph=graph,
        models_to_run=["HistGBM", "RandomForest", "L2_Ridge"],
        extra_iso_thresholds=t1a_iso, bin_thresh_col="y_potent16",
        export_oof_regimes={"1c_CC80_Blocked5CV", "2a_HC50_Greedy5CV", "2c_HC40_Greedy5CV"},
    )
    all_reg_results.extend(res_1a)
    all_leak_rows.extend(lk_1a)
    if len(oof_1a) > 0:
        oof_parts.append(oof_1a)

    # Matched-Test-Cohort Controlled Attribution on GRAMPA
    print("[03] Matched-Test-Cohort Controlled Intervention (GRAMPA HistGBM) ...", flush=True)
    matched_rows = run_matched_cohort_intervention(g_pair, g_cols, "log10_mic_uM", graph, "GRAMPA_MIC_log10uM")
    matched_df = pd.DataFrame(matched_rows)
    matched_df.to_csv(RESULTS / "ml_matched_cohort_attribution.csv", index=False)

    # Track 1A LOSO & Cross-Kingdom Transfer (CC80-blocked)
    print("[03] Track 1A LOSO & Bacteria->Fungi Species Transfer ...", flush=True)
    loso_rows: list[dict[str, Any]] = []
    g_pep_only_cols = biophys_cols + ["is_c_amidated", "is_modified_int"]
    for held_grp in ["Gram_Negative_Bacteria", "Gram_Positive_Bacteria", "Fungi_Yeast", "Fungi_Filamentous_Opportunistic", "Fungi_Filamentous_Plant"]:
        te_df = g_pair.loc[g_pair["target_group"] == held_grp].copy()
        te_cc80 = set(te_df["cc80_cluster"])
        tr_df = g_pair.loc[(g_pair["target_group"] != held_grp) & (~g_pair["cc80_cluster"].isin(te_cc80))].copy()
        if len(te_df) < 50 or len(tr_df) < 200:
            continue
        di_tr, di_te, _ = build_dipeptide_matrix(tr_df["sequence"].tolist(), te_df["sequence"].tolist(), top_k=40)
        Xtr = np.hstack([tr_df[g_pep_only_cols].to_numpy(dtype=np.float32), di_tr])
        Xte = np.hstack([te_df[g_pep_only_cols].to_numpy(dtype=np.float32), di_te])
        reg = make_regressors(SEED)["HistGBM"]
        reg.fit(Xtr, tr_df["log10_mic_uM"].to_numpy())
        pred = reg.predict(Xte)
        rm = cluster_bootstrap_regression_ci(te_df["log10_mic_uM"].to_numpy(), pred, te_df["cc80_cluster"].to_numpy(), n_boot=1000, seed=SEED)
        clf = make_classifiers(SEED)["HistGBM"]
        clf.fit(Xtr, tr_df["y_potent16"].to_numpy())
        prob = clf.predict_proba(Xte)[:, 1]
        bm = eval_clf_metrics(te_df["y_potent16"].to_numpy(), prob, te_df["cc80_cluster"].to_numpy(), "cc80_cluster")
        loso_rows.append({
            "corpus": "GRAMPA", "held_out_level": "Target_Group", "held_out_target": held_grp,
            "n_train": int(len(tr_df)), "n_test": int(len(te_df)),
            "r2": round(rm["r2"], 6), "r2_ci_low": round(rm["r2_ci_low"], 6), "r2_ci_high": round(rm["r2_ci_high"], 6),
            "rmse": round(rm["rmse"], 6), "spearman": round(rm["spearman"], 6),
            "spearman_ci_low": round(rm["spearman_ci_low"], 6), "spearman_ci_high": round(rm["spearman_ci_high"], 6),
            "bin16_auroc": bm["auroc"], "bin16_auroc_ci_low": bm["auroc_ci_low"], "bin16_auroc_ci_high": bm["auroc_ci_high"],
        })

    bact_tr_all = g_pair.loc[g_pair["target_kingdom"] == "Bacteria"]
    for f_sp in ["Candida albicans", "Cryptococcus neoformans", "Fusarium oxysporum", "Botrytis cinerea", "Aspergillus fumigatus"]:
        te_df = g_pair.loc[g_pair["target_species"] == f_sp].copy()
        if len(te_df) < 40:
            continue
        te_cc80 = set(te_df["cc80_cluster"])
        tr_df = bact_tr_all.loc[~bact_tr_all["cc80_cluster"].isin(te_cc80)].copy()
        di_tr, di_te, _ = build_dipeptide_matrix(tr_df["sequence"].tolist(), te_df["sequence"].tolist(), top_k=40)
        Xtr = np.hstack([tr_df[g_pep_only_cols].to_numpy(dtype=np.float32), di_tr])
        Xte = np.hstack([te_df[g_pep_only_cols].to_numpy(dtype=np.float32), di_te])
        reg = make_regressors(SEED)["HistGBM"]
        reg.fit(Xtr, tr_df["log10_mic_uM"].to_numpy())
        pred = reg.predict(Xte)
        rm = cluster_bootstrap_regression_ci(te_df["log10_mic_uM"].to_numpy(), pred, te_df["cc80_cluster"].to_numpy(), n_boot=1000, seed=SEED)
        clf = make_classifiers(SEED)["HistGBM"]
        clf.fit(Xtr, tr_df["y_potent16"].to_numpy())
        prob = clf.predict_proba(Xte)[:, 1]
        bm = eval_clf_metrics(te_df["y_potent16"].to_numpy(), prob, te_df["cc80_cluster"].to_numpy(), "cc80_cluster")
        loso_rows.append({
            "corpus": "GRAMPA", "held_out_level": "CrossKingdom_BactTrain_To_FungalSp", "held_out_target": f_sp,
            "n_train": int(len(tr_df)), "n_test": int(len(te_df)),
            "r2": round(rm["r2"], 6), "r2_ci_low": round(rm["r2_ci_low"], 6), "r2_ci_high": round(rm["r2_ci_high"], 6),
            "rmse": round(rm["rmse"], 6), "spearman": round(rm["spearman"], 6),
            "spearman_ci_low": round(rm["spearman_ci_low"], 6), "spearman_ci_high": round(rm["spearman_ci_high"], 6),
            "bin16_auroc": bm["auroc"], "bin16_auroc_ci_low": bm["auroc_ci_low"], "bin16_auroc_ci_high": bm["auroc_ci_high"],
        })

    # =========================================================================
    # TRACK 1B: DRAMP 5.0 Strict Exact MIC + Assay-Dated Temporal Holdout
    # =========================================================================
    print("[03] Track 1B: DRAMP 5.0 Strict MIC & assay-dated temporal holdout ...", flush=True)
    da = dramp_assays.loc[
        (dramp_assays["is_canonical_20aa"] == 1)
        & (dramp_assays["is_mic_metric"] == 1)
        & (dramp_assays["is_exact_uncensored"] == 1)
        & (dramp_assays["target_kingdom"].isin(["Bacteria", "Fungi"]))
    ].copy()
    d_pair = (
        da.groupby(["sequence", "target_species", "target_group", "target_kingdom"], as_index=False)
        .agg(
            log10_mic_uM=("log10_value_uM", "median"),
            is_c_amidated=("c_term_status", lambda s: int((s == "Amidated").any())),
            is_cyclic=("topology_status", lambda s: int((s == "Cyclic").any())),
        )
        .merge(seq_meta, on="sequence", how="inner")
    )
    d_pair["y_potent16"] = (d_pair["log10_mic_uM"] <= math.log10(16.0)).astype(int)
    top_sp_d = d_pair["target_species"].value_counts().head(15).index.tolist()
    tgrps_d = sorted(d_pair["target_group"].unique())
    for sp in top_sp_d:
        d_pair[f"tsp_{sp}"] = (d_pair["target_species"] == sp).astype(np.float32)
    for tg in tgrps_d:
        d_pair[f"tgrp_{tg}"] = (d_pair["target_group"] == tg).astype(np.float32)
    d_cols = biophys_cols + ["is_c_amidated", "is_cyclic"] + [f"tsp_{s}" for s in top_sp_d] + [f"tgrp_{t}" for t in tgrps_d]

    res_1b, lk_1b, oof_1b = run_cv_benchmark(
        d_pair, d_cols, "log10_mic_uM", "DRAMP5_StrictMIC_log10uM", "Track1_Interaction",
        is_regression=True, split_specs=t1a_splits, graph=graph,
        models_to_run=["HistGBM", "RandomForest", "L2_Ridge"],
        extra_iso_thresholds=t1a_iso, bin_thresh_col="y_potent16",
        export_oof_regimes={"1c_CC80_Blocked5CV", "2a_HC50_Greedy5CV"},
    )
    all_reg_results.extend(res_1b)
    all_leak_rows.extend(lk_1b)
    if len(oof_1b) > 0:
        oof_parts.append(oof_1b)

    # FIX: Per-assay PMID-dated temporal split, excluding ambiguous cross-2018 assays,
    # and selecting top-15 target species STRICTLY inside <=2018 training data
    da_dated = da.loc[(da["assay_year_ambiguous_2018"] == 0) & (da["assay_pub_year"].notna())].copy()
    da_le18 = da_dated.loc[da_dated["assay_pub_year"] <= TEMPORAL_CUTOFF]
    da_ge19 = da_dated.loc[da_dated["assay_pub_year"] >= TEMPORAL_CUTOFF + 1]
    tr18_seqs = set(da_le18["sequence"].unique())
    d_tr18 = (
        da_le18.groupby(["sequence", "target_species", "target_group", "target_kingdom"], as_index=False)
        .agg(
            log10_mic_uM=("log10_value_uM", "median"),
            is_c_amidated=("c_term_status", lambda s: int((s == "Amidated").any())),
            is_cyclic=("topology_status", lambda s: int((s == "Cyclic").any())),
        )
        .merge(seq_meta, on="sequence", how="inner")
    )
    d_te19 = (
        da_ge19.loc[~da_ge19["sequence"].isin(tr18_seqs)]
        .groupby(["sequence", "target_species", "target_group", "target_kingdom"], as_index=False)
        .agg(
            log10_mic_uM=("log10_value_uM", "median"),
            is_c_amidated=("c_term_status", lambda s: int((s == "Amidated").any())),
            is_cyclic=("topology_status", lambda s: int((s == "Cyclic").any())),
        )
        .merge(seq_meta, on="sequence", how="inner")
    )
    # Train-only top-15 species & target groups
    top_sp_tr18 = d_tr18["target_species"].value_counts().head(15).index.tolist()
    tgrps_tr18 = sorted(d_tr18["target_group"].unique())
    for df_tmp in (d_tr18, d_te19):
        df_tmp["y_potent16"] = (df_tmp["log10_mic_uM"] <= math.log10(16.0)).astype(int)
        for sp in top_sp_tr18:
            df_tmp[f"tsp_{sp}"] = (df_tmp["target_species"] == sp).astype(np.float32)
        for tg in tgrps_tr18:
            df_tmp[f"tgrp_{tg}"] = (df_tmp["target_group"] == tg).astype(np.float32)
    d_cols_t = biophys_cols + ["is_c_amidated", "is_cyclic"] + [f"tsp_{s}" for s in top_sp_tr18] + [f"tgrp_{t}" for t in tgrps_tr18]

    tr18_idx_set = set(d_tr18["seq_idx"].tolist())
    te19_mid, te19_hed = graph.test_train_leakage_stats(d_te19["seq_idx"].to_numpy(), tr18_idx_set)
    di_tr, di_te, _ = build_dipeptide_matrix(d_tr18["sequence"].tolist(), d_te19["sequence"].tolist(), top_k=40)
    Xtr18 = np.hstack([d_tr18[d_cols_t].to_numpy(dtype=np.float32), di_tr])
    Xte19 = np.hstack([d_te19[d_cols_t].to_numpy(dtype=np.float32), di_te])

    for mname in ["HistGBM", "RandomForest", "L2_Ridge"]:
        reg = make_regressors(SEED)[mname]
        reg.fit(Xtr18, d_tr18["log10_mic_uM"].to_numpy())
        p19 = reg.predict(Xte19)
        prob19 = None
        if mname == "HistGBM":
            clf = make_classifiers(SEED)["HistGBM"]
            clf.fit(Xtr18, d_tr18["y_potent16"].to_numpy())
            prob19 = clf.predict_proba(Xte19)[:, 1]
            oof_parts.append(pd.DataFrame({
                "track": "Track1_Interaction", "task": "DRAMP5_StrictMIC_log10uM",
                "regime": "4a_Temporal_2019_2026_AllNovelSeq",
                "sequence": d_te19["sequence"].values, "target_species": d_te19["target_species"].values,
                "fold": -1, "cc80_cluster": d_te19["cc80_cluster"].values, "hc50_cluster": d_te19["hc50_cluster"].values,
                "y_true": np.round(d_te19["log10_mic_uM"].values, 5), "y_pred": np.round(p19, 5),
                "max_nw_to_train_ge40": np.round(te19_mid, 4), "has_ed3_in_train": te19_hed,
            }))
        for sub_name, sub_mask, ci_u in [
            ("4a_Temporal_2019_2026_AllNovelSeq", np.ones(len(d_te19), dtype=bool), "cc80_cluster"),
            ("4b_Temporal_2019_2026_MaxID_lt80", te19_mid < 0.80, "cc80_cluster"),
            ("4c_Temporal_2019_2026_MaxID_lt50_EDgt3", (te19_mid < 0.50) & (te19_hed == 0), "hc50_cluster"),
            ("4d_Temporal_2019_2026_MaxID_lt40_EDgt3", (te19_mid < 0.40) & (te19_hed == 0), "hc40_cluster"),
        ]:
            if int(sub_mask.sum()) < 35:
                continue
            y_s = d_te19["log10_mic_uM"].to_numpy()[sub_mask]
            rm_t = cluster_bootstrap_regression_ci(y_s, p19[sub_mask], d_te19[ci_u].to_numpy()[sub_mask], n_boot=1000, seed=SEED)
            ci_i, ci_s = _reg_calibration(y_s, p19[sub_mask])
            rec_t = {
                "track": "Track1_Interaction", "task": "DRAMP5_StrictMIC_log10uM",
                "regime": sub_name, "model": mname, "n_test": int(sub_mask.sum()),
                "median_seq_len": round(float(np.median(d_te19["seq_len"].to_numpy()[sub_mask])), 1),
                "target_var_y": round(float(np.var(y_s)), 5),
                "r2": round(rm_t["r2"], 6), "r2_ci_low": round(rm_t["r2_ci_low"], 6), "r2_ci_high": round(rm_t["r2_ci_high"], 6),
                "rmse": round(rm_t["rmse"], 6), "calib_intercept": ci_i, "calib_slope": ci_s,
                "spearman": round(rm_t["spearman"], 6), "spearman_ci_low": round(rm_t["spearman_ci_low"], 6),
                "spearman_ci_high": round(rm_t["spearman_ci_high"], 6),
                "ci_cluster_unit": ci_u, "n_ci_clusters": int(d_te19.loc[sub_mask, ci_u].nunique()),
                "frac_test_ge50_in_train": round(float(np.mean(te19_mid[sub_mask] >= 0.50)), 6),
                "frac_test_ed3_in_train": round(float(np.mean(te19_hed[sub_mask] == 1)), 6),
            }
            if prob19 is not None:
                bm_t = eval_clf_metrics(d_te19["y_potent16"].to_numpy()[sub_mask], prob19[sub_mask], d_te19[ci_u].to_numpy()[sub_mask], ci_u)
                rec_t["bin16_auroc"] = bm_t["auroc"]
                rec_t["bin16_auroc_ci_low"] = bm_t["auroc_ci_low"]
                rec_t["bin16_auroc_ci_high"] = bm_t["auroc_ci_high"]
            all_reg_results.append(rec_t)

    # =========================================================================
    # TRACK 2: Strictly Separated ASSAYED-ONLY Biological Endpoints vs Secondary Annotation Tags
    # =========================================================================
    print("[03] Track 2: Assayed-Only Hemolysis, Assayed-Only MIC Potency, & Secondary Annotation Tags ...", flush=True)
    p_can = pep_df.loc[pep_df["is_canonical_20aa"] == 1].copy()

    def _cons_bin(s: pd.Series) -> float:
        u = s.dropna().unique()
        return float(u[0]) if len(u) == 1 else float("nan")

    def _agg_unique_peptides(sub_df: pd.DataFrame) -> pd.DataFrame:
        return (
            sub_df.groupby("sequence", as_index=False)
            .agg(
                flag_antifungal=("flag_antifungal", "max"),
                flag_antibacterial=("flag_antibacterial", "max"),
                hem_binary_hc50_50uM=("hem_binary_hc50_50uM", _cons_bin),
                is_c_amidated=("is_c_amidated", "max"),
                is_n_acetylated=("is_n_acetylated", "max"),
                is_cyclic=("is_cyclic", "max"),
            )
            .merge(seq_meta, on="sequence", how="inner")
        )

    u_all_pep = _agg_unique_peptides(p_can)
    # Strict temporal cohorts: exclude pub_year_spans_2018 == 1 for tags, and hem_year_ambiguous_2018 == 1 for hemolysis
    p_hem_clean = p_can.loc[(p_can["hem_binary_hc50_50uM"].notna()) & (p_can["hem_year_ambiguous_2018"] == 0) & (p_can["hem_pub_year"].notna())]
    u_hem_le18 = _agg_unique_peptides(p_hem_clean.loc[p_hem_clean["hem_pub_year"] <= TEMPORAL_CUTOFF]).dropna(subset=["hem_binary_hc50_50uM"]).copy()
    u_hem_ge19 = _agg_unique_peptides(p_hem_clean.loc[p_hem_clean["hem_pub_year"] >= TEMPORAL_CUTOFF + 1]).dropna(subset=["hem_binary_hc50_50uM"]).copy()
    u_hem_ge19 = u_hem_ge19.loc[~u_hem_ge19["sequence"].isin(set(u_hem_le18["sequence"]))].copy().reset_index(drop=True)

    p_tag_clean = p_can.loc[(p_can["pub_year_spans_2018"] == 0) & (p_can["pub_year"].notna())]
    u_tag_le18 = _agg_unique_peptides(p_tag_clean.loc[p_tag_clean["pub_year"] <= TEMPORAL_CUTOFF])
    u_tag_ge19 = _agg_unique_peptides(p_tag_clean.loc[p_tag_clean["pub_year"] >= TEMPORAL_CUTOFF + 1])
    u_tag_ge19 = u_tag_ge19.loc[~u_tag_ge19["sequence"].isin(set(u_tag_le18["sequence"]))].copy().reset_index(drop=True)

    # NEW PRIMARY ASSAYED-ONLY QUANTITATIVE ACTIVITY COHORTS (100% assayed positives & assayed negatives)
    def _build_grampa_assayed_binary(king: str) -> pd.DataFrame:
        sub = (
            grampa_df.loc[grampa_df["target_kingdom"] == king]
            .groupby("sequence", as_index=False)
            .agg(med_log10=("log10_mic_uM", "median"), is_c_amidated=("is_c_amidated", "max"))
            .merge(seq_meta, on="sequence", how="inner")
        )
        sub["is_n_acetylated"] = 0
        sub["is_cyclic"] = 0
        sub["y_assayed16"] = (sub["med_log10"] <= math.log10(16.0)).astype(int)
        return sub

    g_assayed_fung = _build_grampa_assayed_binary("Fungi")
    g_assayed_bact = _build_grampa_assayed_binary("Bacteria")

    # DRAMP 5.0 Assayed-Only Interval-Definite <=16 uM Antifungal & Antibacterial (with assay-dated temporal split)
    def _build_dramp_assayed_binary(king: str, sub_a: pd.DataFrame) -> pd.DataFrame:
        sa = sub_a.loc[(sub_a["target_kingdom"] == king) & (sub_a["is_mic_metric"] == 1) & (sub_a["definite_active_16uM"].notna())]
        if len(sa) == 0:
            return pd.DataFrame()
        g = (
            sa.groupby("sequence", as_index=False)
            .agg(
                y_assayed16=("definite_active_16uM", _cons_bin),
                is_c_amidated=("c_term_status", lambda s: int((s == "Amidated").any())),
                is_n_acetylated=("n_term_status", lambda s: int((s == "Acetylated").any())),
                is_cyclic=("topology_status", lambda s: int((s == "Cyclic").any())),
            )
            .dropna(subset=["y_assayed16"])
            .merge(seq_meta, on="sequence", how="inner")
        )
        g["y_assayed16"] = g["y_assayed16"].astype(int)
        return g

    da_all_can = dramp_assays.loc[dramp_assays["is_canonical_20aa"] == 1]
    da_t_clean = da_all_can.loc[(da_all_can["assay_year_ambiguous_2018"] == 0) & (da_all_can["assay_pub_year"].notna())]
    d_as_fung_all = _build_dramp_assayed_binary("Fungi", da_all_can)
    d_as_fung_le18 = _build_dramp_assayed_binary("Fungi", da_t_clean.loc[da_t_clean["assay_pub_year"] <= TEMPORAL_CUTOFF])
    d_as_fung_ge19 = _build_dramp_assayed_binary("Fungi", da_t_clean.loc[da_t_clean["assay_pub_year"] >= TEMPORAL_CUTOFF + 1])
    if len(d_as_fung_ge19) > 0:
        d_as_fung_ge19 = d_as_fung_ge19.loc[~d_as_fung_ge19["sequence"].isin(set(d_as_fung_le18["sequence"]))].copy().reset_index(drop=True)

    d_as_bact_all = _build_dramp_assayed_binary("Bacteria", da_all_can)
    d_as_bact_le18 = _build_dramp_assayed_binary("Bacteria", da_t_clean.loc[da_t_clean["assay_pub_year"] <= TEMPORAL_CUTOFF])
    d_as_bact_ge19 = _build_dramp_assayed_binary("Bacteria", da_t_clean.loc[da_t_clean["assay_pub_year"] >= TEMPORAL_CUTOFF + 1])
    if len(d_as_bact_ge19) > 0:
        d_as_bact_ge19 = d_as_bact_ge19.loc[~d_as_bact_ge19["sequence"].isin(set(d_as_bact_le18["sequence"]))].copy().reset_index(drop=True)

    t2_cols = biophys_cols + ["is_c_amidated", "is_n_acetylated", "is_cyclic"]
    t2_splits = [
        ("0_UniquePep_Random5CV", None, "cc80_cluster"),
        ("1a_ED1_Blocked5CV", "ed1_cluster", "cc80_cluster"),
        ("1b_CC80_Blocked5CV", "cc80_cluster", "cc80_cluster"),
        ("2a_HC50_Greedy5CV", "hc50_cluster", "hc50_cluster"),
        ("2c_HC40_Greedy5CV", "hc40_cluster", "hc40_cluster"),
    ]
    t2_iso = {
        "2a_HC50_Greedy5CV": [("2b_HC50_ExactMaxID_lt50_EDgt3", 0.50, True)],
        "2c_HC40_Greedy5CV": [("2d_HC40_ExactMaxID_lt40_EDgt3", 0.40, True)],
    }

    # Strictly separate PRIMARY Assayed-Only tasks from SECONDARY Annotation-Tag tasks
    t2_tasks: list[tuple[str, str, str, pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]] = [
        (
            "Track2A_AssayedOnly_Primary",
            "AssayedOnly_Hemolysis_StrictHC50_le50uM",
            "hem_binary_hc50_50uM",
            u_all_pep.dropna(subset=["hem_binary_hc50_50uM"]).copy(),
            u_hem_le18,
            u_hem_ge19,
        ),
        (
            "Track2B_AssayedOnly_Primary",
            "AssayedOnly_Antifungal_MIC16_GRAMPA",
            "y_assayed16",
            g_assayed_fung,
            None,
            None,
        ),
        (
            "Track2B_AssayedOnly_Primary",
            "AssayedOnly_Antibacterial_MIC16_GRAMPA",
            "y_assayed16",
            g_assayed_bact,
            None,
            None,
        ),
        (
            "Track2B_AssayedOnly_Primary",
            "AssayedOnly_Antifungal_StrictMIC16_DRAMP5",
            "y_assayed16",
            d_as_fung_all,
            d_as_fung_le18,
            d_as_fung_ge19,
        ),
        (
            "Track2B_AssayedOnly_Primary",
            "AssayedOnly_Antibacterial_StrictMIC16_DRAMP5",
            "y_assayed16",
            d_as_bact_all,
            d_as_bact_le18,
            d_as_bact_ge19,
        ),
        (
            "Track2C_AnnotationTag_Secondary",
            "AnnotationTag_Antifungal_DRAMP5",
            "flag_antifungal",
            u_all_pep,
            u_tag_le18,
            u_tag_ge19,
        ),
        (
            "Track2C_AnnotationTag_Secondary",
            "AnnotationTag_Antibacterial_DRAMP5",
            "flag_antibacterial",
            u_all_pep,
            u_tag_le18,
            u_tag_ge19,
        ),
    ]

    perm_imp_rows: list[dict[str, Any]] = []

    for track_lbl, task_label, y_c, df_cv, df_tr18, df_te19 in t2_tasks:
        df_cv[y_c] = df_cv[y_c].astype(int)
        res_2, lk_2, oof_2 = run_cv_benchmark(
            df_cv, t2_cols, y_c, task_label, track_lbl,
            is_regression=False, split_specs=t2_splits, graph=graph,
            models_to_run=["HistGBM", "RandomForest", "L2_Logistic"],
            extra_iso_thresholds=t2_iso,
            export_oof_regimes={"1b_CC80_Blocked5CV", "2a_HC50_Greedy5CV"},
        )
        all_clf_results.extend(res_2)
        all_leak_rows.extend(lk_2)
        if len(oof_2) > 0:
            oof_parts.append(oof_2)

        # Temporal holdout when dated cohorts exist
        if df_tr18 is not None and df_te19 is not None and len(df_tr18) >= 100 and len(df_te19) >= 30:
            df_tr18[y_c] = df_tr18[y_c].astype(int)
            df_te19[y_c] = df_te19[y_c].astype(int)
            tr_idx_s = set(df_tr18["seq_idx"].tolist())
            te_mid, te_hed = graph.test_train_leakage_stats(df_te19["seq_idx"].to_numpy(), tr_idx_s)
            di_tr, di_te, _ = build_dipeptide_matrix(df_tr18["sequence"].tolist(), df_te19["sequence"].tolist(), top_k=40)
            Xtr_t = np.hstack([df_tr18[t2_cols].to_numpy(dtype=np.float32), di_tr])
            Xte_t = np.hstack([df_te19[t2_cols].to_numpy(dtype=np.float32), di_te])

            for mname in ["HistGBM", "RandomForest", "L2_Logistic"]:
                clf = make_classifiers(SEED)[mname]
                clf.fit(Xtr_t, df_tr18[y_c].to_numpy())
                p19 = clf.predict_proba(Xte_t)[:, 1]
                if mname == "HistGBM":
                    oof_parts.append(pd.DataFrame({
                        "track": track_lbl, "task": task_label,
                        "regime": "4a_Temporal_2019_2026_AllNovelSeq",
                        "sequence": df_te19["sequence"].values, "target_species": "",
                        "fold": -1, "cc80_cluster": df_te19["cc80_cluster"].values,
                        "hc50_cluster": df_te19["hc50_cluster"].values,
                        "y_true": df_te19[y_c].values, "y_pred": np.round(p19, 5),
                        "max_nw_to_train_ge40": np.round(te_mid, 4), "has_ed3_in_train": te_hed,
                    }))
                for sub_name, sub_mask, ci_u in [
                    ("4a_Temporal_2019_2026_AllNovelSeq", np.ones(len(df_te19), dtype=bool), "cc80_cluster"),
                    ("4b_Temporal_2019_2026_MaxID_lt80", te_mid < 0.80, "cc80_cluster"),
                    ("4c_Temporal_2019_2026_MaxID_lt50_EDgt3", (te_mid < 0.50) & (te_hed == 0), "hc50_cluster"),
                    ("4d_Temporal_2019_2026_MaxID_lt40_EDgt3", (te_mid < 0.40) & (te_hed == 0), "hc40_cluster"),
                ]:
                    y_sub = df_te19[y_c].to_numpy()[sub_mask]
                    if int(sub_mask.sum()) < 25 or int(y_sub.sum()) < 5 or int((1 - y_sub).sum()) < 5:
                        continue
                    cm = eval_clf_metrics(
                        y_sub, p19[sub_mask], df_te19[ci_u].to_numpy()[sub_mask], ci_u,
                        df_te19["seq_len"].to_numpy()[sub_mask],
                    )
                    all_clf_results.append({
                        "track": track_lbl, "task": task_label, "regime": sub_name, "model": mname,
                        **cm,
                        "frac_test_ge50_in_train": round(float(np.mean(te_mid[sub_mask] >= 0.50)), 6),
                        "frac_test_ed3_in_train": round(float(np.mean(te_hed[sub_mask] == 1)), 6),
                    })

        # Permutation importance on primary tasks
        if task_label in {"AssayedOnly_Hemolysis_StrictHC50_le50uM", "AssayedOnly_Antifungal_MIC16_GRAMPA", "AssayedOnly_Antibacterial_MIC16_GRAMPA"}:
            X_bio = df_cv[t2_cols].to_numpy(dtype=np.float32)
            y_vec = df_cv[y_c].to_numpy(dtype=np.int64)
            p_folds, _ = load_frozen_cv_folds(
                PROTOCOL,
                f"{task_label}::1b_CC80_Blocked5CV",
                df_cv["sequence"].tolist(),
                df_cv["cc80_cluster"].to_numpy(),
                lambda: list(GroupKFold(n_splits=5).split(X_bio, y_vec, groups=df_cv["cc80_cluster"].to_numpy())),
            )
            fold_imps = []
            for fi, (tr_i, te_i) in enumerate(p_folds):
                clf_p = make_classifiers(SEED + fi)["HistGBM"]
                clf_p.fit(X_bio[tr_i], y_vec[tr_i])
                pi = permutation_importance(
                    clf_p, X_bio[te_i], y_vec[te_i], scoring="roc_auc", n_repeats=5, random_state=SEED + fi
                )
                fold_imps.append(pi.importances_mean)
            imp_mat = np.vstack(fold_imps)
            for j, fname in enumerate(t2_cols):
                perm_imp_rows.append({
                    "task": task_label, "feature": fname,
                    "mean_delta_auroc": round(float(np.mean(imp_mat[:, j])), 6),
                    "cross_fold_sd": round(float(np.std(imp_mat[:, j], ddof=1)), 6),
                })

    # External Cross-Corpus Hemolysis Transfer: DRAMP 5.0 Strict HC50 <=50 uM -> Hemolytik Strict HC50 <=50 uM
    print("[03] External Cross-Corpus Transfer: DRAMP 5.0 -> Hemolytik (Strict HC50 <=50 uM) ...", flush=True)
    dramp_hem_tr = u_all_pep.dropna(subset=["hem_binary_hc50_50uM"]).copy()
    dramp_hem_tr["hem_binary_hc50_50uM"] = dramp_hem_tr["hem_binary_hc50_50uM"].astype(int)
    hem_u = (
        hem_ext.dropna(subset=["hem_binary_hc50_50uM"])
        .groupby("sequence", as_index=False)
        .agg(
            hem_binary_hc50_50uM=("hem_binary_hc50_50uM", _cons_bin),
            is_c_amidated=("is_c_amidated", "max"),
            is_n_acetylated=("is_n_acetylated", "max"),
            is_cyclic=("topology_status", lambda s: int((s == "Cyclic").any())),
        )
        .dropna(subset=["hem_binary_hc50_50uM"])
        .merge(seq_meta, on="sequence", how="inner")
    )
    hem_u["hem_binary_hc50_50uM"] = hem_u["hem_binary_hc50_50uM"].astype(int)

    tr_h_set = set(dramp_hem_tr["seq_idx"].tolist())
    h_mid, h_hed = graph.test_train_leakage_stats(hem_u["seq_idx"].to_numpy(), tr_h_set)
    di_tr, di_te, _ = build_dipeptide_matrix(dramp_hem_tr["sequence"].tolist(), hem_u["sequence"].tolist(), top_k=40)
    Xtr_h = np.hstack([dramp_hem_tr[t2_cols].to_numpy(dtype=np.float32), di_tr])
    Xte_h = np.hstack([hem_u[t2_cols].to_numpy(dtype=np.float32), di_te])

    for mname in ["HistGBM", "RandomForest", "L2_Logistic"]:
        clf = make_classifiers(SEED)[mname]
        clf.fit(Xtr_h, dramp_hem_tr["hem_binary_hc50_50uM"].to_numpy())
        p_ext = clf.predict_proba(Xte_h)[:, 1]
        if mname == "HistGBM":
            oof_parts.append(pd.DataFrame({
                "track": "Track2A_AssayedOnly_Primary", "task": "AssayedOnly_Hemolysis_StrictHC50_le50uM",
                "regime": "5a_External_Hemolytik_All",
                "sequence": hem_u["sequence"].values, "target_species": "",
                "fold": -1, "cc80_cluster": hem_u["cc80_cluster"].values,
                "hc50_cluster": hem_u["hc50_cluster"].values,
                "y_true": hem_u["hem_binary_hc50_50uM"].values, "y_pred": np.round(p_ext, 5),
                "max_nw_to_train_ge40": np.round(h_mid, 4), "has_ed3_in_train": h_hed,
            }))
        for sub_name, sub_mask, ci_u in [
            ("5a_External_Hemolytik_All", np.ones(len(hem_u), dtype=bool), "cc80_cluster"),
            ("5b_External_Hemolytik_NovelSeq", h_mid < 0.9999, "cc80_cluster"),
            ("5c_External_Hemolytik_MaxID_lt50_EDgt3", (h_mid < 0.50) & (h_hed == 0), "hc50_cluster"),
        ]:
            y_sub = hem_u["hem_binary_hc50_50uM"].to_numpy()[sub_mask]
            if int(sub_mask.sum()) < 25 or int(y_sub.sum()) < 5 or int((1 - y_sub).sum()) < 5:
                continue
            cm = eval_clf_metrics(y_sub, p_ext[sub_mask], hem_u[ci_u].to_numpy()[sub_mask], ci_u, hem_u["seq_len"].to_numpy()[sub_mask])
            all_clf_results.append({
                "track": "Track2A_AssayedOnly_Primary", "task": "AssayedOnly_Hemolysis_StrictHC50_le50uM",
                "regime": sub_name, "model": mname, **cm,
                "frac_test_ge50_in_train": round(float(np.mean(h_mid[sub_mask] >= 0.50)), 6),
                "frac_test_ed3_in_train": round(float(np.mean(h_hed[sub_mask] == 1)), 6),
            })

    # Export all tables
    reg_df = pd.DataFrame(all_reg_results)
    clf_df = pd.DataFrame(all_clf_results)
    leak_df = pd.DataFrame(all_leak_rows)
    loso_df = pd.DataFrame(loso_rows)
    perm_df = pd.DataFrame(perm_imp_rows).sort_values(["task", "mean_delta_auroc"], ascending=[True, False])

    reg_df.to_csv(RESULTS / "ml_track1_mic_benchmarks.csv", index=False)
    clf_df.to_csv(RESULTS / "ml_track2_peptide_benchmarks.csv", index=False)
    leak_df.to_csv(RESULTS / "ml_fold_leakage_audit.csv", index=False)
    loso_df.to_csv(RESULTS / "ml_track1_loso_cross_kingdom.csv", index=False)
    perm_df.to_csv(RESULTS / "ml_permutation_importance_5fold.csv", index=False)
    if oof_parts:
        pd.concat(oof_parts, ignore_index=True).to_csv(RESULTS / "ml_oof_audit.csv", index=False)

    def _pick_reg(task: str, reg: str, mod: str = "HistGBM") -> dict[str, Any]:
        sub = reg_df.loc[(reg_df["task"] == task) & (reg_df["regime"] == reg) & (reg_df["model"] == mod)]
        return sub.iloc[0].to_dict() if len(sub) > 0 else {}

    def _pick_clf(task: str, reg: str, mod: str = "HistGBM") -> dict[str, Any]:
        sub = clf_df.loc[(clf_df["task"] == task) & (clf_df["regime"] == reg) & (clf_df["model"] == mod)]
        return sub.iloc[0].to_dict() if len(sub) > 0 else {}

    summary = {
        "schema_version": "2.0_symmetric_assayed_only_matched_cohort",
        "elapsed_seconds": round(time.time() - t0, 2),
        "dataset_sizes": {
            "grampa_raw_rows": int(len(g_raw)),
            "grampa_unique_seq_species_pairs": int(len(g_pair)),
            "dramp5_strict_exact_mic_pairs": int(len(d_pair)),
            "dramp5_temporal_le2018_clean_mic_pairs": int(len(d_tr18)),
            "dramp5_temporal_ge2019_novel_mic_pairs": int(len(d_te19)),
            "dramp5_unique_peptides": int(len(u_all_pep)),
            "dramp5_assayed_strict_hc50_hemolysis_peptides": int(len(dramp_hem_tr)),
            "dramp5_hemolysis_temporal_le2018": int(len(u_hem_le18)),
            "dramp5_hemolysis_temporal_ge2019_novel": int(len(u_hem_ge19)),
            "grampa_assayed_antifungal_peptides": int(len(g_assayed_fung)),
            "grampa_assayed_antibacterial_peptides": int(len(g_assayed_bact)),
            "dramp5_assayed_antifungal_peptides": int(len(d_as_fung_all)),
            "dramp5_assayed_antibacterial_peptides": int(len(d_as_bact_all)),
            "hemolytik_external_strict_peptides": int(len(hem_u)),
        },
        "matched_cohort_attribution_grampa": matched_rows,
        "track1_grampa_histgbm_ladder": {
            r: _pick_reg("GRAMPA_MIC_log10uM", r, "HistGBM")
            for r in [
                "00_RawAssayRow_Random5CV", "0a_Pair_Random5CV", "1a_PeptideID_Blocked5CV",
                "1b_ED1_Blocked5CV", "1c_CC80_Blocked5CV", "2a_HC50_Greedy5CV",
                "2b_HC50_ExactMaxID_lt50_EDgt3", "2c_HC40_Greedy5CV", "2d_HC40_ExactMaxID_lt40_EDgt3",
            ]
        },
        "track1_dramp5_histgbm_ladder": {
            r: _pick_reg("DRAMP5_StrictMIC_log10uM", r, "HistGBM")
            for r in [
                "0a_Pair_Random5CV", "1a_PeptideID_Blocked5CV", "1c_CC80_Blocked5CV",
                "2a_HC50_Greedy5CV", "2b_HC50_ExactMaxID_lt50_EDgt3", "2d_HC40_ExactMaxID_lt40_EDgt3",
                "4a_Temporal_2019_2026_AllNovelSeq", "4b_Temporal_2019_2026_MaxID_lt80",
                "4c_Temporal_2019_2026_MaxID_lt50_EDgt3", "4d_Temporal_2019_2026_MaxID_lt40_EDgt3",
            ]
        },
        "track2_hemolysis_assayed_histgbm": {
            r: _pick_clf("AssayedOnly_Hemolysis_StrictHC50_le50uM", r, "HistGBM")
            for r in [
                "0_UniquePep_Random5CV", "1b_CC80_Blocked5CV", "2a_HC50_Greedy5CV",
                "2b_HC50_ExactMaxID_lt50_EDgt3", "2d_HC40_ExactMaxID_lt40_EDgt3",
                "4a_Temporal_2019_2026_AllNovelSeq", "4c_Temporal_2019_2026_MaxID_lt50_EDgt3",
                "5a_External_Hemolytik_All", "5b_External_Hemolytik_NovelSeq", "5c_External_Hemolytik_MaxID_lt50_EDgt3",
            ]
        },
        "track2_antifungal_assayed_grampa_histgbm": {
            r: _pick_clf("AssayedOnly_Antifungal_MIC16_GRAMPA", r, "HistGBM")
            for r in ["0_UniquePep_Random5CV", "1b_CC80_Blocked5CV", "2a_HC50_Greedy5CV", "2b_HC50_ExactMaxID_lt50_EDgt3", "2d_HC40_ExactMaxID_lt40_EDgt3"]
        },
        "track2_antibacterial_assayed_grampa_histgbm": {
            r: _pick_clf("AssayedOnly_Antibacterial_MIC16_GRAMPA", r, "HistGBM")
            for r in ["0_UniquePep_Random5CV", "1b_CC80_Blocked5CV", "2a_HC50_Greedy5CV", "2b_HC50_ExactMaxID_lt50_EDgt3", "2d_HC40_ExactMaxID_lt40_EDgt3"]
        },
        "track2_antifungal_assayed_dramp_histgbm": {
            r: _pick_clf("AssayedOnly_Antifungal_StrictMIC16_DRAMP5", r, "HistGBM")
            for r in ["0_UniquePep_Random5CV", "1b_CC80_Blocked5CV", "2a_HC50_Greedy5CV", "2b_HC50_ExactMaxID_lt50_EDgt3", "4a_Temporal_2019_2026_AllNovelSeq"]
        },
        "track2_annotation_tag_antifungal_secondary": {
            r: _pick_clf("AnnotationTag_Antifungal_DRAMP5", r, "HistGBM")
            for r in ["0_UniquePep_Random5CV", "1b_CC80_Blocked5CV", "2b_HC50_ExactMaxID_lt50_EDgt3", "4a_Temporal_2019_2026_AllNovelSeq"]
        },
    }
    (RESULTS / "analysis1_leakage_ml_summary.json").write_bytes(
        (json.dumps(summary, indent=2) + "\n").encode("utf-8")
    )

    print("\n=== TRACK 1A (GRAMPA MIC, HistGBM) ===")
    print(reg_df.loc[(reg_df["task"] == "GRAMPA_MIC_log10uM") & (reg_df["model"] == "HistGBM"),
                     ["regime", "n_test", "median_seq_len", "r2", "spearman", "bin16_auroc", "frac_test_ge50_in_train"]].to_string(index=False))
    print("\n=== MATCHED-TEST-COHORT ATTRIBUTION (GRAMPA, HistGBM) ===")
    print(matched_df[["intervention_arm", "n_test_fixed", "mean_n_train_per_fold", "r2", "r2_ci_low", "r2_ci_high"]].to_string(index=False))
    print("\n=== TRACK 1B (DRAMP5 Strict MIC, HistGBM) ===")
    print(reg_df.loc[(reg_df["task"] == "DRAMP5_StrictMIC_log10uM") & (reg_df["model"] == "HistGBM"),
                     ["regime", "n_test", "r2", "r2_ci_low", "r2_ci_high", "calib_intercept", "calib_slope", "bin16_auroc"]].to_string(index=False))
    print("\n=== TRACK 2 (Assayed-Only Primary + Secondary Annotation Tags, HistGBM) ===")
    print(clf_df.loc[clf_df["model"] == "HistGBM",
                     ["track", "task", "regime", "n_test", "auroc", "auroc_ci_low", "auroc_ci_high", "frac_test_ge50_in_train"]].to_string(index=False))
    print(f"\n[03] Analysis 1 complete in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
