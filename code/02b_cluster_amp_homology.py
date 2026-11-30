"""Step 02b (Major Revision v2): Strictly symmetric exact all-pairs sequence-analog
(Levenshtein d <= 1, 2, 3), exact length->=8 substring linkage (zero bucket skips),
percolation curve (30%-95% symmetric global NW identity), longest-first representative
heuristic (HC), and transitive single-linkage (CC) clustering across all unified
canonical AMP sequences.

Upgrades in v2:
  - Uses strictly symmetric global_nw_identity_numba (identity(A,B) == identity(B,A))
    with runtime exchange-symmetry verification.
  - Exact rarest-8-mer substring index with zero >400 bin skipping.
  - True direct within-corpus ED==1 and ED<=3/substring neighbor counts separated
    from transitive component counts (resolving R9).
  - Explicit graph_completeness tagging (Exact_AllPairs_Eq1 for >=40% vs
    Candidate_3mer_Seeded_LowerBound for 30%) and exact terminology for HC heuristic (R14).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numba as nb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_bootstrap import bootstrap_runtime
from amp_stats_lib import (
    CANONICAL_AA,
    UnionFind,
    global_nw_identity_numba,
    levenshtein_bounded_numba,
)

ROOT = bootstrap_runtime()
DATA_CURATED = ROOT / "data_curated"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


@nb.njit(parallel=True, cache=False)
def find_exact_ed3_and_nw_edges(
    flat_seqs: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    aa_counts: np.ndarray,
    nw_min_thresh: float = 0.40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact all-pairs scan across all N*(N-1)/2 pairs with ZERO false negatives."""
    n = len(lengths)
    row_counts = np.zeros(n, dtype=np.int64)

    for i in nb.prange(n):
        li = lengths[i]
        ci = aa_counts[i]
        s1 = flat_seqs[offsets[i] : offsets[i] + li]
        cnt = 0
        for j in range(i + 1, n):
            lj = lengths[j]
            max_l = li if li >= lj else lj
            min_l = lj if li >= lj else li
            diff_l = max_l - min_l
            can_ed3 = diff_l <= 3
            can_nw = (float(min_l) / float(max_l)) >= nw_min_thresh
            if not can_ed3 and not can_nw:
                continue
            cj = aa_counts[j]
            inter = 0
            dp = 0
            dm = 0
            for a in range(20):
                va = ci[a]
                vb = cj[a]
                if va <= vb:
                    inter += va
                    dm += vb - va
                else:
                    inter += vb
                    dp += va - vb
            ed_lb = dp if dp >= dm else dm
            nw_ub = float(inter) / float(max_l)
            need_ed = can_ed3 and (ed_lb <= 3)
            need_nw = can_nw and (nw_ub >= nw_min_thresh)
            if not need_ed and not need_nw:
                continue
            s2 = flat_seqs[offsets[j] : offsets[j] + lj]
            d_val = 4
            if need_ed:
                d_val = levenshtein_bounded_numba(s1, s2, 3)
            id_val = 0.0
            if need_nw or d_val <= 3:
                id_val = global_nw_identity_numba(s1, s2)
            if d_val <= 3 or id_val >= nw_min_thresh:
                cnt += 1
        row_counts[i] = cnt

    row_starts = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        row_starts[i + 1] = row_starts[i] + row_counts[i]
    total_edges = int(row_starts[n])

    u_out = np.empty(total_edges, dtype=np.int32)
    v_out = np.empty(total_edges, dtype=np.int32)
    d_out = np.empty(total_edges, dtype=np.int8)
    id_out = np.empty(total_edges, dtype=np.float32)

    for i in nb.prange(n):
        pos = row_starts[i]
        li = lengths[i]
        ci = aa_counts[i]
        s1 = flat_seqs[offsets[i] : offsets[i] + li]
        for j in range(i + 1, n):
            lj = lengths[j]
            max_l = li if li >= lj else lj
            min_l = lj if li >= lj else li
            diff_l = max_l - min_l
            can_ed3 = diff_l <= 3
            can_nw = (float(min_l) / float(max_l)) >= nw_min_thresh
            if not can_ed3 and not can_nw:
                continue
            cj = aa_counts[j]
            inter = 0
            dp = 0
            dm = 0
            for a in range(20):
                va = ci[a]
                vb = cj[a]
                if va <= vb:
                    inter += va
                    dm += vb - va
                else:
                    inter += vb
                    dp += va - vb
            ed_lb = dp if dp >= dm else dm
            nw_ub = float(inter) / float(max_l)
            need_ed = can_ed3 and (ed_lb <= 3)
            need_nw = can_nw and (nw_ub >= nw_min_thresh)
            if not need_ed and not need_nw:
                continue
            s2 = flat_seqs[offsets[j] : offsets[j] + lj]
            d_val = 4
            if need_ed:
                d_val = levenshtein_bounded_numba(s1, s2, 3)
            id_val = 0.0
            if need_nw or d_val <= 3:
                id_val = global_nw_identity_numba(s1, s2)
            if d_val <= 3 or id_val >= nw_min_thresh:
                u_out[pos] = i
                v_out[pos] = j
                d_out[pos] = d_val
                id_out[pos] = id_val
                pos += 1

    return u_out, v_out, d_out, id_out


@nb.njit(parallel=True, cache=False)
def find_nw30_edges_with_3mer_filter(
    flat_seqs: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    aa_counts: np.ndarray,
    u_cand: np.ndarray,
    v_cand: np.ndarray,
) -> np.ndarray:
    m = len(u_cand)
    out = np.zeros(m, dtype=np.float32)
    for idx in nb.prange(m):
        i = u_cand[idx]
        j = v_cand[idx]
        li = lengths[i]
        lj = lengths[j]
        max_l = li if li >= lj else lj
        min_l = lj if li >= lj else li
        if float(min_l) / float(max_l) < 0.30:
            continue
        inter = 0
        for a in range(20):
            va = aa_counts[i, a]
            vb = aa_counts[j, a]
            inter += va if va <= vb else vb
        if float(inter) / float(max_l) < 0.30:
            continue
        s1 = flat_seqs[offsets[i] : offsets[i] + li]
        s2 = flat_seqs[offsets[j] : offsets[j] + lj]
        out[idx] = global_nw_identity_numba(s1, s2)
    return out


def find_exact_substrings_len8(seqs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Exact length->=8 substring linkage with ZERO false negatives and ZERO bucket skips.

    Every superstring `sj` containing `si` (len >= 8) must contain ALL 8-mers of `si`,
    including `si`'s rarest 8-mer. Checking only the rarest 8-mer bucket per `si` is
    mathematically exact without dropping frequent 8-mer buckets.
    """
    kmer8_map: dict[str, list[int]] = {}
    for i, s in enumerate(seqs):
        if len(s) >= 8:
            for k8 in {s[p : p + 8] for p in range(len(s) - 7)}:
                kmer8_map.setdefault(k8, []).append(i)

    sub_pairs: set[tuple[int, int]] = set()
    for i, si in enumerate(seqs):
        li = len(si)
        if li < 8:
            continue
        best_bucket: list[int] | None = None
        best_len = 10**9
        for p in range(li - 7):
            bkt = kmer8_map[si[p : p + 8]]
            if len(bkt) < best_len:
                best_len = len(bkt)
                best_bucket = bkt
                if best_len <= 1:
                    break
        if best_bucket is None or best_len <= 1:
            continue
        for j in best_bucket:
            if j == i:
                continue
            sj = seqs[j]
            if len(sj) > li and si in sj:
                sub_pairs.add((i, j) if i < j else (j, i))
            elif len(sj) == li and j > i and si == sj:
                sub_pairs.add((i, j))
    if not sub_pairs:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    arr = np.array(sorted(sub_pairs), dtype=np.int32)
    return arr[:, 0], arr[:, 1]


def greedy_representative_clusters_from_edges(
    n: int,
    lengths: np.ndarray,
    u_e: np.ndarray,
    v_e: np.ndarray,
    prefix: str,
) -> tuple[list[str], int]:
    """Longest-first greedy representative clustering heuristic (HC) on the exact edge graph.

    Note: Custom longest-first representative heuristic under global max-length identity
    (CD-HIT-like paradigm, distinct from official CD-HIT's shorter-length denominator).
    Returns (cluster_labels, n_cross_cluster_edges_leaked).
    """
    adj: list[list[int]] = [[] for _ in range(n)]
    for a, b in zip(u_e.tolist(), v_e.tolist()):
        adj[a].append(b)
        adj[b].append(a)
    order = np.lexsort((np.arange(n), -lengths))
    assigned = np.full(n, -1, dtype=np.int32)
    cid = 0
    for node in order.tolist():
        if assigned[node] != -1:
            continue
        assigned[node] = cid
        for nb_node in adj[node]:
            if assigned[nb_node] == -1:
                assigned[nb_node] = cid
        cid += 1
    leaked = int(np.sum(assigned[u_e] != assigned[v_e])) if len(u_e) > 0 else 0
    labs = [f"{prefix}_{int(c):05d}" for c in assigned]
    return labs, leaked


def summarize_clusters(
    labels: list[str],
    u_edges: np.ndarray,
    v_edges: np.ndarray,
    assert_zero_violations: bool = True,
) -> dict[str, Any]:
    counts = Counter(labels)
    sizes = np.array(list(counts.values()), dtype=int)
    n_seq = len(labels)
    n_singletons = int(np.sum(sizes == 1))
    n_in_multi = int(n_seq - n_singletons)
    lab_arr = np.array(labels)
    violations = int(np.sum(lab_arr[u_edges] != lab_arr[v_edges])) if len(u_edges) > 0 else 0
    if assert_zero_violations:
        assert violations == 0, f"Transitive split violation: {violations}"
    return {
        "n_sequences": n_seq,
        "n_clusters": int(len(counts)),
        "n_singleton_clusters": n_singletons,
        "n_sequences_in_multimember_clusters": n_in_multi,
        "frac_sequences_in_multimember_clusters": round(n_in_multi / n_seq, 6),
        "max_cluster_size": int(sizes.max()),
        "largest_component_frac": round(int(sizes.max()) / n_seq, 6),
        "p99_cluster_size": round(float(np.percentile(sizes, 99)), 2),
        "n_verified_edges": int(len(u_edges)),
        "n_cross_cluster_violations": violations,
        "frac_edges_leaked": round(violations / len(u_edges), 6) if len(u_edges) > 0 else 0.0,
    }


def main() -> None:
    t0 = time.time()
    feat_df = pd.read_parquet(DATA_CURATED / "unique_peptide_features.parquet", columns=["sequence", "seq_len"])
    seqs = sorted(feat_df["sequence"].tolist())
    n = len(seqs)
    aa_idx = {ch: i for i, ch in enumerate(CANONICAL_AA)}

    offsets = np.zeros(n, dtype=np.int64)
    lengths = np.zeros(n, dtype=np.int32)
    aa_counts = np.zeros((n, 20), dtype=np.int16)
    buf = []
    cur = 0
    for i, s in enumerate(seqs):
        enc = np.array([aa_idx[ch] for ch in s], dtype=np.uint8)
        offsets[i] = cur
        lengths[i] = len(enc)
        for v in enc:
            aa_counts[i, v] += 1
        buf.append(enc)
        cur += len(enc)
    flat_seqs = np.concatenate(buf)

    # Runtime symmetry invariant check (including reviewer's exact counterexample!)
    rng_sym = np.random.default_rng(20261130)
    a_test = np.array([aa_idx[c] for c in "AKKVFKRLEKLFSKIQNWK"], dtype=np.uint8)
    b_test = np.array([aa_idx[c] for c in "IKKILSKIKKWWK"], dtype=np.uint8)
    id_ab = global_nw_identity_numba(a_test, b_test)
    id_ba = global_nw_identity_numba(b_test, a_test)
    assert abs(id_ab - id_ba) < 1e-12, f"NW asymmetry detected: {id_ab} vs {id_ba}"
    for _ in range(1000):
        ii = int(rng_sym.integers(0, n))
        jj = int(rng_sym.integers(0, n))
        s_i = flat_seqs[offsets[ii] : offsets[ii] + lengths[ii]]
        s_j = flat_seqs[offsets[jj] : offsets[jj] + lengths[jj]]
        assert abs(global_nw_identity_numba(s_i, s_j) - global_nw_identity_numba(s_j, s_i)) < 1e-12
    print(f"[02b-v2] Verified exact exchange symmetry on 1,001 pairs (counterexample AB=BA={id_ab:.6f}).", flush=True)

    edge_cache = DATA_CURATED / "exact_nw40_ed3_edges.npz"
    use_cache = False
    if edge_cache.exists():
        npz_chk = np.load(edge_cache)
        if "symmetric_v2" in npz_chk and int(npz_chk["n_seqs"]) == n:
            use_cache = True
            u_all, v_all, d_all, id_all = npz_chk["u"], npz_chk["v"], npz_chk["d"], npz_chk["ident"]
            u_sub, v_sub = npz_chk["u_sub"], npz_chk["v_sub"]
            u30_extra, v30_extra, id30_extra = npz_chk["u30"], npz_chk["v30"], npz_chk["id30"]
            print(f"[02b-v2] Loaded cached symmetric v2 edges ({len(u_all):,} exact NW>=0.40/ED<=3 edges).", flush=True)

    if not use_cache:
        print(f"[02b-v2] Running symmetric exact all-pairs (N={n:,}, {n*(n-1)//2:,} pairs) scan ...", flush=True)
        u_all, v_all, d_all, id_all = find_exact_ed3_and_nw_edges(
            flat_seqs, offsets, lengths, aa_counts, nw_min_thresh=0.40
        )
        u_sub, v_sub = find_exact_substrings_len8(seqs)

        # 3-mer candidate graph for 30%-40% identity band (explicitly labeled candidate lower bound!)
        k3_to_col: dict[str, int] = {}
        r_idx, c_idx = [], []
        for i, s in enumerate(seqs):
            if len(s) < 6:
                continue
            for k3 in {s[p : p + 3] for p in range(len(s) - 2)}:
                col = k3_to_col.get(k3)
                if col is None:
                    col = len(k3_to_col)
                    k3_to_col[k3] = col
                r_idx.append(i)
                c_idx.append(col)
        M3 = csr_matrix((np.ones(len(r_idx), dtype=np.int16), (r_idx, c_idx)), shape=(n, len(k3_to_col)))
        col_nnz = np.asarray(M3.sum(axis=0)).ravel()
        keep3 = np.where((col_nnz >= 2) & (col_nnz <= 250))[0]
        S3 = (M3[:, keep3] @ M3[:, keep3].T).tocoo()
        mask_up = (S3.row < S3.col) & (S3.data >= 2)
        uc30 = S3.row[mask_up].astype(np.int32)
        vc30 = S3.col[mask_up].astype(np.int32)
        id30 = find_nw30_edges_with_3mer_filter(flat_seqs, offsets, lengths, aa_counts, uc30, vc30)
        m30_band = (id30 >= 0.30) & (id30 < 0.40)
        u30_extra = uc30[m30_band]
        v30_extra = vc30[m30_band]
        id30_extra = id30[m30_band]

        np.savez_compressed(
            edge_cache,
            symmetric_v2=np.array(1, dtype=np.int8),
            n_seqs=np.array(n, dtype=np.int32),
            u=u_all, v=v_all, d=d_all, ident=id_all,
            u_sub=u_sub, v_sub=v_sub,
            u30=u30_extra, v30=v30_extra, id30=id30_extra,
        )
        print(f"[02b-v2] Saved symmetric {edge_cache.name} ({edge_cache.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.2f}s.", flush=True)

    # 1. Percolation Phase-Transition Curve (30% to 95%)
    u30_all = np.concatenate([u_all[id_all >= 0.40], u30_extra])
    v30_all = np.concatenate([v_all[id_all >= 0.40], v30_extra])
    id30_all = np.concatenate([id_all[id_all >= 0.40], id30_extra])

    perc_rows: list[dict[str, Any]] = []
    thresholds = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.30]
    cc_map_store: dict[str, list[str]] = {}
    hc_map_store: dict[str, list[str]] = {}

    for th in thresholds:
        tag = int(round(th * 100))
        if th >= 0.40:
            m = id_all >= th
            ue, ve = u_all[m], v_all[m]
            g_scope = "Exact_AllPairs_Eq1"
        else:
            m = id30_all >= th
            ue, ve = u30_all[m], v30_all[m]
            g_scope = "Candidate_3mer_Seeded_LowerBound"

        uf = UnionFind(n)
        for a, b in zip(ue.tolist(), ve.tolist()):
            uf.union(a, b)
        cc_labs = uf.labels(prefix=f"CC{tag}")
        cc_sum = summarize_clusters(cc_labs, ue, ve, assert_zero_violations=True)

        hc_labs, _ = greedy_representative_clusters_from_edges(n, lengths, ue, ve, prefix=f"HC{tag}")
        hc_sum = summarize_clusters(hc_labs, ue, ve, assert_zero_violations=False)

        if tag in {80, 70, 60, 50, 40, 30}:
            cc_map_store[f"cc{tag}_cluster"] = cc_labs
            hc_map_store[f"hc{tag}_cluster"] = hc_labs

        perc_rows.append({
            "identity_threshold": th,
            "graph_completeness": g_scope,
            "n_edges": int(len(ue)),
            "cc_n_clusters": cc_sum["n_clusters"],
            "cc_max_cluster_size": cc_sum["max_cluster_size"],
            "cc_largest_component_frac": cc_sum["largest_component_frac"],
            "cc_frac_in_multimember": cc_sum["frac_sequences_in_multimember_clusters"],
            "cc_cross_cluster_violations": cc_sum["n_cross_cluster_violations"],
            "hc_n_clusters": hc_sum["n_clusters"],
            "hc_max_cluster_size": hc_sum["max_cluster_size"],
            "hc_largest_component_frac": hc_sum["largest_component_frac"],
            "hc_cross_cluster_edges_leaked": hc_sum["n_cross_cluster_violations"],
            "hc_frac_edges_leaked": hc_sum["frac_edges_leaked"],
        })

    perc_df = pd.DataFrame(perc_rows)
    perc_df.to_csv(RESULTS / "homology_percolation_curve.csv", index=False)

    # 2. Edit-distance clusters (transitive components)
    ed_store: dict[str, list[str]] = {}
    ed_audits: dict[str, dict[str, Any]] = {}
    u_ed1, v_ed1 = u_all[d_all <= 1], v_all[d_all <= 1]
    u_ed3, v_ed3 = u_all[d_all <= 3], v_all[d_all <= 3]
    u_ed3s = np.concatenate([u_ed3, u_sub])
    v_ed3s = np.concatenate([v_ed3, v_sub])
    for name, ue, ve in [
        ("ed1_cluster", u_ed1, v_ed1),
        ("ed2_cluster", u_all[d_all <= 2], v_all[d_all <= 2]),
        ("ed3_cluster", u_ed3, v_ed3),
        ("ed3_sub_cluster", u_ed3s, v_ed3s),
    ]:
        uf = UnionFind(n)
        for a, b in zip(ue.tolist(), ve.tolist()):
            uf.union(a, b)
        labs = uf.labels(prefix=name.split("_")[0].upper())
        ed_store[name] = labs
        ed_audits[name] = summarize_clusters(labs, ue, ve, assert_zero_violations=True)

    # Per-sequence exact nearest-neighbor descriptors across unified corpus
    nn_ed = np.full(n, 4, dtype=np.int8)
    nn_nw = np.zeros(n, dtype=np.float32)
    deg_ed1 = np.zeros(n, dtype=np.int32)
    deg_ed3 = np.zeros(n, dtype=np.int32)
    deg_nw80 = np.zeros(n, dtype=np.int32)
    for a, b, dv, iv in zip(u_all.tolist(), v_all.tolist(), d_all.tolist(), id_all.tolist()):
        if dv < nn_ed[a]:
            nn_ed[a] = dv
        if dv < nn_ed[b]:
            nn_ed[b] = dv
        if iv > nn_nw[a]:
            nn_nw[a] = iv
        if iv > nn_nw[b]:
            nn_nw[b] = iv
        if dv <= 1:
            deg_ed1[a] += 1
            deg_ed1[b] += 1
        if dv <= 3:
            deg_ed3[a] += 1
            deg_ed3[b] += 1
        if iv >= 0.80:
            deg_nw80[a] += 1
            deg_nw80[b] += 1

    cl_data: dict[str, Any] = {
        "seq_idx": np.arange(n, dtype=np.int32),
        "sequence": seqs,
        "seq_len": lengths,
        **ed_store,
        **cc_map_store,
        **hc_map_store,
        "has_ed1_neighbor": (nn_ed <= 1).astype(int),
        "has_ed2_neighbor": (nn_ed <= 2).astype(int),
        "has_ed3_neighbor": (nn_ed <= 3).astype(int),
        "nn_deg_ed1": deg_ed1,
        "nn_deg_ed3": deg_ed3,
        "nn_deg_nw80": deg_nw80,
        "nn_max_nw_ge40": np.round(nn_nw, 4),
    }
    cl_df = pd.DataFrame(cl_data)
    cl_df.to_parquet(DATA_CURATED / "peptide_homology_clusters.parquet", index=False)

    # 3. True DIRECT within-corpus neighbor counts vs transitive component counts (R9 fix!)
    dramp_seqs = set(pd.read_parquet(DATA_CURATED / "dramp5_peptides.parquet").query("is_canonical_20aa == 1")["sequence"])
    grampa_seqs = set(pd.read_parquet(DATA_CURATED / "grampa_mic_assays.parquet")["sequence"])
    hem_seqs = set(pd.read_parquet(DATA_CURATED / "hemolytik_assays.parquet")["sequence"])

    def _within_stats(s_set: set[str]) -> dict[str, Any]:
        in_mask = np.array([s in s_set for s in seqs], dtype=bool)
        n_s = int(in_mask.sum())

        def _direct_frac(ue: np.ndarray, ve: np.ndarray) -> dict[str, Any]:
            m_both = in_mask[ue] & in_mask[ve]
            has_nb = np.zeros(n, dtype=bool)
            has_nb[ue[m_both]] = True
            has_nb[ve[m_both]] = True
            cnt = int((has_nb & in_mask).sum())
            return {
                "n_direct_edges": int(m_both.sum()),
                "n_sequences_with_direct_neighbor": cnt,
                "frac_sequences_with_direct_neighbor": round(cnt / n_s, 6) if n_s > 0 else 0.0,
            }

        sub = cl_df.loc[in_mask]
        res: dict[str, Any] = {
            "n_unique_sequences": n_s,
            "direct_ed1_within_corpus": _direct_frac(u_ed1, v_ed1),
            "direct_ed3_within_corpus": _direct_frac(u_ed3, v_ed3),
            "direct_ed3_or_sub_within_corpus": _direct_frac(u_ed3s, v_ed3s),
        }
        for col in ["ed1_cluster", "ed3_cluster", "ed3_sub_cluster", "cc80_cluster", "cc70_cluster", "hc50_cluster", "hc40_cluster", "hc30_cluster"]:
            vc = sub[col].value_counts()
            n_m = int(vc[vc >= 2].sum())
            res[col] = {
                "n_clusters": int(len(vc)),
                "n_in_multimember": n_m,
                "frac_in_multimember": round(n_m / n_s, 6) if n_s > 0 else 0.0,
                "max_cluster_size": int(vc.max()) if len(vc) > 0 else 0,
            }
        return res

    audit = {
        "schema_version": "2.0_symmetric_nw",
        "nw_identity_symmetry_verified": True,
        "hc_method_note": "Custom longest-first representative heuristic on symmetric global max-length identity graph (distinct from official CD-HIT shorter-length denominator)",
        "n_total_unique_sequences": n,
        "total_pairs_exact_audited": int(n * (n - 1) // 2),
        "exact_ed3_nw40_edges": int(len(u_all)),
        "exact_substring_len8_edges": int(len(u_sub)),
        "band30_40_3mer_candidate_edges": int(len(u30_extra)),
        "ed_clusters": ed_audits,
        "percolation_highlights": {
            row["identity_threshold"]: {
                "graph_completeness": row["graph_completeness"],
                "cc_largest_frac": row["cc_largest_component_frac"],
                "cc_n_clusters": row["cc_n_clusters"],
                "hc_n_clusters": row["hc_n_clusters"],
                "hc_edges_leaked": row["hc_cross_cluster_edges_leaked"],
                "hc_frac_edges_leaked": row["hc_frac_edges_leaked"],
            }
            for row in perc_rows
        },
        "dramp5_within_corpus": _within_stats(dramp_seqs),
        "grampa_within_corpus": _within_stats(grampa_seqs),
        "hemolytik_within_corpus": _within_stats(hem_seqs),
    }
    (DATA_CURATED / "homology_clustering_audit.json").write_bytes(
        (json.dumps(audit, indent=2) + "\n").encode("utf-8")
    )
    print(perc_df.to_string(index=False))
    print(
        f"[02b-v2] Direct within-corpus ED1: DRAMP {audit['dramp5_within_corpus']['direct_ed1_within_corpus']['frac_sequences_with_direct_neighbor']*100:.2f}%, "
        f"GRAMPA {audit['grampa_within_corpus']['direct_ed1_within_corpus']['frac_sequences_with_direct_neighbor']*100:.2f}%."
    )
    print(f"[02b-v2] Done in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
