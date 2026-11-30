"""Shared statistical, biophysical, sequence-clustering, unit-conversion,
Pareto-frontier, and empirical-Bayes library for the AMP database audit.

Single source of truth imported by unit tests and all downstream scripts.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import numba as nb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, expit, gammaln, roots_hermite
from scipy.stats import beta as beta_dist
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score

# ---------------------------------------------------------------------------
# Amino-acid physicochemical constants (canonical 20 L-amino acids)
# ---------------------------------------------------------------------------

CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(CANONICAL_AA)

# Average residue molecular weights (Da) = free amino acid MW - H2O (18.01528 Da)
AA_RESIDUE_MW: dict[str, float] = {
    "A": 71.0788, "C": 103.1388, "D": 115.0886, "E": 129.1155, "F": 147.1766,
    "G": 57.0519, "H": 137.1411, "I": 113.1594, "K": 128.1741, "L": 113.1594,
    "M": 131.1926, "N": 114.1038, "P": 97.1167, "Q": 128.1307, "R": 156.1875,
    "S": 87.0782, "T": 101.1051, "V": 99.1326, "W": 186.2132, "Y": 163.1760,
}
WATER_MW = 18.01528
AMIDATION_DELTA_MW = -0.98402   # -OH -> -NH2
ACETYLATION_DELTA_MW = 42.0367  # +COCH3 - H

# Eisenberg consensus normalized hydrophobicity scale (Eisenberg et al. 1982, 1984)
EISENBERG_SCALE: dict[str, float] = {
    "A": 0.62, "C": 0.29, "D": -0.90, "E": -0.74, "F": 1.19,
    "G": 0.48, "H": -0.40, "I": 1.38, "K": -1.50, "L": 1.06,
    "M": 0.64, "N": -0.78, "P": 0.12, "Q": -0.85, "R": -2.53,
    "S": -0.18, "T": -0.05, "V": 1.08, "W": 0.81, "Y": 0.26,
}

# Kyte-Doolittle hydropathy scale (Kyte & Doolittle 1982)
KD_SCALE: dict[str, float] = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

# Boman index side-chain solubility values (Radzicka & Wolfenden 1988; Boman 2003, kcal/mol, negated)
BOMAN_SCALE: dict[str, float] = {
    "L": -4.92, "I": -4.92, "V": -4.04, "F": -2.98, "M": -2.35,
    "W": -2.33, "A": -1.81, "C": -1.28, "G": -0.94, "Y": 0.14,
    "T": 2.57, "S": 3.40, "H": 4.66, "Q": 5.54, "K": 5.55,
    "N": 6.64, "E": 6.81, "D": 8.72, "R": 14.92, "P": 0.0,
}


def peptide_mol_weight_da(
    seq: str,
    c_amidated: bool = False,
    n_acetylated: bool = False,
    n_disulfide_bonds: int = 0,
) -> float:
    """Compute average molecular weight (Da) of a canonical peptide sequence."""
    s = "".join(ch for ch in str(seq).upper() if ch in AA_RESIDUE_MW)
    if not s:
        return float("nan")
    mw = WATER_MW + sum(AA_RESIDUE_MW[ch] for ch in s)
    if c_amidated:
        mw += AMIDATION_DELTA_MW
    if n_acetylated:
        mw += ACETYLATION_DELTA_MW
    if n_disulfide_bonds > 0:
        mw -= 2.01588 * n_disulfide_bonds
    return float(mw)


def convert_conc_to_uM(
    value: float,
    unit_raw: str,
    mw_da: float,
) -> tuple[float, str]:
    """Convert a concentration value in molar or mass/volume units strictly to uM.

    Returns (value_uM, normalized_unit_family). Returns (nan, 'unknown') when
    unit is unrecognized or mw_da is invalid for mass/volume conversion.
    """
    if not math.isfinite(value) or value <= 0.0:
        return (float("nan"), "invalid_value")
    u = str(unit_raw or "").strip().lower()
    u = u.replace("μ", "u").replace("µ", "u").replace(" ", "")
    u = u.replace("ml-1", "/ml").replace("ml−1", "/ml").replace("l-1", "/l").replace("l−1", "/l")
    # Molar family
    if u in {"um", "umol/l", "umol/dm3", "microm", "micromolar"}:
        return (float(value), "uM")
    if u in {"nm", "nmol/l", "nanomolar"}:
        return (float(value) * 1e-3, "nM")
    if u in {"mm", "mmol/l", "millimolar"}:
        return (float(value) * 1e3, "mM")
    if u in {"m", "mol/l"}:
        return (float(value) * 1e6, "M")
    # Mass/volume family: 1 ug/mL = 1 mg/L = 1000 / MW_Da uM
    if not math.isfinite(mw_da) or mw_da <= 0.0:
        return (float("nan"), "missing_mw")
    if u in {"ug/ml", "mcg/ml", "mg/l", "ug/cm3"}:
        return (float(value) * 1000.0 / mw_da, "ug/mL")
    if u in {"mg/ml", "g/l"}:
        return (float(value) * 1e6 / mw_da, "mg/mL")
    if u in {"ng/ml", "ug/l"}:
        return (float(value) / mw_da, "ng/mL")
    return (float("nan"), "unknown")


def net_charge_ph(
    seq: str,
    ph: float = 7.4,
    c_amidated: bool = False,
    n_acetylated: bool = False,
) -> float:
    """Henderson-Hasselbalch net charge at specified pH including terminal caps."""
    s = "".join(ch for ch in str(seq).upper() if ch in AA_SET)
    if not s:
        return float("nan")
    pos = 0.0 if n_acetylated else 1.0 / (1.0 + 10.0 ** (ph - 9.69))
    neg = 0.0 if c_amidated else 1.0 / (1.0 + 10.0 ** (2.34 - ph))
    pos += s.count("K") / (1.0 + 10.0 ** (ph - 10.54))
    pos += s.count("R") / (1.0 + 10.0 ** (ph - 12.48))
    pos += s.count("H") / (1.0 + 10.0 ** (ph - 6.04))
    neg += s.count("D") / (1.0 + 10.0 ** (3.90 - ph))
    neg += s.count("E") / (1.0 + 10.0 ** (4.07 - ph))
    neg += s.count("C") / (1.0 + 10.0 ** (8.37 - ph))
    neg += s.count("Y") / (1.0 + 10.0 ** (10.46 - ph))
    return float(pos - neg)


def hydrophobic_moment(seq: str, angle_deg: float = 100.0, window: int = 11) -> tuple[float, float]:
    """Eisenberg mean and max-window hydrophobic moment (alpha=100 deg, beta=160 deg)."""
    s = "".join(ch for ch in str(seq).upper() if ch in EISENBERG_SCALE)
    n = len(s)
    if n == 0:
        return (float("nan"), float("nan"))
    h = np.array([EISENBERG_SCALE[ch] for ch in s], dtype=float)
    ang = np.deg2rad(angle_deg) * np.arange(n, dtype=float)
    cos_a = np.cos(ang)
    sin_a = np.sin(ang)
    full_mu = math.hypot(float(np.dot(h, cos_a)), float(np.dot(h, sin_a))) / n
    if n <= window:
        return (full_mu, full_mu)
    best = 0.0
    for i in range(n - window + 1):
        hs = h[i : i + window]
        cs = cos_a[i : i + window]
        sn = sin_a[i : i + window]
        val = math.hypot(float(np.dot(hs, cs)), float(np.dot(hs, sn))) / window
        if val > best:
            best = val
    return (float(full_mu), float(best))


def compute_peptide_descriptors(
    seq: str,
    c_amidated: bool = False,
    n_acetylated: bool = False,
) -> dict[str, float]:
    """Compute biophysical, amphipathic, compositional, and charge descriptors."""
    s = "".join(ch for ch in str(seq).upper() if ch in AA_SET)
    n = len(s)
    if n == 0:
        return {"seq_len": 0.0}
    mw = peptide_mol_weight_da(s, c_amidated=c_amidated, n_acetylated=n_acetylated)
    q_ph74 = net_charge_ph(s, ph=7.4, c_amidated=c_amidated, n_acetylated=n_acetylated)
    q_unmod = net_charge_ph(s, ph=7.4, c_amidated=False, n_acetylated=False)
    h_eis = float(np.mean([EISENBERG_SCALE[ch] for ch in s]))
    gravy = float(np.mean([KD_SCALE[ch] for ch in s]))
    boman = float(np.mean([BOMAN_SCALE[ch] for ch in s]))
    mu_h_full, mu_h_max11 = hydrophobic_moment(s, angle_deg=100.0, window=11)
    mu_b_full, _ = hydrophobic_moment(s, angle_deg=160.0, window=11)

    n_k = s.count("K")
    n_r = s.count("R")
    n_h = s.count("H")
    n_d = s.count("D")
    n_e = s.count("E")
    n_c = s.count("C")
    n_w = s.count("W")
    n_p = s.count("P")
    n_g = s.count("G")
    n_arom = s.count("F") + n_w + s.count("Y")
    n_hydro = sum(s.count(ch) for ch in "AILMFWV")
    aliph = 100.0 * (s.count("A") + 2.9 * s.count("V") + 3.9 * (s.count("I") + s.count("L"))) / n

    counts = np.array([s.count(ch) for ch in CANONICAL_AA], dtype=float)
    probs = counts / n
    nz = probs[probs > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))

    out: dict[str, float] = {
        "seq_len": float(n),
        "log_seq_len": float(math.log10(n)),
        "mw_da": mw,
        "net_charge_ph74": q_ph74,
        "net_charge_unmod": q_unmod,
        "charge_density": q_ph74 / n,
        "pos_frac": (n_k + n_r + n_h) / n,
        "neg_frac": (n_d + n_e) / n,
        "arg_lys_ratio": n_r / float(n_k + n_r) if (n_k + n_r) > 0 else 0.0,
        "eisenberg_hydro": h_eis,
        "gravy": gravy,
        "hydro_frac": n_hydro / n,
        "mu_h_alpha": mu_h_full,
        "mu_h_alpha_max11": mu_h_max11,
        "mu_h_beta": mu_b_full,
        "boman_index": boman,
        "aliphatic_index": aliph,
        "aromaticity": n_arom / n,
        "trp_frac": n_w / n,
        "pro_frac": n_p / n,
        "gly_frac": n_g / n,
        "cys_count": float(n_c),
        "cys_frac": n_c / n,
        "is_cys_rich_disulfide": 1.0 if (n_c >= 4 and n_c % 2 == 0) else 0.0,
        "shannon_entropy": entropy,
    }
    for idx, aa in enumerate(CANONICAL_AA):
        out[f"aa_{aa}"] = float(probs[idx])
    return out


# ---------------------------------------------------------------------------
# Exact Numba Levenshtein edit distance & Needleman-Wunsch sequence identity
# ---------------------------------------------------------------------------

@nb.njit(cache=False)
def levenshtein_bounded_numba(a1: np.ndarray, a2: np.ndarray, max_d: int) -> int:
    """Exact Levenshtein edit distance returning max_d + 1 if distance > max_d."""
    n = len(a1)
    m = len(a2)
    if abs(n - m) > max_d:
        return max_d + 1
    if n == 0:
        return m
    if m == 0:
        return n
    prev = np.empty(m + 1, dtype=np.int32)
    curr = np.empty(m + 1, dtype=np.int32)
    for j in range(m + 1):
        prev[j] = j
    for i in range(1, n + 1):
        curr[0] = i
        row_min = i
        ch1 = a1[i - 1]
        j_lo = max(1, i - max_d - 1)
        j_hi = min(m, i + max_d + 1)
        if j_lo > 1:
            curr[j_lo - 1] = max_d + 2
        for j in range(j_lo, j_hi + 1):
            cost = 0 if ch1 == a2[j - 1] else 1
            v = prev[j - 1] + cost
            v_del = prev[j] + 1
            v_ins = curr[j - 1] + 1
            if v_del < v:
                v = v_del
            if v_ins < v:
                v = v_ins
            curr[j] = v
            if v < row_min:
                row_min = v
        if j_hi < m:
            curr[j_hi + 1] = max_d + 2
        if row_min > max_d:
            return max_d + 1
        for j in range(m + 1):
            prev[j] = curr[j]
    return int(prev[m])


@nb.njit(cache=False)
def global_nw_identity_numba(a1: np.ndarray, a2: np.ndarray) -> float:
    """Strictly symmetric global Needleman-Wunsch identity = aligned_matches / max(len1, len2).

    Scoring: match = +2, mismatch = -1, linear gap = -2. Among all optimal-score
    global alignments, tie-breaking deterministically maximizes aligned matches,
    guaranteeing exact exchange symmetry: identity(A, B) == identity(B, A) for all A, B.
    """
    n = len(a1)
    m = len(a2)
    if n == 0 or m == 0:
        return 0.0
    max_len = n if n >= m else m
    prev_sc = np.empty(m + 1, dtype=np.int32)
    curr_sc = np.empty(m + 1, dtype=np.int32)
    prev_mt = np.empty(m + 1, dtype=np.int32)
    curr_mt = np.empty(m + 1, dtype=np.int32)
    for j in range(m + 1):
        prev_sc[j] = -2 * j
        prev_mt[j] = 0
    for i in range(1, n + 1):
        curr_sc[0] = -2 * i
        curr_mt[0] = 0
        ch1 = a1[i - 1]
        for j in range(1, m + 1):
            is_m = 1 if ch1 == a2[j - 1] else 0
            s_d = prev_sc[j - 1] + (2 if is_m else -1)
            m_d = prev_mt[j - 1] + is_m
            s_u = prev_sc[j] - 2
            m_u = prev_mt[j]
            s_l = curr_sc[j - 1] - 2
            m_l = curr_mt[j - 1]
            best_sc = s_d
            best_mt = m_d
            if s_u > best_sc or (s_u == best_sc and m_u > best_mt):
                best_sc = s_u
                best_mt = m_u
            if s_l > best_sc or (s_l == best_sc and m_l > best_mt):
                best_sc = s_l
                best_mt = m_l
            curr_sc[j] = best_sc
            curr_mt[j] = best_mt
        for j in range(m + 1):
            prev_sc[j] = curr_sc[j]
            prev_mt[j] = curr_mt[j]
    return float(prev_mt[m]) / float(max_len)


@nb.njit(parallel=True, cache=False)
def eval_edit_and_nw_pairs_numba(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    flat_seqs: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    max_d: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute bounded Levenshtein distance and exact global NW identity in parallel."""
    k = len(u_arr)
    dists = np.empty(k, dtype=np.int8)
    idents = np.empty(k, dtype=np.float32)
    for idx in nb.prange(k):
        u = u_arr[idx]
        v = v_arr[idx]
        s1 = flat_seqs[offsets[u] : offsets[u] + lengths[u]]
        s2 = flat_seqs[offsets[v] : offsets[v] + lengths[v]]
        dists[idx] = levenshtein_bounded_numba(s1, s2, max_d)
        idents[idx] = global_nw_identity_numba(s1, s2)
    return dists, idents


class UnionFind:
    """Disjoint-set union for deterministic single-linkage connected components."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]

    def labels(self, prefix: str = "CC") -> list[str]:
        roots = [self.find(i) for i in range(len(self.parent))]
        order: dict[int, int] = {}
        out: list[str] = []
        for r in roots:
            if r not in order:
                order[r] = len(order)
            out.append(f"{prefix}_{order[r]:05d}")
        return out


# ---------------------------------------------------------------------------
# Statistical inference, calibration, Pareto frontier & Empirical Bayes
# ---------------------------------------------------------------------------

def bh_fdr(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def holm_bonferroni(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, dtype=float)
    running_max = 0.0
    for i in range(n):
        val = min(1.0, ranked[i] * (n - i))
        running_max = max(running_max, val)
        adj[i] = running_max
    out = np.empty(n, dtype=float)
    out[order] = adj
    return out


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided (1 - alpha) Clopper-Pearson upper bound for Binomial(n, p)."""
    if n <= 0:
        return float("nan")
    if k >= n:
        return 1.0
    if k == 0:
        return float(1.0 - alpha ** (1.0 / n))
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided (1 - alpha) exact Clopper-Pearson binomial confidence interval."""
    if n <= 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return float("nan")
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def cluster_bootstrap_ci(
    df: pd.DataFrame,
    cluster_col: str,
    stat_fn: Callable[[pd.DataFrame], float],
    n_boot: int = 1000,
    seed: int = 20261130,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Nonparametric cluster bootstrap percentile CI with deterministic RNG.

    Uses fast NumPy index-array resampling (df.iloc[flat_idx]) instead of
    slow per-cluster pd.concat, ~100x faster and mathematically identical.
    """
    point = float(stat_fn(df))
    if len(df) == 0 or df[cluster_col].nunique() < 2:
        return {
            "point": point,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "se": float("nan"),
            "n_clusters": int(df[cluster_col].nunique()),
        }
    cl_codes, _ = pd.factorize(df[cluster_col], sort=True)
    n_cl = int(cl_codes.max()) + 1
    order = np.argsort(cl_codes, kind="mergesort")
    cl_sorted = cl_codes[order]
    splits = np.searchsorted(cl_sorted, np.arange(n_cl + 1))
    grp_idx = [order[splits[i] : splits[i + 1]] for i in range(n_cl)]

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    df_reset = df.reset_index(drop=True)
    for b in range(n_boot):
        draw = rng.integers(0, n_cl, size=n_cl)
        flat_idx = np.concatenate([grp_idx[i] for i in draw])
        boots[b] = float(stat_fn(df_reset.iloc[flat_idx]))
    valid = boots[np.isfinite(boots)]
    if len(valid) < 20:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan"), "n_clusters": n_cl}
    return {
        "point": point,
        "ci_low": float(np.percentile(valid, 100.0 * (alpha / 2.0))),
        "ci_high": float(np.percentile(valid, 100.0 * (1.0 - alpha / 2.0))),
        "se": float(np.std(valid, ddof=1)),
        "n_clusters": n_cl,
    }


def fast_cluster_bootstrap_mean_ci(
    vals: np.ndarray,
    clusters: np.ndarray,
    equal_cluster_weight: bool = False,
    n_boot: int = 1000,
    seed: int = 20261130,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Exact O(n_cl * n_boot) vectorized cluster-bootstrap CI for raw or cluster-equal mean."""
    v = np.asarray(vals, dtype=float)
    m_fin = np.isfinite(v)
    v = v[m_fin]
    cl = np.asarray(clusters)[m_fin]
    if len(v) == 0:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan"), "n_clusters": 0}
    cl_codes, _ = pd.factorize(cl, sort=True)
    n_cl = int(cl_codes.max()) + 1
    cl_n = np.bincount(cl_codes, minlength=n_cl).astype(float)
    cl_s = np.bincount(cl_codes, weights=v, minlength=n_cl)
    cl_m = cl_s / cl_n
    point = float(np.mean(cl_m)) if equal_cluster_weight else float(np.sum(cl_s) / np.sum(cl_n))
    if n_cl < 2:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan"), "n_clusters": n_cl}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_cl, size=(n_boot, n_cl))
    if equal_cluster_weight:
        boots = cl_m[draws].mean(axis=1)
    else:
        boots = cl_s[draws].sum(axis=1) / cl_n[draws].sum(axis=1)
    return {
        "point": point,
        "ci_low": float(np.percentile(boots, 100.0 * (alpha / 2.0))),
        "ci_high": float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0))),
        "se": float(np.std(boots, ddof=1)),
        "n_clusters": n_cl,
    }


def classify_interval_threshold(
    val_low: float,
    val_high: float,
    is_left_censored: int,
    is_right_censored: int,
    cutoff: float,
    is_approx: int = 0,
    right_strict: int = 1,
) -> float:
    """Strict interval-definite binary classification against `cutoff` (R8 + v4 boundary openness).

    Returns:
      1.0 (definite <= cutoff) ONLY if the entire measurement interval lies <= cutoff.
      0.0 (definite > cutoff)  ONLY if the entire measurement interval lies > cutoff.
      nan (indeterminate)      otherwise (e.g., MIC > 8 vs 16, HC50 >= 50 vs 50, or range 8-32 vs 16).
    """
    if not (math.isfinite(val_low) and math.isfinite(val_high)) or val_low <= 0 or val_high <= 0:
        return float("nan")
    if is_approx:
        return float("nan")
    if is_right_censored:
        # Strict '>' gives (val_low, +inf) -> definite > cutoff iff val_low >= cutoff.
        # Non-strict '>=' gives [val_low, +inf) -> definite > cutoff iff val_low > cutoff.
        if (val_low >= cutoff and right_strict) or (val_low > cutoff):
            return 0.0
        return float("nan")
    if is_left_censored:
        # Interval is (0, val_high) or (0, val_high] -> definite <= cutoff iff val_high <= cutoff.
        if val_high <= cutoff:
            return 1.0
        return float("nan")
    # Exact point or closed range [val_low, val_high]
    if val_high <= cutoff:
        return 1.0
    if val_low > cutoff:
        return 0.0
    return float("nan")


@nb.njit(cache=False)
def _exact_reranked_weighted_spearman_numba(
    gx: np.ndarray,
    gy: np.ndarray,
    n_gx: int,
    n_gy: int,
    cl_codes: np.ndarray,
    draws_mult: np.ndarray,
) -> np.ndarray:
    """Exact empirical reranked Spearman rho across cluster-bootstrap draws.

    For each draw b with cluster multiplicities draws_mult[b, c], computes exact
    average mid-ranks matching scipy.stats.spearmanr on the materialized resampled
    arrays to floating-point precision (< 1e-13) without re-sorting.
    """
    n_boot = draws_mult.shape[0]
    n_obs = len(gx)
    out = np.empty(n_boot, dtype=np.float64)
    cnt_x = np.empty(n_gx, dtype=np.float64)
    cnt_y = np.empty(n_gy, dtype=np.float64)
    rk_x = np.empty(n_gx, dtype=np.float64)
    rk_y = np.empty(n_gy, dtype=np.float64)

    for b in range(n_boot):
        for k in range(n_gx):
            cnt_x[k] = 0.0
        for k in range(n_gy):
            cnt_y[k] = 0.0
        n_tot = 0.0
        for i in range(n_obs):
            w = float(draws_mult[b, cl_codes[i]])
            if w > 0.0:
                cnt_x[gx[i]] += w
                cnt_y[gy[i]] += w
                n_tot += w
        if n_tot < 3.0:
            out[b] = np.nan
            continue
        cum = 0.0
        for k in range(n_gx):
            c = cnt_x[k]
            if c > 0.0:
                rk_x[k] = cum + 0.5 * (c + 1.0)
                cum += c
            else:
                rk_x[k] = 0.0
        cum = 0.0
        for k in range(n_gy):
            c = cnt_y[k]
            if c > 0.0:
                rk_y[k] = cum + 0.5 * (c + 1.0)
                cum += c
            else:
                rk_y[k] = 0.0
        mean_r = 0.5 * (n_tot + 1.0)
        sxx = 0.0
        syy = 0.0
        sxy = 0.0
        for i in range(n_obs):
            w = float(draws_mult[b, cl_codes[i]])
            if w > 0.0:
                dx = rk_x[gx[i]] - mean_r
                dy = rk_y[gy[i]] - mean_r
                sxx += w * dx * dx
                syy += w * dy * dy
                sxy += w * dx * dy
        if sxx > 1e-12 and syy > 1e-12:
            out[b] = sxy / math.sqrt(sxx * syy)
        else:
            out[b] = np.nan
    return out


def fast_cluster_bootstrap_spearman_ci(
    x: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261130,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Exact empirically reranked cluster-bootstrap CI for Spearman rank correlation."""
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    m_fin = np.isfinite(xv) & np.isfinite(yv)
    xv, yv, cl = xv[m_fin], yv[m_fin], np.asarray(clusters)[m_fin]
    if len(xv) < 5:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan"), "n_clusters": 0}
    pt = float(spearmanr(xv, yv).statistic)
    cl_codes, _ = pd.factorize(cl, sort=True)
    n_cl = int(cl_codes.max()) + 1
    if n_cl < 5:
        return {"point": pt, "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan"), "n_clusters": n_cl}
    _, gx = np.unique(xv, return_inverse=True)
    _, gy = np.unique(yv, return_inverse=True)
    n_gx = int(gx.max()) + 1
    n_gy = int(gy.max()) + 1
    rng = np.random.default_rng(seed)
    draws_mult = np.zeros((n_boot, n_cl), dtype=np.int32)
    for b in range(n_boot):
        draws_mult[b] = np.bincount(rng.integers(0, n_cl, size=n_cl), minlength=n_cl)
    boots = _exact_reranked_weighted_spearman_numba(
        gx.astype(np.int32), gy.astype(np.int32), n_gx, n_gy, cl_codes.astype(np.int32), draws_mult
    )
    valid = boots[np.isfinite(boots)]
    if len(valid) < 50:
        return {"point": pt, "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan"), "n_clusters": n_cl}
    return {
        "point": pt,
        "ci_low": float(np.percentile(valid, 100.0 * (alpha / 2.0))),
        "ci_high": float(np.percentile(valid, 100.0 * (1.0 - alpha / 2.0))),
        "se": float(np.std(valid, ddof=1)),
        "n_clusters": n_cl,
    }


def cluster_bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261130,
) -> tuple[float, float, float]:
    """Fast exact vectorized cluster-bootstrap 95% CI for AUROC."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=float)
    pt = float(roc_auc_score(y, p)) if len(np.unique(y)) >= 2 else float("nan")
    if not math.isfinite(pt):
        return (pt, float("nan"), float("nan"))
    cl_codes, _ = pd.factorize(clusters, sort=True)
    n_cl = int(cl_codes.max()) + 1
    if n_cl < 5:
        return (pt, float("nan"), float("nan"))

    order = np.argsort(p, kind="mergesort")
    y_s = y[order]
    p_s = p[order]
    cl_s = cl_codes[order]
    tie_starts = np.concatenate([[0], np.where(p_s[1:] != p_s[:-1])[0] + 1, [len(p_s)]])
    has_ties = len(tie_starts) - 1 < len(p_s)

    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_cl, size=n_cl), minlength=n_cl)
        w = counts[cl_s]
        wp = w * y_s
        wn = w - wp
        n_pos = int(wp.sum())
        n_neg = int(wn.sum())
        if n_pos == 0 or n_neg == 0:
            continue
        if not has_ties:
            cum_neg = np.cumsum(wn)
            auc_b = float(np.dot(wp, cum_neg)) / float(n_pos * n_neg)
        else:
            gp = np.add.reduceat(wp, tie_starts[:-1]).astype(float)
            gn = np.add.reduceat(wn, tie_starts[:-1]).astype(float)
            cum_neg_before = np.cumsum(gn) - gn
            auc_b = float(np.dot(gp, cum_neg_before + 0.5 * gn)) / float(n_pos * n_neg)
        boots.append(auc_b)
    if len(boots) < 50:
        return (pt, float("nan"), float("nan"))
    return (pt, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def cluster_bootstrap_regression_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261130,
) -> dict[str, float]:
    """Cluster-bootstrap 95% CIs for R^2, RMSE, and Spearman rho."""
    y = np.asarray(y_true, dtype=float)
    yhat = np.asarray(y_pred, dtype=float)
    pt_r2 = float(r2_score(y, yhat))
    pt_rmse = float(math.sqrt(np.mean((y - yhat) ** 2)))
    pt_rho = float(spearmanr(y, yhat).statistic)

    # Vectorized weighted cluster bootstrap (exact R^2 & Spearman via cluster multiplicities, ~25x faster!)
    cl_codes, _ = pd.factorize(clusters, sort=True)
    n_cl = int(cl_codes.max()) + 1
    if n_cl < 5:
        return {
            "r2": pt_r2, "r2_ci_low": float("nan"), "r2_ci_high": float("nan"),
            "rmse": pt_rmse, "spearman": pt_rho,
            "spearman_ci_low": float("nan"), "spearman_ci_high": float("nan"),
        }

    # Pre-aggregate per-cluster sufficient statistics for exact O(n_cl) R^2 bootstrap
    sq_err = (y - yhat) ** 2
    cl_n = np.bincount(cl_codes, minlength=n_cl).astype(float)
    cl_y = np.bincount(cl_codes, weights=y, minlength=n_cl)
    cl_y2 = np.bincount(cl_codes, weights=y * y, minlength=n_cl)
    cl_sse = np.bincount(cl_codes, weights=sq_err, minlength=n_cl)

    _, gy_u = np.unique(y, return_inverse=True)
    _, gp_u = np.unique(yhat, return_inverse=True)
    n_gy = int(gy_u.max()) + 1
    n_gp = int(gp_u.max()) + 1

    rng = np.random.default_rng(seed)
    draws_mult = np.zeros((n_boot, n_cl), dtype=np.int32)
    r2s = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        m_int = np.bincount(rng.integers(0, n_cl, size=n_cl), minlength=n_cl)
        draws_mult[b] = m_int
        m = m_int.astype(float)
        nb_tot = float(np.dot(m, cl_n))
        sy = float(np.dot(m, cl_y))
        sy2 = float(np.dot(m, cl_y2))
        sse = float(np.dot(m, cl_sse))
        sst = sy2 - (sy * sy) / nb_tot
        r2s[b] = 1.0 - sse / sst if sst > 1e-12 else float("nan")

    rhos = _exact_reranked_weighted_spearman_numba(
        gy_u.astype(np.int32), gp_u.astype(np.int32), n_gy, n_gp, cl_codes.astype(np.int32), draws_mult
    )
    return {
        "r2": pt_r2,
        "r2_ci_low": float(np.nanpercentile(r2s, 2.5)),
        "r2_ci_high": float(np.nanpercentile(r2s, 97.5)),
        "rmse": pt_rmse,
        "spearman": pt_rho,
        "spearman_ci_low": float(np.nanpercentile(rhos, 2.5)),
        "spearman_ci_high": float(np.nanpercentile(rhos, 97.5)),
    }


def pareto_frontier_mask(x_minimize: np.ndarray, y_maximize: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated points minimizing x (e.g. log10 MIC) and maximizing y (e.g. log10 HC50).

    Exact mathematical definition:
        point p is non-dominated iff there is NO point q such that
        x_q <= x_p AND y_q >= y_p AND (x_q < x_p OR y_q > y_p).
    Handles both equal-y/smaller-x dominance (rejected) and exact (x, y) ties (all kept).
    """
    x = np.asarray(x_minimize, dtype=float)
    y = np.asarray(y_maximize, dtype=float)
    n = len(x)
    mask = np.zeros(n, dtype=bool)
    valid = np.isfinite(x) & np.isfinite(y)
    idx_v = np.where(valid)[0]
    if len(idx_v) == 0:
        return mask
    # Sort ascending by x, tie-breaking descending by y
    order = idx_v[np.lexsort((-y[idx_v], x[idx_v]))]
    best_y = -np.inf
    last_x = np.nan
    for i in order:
        if y[i] > best_y + 1e-12:
            mask[i] = True
            best_y = y[i]
            last_x = x[i]
        elif abs(y[i] - best_y) <= 1e-12 and abs(x[i] - last_x) <= 1e-12:
            # Exact (x, y) tie with current frontier point -> neither dominates the other
            mask[i] = True
    return mask


def fit_beta_binomial_and_logit_normal_eb(
    k_arr: np.ndarray,
    n_arr: np.ndarray,
) -> dict[str, Any]:
    """Fit matched-estimand Beta-Binomial (MoM & MLE) and Logit-Normal (GH-31 MLE)
    Empirical-Bayes hierarchical models to binomial counts (k_i, n_i).

    Strictly distinguishes posterior-mean estimands from latent-prior estimands.
    """
    k = np.asarray(k_arr, dtype=float)
    n = np.asarray(n_arr, dtype=float)
    valid = (n >= 1) & np.isfinite(k) & np.isfinite(n)
    k, n = k[valid], n[valid]
    if len(k) < 3:
        return {"n_groups": int(len(k))}

    # 1. Beta-Binomial Method of Moments
    p_bar = float(np.sum(k) / np.sum(n))
    w = n / np.sum(n)
    p_hat = k / n
    s2 = float(np.sum(w * (p_hat - p_bar) ** 2))
    bin_var = p_bar * (1.0 - p_bar) * float(np.sum(w / n))
    denom = p_bar * (1.0 - p_bar) * (1.0 - float(np.sum(w / n)))
    rho_mom = max(1e-4, min(0.95, (s2 - bin_var) / denom)) if denom > 1e-12 else 0.05
    m_mom = (1.0 - rho_mom) / rho_mom
    a_mom = max(1e-3, p_bar * m_mom)
    b_mom = max(1e-3, (1.0 - p_bar) * m_mom)
    post_mom = (k + a_mom) / (n + a_mom + b_mom)

    # 2. Beta-Binomial MLE
    def _neg_ll_bb(params: np.ndarray) -> float:
        la, lb = params
        a, b = math.exp(la), math.exp(lb)
        ll = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + betaln(k + a, n - k + b) - betaln(a, b)
        return -float(np.sum(ll))

    res_bb = minimize(
        _neg_ll_bb,
        x0=np.array([math.log(max(a_mom, 0.1)), math.log(max(b_mom, 0.1))]),
        method="Nelder-Mead",
        options={"maxiter": 3000},
    )
    a_mle, b_mle = math.exp(float(res_bb.x[0])), math.exp(float(res_bb.x[1]))
    post_bb_mle = (k + a_mle) / (n + a_mle + b_mle)

    # 3. 31-node Gauss-Hermite Logit-Normal MLE
    gh_x, gh_w = roots_hermite(31)
    gh_w_norm = gh_w / math.sqrt(math.pi)

    def _neg_ll_ln(params: np.ndarray) -> float:
        mu, log_sig = params
        sig = math.exp(log_sig)
        z = mu + math.sqrt(2.0) * sig * gh_x  # (31,)
        p_grid = np.clip(expit(z), 1e-12, 1.0 - 1e-12)
        log_p = np.log(p_grid)[None, :]
        log_q = np.log(1.0 - p_grid)[None, :]
        # Log-sum-exp per group
        log_lik = k[:, None] * log_p + (n - k)[:, None] * log_q + np.log(gh_w_norm)[None, :]
        m_max = np.max(log_lik, axis=1, keepdims=True)
        ll_i = m_max[:, 0] + np.log(np.sum(np.exp(log_lik - m_max), axis=1))
        return -float(np.sum(ll_i))

    mu0 = math.log(max(p_bar, 1e-4) / max(1.0 - p_bar, 1e-4))
    res_ln = minimize(_neg_ll_ln, x0=np.array([mu0, 0.0]), method="Nelder-Mead", options={"maxiter": 3000})
    mu_ln, sig_ln = float(res_ln.x[0]), math.exp(float(res_ln.x[1]))

    # Posterior means under Logit-Normal
    z_g = mu_ln + math.sqrt(2.0) * sig_ln * gh_x
    p_grid = np.clip(expit(z_g), 1e-12, 1.0 - 1e-12)
    log_lik = k[:, None] * np.log(p_grid)[None, :] + (n - k)[:, None] * np.log(1.0 - p_grid)[None, :] + np.log(gh_w_norm)[None, :]
    m_max = np.max(log_lik, axis=1, keepdims=True)
    wts = np.exp(log_lik - m_max)
    wts /= np.sum(wts, axis=1, keepdims=True)
    post_ln = np.sum(wts * p_grid[None, :], axis=1)

    return {
        "n_groups": int(len(k)),
        "global_rate": round(p_bar, 6),
        "bb_mom_alpha": round(a_mom, 6),
        "bb_mom_beta": round(b_mom, 6),
        "bb_mom_M": round(a_mom + b_mom, 6),
        "bb_mle_alpha": round(a_mle, 6),
        "bb_mle_beta": round(b_mle, 6),
        "bb_mle_M": round(a_mle + b_mle, 6),
        "ln_mle_mu": round(mu_ln, 6),
        "ln_mle_sigma": round(sig_ln, 6),
        "post_mom_mean": round(float(np.mean(post_mom)), 6),
        "post_bb_mle_mean": round(float(np.mean(post_bb_mle)), 6),
        "post_ln_mle_mean": round(float(np.mean(post_ln)), 6),
        "post_mom_arr": post_mom,
        "post_bb_mle_arr": post_bb_mle,
        "post_ln_mle_arr": post_ln,
    }


# ---------------------------------------------------------------------------
# Portable Frozen Cross-Validation Fold Loader (Checksum + Group-Leakage Checked)
# ---------------------------------------------------------------------------

_FROZEN_FOLD_CACHE: dict[str, pd.DataFrame] = {}


def load_frozen_cv_folds(
    protocol_dir: Path,
    split_key: str,
    sample_keys: list[str],
    groups: np.ndarray | None,
    fallback_builder: Callable[[], list[tuple[np.ndarray, np.ndarray]]],
    n_splits: int = 5,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], bool]:
    """Load exact frozen CV fold assignments from protocol/frozen_cv_folds.parquet.

    Validates:
      1. SHA-256 checksum of frozen_cv_folds.parquet against frozen_cv_folds_manifest.json.
      2. Exact 1-to-1 sample_key alignment (identical sample set and row count).
      3. Zero cross-fold group leakage whenever `groups` is provided.
    Returns (folds, used_frozen). Falls back to `fallback_builder()` only when no
    frozen manifest exists yet (initial bootstrap).
    """
    pq_path = protocol_dir / "frozen_cv_folds.parquet"
    man_path = protocol_dir / "frozen_cv_folds_manifest.json"
    if not (pq_path.exists() and man_path.exists()):
        return fallback_builder(), False

    cache_k = str(pq_path.resolve())
    if cache_k not in _FROZEN_FOLD_CACHE:
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        actual_sha = hashlib.sha256(pq_path.read_bytes()).hexdigest()
        expected_sha = manifest.get("frozen_cv_folds_parquet_sha256", "")
        if actual_sha != expected_sha:
            raise ValueError(
                f"Frozen CV fold checksum mismatch: actual={actual_sha} != expected={expected_sha}"
            )
        _FROZEN_FOLD_CACHE[cache_k] = pd.read_parquet(pq_path)

    full_df = _FROZEN_FOLD_CACHE[cache_k]
    sub = full_df.loc[full_df["split_key"] == split_key]
    if len(sub) == 0:
        return fallback_builder(), False

    if len(sub) != len(sample_keys):
        raise ValueError(
            f"Frozen fold row count mismatch for {split_key}: manifest={len(sub)} vs runtime={len(sample_keys)}"
        )

    key_to_fold = dict(zip(sub["sample_key"].tolist(), sub["fold_id"].to_numpy(dtype=np.int32).tolist()))
    if len(key_to_fold) != len(sample_keys):
        raise ValueError(f"Duplicate sample_keys in frozen fold manifest for {split_key}")

    fold_ids = np.empty(len(sample_keys), dtype=np.int32)
    for i, sk in enumerate(sample_keys):
        if sk not in key_to_fold:
            raise ValueError(f"Missing sample_key '{sk}' in frozen fold manifest for {split_key}")
        fold_ids[i] = key_to_fold[sk]

    if groups is not None:
        # Strict group-isolation invariant: every group belongs to strictly one fold!
        grp_fold: dict[Any, int] = {}
        for g_val, f_id in zip(groups.tolist(), fold_ids.tolist()):
            prev = grp_fold.get(g_val)
            if prev is None:
                grp_fold[g_val] = f_id
            elif prev != f_id:
                raise ValueError(
                    f"Group leakage detected in frozen fold {split_key}: group '{g_val}' spans folds {prev} and {f_id}"
                )

    all_idx = np.arange(len(sample_keys), dtype=np.int64)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fi in range(n_splits):
        te_mask = fold_ids == fi
        te_idx = all_idx[te_mask]
        tr_idx = all_idx[~te_mask]
        if len(te_idx) == 0 or len(tr_idx) == 0:
            raise ValueError(f"Empty fold {fi} in frozen manifest for {split_key}")
        folds.append((tr_idx, te_idx))
    return folds, True
