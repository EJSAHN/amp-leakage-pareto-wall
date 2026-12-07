"""Unit & scientific regression test suite for the AMP sequence-analog leakage,
cross-kingdom transfer, potency-selectivity landscape, and assay-missingness pipeline.

Covers core biophysical, parsing, alignment, and statistical invariants:
  1. MW & ug/mL -> uM conversions
  2. Biophysical descriptors & defensin cysteine counts
  3. Strictly symmetric global NW identity (including exact counterexample A/B exchange) & multiset bounds
  4. Strict hemolysis endpoint separation, comparators, paired-list parsing, & explicit-negative rescue
  5. Bibliographic publication-year parsing (rejecting page/article numbers) & per-assay [Ref.PMID] dating
  6. Reference-species self-exclusion in species-to-group transfer (E. coli-only counterexample returns [])
  7. Strict interval-definite censoring classification (MIC > 8 vs 16 -> NaN indeterminate)
  8. Direct d_Lev == 1 edge neighbors vs transitive ED1 connected components (AAAA -> AAAK -> AAKK)
  9. Chemical-entity key separation (Free vs Amidated, L vs D stereochemistry)
 10. Exact empirically reranked Spearman cluster bootstrap matching brute-force scipy.stats.spearmanr
 11. Pareto frontier, Clopper-Pearson bounds, matched-estimand EB, BH-FDR, Holm-Bonferroni, & split causality
"""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CODE_DIR = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))

from amp_stats_lib import (
    CANONICAL_AA,
    UnionFind,
    _exact_reranked_weighted_spearman_numba,
    bh_fdr,
    classify_interval_threshold,
    clopper_pearson_ci,
    clopper_pearson_upper,
    cluster_bootstrap_auroc_ci,
    compute_peptide_descriptors,
    convert_conc_to_uM,
    expected_calibration_error,
    fit_beta_binomial_and_logit_normal_eb,
    global_nw_identity_numba,
    holm_bonferroni,
    hydrophobic_moment,
    levenshtein_bounded_numba,
    pareto_frontier_mask,
    peptide_mol_weight_da,
)


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, CODE_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


curate_amp = _load_mod("curate_amp", "02_curate_amp_corpora.py")
analysis2_mod = _load_mod("analysis2_mod", "04_analysis2_cross_kingdom.py")
analysis3_mod = _load_mod("analysis3_mod", "05_analysis3_pareto_toxicity.py")


class TestAmpPipeline(unittest.TestCase):
    def test_mw_and_unit_conversion_ugml_to_uM(self) -> None:
        mag2 = "GIGKFLHSAKKFGKAFVGEIMNS"
        mw_free = peptide_mol_weight_da(mag2, c_amidated=False, n_acetylated=False)
        mw_amid = peptide_mol_weight_da(mag2, c_amidated=True, n_acetylated=False)
        mw_acet = peptide_mol_weight_da(mag2, c_amidated=False, n_acetylated=True)
        self.assertGreater(mw_free, 2460.0)
        self.assertLess(mw_free, 2475.0)
        self.assertAlmostEqual(mw_free - mw_amid, 0.98402, places=4)
        self.assertAlmostEqual(mw_acet - mw_free, 42.0367, places=4)

        val_uM, fam = convert_conc_to_uM(100.0, "μg/mL", 2500.0)
        self.assertAlmostEqual(val_uM, 40.0, places=6)
        self.assertEqual(fam, "ug/mL")
        self.assertAlmostEqual(convert_conc_to_uM(500.0, "nM", 2500.0)[0], 0.5, places=6)
        self.assertAlmostEqual(convert_conc_to_uM(0.2, "mM", 2500.0)[0], 200.0, places=6)
        val_bad, fam_bad = convert_conc_to_uM(10.0, "arbitrary_units", 2500.0)
        self.assertTrue(math.isnan(val_bad))
        self.assertEqual(fam_bad, "unknown")

    def test_biophysical_descriptors_charge_amphipathicity_and_defensin(self) -> None:
        helix = "KLAKLAKKLAKLAK"
        d_free = compute_peptide_descriptors(helix, c_amidated=False)
        d_amid = compute_peptide_descriptors(helix, c_amidated=True)
        self.assertGreater(d_free["net_charge_ph74"], 5.5)
        self.assertAlmostEqual(d_amid["net_charge_ph74"] - d_free["net_charge_ph74"], 1.0, places=2)
        mu_a, _ = hydrophobic_moment(helix, angle_deg=100.0)
        self.assertGreater(mu_a, 0.45)

        anionic = "DEDEDEDEDEDEDE"
        d_an = compute_peptide_descriptors(anionic)
        self.assertLess(d_an["net_charge_ph74"], -12.0)
        self.assertGreater(d_an["boman_index"], 5.0)

        defensin = "QKLCERPSGTWSGVCGNNNACKNQCINLEKARHGSCNYVFPAHKCICYFPC"
        d_def = compute_peptide_descriptors(defensin)
        self.assertEqual(d_def["cys_count"], 8.0)
        self.assertEqual(d_def["is_cys_rich_disulfide"], 1.0)

    def test_strictly_symmetric_nw_identity_and_multiset_bounds(self) -> None:
        aa_idx = {ch: i for i, ch in enumerate(CANONICAL_AA)}
        enc = lambda s: np.array([aa_idx[ch] for ch in s], dtype=np.uint8)

        # counterexamples: MUST satisfy identity(A, B) == identity(B, A)
        for seq_a, seq_b in [
            ("AKKVFKRLEKLFSKIQNWK", "IKKILSKIKKWWK"),
            ("GIVDFAKKVVGGIRNALGI", "GVIKSVLKGVAKTVALGML"),
        ]:
            id_ab = global_nw_identity_numba(enc(seq_a), enc(seq_b))
            id_ba = global_nw_identity_numba(enc(seq_b), enc(seq_a))
            self.assertAlmostEqual(id_ab, id_ba, places=12)
            self.assertAlmostEqual(id_ab, 8.0 / 19.0, places=6)

        s0 = "GIGKFLHSAKKFGKAFVGEIMNS"
        s1 = "GIGKFLHSAKKFGKAFVGEIMNA"
        self.assertEqual(levenshtein_bounded_numba(enc(s0), enc(s1), 3), 1)
        self.assertAlmostEqual(global_nw_identity_numba(enc(s0), enc(s1)), 22.0 / 23.0, places=5)

        rng = np.random.default_rng(2026)
        for _ in range(300):
            l1 = int(rng.integers(8, 25))
            l2 = int(rng.integers(8, 25))
            a1 = rng.integers(0, 20, size=l1, dtype=np.uint8)
            a2 = rng.integers(0, 20, size=l2, dtype=np.uint8)
            # Exact exchange symmetry on every random pair
            nw_ab = global_nw_identity_numba(a1, a2)
            nw_ba = global_nw_identity_numba(a2, a1)
            self.assertAlmostEqual(nw_ab, nw_ba, places=12)
            # Multiset pruning bounds remain exact zero-false-negative
            c1 = np.bincount(a1, minlength=20)
            c2 = np.bincount(a2, minlength=20)
            dp = int(np.maximum(0, c1 - c2).sum())
            dm = int(np.maximum(0, c2 - c1).sum())
            self.assertGreaterEqual(levenshtein_bounded_numba(a1, a2, max(l1, l2)), max(dp, dm))
            self.assertLessEqual(nw_ab, float(np.minimum(c1, c2).sum()) / float(max(l1, l2)) + 1e-6)

    def test_strict_hemolysis_endpoint_and_negative_rescue(self) -> None:
        # True no-information sentinels remain untested
        for s in [
            "No hemolysis information or data found in the reference(s) presented in this entry",
            "[Ref:22029824] Not found in the literature",
            "Not available",
            "ND",
        ]:
            h = curate_amp.parse_hemolysis_entry(s, 2500.0)
            self.assertEqual(h["hem_tested"], 0, msg=s)
            self.assertTrue(math.isnan(h["hem_binary_hc50_50uM"]))

        # Observed negative findings MUST be rescued as tested=1 (NOT missing)
        h_neg = curate_amp.parse_hemolysis_entry("Sheep erythrocytes: No hemolysis up tp 500 µg/ml", 2500.0)
        self.assertEqual(h_neg["hem_tested"], 1)
        self.assertEqual(h_neg["hem_binary_hc50_50uM"], 0.0)  # 500 ug/mL = 200 uM >= 50 uM

        h_neg_low = curate_amp.parse_hemolysis_entry("No hemolysis below 20 uM", 2500.0)
        self.assertEqual(h_neg_low["hem_tested"], 1)
        self.assertTrue(math.isnan(h_neg_low["hem_binary_hc50_50uM"]))  # 20 < 50 -> indeterminate

        c_lc = curate_amp.parse_cytotoxicity_entry(
            "[Ref.27058430]no cytotoxicity against human lymphocytes in concentrations ranging from 0.066 to 8.5μmol/L and its LC50=67.8μmol/L",
            2500.0,
        )
        self.assertEqual(c_lc["cyt_tested"], 1)
        self.assertAlmostEqual(c_lc["cyt_cc50_uM"], 67.8, places=3)

        # counterexamples:
        # DRAMP04011: 25% at 50 uM, 50% at 100 uM -> HC50=100 uM -> binary 0.0 (NOT 1.0)
        h04011 = curate_amp.parse_hemolysis_entry("[Ref.17128968]25% hemolytic at 50 μM, 50% hemolytic activity at 100 μM against rat red blood cells", 2500.0)
        self.assertEqual(h04011["hem_state"], "Tested_Strict_HC50")
        self.assertAlmostEqual(h04011["hem_strict_hc50_uM"], 100.0, places=3)
        self.assertEqual(h04011["hem_binary_hc50_50uM"], 0.0)

        # DRAMP31914: 50% Hemolysis > 64 uM -> HC50 > 64 uM -> binary 0.0 (NOT 1.0)
        h31914 = curate_amp.parse_hemolysis_entry("Human erythrocytes: 50% Hemolysis>64µM", 2500.0)
        self.assertEqual(h31914["hem_state"], "Tested_Strict_HC50")
        self.assertEqual(h31914["hem_strict_hc50_right_censored"], 1)
        self.assertEqual(h31914["hem_binary_hc50_50uM"], 0.0)

        # DRAMP02427: paired list 2.9% & 75% at 12.5 uM & 100 uM -> HC50 in (12.5, 100) -> NaN indeterminate
        h02427 = curate_amp.parse_hemolysis_entry("[Ref.21504572] It has 2.9% and 75% hemolysis at concentrations of 12.5 μM and 100 μM against human erythrocytes .", 2500.0)
        self.assertTrue(math.isnan(h02427["hem_binary_hc50_50uM"]))

        # DRAMP21337: 50% hemolysis at 75 uM -> binary 0.0 (NOT 1.0)
        h21337 = curate_amp.parse_hemolysis_entry("[Ref.31226350] 50% hemolysis at 75 μM for human red blood cells", 2500.0)
        self.assertEqual(h21337["hem_binary_hc50_50uM"], 0.0)

        # MHC=20 uM, HC10=20 uM, <20% at 40 uM, >10% at 100 uM, dose-free "non-hemolytic" -> ALL NaN for HC50<=50
        for amb in ["MHC=20 uM", "HC10=20 uM", "<20% Hemolysis = 40 uM", ">10% hemolysis at 100 uM", "non-hemolytic"]:
            ha = curate_amp.parse_hemolysis_entry(amb, 2500.0)
            self.assertEqual(ha["hem_tested"], 1, msg=amb)
            self.assertTrue(math.isnan(ha["hem_binary_hc50_50uM"]), msg=f"Expected NaN for '{amb}', got {ha['hem_binary_hc50_50uM']}")
            self.assertTrue(math.isnan(ha["hem_strict_hc50_uM"]), msg=f"MHC/pct must NOT populate strict HC50 for '{amb}'")

        # Unicode subscript HC₅₀>100 uM -> Strict HC50, binary 0.0
        h_sub = curate_amp.parse_hemolysis_entry("[Ref.22853877]Uninfected red blood cells (HC₅₀>50 μM)", 2500.0)
        self.assertEqual(h_sub["hem_state"], "Tested_Strict_HC50")
        self.assertEqual(h_sub["hem_binary_hc50_50uM"], 0.0)

    def test_bibliographic_year_and_per_assay_pmid_dating(self) -> None:
        # Page/article numbers MUST NOT be mistaken for publication years
        self.assertEqual(curate_amp.parse_single_ref_year("Parasitol Res. 2019 Jun;118(6):1993-1998."), 2019.0)
        self.assertEqual(curate_amp.parse_single_ref_year("Cells. 2020 Aug 29;9(9):1989."), 2020.0)
        self.assertEqual(curate_amp.parse_single_ref_year("Biochemistry 2006; 45: 14285-14297."), 2006.0)

        # DRAMP29092: mixed 2020 fungal ref + 2015 bacterial ref -> per-assay years separated cleanly
        rmap = curate_amp.parse_dramp_reference_map(
            "32731574##26028561",
            "Antibiotics (Basel). 2020 Jul 28;9(8):454.##Biochem Biophys Res Commun. 2015 Jul 31;463(3):322-8.",
        )
        self.assertEqual(rmap["pub_year_spans_2018"], 1)
        self.assertEqual(rmap["pmid_to_year"]["32731574"], 2020)
        self.assertEqual(rmap["pmid_to_year"]["26028561"], 2015)
        assays = curate_amp.parse_dramp_target_assays(
            "DRAMP29092", "FKRLKKLISWIKRKRQQ", 2200.0,
            "[Ref.32731574]Yeast: C. albicans (MIC = 16 μM)##[Ref.26028561]Bacteria: E. coli (MIC = 1.0 μM)",
            ref_info=rmap,
        )
        by_sp = {a["target_species"]: a for a in assays}
        self.assertEqual(by_sp["Candida albicans"]["assay_pub_year"], 2020.0)
        self.assertEqual(by_sp["Escherichia coli"]["assay_pub_year"], 2015.0)

    def test_reference_species_self_exclusion(self) -> None:
        # Synthetic dataset with 20 sequences tested ONLY on E. coli -> MUST produce NO Gram-negative transfer row
        df_ecoli_only = pd.DataFrame({
            "chem_entity_key": [f"SEQ{i:02d}|C:Free|N:Free|S:L_only|T:Linear" for i in range(20)],
            "sequence": [f"KLAKLAKKLAKL{i:02d}" for i in range(20)],
            "target_species": ["Escherichia coli"] * 20,
            "target_group": ["Gram_Negative_Bacteria"] * 20,
            "log10_mic_uM": np.linspace(-0.5, 1.0, 20),
            "cc80_cluster": [f"CC_{i:02d}" for i in range(20)],
            "hc50_cluster": [f"HC_{i:02d}" for i in range(20)],
            "is_c_amidated": [0] * 20,
        })
        out = analysis2_mod.compute_paired_transfer(
            df_ecoli_only, "target_species", "Escherichia coli",
            "target_group", ["Gram_Negative_Bacteria"], "SYNTH_TEST",
            entity_col="chem_entity_key",
        )
        self.assertEqual(len(out), 0, "E. coli-only cohort must NEVER self-match into Gram_Negative_Bacteria")

    def test_interval_definite_censoring_and_taxonomy(self) -> None:
        # MIC > 8 vs 16 uM MUST be indeterminate (NaN), NOT 2x-substituted into <=16
        self.assertTrue(math.isnan(classify_interval_threshold(8.0, 8.0, is_left_censored=0, is_right_censored=1, cutoff=16.0)))
        self.assertEqual(classify_interval_threshold(16.0, 16.0, is_left_censored=0, is_right_censored=1, cutoff=16.0), 0.0)
        self.assertEqual(classify_interval_threshold(8.0, 8.0, is_left_censored=1, is_right_censored=0, cutoff=16.0), 1.0)
        # Range 8-32 spanning 16 -> indeterminate
        self.assertTrue(math.isnan(classify_interval_threshold(8.0, 32.0, is_left_censored=0, is_right_censored=0, cutoff=16.0)))
        # Approximate ~16 -> indeterminate
        self.assertTrue(math.isnan(classify_interval_threshold(16.0, 16.0, is_left_censored=0, is_right_censored=0, cutoff=16.0, is_approx=1)))
        # Interval-definite MIC bin for >8 -> Indeterminate
        self.assertEqual(analysis3_mod.assign_interval_definite_mic_bin(8.0, 8.0, 0, 1, 0), "Indeterminate")
        self.assertEqual(analysis3_mod.assign_interval_definite_mic_bin(64.0, 64.0, 0, 1, 0), ">64 uM (Weak)")
        # Taxonomy separation: Neurospora crassa is NOT a plant pathogen; Phytophthora is Oomycete
        self.assertEqual(curate_amp.classify_target_organism("Neurospora crassa")[1], "Fungi_Filamentous_Model_Saprophyte")
        self.assertEqual(curate_amp.target_kingdom(curate_amp.classify_target_organism("Phytophthora infestans")[1]), "Oomycete")

    def test_direct_ed1_vs_transitive_component_and_chem_key(self) -> None:
        # AAAA -> AAAK -> AAKK: AAAA and AAKK are in the same ED1 component, but d_Lev(AAAA, AAKK) == 2 (NOT direct ED1)
        aa_idx = {ch: i for i, ch in enumerate(CANONICAL_AA)}
        enc = lambda s: np.array([aa_idx[ch] for ch in s], dtype=np.uint8)
        seqs = ["AAAA", "AAAK", "AAKK"]
        uf = UnionFind(3)
        direct_adj = {0: set(), 1: set(), 2: set()}
        for i in range(3):
            for j in range(i + 1, 3):
                if levenshtein_bounded_numba(enc(seqs[i]), enc(seqs[j]), 3) <= 1:
                    uf.union(i, j)
                    direct_adj[i].add(j)
                    direct_adj[j].add(i)
        self.assertEqual(uf.find(0), uf.find(2))      # Same transitive ED1 component
        self.assertNotIn(2, direct_adj[0])            # NOT a direct single-edit neighbor

        # chemical-entity key distinguishes Free vs Amidated and L vs D
        k1 = curate_amp.make_chem_entity_key("KLAKLAK", "Free", "Free", "L_only", "Linear")
        k2 = curate_amp.make_chem_entity_key("KLAKLAK", "Amidated", "Free", "L_only", "Linear")
        k3 = curate_amp.make_chem_entity_key("KLAKLAK", "Free", "Free", "D_or_Mixed", "Linear")
        self.assertEqual(len({k1, k2, k3}), 3)

    def test_exact_reranked_weighted_spearman_matches_scipy(self) -> None:
        # Verify Numba exact reranked Spearman matches brute-force materialized scipy.stats.spearmanr with ties
        rng = np.random.default_rng(42)
        x = rng.choice([1.0, 2.0, 2.0, 3.5, 5.0, 8.0], size=40)
        y = x * 0.7 + rng.choice([-1.0, 0.0, 0.0, 1.5], size=40)
        cl = np.repeat(np.arange(10, dtype=np.int32), 4)
        _, gx = np.unique(x, return_inverse=True)
        _, gy = np.unique(y, return_inverse=True)
        draws = np.zeros((25, 10), dtype=np.int32)
        for b in range(25):
            draws[b] = np.bincount(rng.integers(0, 10, size=10), minlength=10)
        fast_out = _exact_reranked_weighted_spearman_numba(
            gx.astype(np.int32), gy.astype(np.int32), int(gx.max()) + 1, int(gy.max()) + 1, cl, draws
        )
        for b in range(25):
            xs_mat, ys_mat = [], []
            for i in range(len(x)):
                w = int(draws[b, cl[i]])
                if w > 0:
                    xs_mat.extend([x[i]] * w)
                    ys_mat.extend([y[i]] * w)
            ref = float(spearmanr(xs_mat, ys_mat).statistic)
            self.assertAlmostEqual(float(fast_out[b]), ref, places=12)

    def test_pareto_eb_power_and_split_causality(self) -> None:
        x = np.array([0.0, 0.5, 0.5, 1.0, 1.5])
        y = np.array([1.0, 1.5, 0.8, 2.0, 1.8])
        self.assertEqual(pareto_frontier_mask(x, y).tolist(), [True, True, False, True, False])
        self.assertLess(clopper_pearson_upper(0, 59, alpha=0.05), 0.05)
        self.assertGreater(clopper_pearson_upper(0, 58, alpha=0.05), 0.05)
        lo, hi = clopper_pearson_ci(5, 10, alpha=0.05)
        self.assertTrue(lo < 0.5 < hi)

        k_arr = np.array([0, 1, 2, 5, 8, 10, 0, 3, 6, 9], dtype=float)
        n_arr = np.array([10, 10, 10, 10, 10, 10, 5, 10, 10, 10], dtype=float)
        eb = fit_beta_binomial_and_logit_normal_eb(k_arr, n_arr)
        self.assertAlmostEqual(eb["post_mom_mean"], eb["post_bb_mle_mean"], delta=0.08)

        q = bh_fdr([0.001, 0.02, 0.4])
        h = holm_bonferroni([0.001, 0.02, 0.4])
        self.assertTrue(q[0] <= q[1] <= q[2])
        self.assertTrue(h[0] <= h[1] <= h[2])
        self.assertAlmostEqual(expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0])), 0.0, places=8)

        # Origin taxonomy precedence & GRAMPA scale
        self.assertEqual(curate_amp.classify_origin("European midwife toad (Alytes obstetricans)"), "Amphibian")
        self.assertEqual(curate_amp.classify_origin("Arabidopsis thaliana (Mouse-ear cress)"), "Plant")
        self.assertAlmostEqual(10.0 ** (-0.397940), 0.40, places=3)

    def test_pareto_frontier_equality_dominance_and_exact_ties(self) -> None:
        # Exact Pareto condition: p non-dominated iff NOT EXISTS q with x_q<=x_p, y_q>=y_p, (x_q<x_p or y_q>y_p)
        # (1.0, 100) strictly dominates (2.0, 100) [equal y, smaller x] and (1.0, 50) [equal x, larger y];
        # exact tie (1.0, 100) and (1.0, 100) are mutually non-dominated (both True)
        x = np.array([1.0, 2.0, 1.0, 1.0, 3.0, 3.0])
        y = np.array([100.0, 100.0, 50.0, 100.0, 200.0, 150.0])
        mask = pareto_frontier_mask(x, y)
        # Brute-force mathematical definition check
        expected = []
        for i in range(len(x)):
            dom = any(
                (x[j] <= x[i]) and (y[j] >= y[i]) and ((x[j] < x[i]) or (y[j] > y[i]))
                for j in range(len(x))
            )
            expected.append(not dom)
        self.assertEqual(mask.tolist(), expected)
        self.assertEqual(mask.tolist(), [True, False, False, True, True, False])

    def test_hemolytik1046_and_strict_comparator_boundaries(self) -> None:
        # 1. Exact Hemolytik1046 counterexample: contradictory parenthetical "(non-hemolytic)" after 60.8% at 100 uM
        # MUST remain indeterminate (NaN), NOT negative (0)
        h1046 = curate_amp.parse_hemolysis_entry(
            "60.8% hemolysis at 100μM ; 60.8% hemolysis at 100μM (non-hemolytic)", mw_da=3000.0
        )
        self.assertTrue(math.isnan(h1046["hem_binary_hc50_50uM"]), f"Hemolytik1046 must be indeterminate, got {h1046}")
        self.assertTrue(math.isnan(h1046["hem_nonhem_bound_uM"]))
        # Genuine "~0% hemolysis at 200uM (non-hemolytic)" MUST stay definite 0
        h2195 = curate_amp.parse_hemolysis_entry(
            "~0% hemolysis at 200μM (non-hemolytic) ; ~0% hemolysis at 200μM (non-hemolytic)", mw_da=1200.0
        )
        self.assertEqual(h2195["hem_binary_hc50_50uM"], 0.0)

        # 2. Strict '>' vs non-strict '>=' at the exact cutoff (50 uM / 16 uM):
        # HC50 >= 50 uM allows HC50 == 50 -> indeterminate; HC50 > 50 uM -> definite 0
        self.assertTrue(math.isnan(classify_interval_threshold(50.0, 50.0, 0, 1, 50.0, right_strict=0)))
        self.assertEqual(classify_interval_threshold(50.0, 50.0, 0, 1, 50.0, right_strict=1), 0.0)
        self.assertEqual(classify_interval_threshold(64.0, 64.0, 0, 1, 50.0, right_strict=0), 0.0)
        h_ge50 = curate_amp.parse_hemolysis_entry("HC50 >= 50 uM", mw_da=2000.0)
        h_gt50 = curate_amp.parse_hemolysis_entry("HC50 > 50 uM", mw_da=2000.0)
        self.assertTrue(math.isnan(h_ge50["hem_binary_hc50_50uM"]))
        self.assertEqual(h_gt50["hem_binary_hc50_50uM"], 0.0)

        # 3. "No hemolysis below 50 uM" does NOT observe 50 uM -> indeterminate; "up to 50 uM" -> definite 0
        h_below50 = curate_amp.parse_hemolysis_entry("No hemolysis below 50 uM", mw_da=2000.0)
        h_upto50 = curate_amp.parse_hemolysis_entry("No hemolysis up to 50 uM", mw_da=2000.0)
        h_below100 = curate_amp.parse_hemolysis_entry("No hemolysis below 100 uM", mw_da=2000.0)
        self.assertTrue(math.isnan(h_below50["hem_binary_hc50_50uM"]))
        self.assertEqual(h_upto50["hem_binary_hc50_50uM"], 0.0)
        self.assertEqual(h_below100["hem_binary_hc50_50uM"], 0.0)

        # 4. Paired percentage list with leading comparator MUST NOT drop '<' or '<=' to produce false positive 1
        h_pair_lt = curate_amp.parse_hemolysis_entry(
            "<50% and 75% hemolysis at concentrations of 50 uM and 100 uM", mw_da=2000.0
        )
        h_pair_le = curate_amp.parse_hemolysis_entry(
            "<=50% and 75% hemolysis at concentrations of 50 uM and 100 uM", mw_da=2000.0
        )
        self.assertNotEqual(h_pair_lt["hem_binary_hc50_50uM"], 1.0)
        self.assertEqual(h_pair_lt["hem_binary_hc50_50uM"], 0.0)
        self.assertTrue(math.isnan(h_pair_le["hem_binary_hc50_50uM"]))

    def test_grampa_unknown_mod_source_and_distinct_species_taxonomy(self) -> None:
        # K. oxytoca and A. calcoaceticus MUST stay distinct species within Gram_Negative_Bacteria
        sp_ko, grp_ko = curate_amp.classify_target_organism("K. oxytoca")
        sp_ac, grp_ac = curate_amp.classify_target_organism("A. calcoaceticus")
        self.assertEqual((sp_ko, grp_ko), ("Klebsiella oxytoca", "Gram_Negative_Bacteria"))
        self.assertEqual((sp_ac, grp_ac), ("Acinetobacter calcoaceticus", "Gram_Negative_Bacteria"))
        # YADAMP rows with datasource_has_modifications == False must map to Unannotated, NOT Free/L_only/Linear
        g_cur_path = Path(__file__).resolve().parents[1] / "data_curated" / "grampa_mic_assays.parquet"
        if g_cur_path.exists():
            gdf = pd.read_parquet(g_cur_path)
            if "datasource_has_modifications_int" in gdf.columns:
                unk = gdf.loc[gdf["datasource_has_modifications_int"] == 0]
                self.assertGreater(len(unk), 0)
                self.assertTrue((unk["c_term_status"] == "Unannotated").all())
                self.assertTrue((unk["stereo_status"] == "Unannotated").all())
                self.assertTrue((unk["topology_status"] == "Unannotated").all())

    def test_primary_source_corrections_propagation(self) -> None:
        """Verify Conlon 2009 and Frecer 2004 primary-source corrections propagate to curated tables."""
        proj = Path(__file__).resolve().parents[1]
        ledger_p = proj / "protocol" / "primary_source_corrections.json"
        self.assertTrue(ledger_p.exists())
        dp_p = proj / "data_curated" / "dramp5_peptides.parquet"
        dt_p = proj / "data_curated" / "dramp5_target_assays.parquet"
        uf_p = proj / "data_curated" / "unique_peptide_features.parquet"
        if dp_p.exists() and dt_p.exists() and uf_p.exists():
            dp = pd.read_parquet(dp_p).set_index("dramp_id")
            dt = pd.read_parquet(dt_p)
            uf = pd.read_parquet(uf_p)
            # Conlon 2009: DRAMP01890/01891 must be left-censored <=8 uM (not exact) and toxic=1
            for did in ("DRAMP01890", "DRAMP01891"):
                self.assertEqual(int(dp.loc[did, "hem_strict_hc50_left_censored"]), 1)
                self.assertEqual(int(dp.loc[did, "hem_strict_hc50_is_exact_point"]), 0)
                self.assertAlmostEqual(float(dp.loc[did, "hem_strict_hc50_uM"]), 8.0, places=6)
                self.assertEqual(float(dp.loc[did, "hem_binary_hc50_50uM"]), 1.0)
            # Conlon 2009: DRAMP01892/01893 must be quarantined (neither exact nor confident negative 0)
            for did in ("DRAMP01892", "DRAMP01893"):
                self.assertEqual(int(dp.loc[did, "hem_strict_hc50_is_exact_point"]), 0)
                self.assertTrue(pd.isna(dp.loc[did, "hem_strict_hc50_uM"]))
                self.assertTrue(pd.isna(dp.loc[did, "hem_binary_hc50_50uM"]))
            # Frecer 2004 V1 (DRAMP04064): sequence fixed to Table 1, ghost CVKCKCKCGSGVKVKVKVC gone
            self.assertEqual(str(dp.loc["DRAMP04064", "sequence"]), "CVKVKVKVGSGVKVKVKVC")
            self.assertEqual(int((uf["sequence"] == "CVKCKCKCGSGVKVKVKVC").sum()), 0)
            # Frecer 2004 V1-V7: mods restored and Table 2 comparators/518 nM applied
            for did in ("DRAMP04064", "DRAMP04065", "DRAMP04066", "DRAMP04067", "DRAMP04068", "DRAMP04069", "DRAMP04070"):
                self.assertEqual(str(dp.loc[did, "c_term_status"]), "Amidated")
                self.assertEqual(str(dp.loc[did, "n_term_status"]), "Acetylated")
                self.assertEqual(str(dp.loc[did, "topology_status"]), "Cyclic")
                self.assertEqual(str(dp.loc[did, "stereo_status"]), "L_only")
            v6_sal = dt.loc[(dt["dramp_id"] == "DRAMP04069") & (dt["target_species"] == "Salmonella enterica")]
            self.assertEqual(len(v6_sal), 1)
            self.assertAlmostEqual(float(v6_sal["value_raw"].iloc[0]), 518.0, places=3)
            # All 17 restored <= rows must have is_left_censored == 1 and is_exact_uncensored == 0
            frecer_le = dt.loc[
                dt["dramp_id"].isin([f"DRAMP0406{i}" for i in range(4, 10)] + ["DRAMP04070"])
                & (dt["operator"] == "<=")
            ]
            self.assertEqual(len(frecer_le), 17)
            self.assertTrue((frecer_le["is_left_censored"] == 1).all())
            self.assertTrue((frecer_le["is_exact_uncensored"] == 0).all())

    def test_five_seed_single_model_mean_distinct_from_ensemble(self) -> None:
        """Regression test: mean(R^2_s) across seeds must stay strictly distinct from R^2(mean(pred_s))."""
        import importlib.util
        mod_path = Path(__file__).resolve().parents[1] / "code" / "03_analysis1_leakage_ml.py"
        spec = importlib.util.spec_from_file_location("analysis1_ml_mod", mod_path)
        assert spec is not None and spec.loader is not None
        ml_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ml_mod)

        rng = np.random.default_rng(12345)
        n = 500
        y = rng.normal(0.0, 1.0, size=n)
        cl = np.array([f"C{i // 10}" for i in range(n)])
        # 5 noisy single-model predictions around 0.6*y with independent noise -> ensemble MUST beat single-model mean
        preds = [0.6 * y + rng.normal(0.0, 0.5, size=n) for _ in range(5)]
        base = 0.2 * y + rng.normal(0.0, 0.5, size=n)
        res = ml_mod.summarize_multiseed_r2_vs_ensemble(y, preds, base, cl, n_boot=200, seed=42)
        expected_mean = float(np.mean([1.0 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2) for p in preds]))
        expected_ens = float(1.0 - np.sum((y - np.mean(preds, axis=0)) ** 2) / np.sum((y - np.mean(y)) ** 2))
        self.assertAlmostEqual(res["mean_single_model_r2"], expected_mean, places=5)
        self.assertAlmostEqual(res["ensemble_r2"], expected_ens, places=5)
        self.assertGreater(res["ensemble_r2"], res["mean_single_model_r2"] + 0.05)

        # Also verify exported matched-cohort CSV keeps single-model mean and ensemble separated
        mc_p = Path(__file__).resolve().parents[1] / "results" / "ml_matched_cohort_attribution.csv"
        if mc_p.exists():
            mc = pd.read_csv(mc_p).set_index("intervention_arm")
            self.assertIn("2b_SequenceLevel_SizeMatched_Control_5SeedSingleModelMean", mc.index)
            self.assertIn("2c_SequenceLevel_SizeMatched_Control_5ModelEnsemble", mc.index)
            r_mean = float(mc.loc["2b_SequenceLevel_SizeMatched_Control_5SeedSingleModelMean", "r2"])
            r_ens = float(mc.loc["2c_SequenceLevel_SizeMatched_Control_5ModelEnsemble", "r2"])
            self.assertGreater(r_ens, r_mean + 0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
