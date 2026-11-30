"""Step 02c: Write and LF-SHA256-lock protocol/preanalysis_protocol.json.

Executed strictly after data provenance/curation and before confirmatory
analyses (Steps 03-06).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_bootstrap import bootstrap_runtime

ROOT = bootstrap_runtime()
PROTOCOL_DIR = ROOT / "protocol"
PROTOCOL_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    protocol = {
        "protocol_version": "1.0.0",
        "project_slug": "amp-leakage-pareto-wall",
        "data_sources": {
            "primary_corpus": {
                "name": "DRAMP 5.0 (general, expanded, stability, clinical, specific spreadsheets)",
                "doi": "10.5281/zenodo.22885950",
                "license": "CC-BY-4.0",
            },
            "external_mic_corpus": {
                "name": "GRAMPA multi-database quantitative MIC corpus (DBAASP, YADAMP, DRAMP, APD, DADP)",
                "doi": "10.1101/692681",
                "exclusions": "Exclude non-microbial human cancer cell-line targets (e.g., H. lung, H. breast) and non-canonical sequences.",
            },
            "external_hemolysis_corpus": {
                "name": "Hemolytik curated hemolytic peptide database",
                "doi": "10.5281/zenodo.20079981",
                "license": "MIT",
            },
        },
        "data_hygiene_rules": {
            "unit_conversion": "Convert all mass/volume MIC, HC50, MHC, and CC50 values strictly to uM via exact sequence average molecular weight adjusted for C-terminal amidation (-0.984 Da) and N-terminal acetylation (+42.037 Da).",
            "censoring_policy": "Preserve right-censored (>, >=) and left-censored (<, <=) flags explicitly; run parallel sensitivities using uncensored exact values, boundary values, and censoring-invariant binary potency thresholds (MIC <= 16 uM and <= 32 uM).",
            "missingness_policy": "Never impute untested/unrecorded hemolysis, cytotoxicity, or cross-kingdom target assays as negative (0) in primary analyses; quantify negative-imputation distortion explicitly in Analysis 4.",
        },
        "confirmatory_hypotheses": {
            "H1_analog_leakage_percolation_and_unit_matched_ml": (
                "Single- and few-residue analog series comprise a majority of AMP database entries; single-linkage "
                "clustering undergoes a giant-component percolation transition below 65-70% identity on short cationic peptides "
                "while greedy clustering leaks cross-cluster homologs. Across strictly separated Interaction-level (Track 1: "
                "MIC regression and binary potency) and Unique-Peptide (Track 2: antifungal, antibacterial, hemolytic) benchmarks, "
                "analog/homology blocking, exact MaxID/MinED test isolation, Leave-One-Target-Group-Out, and strict <=2018 -> 2019-2026 "
                "temporal holdouts sharply reduce apparent generalization relative to naive random splits."
            ),
            "H2_cross_kingdom_activity_transfer_barrier": (
                "Potent antibacterial peptides (active against E. coli or S. aureus) experience substantial potency loss "
                "(positive delta log10 MIC and active-to-inactive transition) when transferred across kingdoms to yeasts "
                "(Candida, Cryptococcus) and filamentous human or plant-pathogenic fungi (Aspergillus, Fusarium, Botrytis, "
                "Alternaria, Magnaporthe), audited across raw, CC80/HC50 cluster-equal-weighted, target-species-equal-weighted, "
                "natural-vs-synthetic, modification-adjusted, and censoring-invariant binary sensitivities."
            ),
            "H3_activity_toxicity_pareto_wall": (
                "Antimicrobial and especially antifungal potency trades off against mammalian erythrocyte hemolysis (HC50) "
                "and cytotoxicity (CC50), narrowing therapeutic indices (TI = HC50 / MIC). After CC80/HC50 deduplication and "
                "origin/modification controls, biophysical and architectural regimes (cysteine-rich disulfide plant defensins, "
                "charge density, Eisenberg helical hydrophobic moment, Arg/Lys ratio, C-terminal amidation) are tested for "
                "Pareto-frontier shifts in DRAMP 5.0 and cross-validated in GRAMPA x Hemolytik."
            ),
            "H4_assay_missingness_bias_and_power_limits": (
                "Most cataloged AMPs lack recorded hemolysis (~78%) and cytotoxicity (~84%) assays; cross-matching DRAMP 5.0 "
                "unrecorded entries against Hemolytik empirically exposes hidden hemolytic toxicity, treating untested peptides "
                "as non-toxic (0) distorts ML calibration and false-safety rates, and exact Clopper-Pearson zero-event bounds "
                "(requiring n = 59 to exclude a 5% toxicity rate and n = 29 for 10%) plus Beta-Binomial/Logit-Normal EB "
                "shrinkage quantify finite-sample safety power gaps across peptide families."
            ),
        },
        "statistical_governance": {
            "master_seed": 20261130,
            "bootstrap_replicates": 1000,
            "cv_folds": 5,
            "temporal_train_cutoff_year": 2018,
            "primary_potency_threshold_uM": 16.0,
            "sensitivity_potency_threshold_uM": 32.0,
            "primary_hemolysis_toxic_threshold_uM": 50.0,
            "familywise_control": "Holm-Bonferroni across primary hypothesis families",
            "exploratory_control": "Benjamini-Hochberg FDR (q < 0.05)",
            "reporting_honesty": "Report every null difference, weighting-sensitive attenuation, percolation caveat, and low-AUROC/low-R2 regime transparently.",
        },
    }

    text = json.dumps(protocol, indent=2, ensure_ascii=False) + "\n"
    lf_bytes = text.replace("\r\n", "\n").encode("utf-8")
    out_path = PROTOCOL_DIR / "preanalysis_protocol.json"
    out_path.write_bytes(lf_bytes)

    sha = hashlib.sha256(lf_bytes).hexdigest()
    lock_meta = {
        "protocol_file": "protocol/preanalysis_protocol.json",
        "sha256_lf": sha,
        "bytes_lf": len(lf_bytes),
    }
    (PROTOCOL_DIR / "protocol_sha256.json").write_bytes(
        (json.dumps(lock_meta, indent=2) + "\n").encode("utf-8")
    )
    print(f"[02c] Locked protocol/preanalysis_protocol.json (SHA-256 LF = {sha})")


if __name__ == "__main__":
    main()
