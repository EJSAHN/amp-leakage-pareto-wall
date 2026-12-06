# Homology Percolation, Endpoint Heterogeneity, Cross-Kingdom Potency Loss, and Assay Missingness in Antimicrobial Peptide Databases

Reproducible CPU-only analysis pipeline evaluating symmetric sequence-homology percolation and cross-cluster edge leakage across 14,176 canonical antimicrobial peptides (100,472,400 unordered pairwise comparisons), fixed-test-cohort homolog-removal ablation (`n = 28,020` GRAMPA test pairs), assayed-only quantitative MIC and hemolysis machine-learning benchmarks (`HistGBM`, `RandomForest`, `L2 Ridge/Logistic`), anchor-excluded cross-kingdom transfer on five-part recorded chemistry-category keys (with explicit `C:Free` and resolved L-amino-acid sensitivities), uncensored `MIC` vs. `HC50` potency-selectivity landscapes with Holm-Bonferroni and Benjamini-Hochberg FDR control, conditional cross-database annotation reconciliation with `CC80` cluster-bootstrap 95% CIs, positive-unlabeled (PU) distortion with per-sequence out-of-fold predictions (`results/pu_ml_oof_predictions.csv`), and IID Bernoulli reference safety power benchmarks across DRAMP 5.0, GRAMPA, and Hemolytik.

## Primary Public Data Sources and Licenses

| Resource | Version / Access | Canonical Identifier | License |
|---|---|---|---|
| DRAMP 5.0 (General, Clinical, Stability, Specific, Expanded) | Zenodo 5.0 (Sept 2026) | https://doi.org/10.5281/zenodo.22885950 | CC-BY-4.0 |
| GRAMPA Quantitative MIC Corpus | GitHub release (`zswitten/Antimicrobial-Peptides`) | https://doi.org/10.1101/692681 | MIT / Public |
| Hemolytik Experimental Hemolysis Database | Zenodo snapshot | https://doi.org/10.5281/zenodo.20079981 | MIT |

Raw upstream archives are not redistributed in this repository; `code/01_fetch_amp_sources.py` downloads all source files directly from their canonical archives and validates SHA-256 checksums against `data/raw/expected_sha256.json`.

## Protocol Provenance

- `protocol/preanalysis_protocol.json` (LF SHA-256 recorded in `protocol/protocol_sha256.json`) preserves the original pre-analysis specification unmodified.
- `protocol/protocol_amendment.json` documents methodological refinements beyond the initial specification (symmetric `(score, matches)` global Needleman-Wunsch alignment, hemolysis endpoint separation including `Hemolytik1046` and inequality boundary openness, MIC-family composition and literal-MIC sensitivity, cross-class HC50 precedence and 8-conflict-excluded sensitivity, five-part recorded chemistry-category keys with explicit `C:Free` and resolved L-linear strata, per-assay `[Ref.PMID]` publication-year dating, anchor-species exclusion, distinct GRAMPA median vs. DRAMP any-species binary retention estimands, multiplicity control, three-condition fixed-cohort ablation [`>=50%` NW, `d <= 3`, or length-`>=8` exact substring], exact Pareto tie non-domination, per-sequence PU OOF export, and conditional overlap framing).
- `protocol/frozen_cv_folds.parquet` and `protocol/frozen_cv_folds_manifest.json` archive all 49 task/regime 5-fold CV partitions (separating task-specific `n = 1,432` hemolysis folds from full-corpus `n = 10,145` PU folds) with SHA-256 and zero-group-leakage verification for cross-platform reproducibility across NumPy/scikit-learn builds.

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing All Analyses and Figures

Run the unit and regression test suite first (`12/12` tests covering molecular weight and `ug/mL -> uM` conversion, biophysical descriptors, exchange symmetry `NW(A, B) = NW(B, A)`, hemolysis endpoint separation and boundary openness, five-part recorded chemistry-category keys, structured publication-year parsing, anchor-species exclusion, interval-definite censoring classification, direct `d = 1` vs. transitive component separation, empirically reranked weighted Spearman correlation, and Pareto frontier dominance with `(x, y)` ties):

```bash
python -B -m unittest discover -s tests -v
```

Run the complete end-to-end pipeline on standard CPU hardware (no GPU required):

```bash
python -B run_all.py
```

### Analysis Modules

- `code/01_fetch_amp_sources.py` — Downloads DRAMP 5.0, GRAMPA, and Hemolytik from Zenodo/GitHub and validates SHA-256 provenance against `data/raw/expected_sha256.json`.
- `code/02_curate_amp_corpora.py` — Standardizes natural-residue canonical sequences (`4-150 aa`), five-part recorded chemistry-category keys, MIC-family vs. non-MIC metrics, separated hemolysis endpoint classes, explicit negative toxicity statements, structured per-assay `[Ref.PMID]` publication years, microbial taxonomy groups (excluding 894 human cancer cell-line rows and separating *Neurospora crassa* and oomycetes), and DRAMP provenance flags in GRAMPA.
- `code/02b_cluster_amp_homology.py` — Runs symmetric `(score, matches)` global Needleman-Wunsch alignment and multiset-bounded all-pairs scanning across all 100,472,400 pairs (`>=40%` exhaustive; `30%-40%` 3-mer-seeded candidate lower bound), comparing transitive single-linkage (`CC`) against a custom longest-first representative heuristic (`HC`) and separating direct within-corpus `d = 1` neighbors from transitive `ED1` components.
- `code/02c_lock_protocol.py` — Verifies the SHA-256 checksum of `protocol/preanalysis_protocol.json`.
- `code/02d_freeze_cv_folds.py` — Archives and checksum-verifies all 49 task/regime 5-fold CV partitions into `protocol/frozen_cv_folds.parquet` and `protocol/frozen_cv_folds_manifest.json`.
- `code/03_analysis1_leakage_ml.py` — Runs quantitative MIC regression (`GRAMPA` and `DRAMP 5.0`), fixed-test-cohort homolog-removal ablation (`n = 28,020` fixed, removing `>=50%` NW identity, `d <= 3`, or length-`>=8` exact substrings), assayed-only binary tasks (`HC50 <= 50 uM` hemolysis on task-specific 5-fold `CC80` splits with 87 features including fold-internal top-40 dipeptides, external Hemolytik validation, assayed antibacterial/antifungal `MIC <= 16 uM`), secondary recorded activity-tag prediction, `CC80`-blocked LOSO/cross-kingdom transfer, and retrospective assay-dated `<=2018 -> 2019-2026` splits.
- `code/04_analysis2_cross_kingdom.py` — Quantifies anchor-excluded `E. coli` and `S. aureus` transfer on five-part recorded chemistry-category keys across GRAMPA (median destination-group binary retention), DRAMP-excluded GRAMPA, and interval-definite DRAMP 5.0 (any-species definite binary retention); computes literal-`MIC`-only sensitivity; separates activity-tag prevalence from paired MIC origin strata and isolates explicit `C:Free` (`n = 120`) from `Not_Annotated_C_Amidated` (`n = 491`) with Holm-adjusted contrasts; and estimates cross-target Empirical-Bayes discordance (`BB-MoM`, `BB-MLE`, 31-node Gauss-Hermite `LN-MLE`).
- `code/05_analysis3_pareto_toxicity.py` — Evaluates uncensored `MIC` vs. `HC50` potency-selectivity landscapes (DRAMP 5.0, GRAMPA x Hemolytik, DRAMP-excluded GRAMPA x Hemolytik, sequence-only sensitivity), verifies the algebraic paired-TI identity, tests kingdom-by-potency interactions with Holm control, runs `CC80`-equal biophysical regressions with within-9 and all-27 Benjamini-Hochberg FDR control, and summarizes clinical stages.
- `code/06_analysis4_missingness_power.py` — Quantifies missingness strata, performs conditional cross-database annotation reconciliation with `CC80` cluster-bootstrap 95% CIs (recorded chemistry-category, resolved L-linear `9/26`, sequence-only, direct `d = 1` [`38/137`] vs. transitive `ED1` [`76/239`] neighborhood hazards), separates same-cohort vs. changed-cohort PU distortion on frozen full-corpus 10,145-sequence `CC80` folds (`8,713` sequences lacking a definite consistent HC50 label imputed negative; 47 features, no dipeptides; per-sequence OOF exported in `results/pu_ml_oof_predictions.csv` + 8-conflict-excluded HistGBM refit sensitivity), and computes IID Bernoulli Clopper-Pearson `U95` reference benchmarks and descriptive pooled-rate `BH-FDR` excess-toxicity alerts.
- `code/07_generate_figures.py` — Generates vector PDF and 300-DPI PNG figures (`Fig1`-`Fig4`) with automated PyMuPDF typography verification.

### Column Naming Notes

In machine-readable CSV outputs, column and row identifiers containing `untested`, `HemUntested`, or `Untested0` refer to entries lacking a recorded DRAMP assay field; `ExactChemEntity` refers to five-part recorded chemistry-category key matches; and `EDgt3` / `has_ed3_in_train` refer to the combined `d <= 3` or length-`>=8` exact-substring union.

## Repository Layout

```text
├── LICENSE
├── README.md
├── SHA256SUMS.txt
├── requirements.txt
├── run_all.py
├── code/
├── data/raw/
├── protocol/
├── results/
└── tests/
```

## License

Code is released under the MIT License (see `LICENSE`). Upstream datasets retain their respective open licenses listed above.
