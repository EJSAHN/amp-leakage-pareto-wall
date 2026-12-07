# Homology Percolation, Endpoint Heterogeneity, Cross-Kingdom Potency Loss, and Assay Missingness in Antimicrobial Peptide Databases

Reproducible CPU-only analysis pipeline evaluating symmetric sequence-homology percolation and cross-cluster edge leakage across 14,175 primary-audited canonical antimicrobial peptides (100,458,225 unordered pairwise comparisons), fixed-test-cohort homolog-removal ablation (`n = 28,038` GRAMPA archived-activity test pairs with row-level and five-seed sequence-level controls reporting single-model mean separately from the five-model prediction ensemble), assayed-only quantitative archived-activity/MIC and hemolysis machine-learning benchmarks (`HistGBM`, `RandomForest`, `L2 Ridge/Logistic`), anchor-excluded cross-kingdom transfer on five-part recorded chemistry-category keys (mapping GRAMPA sources without modification tracking to `Unannotated`, with explicit `C:Free`, resolved L-amino-acid, and DBAASP-excluded sensitivities), primary-audited uncensored DRAMP `MIC` vs. `HC50` potency-selectivity landscapes (with GRAMPA x Hemolytik `HC50`-to-archived-activity selectivity proxies, Holm-Bonferroni, and Benjamini-Hochberg FDR control), conditional cross-database annotation reconciliation with `CC80` cluster-bootstrap 95% CIs, positive-unlabeled (PU) distortion with per-sequence out-of-fold predictions (`results/pu_ml_oof_predictions.csv`), and one-sided IID Bernoulli reference safety power benchmarks across DRAMP 5.0, GRAMPA, and Hemolytik.

## Primary Public Data Sources and Licenses

| Resource | Version / Access | Canonical Identifier | License |
|---|---|---|---|
| DRAMP 5.0 (General, Clinical, Stability, Specific, Expanded) | Zenodo 5.0 (Sept 2026) | https://doi.org/10.5281/zenodo.22885950 | CC-BY-4.0 |
| GRAMPA Archived Antimicrobial Activity Corpus (mixed endpoints) | GitHub release (`zswitten/Antimicrobial-Peptides`) | https://doi.org/10.1101/692681 | MIT / Public |
| Hemolytik Experimental Hemolysis Database | Zenodo snapshot | https://doi.org/10.5281/zenodo.20079981 | MIT |

Raw upstream archives are not redistributed in this repository; `code/01_fetch_amp_sources.py` downloads all source files directly from their canonical archives and validates SHA-256 checksums against `data/raw/expected_sha256.json`.

## Protocol Provenance

- `protocol/preanalysis_protocol.json` (LF SHA-256 recorded in `protocol/protocol_sha256.json`) preserves the original pre-analysis specification unmodified.
- `protocol/protocol_amendment.json` documents methodological refinements beyond the initial specification (symmetric `(score, matches)` global Needleman-Wunsch alignment, hemolysis endpoint separation including `Hemolytik1046` and inequality boundary openness, MIC-family composition and literal-MIC sensitivity, cross-class HC50 precedence and 8-conflict-excluded sensitivity, five-part recorded chemistry-category keys with explicit `C:Free` and resolved L-linear strata, per-assay `[Ref.PMID]` publication-year dating, anchor-species exclusion, distinct GRAMPA median vs. DRAMP any-species binary retention estimands, multiplicity control, three-condition fixed-cohort ablation [`>=50%` NW, `d <= 3`, or length-`>=8` exact substring] separating five-seed single-model mean from the five-model ensemble, exact Pareto tie non-domination, per-sequence PU OOF export, and conditional overlap framing).
- `protocol/primary_source_corrections.json` preserves raw downloads unmodified while deterministically propagating verified primary-source corrections and quarantines during curation (Conlon et al. 2009 `DRAMP01890`/`DRAMP01891` updated to left-censored `LC50 <= 8 uM` and `DRAMP01892`/`DRAMP01893` hemolysis quarantined pending full table; Frecer et al. 2004 Tables 1-2 `DRAMP04064`-`DRAMP04070` V1 sequence, terminal/disulfide modifications, and 21 assay comparator/numeric discrepancies corrected).
- `protocol/frozen_cv_folds.parquet` and `protocol/frozen_cv_folds_manifest.json` archive all 49 task/regime 5-fold CV partitions (with manifest `revision_history` and SHA-256 provenance) for cross-platform reproducibility across NumPy/scikit-learn builds.

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing All Analyses and Figures

Run the unit and regression test suite first (`15/15` tests covering molecular weight and `ug/mL -> uM` conversion, biophysical descriptors, exchange symmetry `NW(A, B) = NW(B, A)`, hemolysis endpoint separation and boundary openness, five-part recorded chemistry-category keys, structured publication-year parsing, anchor-species exclusion, interval-definite censoring classification, direct `d = 1` vs. transitive component separation, empirically reranked weighted Spearman correlation, Pareto frontier dominance with `(x, y)` ties, YADAMP `Unannotated` and distinct *K. oxytoca*/*A. calcoaceticus* curation, primary-source correction ledger propagation, and strict separation of multi-seed single-model mean `R^2` from prediction-averaged ensemble `R^2`):

```bash
python -B -m unittest discover -s tests -v
```

Run the complete end-to-end pipeline on standard CPU hardware (no GPU required):

```bash
python -B run_all.py
```

### Analysis Modules

- `code/01_fetch_amp_sources.py` — Downloads DRAMP 5.0, GRAMPA, and Hemolytik from Zenodo/GitHub and validates SHA-256 provenance against `data/raw/expected_sha256.json`.
- `code/02_curate_amp_corpora.py` — Standardizes natural-residue canonical sequences (`4-150 aa`), applies `protocol/primary_source_corrections.json`, builds five-part recorded chemistry-category keys (mapping YADAMP rows without modification tracking to `Unannotated`), separates MIC-family vs. non-MIC metrics and hemolysis endpoint classes, rescues explicit negative toxicity statements, parses per-assay `[Ref.PMID]` publication years, and classifies microbial taxonomy groups (excluding 894 human cancer cell-line rows, preserving *K. oxytoca* and *A. calcoaceticus*, and separating *Neurospora crassa* and oomycetes).
- `code/02b_cluster_amp_homology.py` — Runs symmetric `(score, matches)` global Needleman-Wunsch alignment and multiset-bounded all-pairs scanning across all 100,458,225 canonical sequence pairs (`>=40%` exhaustive; `30%-40%` 3-mer-seeded candidate lower bound), comparing transitive single-linkage (`CC`) against a custom longest-first representative heuristic (`HC`).
- `code/02c_lock_protocol.py` — Verifies the SHA-256 checksum of `protocol/preanalysis_protocol.json`.
- `code/02d_freeze_cv_folds.py` — Archives and checksum-verifies all 49 task/regime 5-fold CV partitions into `protocol/frozen_cv_folds.parquet` and `protocol/frozen_cv_folds_manifest.json` (with `revision_history`).
- `code/03_analysis1_leakage_ml.py` — Runs quantitative archived-activity (`GRAMPA`) and uncensored MIC (`DRAMP 5.0`) regression, fixed-test-cohort homolog-removal ablation (`n = 28,038` fixed GRAMPA pairs, separating row-level control, five-seed sequence single-model mean, and five-model prediction ensemble), assayed-only binary tasks (`HC50 <= 50 uM` hemolysis, external Hemolytik validation, assayed antibacterial/antifungal `<= 16 uM`), secondary recorded activity-tag prediction, `CC80`-blocked LOSO/cross-kingdom transfer, and retrospective assay-dated `<=2018 -> 2019-2026` splits.
- `code/04_analysis2_cross_kingdom.py` — Quantifies anchor-excluded `E. coli` and `S. aureus` transfer on five-part recorded chemistry-category keys across GRAMPA archived activity (with DRAMP-excluded and DBAASP-excluded sensitivities) and interval-definite DRAMP 5.0 MIC-family assays; computes literal-`MIC`-only sensitivity; separates activity-tag prevalence from paired MIC origin strata; and estimates cross-target Empirical-Bayes discordance (`BB-MoM`, `BB-MLE`, `LN-MLE`).
- `code/05_analysis3_pareto_toxicity.py` — Evaluates primary-audited uncensored DRAMP `MIC` vs. `HC50` potency-selectivity landscapes and GRAMPA x Hemolytik `HC50`-to-archived-activity selectivity proxies, exports both geometric (`10**median(log10 TI)`) and arithmetic medians, verifies the algebraic paired-TI identity, tests kingdom-by-potency interactions with Holm control, runs `CC80`-equal biophysical regressions with within-9 and all-27 Benjamini-Hochberg FDR control, and runs complete Conlon+Frecer exclusion sensitivity.
- `code/06_analysis4_missingness_power.py` — Quantifies missingness strata, performs conditional cross-database annotation reconciliation with `CC80` cluster-bootstrap 95% CIs, separates same-cohort vs. changed-cohort PU distortion on frozen full-corpus `CC80` folds (per-sequence OOF exported in `results/pu_ml_oof_predictions.csv` + 8-conflict-excluded HistGBM refit sensitivity), and computes one-sided IID Bernoulli Clopper-Pearson `U95` reference benchmarks and descriptive pooled-rate `BH-FDR` excess-toxicity alerts.
- `code/07_generate_figures.py` — Generates vector PDF and 300-DPI PNG figures (`Fig1`-`Fig4`) with automated PyMuPDF typography verification.

### Column Naming & Data Dictionary Notes

In machine-readable CSV and Parquet outputs, legacy column names such as `log10_mic_uM` and `GRAMPA_MIC_log10uM` are retained for programmatic compatibility but represent GRAMPA archived antimicrobial activity concentrations (mixed upstream MIC, LC50, IC50, and LD50 endpoints without preserved censoring flags; verified endpoint-parsed MIC-family records appear in `DRAMP5_StrictMIC_*` outputs). Identifiers containing `untested`, `HemUntested`, or `Untested0` refer to entries lacking a recorded DRAMP assay field; `ExactChemEntity` refers to five-part recorded chemistry-category key matches; and `EDgt3` / `has_ed3_in_train` refer to the combined `d <= 3` or length-`>=8` exact-substring union.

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
