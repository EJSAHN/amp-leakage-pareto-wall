# Homology Percolation, Endpoint Heterogeneity, Cross-Kingdom Potency Loss, and Assay Missingness in Antimicrobial Peptide Databases

Reproducible CPU-only analysis pipeline auditing symmetric sequence-homology percolation and cross-cluster edge leakage across 14,176 canonical antimicrobial peptides (100,472,400 unordered pairwise comparisons), fixed-test-cohort controlled homology-removal ablation (`n = 28,020` GRAMPA test pairs), strictly assayed-only quantitative MIC and hemolysis machine-learning benchmarks (`HistGBM`, `RandomForest`, `L2 Ridge/Logistic`), anchor-excluded cross-kingdom transfer on five-part recorded chemistry-category keys (with explicit `C:Free` and strictly resolved L-amino-acid sensitivities), strict exact `MIC` vs. exact `HC50` potency-selectivity landscapes with Holm-Bonferroni and Benjamini-Hochberg FDR control, conditional cross-database annotation reconciliation with `CC80` cluster-bootstrap 95% CIs, positive-unlabeled (PU) distortion with per-sequence out-of-fold predictions (`results/pu_ml_oof_predictions.csv`), and IID Bernoulli reference safety power limits across DRAMP 5.0, GRAMPA, and Hemolytik.

## Primary Public Data Sources and Licenses

| Resource | Version / Access | Canonical Identifier | License |
|---|---|---|---|
| DRAMP 5.0 (General, Clinical, Stability, Specific, Expanded) | Zenodo v5.0 (Sept 2026) | https://doi.org/10.5281/zenodo.22885950 | CC-BY-4.0 |
| GRAMPA Quantitative MIC Corpus | GitHub release (`zswitten/Antimicrobial-Peptides`) | https://doi.org/10.1101/692681 | MIT / Public |
| Hemolytik Experimental Hemolysis Database | Zenodo v1 snapshot | https://doi.org/10.5281/zenodo.20079981 | MIT |

Raw upstream archives are not redistributed in this repository; `code/01_fetch_amp_sources.py` downloads all source files directly from their canonical archives and validates SHA-256 checksums against `data/raw/expected_sha256.json`.

## Protocol Provenance

- `protocol/preanalysis_protocol.json` (LF SHA-256 recorded in `protocol/protocol_sha256.json`) preserves the original frozen pre-analysis specification unmodified.
- `protocol/major_revision_addendum.json` (v4.0) records all post-audit methodological refinements (symmetric `(score, matches)` global Needleman-Wunsch alignment, strict endpoint separation including `Hemolytik1046` & strict boundary openness, MIC-family breakdown + literal-MIC sensitivity, named-HC50 conflict precedence + 8-record exclusion sensitivity, five-part recorded chemistry-category keys with explicit `C:Free` and resolved L-linear strata, per-assay `[Ref.PMID]` publication-year resolution, anchor-species exclusion, distinct GRAMPA median vs. DRAMP any-species binary retention estimands, multiplicity control, three-condition fixed-cohort ablation [`>=50%` NW, `d <= 3`, or exact length-`>=8` substring], exact Pareto tie non-domination, per-sequence PU OOF export, and conditional reconciliation framing).
- `protocol/frozen_cv_folds.parquet` & `protocol/frozen_cv_folds_manifest.json` lock all 49 task/regime 5-fold CV partitions (strictly separating Track 2A task-specific `n = 1,432` folds from Analysis 4 full-corpus `n = 10,145` PU folds) with SHA-256 and zero-group-leakage validation for exact cross-platform reproducibility across NumPy/scikit-learn versions.

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing All Analyses and Figures

Run the unit and scientific regression test suite first (`12/12` tests covering exact molecular weight and `ug/mL -> uM` conversion, biophysical descriptors, strict exchange symmetry `NW(A, B) == NW(B, A)` including tie-breaking counterexamples, strict `HC50` vs. monotonic-percentage and explicit-negative hemolysis parsing, `Hemolytik1046` & strict `>`/`>=`/`below`/`paired-<` boundary openness, five-part recorded chemistry-category keys, structured publication-year parsing, anchor-species exclusion, interval-definite censoring classification, direct `d = 1` vs. transitive component separation, exact empirically reranked weighted Spearman correlation, and exact Pareto frontier dominance with `(x, y)` ties):

```bash
python -m unittest discover -s tests -v
```

Run the complete end-to-end pipeline on standard CPU hardware (no GPU required):

```bash
python run_all.py
```

### Analysis Modules

- `code/01_fetch_amp_sources.py` — Downloads DRAMP 5.0, GRAMPA, and Hemolytik from Zenodo/GitHub and records SHA-256 provenance.
- `code/02_curate_amp_corpora.py` — Standardizes natural-residue canonical sequences (`4-150 aa`), five-part recorded chemistry-category keys, strict `MIC` vs. non-MIC metrics, strict `HC50` vs. `MHC/HC10` vs. monotonic `%` vs. qualitative toxicity states, explicit negative toxicity statements, structured per-assay `[Ref.PMID]` publication years, microbial taxonomy groups (excluding 894 human cancer cell-line rows and separating *Neurospora crassa* and oomycetes), and DRAMP provenance flags in GRAMPA.
- `code/02b_cluster_amp_homology.py` — Executes strictly symmetric `(score, matches)` global Needleman-Wunsch alignment and exact multiset-bounded all-pairs auditing across all 100,472,400 pairs (`>=40%` exact; `30%-40%` 3-mer-seeded candidate lower bound), comparing transitive single-linkage (`CC`) against a custom longest-first representative heuristic (`HC`) and separating direct within-corpus `d = 1` neighbors from transitive `ED1` components.
- `code/02c_lock_protocol.py` — Verifies the SHA-256 checksum of `protocol/preanalysis_protocol.json`.
- `code/02d_freeze_cv_folds.py` — Freezes and checksum-verifies all 49 task/regime 5-fold CV partitions into `protocol/frozen_cv_folds.parquet` and `protocol/frozen_cv_folds_manifest.json` (strictly keeping Track 2A task-specific and Analysis 4 full-corpus PU folds separate).
- `code/03_analysis1_leakage_ml.py` — Runs unit-matched Track 1 (`GRAMPA` and `DRAMP 5.0` MIC-family regression), fixed-test-cohort controlled homology-removal ablation (`n = 28,020` fixed, removing `>=50%` NW identity, `d <= 3`, or exact length-`>=8` substrings), strictly assayed-only Track 2 binary tasks (`HC50 <= 50 uM` hemolysis on frozen task-specific 5-fold `CC80` splits with 87 features including fold-internal top-40 dipeptides, external Hemolytik validation, assayed antibacterial/antifungal `MIC <= 16 uM`), secondary recorded activity-tag prediction, `CC80`-blocked LOSO/cross-kingdom transfer, and retrospective assay-dated `<=2018 -> 2019-2026` splits.
- `code/04_analysis2_cross_kingdom.py` — Quantifies anchor-excluded `E. coli` and `S. aureus` transfer on five-part recorded chemistry-category keys across GRAMPA (median destination-group binary retention), DRAMP-excluded GRAMPA, and interval-definite DRAMP 5.0 (any-species definite binary retention); computes literal-`MIC`-only sensitivity; separates activity-tag prevalence from paired strict-MIC origin strata and isolates explicit `C:Free` (`n = 120`) from `Not_Annotated_C_Amidated` (`n = 491`) with Holm-adjusted contrasts; and estimates cross-target Empirical-Bayes discordance (`BB-MoM`, `BB-MLE`, 31-node Gauss-Hermite `LN-MLE`).
- `code/05_analysis3_pareto_toxicity.py` — Maps observed strict exact `MIC` vs. exact `HC50` potency-selectivity landscapes (DRAMP 5.0, GRAMPA x Hemolytik, DRAMP-excluded GRAMPA x Hemolytik, sequence-only sensitivity), verifies the algebraic paired-TI identity, tests kingdom-by-potency interactions with Holm control, runs `CC80`-equal biophysical regressions with within-9 and all-27 Benjamini-Hochberg FDR control, and audits mutually exclusive clinical stages.
- `code/06_analysis4_missingness_power.py` — Audits explicit missingness strata, runs conditional cross-database annotation reconciliation with `CC80` cluster-bootstrap 95% CIs (recorded chemistry-category, strictly resolved L-linear `9/26`, sequence-only, direct `d = 1` [`38/137`] vs. transitive `ED1` [`76/239`] neighborhood hazards), separates same-cohort vs. changed-cohort PU distortion on frozen full-corpus 10,145-sequence `CC80` folds (`8,713` sequences lacking a definite consistent strict-HC50 label imputed negative; 47 features, no dipeptides; per-sequence OOF exported in `results/pu_ml_oof_predictions.csv` + 8-conflict-excluded HistGBM refit sensitivity), and computes IID Bernoulli Clopper-Pearson `U95` reference benchmarks and descriptive pooled-rate `BH-FDR` excess-toxicity screening alerts.
- `code/07_generate_figures.py` — Generates vector PDF and 300-DPI PNG figures (`Fig1`-`Fig4`) with automated PyMuPDF typography and overlap verification.

*Data-dictionary note:* For backward code compatibility, legacy machine identifiers containing `untested`, `HemUntested`, `Untested0`, `ExactChemEntity`, and `EDgt3`/`has_ed3_in_train` denote unrecorded DRAMP fields, five-part recorded chemistry-category matches, and the `d <= 3` or exact length-`>=8` substring union, respectively.

## Repository Layout

```text
├── LICENSE
├── README.md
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
