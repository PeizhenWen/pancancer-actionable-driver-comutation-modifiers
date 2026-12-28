# Co-mutation modifiers of actionable drivers, anatomical site divergence, and survival across 78,629 patients

Reproducible Python and R 4.5.3 multi-cohort clinical-genomic analysis, cross-cohort overlap deduplication (78,629 unique patients after removing 19,567 shared MSK-IMPACT-50K/MSK-CHORD patients and 801 shared TCGA/PCAWG donors), lineage-standardized East Asian versus Western co-mutation contrasts, undated exact-cancer-type 1:1 primary-versus-metastasis divergence auditing, diagnosis-anchored left-truncated Cox survival modeling, Fine-Gray competing-risks targeted-therapy decomposition, dual-engine parity verification (42/42 Python-R checks), figure-generation scripts, and aggregate summary outputs accompanying the study above.

All 52 primary clinical, somatic mutation, copy-number, structural-variant, and treatment timeline tables (plus the download manifest; 53 files total) are publicly accessible via cBioPortal, NCI GDC PanCanAtlas, and UCSC Xena and indexed by SHA-256 in `environment/raw_data_sha256.json`. Individual-level patient rows are not redistributed in this repository.

## Contents

### `code/`
- `code/01_download_full_data.py` — Programmatic cohort download from cBioPortal, NCI GDC PanCanAtlas, and UCSC Xena with SHA-256 checksum logging.
- `code/02_analyze_cohorts.py` — Ten-cohort harmonization (including bare cBioPortal cross-gene fusion capture), 4-panel MSK-IMPACT empirical coverage audit, Mantel-Haenszel lineage-standardized regional contrasts, exact-cancer-type 1:1 pairing, left-truncated survival, prevalent-versus-initiator targeted therapy modeling, driver-matched 5-fold out-of-fold 24-month IPCW AUC/Brier and decision-curve analysis, and DerSimonian-Laird external random-effects meta-analysis.
- `code/02b_r_verify.R` — Independent R 4.5.3 verification (`survival`, `lme4`, `cmprsk`) covering 11 mixed-effects logistic models, left-truncated Cox and Schoenfeld residuals, Fine-Gray competing-risks (`cmprsk::crr`) and cause-specific Cox decomposition, confirmed-MSS survival, and external calibration.
- `code/02d_supplemental_audits.py` — Complete patient-flow denominator reconciliation, common-outcome VanderWeele-Ding E-values, competing-risks and rechallenge breakdown, strict FDA on-label sensitivity (`n = 282`), prevalent-user split (`431`/`74`/`46`), confirmed-MSS (`n = 2,986`), stage-adjusted (`n = 3,397`), and direct *CDKN2A* homozygous deletion versus truncating/splice mutation contrast.
- `code/02c_merge_r_parity.py` — Automated 42-metric Python-versus-R numerical parity ledger (42/42 PASS, maximum `|Δ| = 0.00002`).
- `code/04_make_figures.py` — Print-scale vector PDF generation for Main Figures 1-3 and Supplementary Figures 1-2.

### `results/`
- `results/master_results.json` — Frozen aggregate statistical outputs matching the published study.
- `results/r_verification.json` — Independent R 4.5.3 verification outputs.

### `environment/`
- `environment/raw_data_sha256.json` — Complete 53-file raw public-cohort SHA-256 provenance manifest.
- `environment/manifest_sha256.json` — SHA-256 integrity manifest for repository scripts and aggregate results.
- `environment/python_environment.txt` — Locked Python 3.10 package manifest.
- `environment/r_session_info.txt` — R 4.5.3 session and package versions (`survival`, `lme4`, `cmprsk`).

## Reproduction

1. Install the Python 3.10 and R 4.5.3 dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Run `code/01_download_full_data.py` to retrieve primary public tables from cBioPortal, NCI GDC, and UCSC Xena and verify hashes against `environment/raw_data_sha256.json`.
3. Execute `code/02_analyze_cohorts.py`, `code/02b_r_verify.R`, `code/02d_supplemental_audits.py`, `code/02c_merge_r_parity.py`, and `code/04_make_figures.py` sequentially. Frozen summary outputs matching the published study are provided in `results/`.

## License

Released under the MIT License (see `LICENSE`).
