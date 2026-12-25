# Co-mutation modifiers of actionable drivers, site divergence, and targeted-therapy survival across 79,430 patients

Reproducible Python and R 4.5.3 multi-cohort clinical-genomic analysis, deterministic primary-to-metastasis 1:1 pairing, left-truncated time-varying Cox survival modeling, dual-engine parity verification, figure-generation scripts, and aggregate summary outputs accompanying the study above. All primary genomic and clinical cohorts are publicly accessible via cBioPortal, NCI GDC PanCanAtlas, and UCSC Xena; individual-level patient rows are not redistributed in this repository.

## Contents

### `code/`
- `code/01_download_full_data.py`
- `code/02_analyze_p17.py`
- `code/02b_r_p17_verify.R`
- `code/02c_merge_r_parity.py`
- `code/04_make_figures.py`

### `results/`
- `results/master_results.json`
- `results/r_p17_verification.json`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python 3.10 and R 4.5.3 dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify file integrity against `environment/manifest_sha256.json`.
3. Run the numbered data-acquisition, statistical analysis, independent R cross-verification, and figure-generation scripts in `code/` sequentially. Frozen summary outputs matching the published study are provided in `results/`.

## License

Released under the MIT License (see `LICENSE`).
