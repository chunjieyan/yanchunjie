# Changelog

## [3.0.0] - 2026-12-19
### Added & Updated
- Expanded benchmark to **5 datasets** (adding simultaneous-checkout invoices in **UCI Online Retail**, 50 SHA-256-frozen contract files) and **10 neural sequential architectures** (adding `TiM4Rec` and `ReaRec`) across **633 completed checkpoints** (374 exact-invariant with zero violations + 259 non-invariant).
- Added complete comparison of **four zero-parameter exact-invariance remedy families** (`LBSP-Mean`/`ABSP-Mean`, `ID-Canon`/`Pop-Canon`, `LB-TiedPos`/`AB-TiedPos`, and `Shuffle+Canon`), three-seed positional swap interventions, matched-denominator gradient probes, whole-bucket pre-truncation audits, cross-build/rerun noise audits, and replicated `5x` single-process RTX 4090 efficiency profiles.
- Added the complete **105-row seed-level mixed-model input matrix** (`manuscript_neurocomputing/supplementary_data/lmm_inputs.csv`), all **28 aggregate CSV tables**, the standalone Table 1 verification script and output log (`verify_table1_stats.py`, `table1_verification_log.txt`), `Supplementary_Material.pdf` (Tables S1–S15, Figs. S1–S2), and `README_REPRODUCIBILITY.md`.
- Neutralized repository structure (`src/`, `tests/`, `manifests/`, `manuscript_neurocomputing/`) and updated `CITATION.cff` and CI validation.

## [2.0.0] - 2026-11-25
- Earlier 216-model, 8-backbone, 4-dataset release preserved in git tag `v2.0.0` and Zenodo version archive.

## [1.0.0] - 2026-11-02
- Initial 42-model release preserved in Zenodo concept archive (`10.5281/zenodo.23879414`).
