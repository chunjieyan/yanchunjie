# Timestamp Ties in Neural Sequential Recommendation: Diagnosis and Exact-Invariance Remedies

Official reproducible codebase, frozen split contracts, machine-readable experimental logs, and LaTeX manuscript sources for:

> **Timestamp Ties in Neural Sequential Recommendation: Diagnosis and Exact-Invariance Remedies**  
> Chunjie Yan, Jingjing Fan\*  
> *School of Information Engineering & Hebei Key Laboratory of Smart City Perception and Intelligent Computing, Hebei University of Architecture, Zhangjiakou 075000, China*  
> \*Corresponding author: `fjj1960@hebiace.edu.cn`

- **Code repository:** <https://github.com/chunjieyan/yanchunjie> (`v3.0.0`)
- **Zenodo archive (`v3.0.0` version DOI):** <https://doi.org/10.5281/zenodo.25410074>
- **Zenodo archive (all versions, concept DOI):** <https://doi.org/10.5281/zenodo.23879414>

---

## Experimental Scale & Key Summary

- **5 benchmarks (50 SHA-256-frozen contract files):** MovieLens-1M (second grain), Amazon Beauty / Sports / Toys (day grain), and UCI Online Retail (simultaneous-checkout invoice-minute grain, 5-core with $\ge 3$ distinct invoice timestamps per user, `197,286` events, `1,883` users, `3,001` items).
- **10 neural sequential backbones:** SASRec, TiSASRec, GRU4Rec, FMLP-Rec, BSARec, LRURec, LSAB, TiCoSeRec, TiM4Rec, and ReaRec.
- **633 completed neural checkpoints** (`374` invariant + `259` non-invariant):
  - Core multi-backbone suite: `264` checkpoints (`132` invariant, `B1`: PyTorch `2.4.x`, exact string not logged).
  - Extended suite I (`R1–R6`): `257` checkpoints (`170` invariant, `B2`: `2.5.1+cu124` [130] and `B3`: `2.13.0+cu132` [127]).
  - Extended suite II (`R7–R9`): `112` checkpoints (`72` invariant, `B3`: `2.13.0+cu132`, RTX 4090, driver `595.71.05`).
- **Exact-invariance verification:** All `374/374` invariant checkpoints achieve `100.0%` post-truncation last-bucket Top-10 overlap and `0.0%` hit flips across five sealed permutations (`0` violations); all `18/18` all-bucket-invariant checkpoints (`12` `ABSP-Mean` + `6` `AB-TiedPos`) also achieve `100.0%` all-bucket overlap.
- **Four zero-parameter remedies:** `ID-Canon` / `Shuffle+Canon` (canonical intra-bucket sorting, optional training-time GPU bucket shuffling), `LB-TiedPos` / `AB-TiedPos` (tied positional indices), and `LBSP-Mean` / `ABSP-Mean` (deterministic set pooling).

---

## Repository Structure

| Path | Description |
| --- | --- |
| `src/` | Pure PyTorch + NumPy training, evaluation, and diagnostic framework (`pooling.py`, `models.py`, `protocol.py`, `train_eval.py`, `freeze_onlineretail.py`, `run_*suite.py`, `eval_*diagnostics.py`, `benchmark_costs.py`). |
| `manifests/` | Frozen `dataset_contracts.json` (SHA-256 digests and exact split counts for all 5 benchmarks) and 1-indexed `item_id_map.csv` bijections. |
| `tests/` | Unit tests for bit-exact tie invariance (`lbsp_*`, `absp_*`, `lb_tied_pos`, `ab_tied_pos`), GPU bucket shuffling, and dataset contract checks. |
| `manuscript_neurocomputing/` | Manuscript LaTeX source (`main.tex`, `references.bib`, `tables/`, `figures/`), standalone `Supplementary_Material.pdf` / `.tex`, `Highlights.txt`, and `README_REPRODUCIBILITY.md`. |
| `manuscript_neurocomputing/supplementary_data/` | 28 machine-readable CSV result tables (including the 633-checkpoint ledger and 105-row LMM input matrix `lmm_inputs.csv` [84 `vs_Control` + 21 `vs_IDCanon_ML1M`]) and `table1_verification_log.txt` (50/50 SHA-256 + 78 unique Online Retail checkpoint audit). |
| `manuscript_neurocomputing/scripts/` | Reproducible table/figure builders, `verify_table1_stats.py`, `audit_manuscript.py`, and `pack_elsevier_em.py`. |

> For the complete table-by-table and figure-by-figure mapping from `supplementary_data/*.csv` to the manuscript and supplementary material, see [`manuscript_neurocomputing/README_REPRODUCIBILITY.md`](manuscript_neurocomputing/README_REPRODUCIBILITY.md).

---

## Quick Verification

1. **Verify Table 1 statistics, SHA-256 contracts, and completed Online Retail runs** (read-only):
   ```bash
   python manuscript_neurocomputing/scripts/verify_table1_stats.py \
       --out manuscript_neurocomputing/supplementary_data/table1_verification_log.txt
   ```
   Pass `--core-data-root <path-to-core-processed>` to additionally re-hash all 40 MovieLens-1M and Amazon frozen CSV files (50/50 total).

2. **Freeze UCI Online Retail from the official UCI archive** (`online_retail_uci.zip`, UCI ML Repository ID 352):
   ```bash
   python src/freeze_onlineretail.py
   ```

3. **Run unit tests for exact invariance and dataset contracts:**
   ```bash
   python tests/test_smoke_all_models.py
   ```

4. **Compile manuscript and supplementary material:**
   ```powershell
   cd manuscript_neurocomputing
   powershell -ExecutionPolicy Bypass -File compile.ps1 -Target main
   powershell -ExecutionPolicy Bypass -File compile.ps1 -Target Supplementary_Material
   ```

---

## License & Citation

This repository is released for academic reproducibility alongside the manuscript. Raw third-party datasets and model checkpoints are excluded under provider terms; SHA-256 dataset contracts and complete aggregate CSV results are included. If you use this code or diagnostic protocol, please cite the paper and Zenodo archive (`https://doi.org/10.5281/zenodo.25410074`, `v3.0.0`; all versions: `https://doi.org/10.5281/zenodo.23879414`).
