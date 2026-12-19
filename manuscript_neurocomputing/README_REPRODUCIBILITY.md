# Reproducibility Guide & Artifact Map (v3.0.0)

**Manuscript:** *Timestamp Ties in Neural Sequential Recommendation: Diagnosis and Exact-Invariance Remedies*  
**Authors:** Chunjie Yan, Jingjing Fan\* (Hebei University of Architecture)  
**Target Journal:** *Neurocomputing* (Elsevier)  
**GitHub:** `https://github.com/chunjieyan/yanchunjie` (`v3.0.0`)  
**Zenodo Version 3.0.0 DOI:** `https://doi.org/10.5281/zenodo.25410074`  
**Zenodo Concept DOI (all versions):** `https://doi.org/10.5281/zenodo.23879414`

---

## 1. Benchmark & Checkpoint Suite (633 Completed Models)

| Suite | Blocks | PyTorch / CUDA Build (Tag) | Completed Models | Invariant | Non-Invariant |
|---|---|---|---:|---:|---:|
| Core Multi-Backbone | `stage1`–`stage4` + legacy `SASRec` | `2.4.x` (`B1`, exact string n.l.) | 264 | 132 | 132 |
| Extended Suite I | `R1`–`R6` | `2.5.1+cu124` (`B2`, 130) / `2.13.0+cu132` (`B3`, 127) | 257 | 170 | 87 |
| Extended Suite II | `R7` (63), `R8` (30), `R9` (19) | `2.13.0+cu132` (`B3`, 112) | 112 | 72 | 40 |
| **Total** | **All completed checkpoints** (`264 B1 + 130 B2 + 239 B3`) | — | **633** | **374** | **259** |

- All **374** invariant checkpoints pass 100.0% post-truncation last-bucket overlap and 0.0% hit-flip checks (0 violations).
- All **18** all-bucket-invariant checkpoints (12 core `ABSP-Mean` + 6 `AB-TiedPos`) pass 100.0% all-bucket overlap and 0.0% hit-flip checks (0 violations).
- Three unfinished `R1` extension directories (`sports__tim4rec__lbsp_canon__seed1001`, `sports__tim4rec__lbsp_canon__seed2025`, `sports__tim4rec__lbsp_mean__seed2025`) from an earlier wall-clock cutoff lacked `metrics.json` and are excluded from the 633 count; `Sports TiM4Rec` is evaluated strictly on matched seeds `42, 2026, 3407`.
- **`supplementary_data/lmm_inputs.csv` (105 rows):** contains the complete seed-level paired input matrix behind Main Table 6c and Supplementary Table S15 — **84 rows** with `contrast=vs_Control` (28 backbone–dataset cells × 3 seeds entering the `vs. Control` crossed REML LMM) plus **21 rows** with `contrast=vs_IDCanon_ML1M` (7 MovieLens-1M backbones × 3 seeds entering the ML-1M `vs. ID-Canon` LMM, which combine with the 63 Amazon `vs_Control` rows where `ID-Canon ≡ Control` to form the 84-row `vs. ID-Canon` LMM).
- **Code flag mapping for Table S14c:** in `src/pooling.py`, `lbsp_canon` implements `ID-Canon` (ascending-ID sorting of the final tied bucket $B_m$ with no embedding pooling or length compression), and `none` implements unpooled `Control` (`Shuffle` and `Shuffle+Canon` add identical per-epoch GPU bucket shuffling on top of these two flags).

---

## 2. Main-Paper Tables & Figures → Source Scripts & Frozen CSVs

| Asset | File | Generating Script | Primary Frozen CSV / Source |
|---|---|---|---|
| **Table 1** | `tables/table1_dataset_metadata.tex` | `scripts/build_ext3_assets.py` (verified by `scripts/verify_table1_stats.py`) | `manifests/dataset_contracts.json`, `supplementary_data/table1_verification_log.txt` |
| **Table 2** | `tables/table_build_provenance.tex` | Audited from checkpoint `config.json` & suite master logs | All 633 checkpoint logs (`264 B1 + 130 B2 + 239 B3`) |
| **Table 3** | `tables/table2_multi_backbone.tex` | `scripts/build_ext3_assets.py` (on `build_ext2_assets.py`) | `supplementary_data/master_summary.csv` |
| **Table 4** | `tables/table4_four_methods.tex` | `scripts/build_ext3_assets.py` | `master_summary.csv` + `R1` `*__sasrec__none__shuftr__*/metrics.json` |
| **Table 5** | `tables/table_m3_ml1m_decomposition.tex` | `scripts/build_ext3_assets.py` | `supplementary_data/ext3_ml1m_daystrict_and_train_infer.csv` |
| **Table 6** | `tables/table6_cross_backbone_lbsp.tex` | `scripts/build_ext3_assets.py` | `ext3_samebuild_ml1m_and_lmm.csv`, `lmm_inputs.csv`, `master_summary.csv`, `paired_contrasts.csv` |
| **Table 7** | `tables/table7_pooling_ablation_absp.tex` | `scripts/build_ext3_assets.py` | `supplementary_data/master_summary.csv`, `paired_contrasts.csv` |
| **Table 8** | `tables/table8_invariance_taxonomy.tex` | `scripts/build_ext3_assets.py` | `ext1_invariance_contrasts.csv`, `R1`/`R8` `metrics.json` |
| **Table 9** | `tables/table_m2_cross_backbone_shufcanon.tex` | `scripts/build_ext3_assets.py` (+ per-seed build tags) | `supplementary_data/ext3_cross_backbone_shufcanon.csv` |
| **Table 10** | `tables/table9_external_and_grain.tex` | `scripts/build_ext3_assets.py` | `ext2_onlineretail_basket_and_wbt.csv`, `ext1_onlineretail_and_grain.csv`, `ext3_wbt_pretrunc_and_basket.csv`, `ext3_ml1m_daystrict_and_train_infer.csv` |
| **Table 11** | `tables/table_causal_swap_main.tex` | `scripts/build_ext3_assets.py` | `supplementary_data/ext3_swap_and_grad_3seed.csv` |
| **Table 12** (App. A) | `tables/appendix_extended_diagnostics.tex` | `scripts/build_ext3_assets.py` | `ext1_ref_vs_perm.csv`, `ext3_swap_and_grad_3seed.csv` |
| **Table 13** (App. B) | `tables/appendix_unified_costs.tex` | `scripts/build_ext3_assets.py` | `ext2_robust_cost_profile.csv` |
| **Fig. 1** | `figures/Fig1.pdf` | `scripts/build_ext3_assets.py` | `ext3_swap_and_grad_3seed.csv` (3-seed Panel c) + Beauty seed-42 case |
| **Fig. 2** | `figures/Fig2.pdf` | `scripts/build_ext3_assets.py` | Formulation diagram (numbers from Tables 1, 2, 13) |
| **Fig. 3–4, 6–8** | `figures/Fig{3,4,6,7,8}.pdf` | `scripts/build_neurocomp_figures.py` / `build_ext1_figures.py` | `master_summary.csv`, `paired_contrasts.csv` |
| **Fig. 5** | `figures/Fig5.pdf` | `scripts/build_ext2_assets.py` | `ext1_bucket_stratified.csv` |
| **Fig. 9** | `figures/Fig13.pdf` | `scripts/build_ext3_assets.py` | `ext3_cross_backbone_shufcanon.csv` |
| **Fig. 10** | `figures/Fig12.pdf` | `scripts/build_ext3_assets.py` | `ext3_swap_and_grad_3seed.csv`, `ext1_onlineretail_and_grain.csv` |
| **Fig. 11** (App. B) | `figures/Fig10.pdf` | `scripts/build_ext2_assets.py` | `ext2_robust_cost_profile.csv` |

---

## 3. Supplementary Material Tables & Figures

| Asset | File | Primary Frozen CSV |
|---|---|---|
| **Table S1** (633-model ledger & 78 Online Retail checkpoints) | `tables/supp_model_ledger.tex` | `ext2_model_ledger.csv` + `R7`–`R9` counts |
| **Table S2** (Core cross-seed overlap) | `tables/table3_sensitivity.tex` | `master_summary.csv` |
| **Table S3** (Pooled vs. singleton) | `tables/table5_lbsp_subgroups.tex` | `paired_contrasts.csv` |
| **Table S4** (Beauty grid & OR sibling check) | `tables/supp_r6_r8_details.tex` | `ext2_grid_and_tisasrec.csv`, `ext3_ml1m_daystrict_and_train_infer.csv`, `ext3_cross_backbone_shufcanon.csv`, `ext3_wbt_pretrunc_and_basket.csv` |
| **Table S5 / Fig. S1** (Seed pairs & bootstrap) | `tables/appendix_seed_pair_reference.tex`, `figures/Fig9.pdf` | `paired_contrasts.csv` |
| **Table S6** (Distinct-order diagnostics) | `tables/appendix_table_secondary.tex` | `master_summary.csv` |
| **Table S7** (Per-seed breakdown) | `tables/appendix_per_seed_accuracy.tex` | `suite_ledger.csv` |
| **Table S8** (Ensemble inference cost) | `tables/appendix_measured_costs.tex` | `unified_cost_profile.csv` |
| **Table S9** (Sampled-LOO calibration) | `tables/appendix_calibration.tex` | `master_summary.csv` |
| **Tables S10–S12 / Fig. S2** (Trajectories & warm/cold) | `tables/appendix_x7_*.tex`, `figures/Fig11.pdf` | `suite_ledger.csv`, `training_log.csv` |
| **Table S13** (Within-model vs. cross-seed, 5 datasets) | `tables/table_m9_within_vs_cross_seed.tex` | `ext3_swap_and_grad_3seed.csv` |
| **Table S14** (ML-1M cross-build audit, `Shuffle+Canon` cost & 29-pair rerun noise) | `tables/supp_build_and_rerun_audits.tex` | `ext3_samebuild_ml1m_and_lmm.csv`, `shuffle_canon_cost_profile.csv` |
| **Table S15** (LMM sensitivity, HKSJ archive, `k=4/28` diff & all 105 LMM inputs) | `tables/supp_lmm_ledger.tex` | `ext3_samebuild_ml1m_and_lmm.csv`, `lmm_inputs.csv` |

---

## 4. Key Pipeline & Compilation Commands

1. **Freeze UCI Online Retail (first-purchase 5-core, ≥3 distinct invoice timestamps):** `python -m src.freeze_onlineretail`
2. **Verify Table 1 statistics, SHA-256 contracts (50/50), and Online Retail runs (78 unique / 100 scanned files):** `python scripts/verify_table1_stats.py --out supplementary_data/table1_verification_log.txt` (pass `--core-data-root <path>` to re-hash ML-1M/Amazon CSVs).
3. **Run invariance unit tests:** `python tests/test_invariance_extended_smoke.py` and `python tests/test_smoke_all_models.py`
4. **Run Extended Suite II training (112 jobs):** `python -m src.run_ext3_suite --workers-ml1m 6 --workers-light 8`
5. **Run diagnostics & crossed REML LMM (6 CSVs):** `python -m src.eval_diagnostics`
6. **Rebuild tables & figures from frozen CSVs:** run `python scripts/build_ext2_assets.py` followed by `python scripts/build_ext3_assets.py` (or inspect `tables/table_build_provenance.tex`, `tables/supp_build_and_rerun_audits.tex`, and `tables/supp_lmm_ledger.tex` directly).
7. **Compile PDFs (Windows PowerShell):** `.\compile.ps1 -Target main` and `.\compile.ps1 -Target Supplementary_Material`.
8. **Audit & pack submission bundles:** `python scripts/audit_manuscript.py` and `python scripts/pack_elsevier_em.py`.

---

## 5. Zenodo Release v3.0.0

Archived on Zenodo under version 3.0.0 DOI `https://doi.org/10.5281/zenodo.25410074` (all versions concept DOI `https://doi.org/10.5281/zenodo.23879414`), containing all 28 `supplementary_data/*.csv` files (including `lmm_inputs.csv`), `table1_verification_log.txt`, `scripts/verify_table1_stats.py`, `src/eval_diagnostics.py`, `README_REPRODUCIBILITY.md`, and `Supplementary_Material.pdf` for:  
***Timestamp Ties in Neural Sequential Recommendation: Diagnosis and Exact-Invariance Remedies***.
