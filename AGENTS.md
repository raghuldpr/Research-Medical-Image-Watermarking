# Research Project Rules (`AGENTS.md`)

All agents and contributors working in this repository must follow these rules strictly:

1. Implement and validate the fixed-alpha DWT-SVD baseline first.
2. PSO and DE must be implemented separately after baseline validation.
3. Never fabricate experimental results, citations, or research findings.
4. Verify research papers using their DOI or reliable publisher sources.
5. Use patient-wise data splitting to prevent data leakage.
6. Fix and record random seeds for reproducibility.
7. Never modify original files inside `data/`.
8. Record experiment configurations, metrics, and logs inside `results/`.
9. Keep baseline, PSO, and DE experiments separate.
10. Use equal optimization budgets for fair comparisons.
11. Document preprocessing, attacks, evaluation metrics, and experimental settings.
12. Never claim research novelty without verifying existing literature.

---

## Current Experiment Context & Laptop Handoff (`results/comparison_ganic/`)

- **Frozen Reference Method (DO NOT MODIFY):**
  - 1-level Haar DWT + principal-component SVD on `LL, LH, HL, HH` with `pso_alpha` from `configs/final_evaluation_frozen.json` and `reliability_fisher_centered` decoder.
  - Frozen 100-patient evaluation artifacts reside in `results/final_evaluation/full/` and `configs/final_evaluation_frozen.json` (`fresh_patient_manifest.json` lists the 100 fresh NIH ChestX-ray14 patients and SHA-256 digests).
  - Never modify `data/`, `configs/`, `src/`, or `results/final_evaluation/`.

- **Ganic & Eskicioglu (2004) Comparison Setup (`results/comparison_ganic/`):**
  - **Primary source verified:** Ganic & Eskicioglu (2004), *"Robust DWT-SVD domain image watermarking: embedding data in all frequencies"*, ACM MM&Sec '04, DOI `10.1145/1022431.1022461` (Page 3, Section 2 Embedding Steps 1–6 & Extraction Steps 1–4, unnumbered equations; Page 4, Section 3 Haar wavelet, `alpha_LL = 0.05`, `alpha_other = 0.005`, 10:1 ratio).
  - **Calibrated scaling (FROZEN — DO NOT RETUNE):** Calibrated strictly on `opt_images` (`89, 121, 583, 731`) in `results/comparison_ganic/calibration_opt_images.json` preserving the 10:1 ratio: `s_star = 0.019197165268028588` (`alpha_LL = 0.19197165268028588`, `alpha_HL = alpha_LH = alpha_HH = 0.019197165268028588`), matching `pso_alpha` `opt_images` mean PSNR (`41.8698 dB`).
  - **Completed & verified:** 2-image smoke test (`results/comparison_ganic/smoke/`) passed numerical parity (`max |delta pNC| = 1.11e-16` vs. `local_smoke_test`) and implementation checks (`float64` round-trip `9.73e-12`).
  - **Pending full run (execute cleanly from 0/100 on 16 GB RAM i5-13th Gen laptop in one single environment):**
    - Run `results/comparison_ganic/run_comparison.py --mode full --workers 8 --fresh-img-dir <path-to-chestxray14_fresh/images>`.
    - Script automatically verifies SHA-256 of all 100 images, saves `environment_versions.json`, regenerates `key_svd_factors.npz`, saves per-patient SVD factors under `results/comparison_ganic/full/svd_factors/`, reruns `pc_svd_pso::reliability_fisher_centered` alongside `ganic2004` (`LL`, `HL`, `LH`, `HH`, `equal` [labelled as our adaptation], `ORACLE_best_band_per_attack`), runs both negative controls (20 forged keys on watermarked images + 20 genuine keys on clean & attacked unwatermarked images), computes per-patient and pooled FAR, paired per-patient Wilcoxon/Holm/95% CI tests (including PSNR and SSIM), and lists every attack where Ganic beats `pc_svd_pso`.
  - **Reporting rules:**
    1. Pre-registered rule: **High pNC with high false acceptance is NOT counted as better robustness**; always report Ganic's robustness alongside its forged-watermark and unwatermarked-host FARs.
    2. Main comparisons: `pc_svd_pso::reliability_fisher_centered` vs. `ganic2004::LL` (fixed) and vs. `ganic2004::ORACLE_best_band_per_attack`; label `ganic2004::equal` explicitly as our adaptation.
    3. State accurately that Ganic's `LL` band carries genuine watermark signal (e.g., clean and JPEG recovery with low/zero unwatermarked clean FAR) alongside its FPP vulnerability; do not claim all its pNC is false positive.
    4. If mean PSNR on the 100 patients differs by `> 0.1 dB`, report it and do NOT retune.
    5. Report every attack where Ganic beats `pc_svd_pso`, and document all deviations from the 2004 paper.
