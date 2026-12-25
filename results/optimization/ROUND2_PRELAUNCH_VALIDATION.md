# Round 2 Pre-Launch Scientific & Technical Verification Report

> **Verification Status:** **PASSED (Ready to Commit & Push; Launch Deferred Until User Approval)**  
> **Scope:** Independent audit of `SFC-LSHADE` cross-commit compatibility, evaluation partition freezing, multi-objective selection rules & hypervolume normalization, actual CUDA vs. CPU execution profile, Round 2 inventory (`44` new + `16` reused), `SFC-LSHADE` ablation design (`18` screening runs), Ruff/pytest checks, and `data/` SHA-256 integrity.

---

## Summary of Required Pre-Launch Decisions

1. **Are old `SFC-LSHADE` seeds (`42–45`) scientifically compatible?**  
   **YES — 100% compatible.** Proved by both an **empty Git diff** (`b23ac6f` to `8918684` and working tree) across all optimization/watermarking core modules (`sfc_lshade.py`, `constraints.py`, `objective.py`, `budget_tracker.py`, `gpu_backend.py`, `embedding.py`, `extraction.py`, `dwt.py`, `attacks.py`) and **16-decimal-digit identical Colab `NFE=30` fitness parity** (`0.6270642274818543`, `41.69836866717914 dB`, `0.9594822824001312`) between `SFC-LSHADE_seed42.json` and post-`8918684` Colab `CMA-ES_seed42`.
2. **Are any reruns of existing `1,200-NFE` seeds necessary?**  
   **NO.** All `16` existing Round 1 seeds across the Round 2 suite (`SFC-LSHADE` `42–45`, `CMA-ES` `42–44`, `PSO` `42–44`, `L-SHADE` `42–44`, `C-MOEA/D-L2` `42–44`) remain valid and reused verbatim.
3. **Final number of new and reused experiments:**
   - **Round 2 Finalist + Control Comparison (`60` total across `6` algorithms × `42–51`):** **`16` reused + `44` new runs** (`21` on Colab Account 1 + `23` on Colab Account 2), plus **`9` preserved reference-only `1,200-NFE` runs** (`AttackAware-SFC-LSHADE`, `Constrained-BO`, `DE` `42–44`) and **`3` Stage 1 `300-NFE` `MOEA/D` screening runs** (not reused in `1,200-NFE`).
   - **Staged `SFC-LSHADE` Ablation Screening (separate `ablations/` run after Round 2):** **`18` new runs** (`6` configs × paired seeds `42–44` at `1,200 NFE`).
4. **Is the Colab T4 GPU actually used?**  
   **YES — in a hybrid architecture (`GpuObjectiveEvaluator`):** batched float32 embedding, PSNR/SSIM (`avg_pool2d`), `6/8` optimization attacks, Haar slicing, `torch.einsum` extraction, and batched `pNC`/`uNC`/`BER` execute on CUDA (`3.627×` measured T4 speedup, `642.16 MB` peak VRAM, `0.1512 s/NFE` vs. `0.5485 s/NFE` Colab 2-vCPU). Host SVD (`np.linalg.svd`), PyWavelets IDWT at startup, `2/8` JPEG compression attacks (`cv2`), optimizer updates, and all post-run `val_images`/`test_images` evaluations remain on **CPU**.
5. **Are statistical and multi-objective protocols frozen?**  
   **YES.** Both `select_knee_point` and pre-registered `select_constrained_operating_point(psnr_min=41.5, ssim_min=0.95)` are frozen in [comparison.py](file:///home/raghuldpr/Desktop/Research/src/optimization/comparison.py) prior to Round 2 launch, reference point `(1, 1, 1)` is mathematically verified, and paired 10-seed Friedman + Holm-Bonferroni + Wilcoxon + rank-biserial tests operate strictly on `val_images` post-evaluated via the unified local CPU reference stack.
6. **Do all tests and integrity checks pass?**  
   **YES** (verified below after final edits: Ruff clean, 76 unit tests passing, `data/` 20/20 SHA-256 unchanged).
7. **Is the project ready to push and launch?**  
   **YES (code/configs/plans ready to freeze locally and push when approved), with one explicit dataset blocker documented:** the existing 20-image pilot contains **zero unexposed patients** for an independent Stage 3 final test set; see Section 2 below.

---

## 1. Detailed `SFC-LSHADE` Code-Version Compatibility Audit

- **Git Diff Evidence (`b23ac6f` → `8918684` → working tree):**
  - `src/optimization/sfc_lshade.py`: **0 lines changed**
  - `src/optimization/constraints.py`: **0 lines changed**
  - `src/optimization/objective.py`: **0 lines changed**
  - `src/optimization/budget_tracker.py`: **0 lines changed**
  - `src/gpu_backend.py`, `src/embedding.py`, `src/extraction.py`, `src/dwt.py`, `src/attacks.py`: **0 lines changed**
  - `src/optimization/experiment_runner.py` (`b23ac6f..8918684`): added post-optimization `_evaluate_split_streaming` on `val_images`, `round1_report`, and `--account-config` CLI parsing; optimization inputs (`opt_images`, `w_bin` seed 42, `TRAINING_ATTACKS`, `attack_seed=42`, `mode="robustness"`, `backend="auto"`, `run_sfc_lshade` hyperparameters) remained **100% unchanged**. Working-tree updates after `8918684` only added `--recompute-eval`, `run_specs`, `code_version`/`account_id`/`eval_env` logging, `Abl_LSHADE_AdaptiveOnly`, and `val_images` support in `ablations`/`fusion`.
- **Empirical Execution & 16-Digit Determinism Evidence:**
  - `SFC-LSHADE_seed42..45.json` wall times (`188.04s`, `190.71s`, `192.19s`, `191.51s`) match Colab T4 `GpuObjectiveEvaluator` timings (`~189–191s` for Account 1 `CMA-ES`/`L-SHADE`).
  - At `NFE = 30`, `SFC-LSHADE_seed42.json` (`best_objective = 0.6270642274818543`, `best_psnr_mean = 41.69836866717914`, `best_ssim_mean = 0.9594822824001312`, `best_pnc_attack_mean = 0.699679933488369`) matches post-`8918684` Colab `CMA-ES_seed42.json` (`0.6270642274818543`, `41.69836866717914`, `0.9594822824001312`, `0.699679933488369`) to all 16 digits (both evaluate the identical 30-point LHS warm-start under `GpuObjectiveEvaluator`).
  - **Conclusion:** `SFC-LSHADE` seeds `42–45` (`1,200 NFE`) are fully compatible with Round 2 (`46–51`) and all other finalists (`42–51`); final validation metrics for all 60 runs will be computed on the unified local CPU reference stack via `--recompute-eval`.

---

## 2. Frozen Evaluation Partitions & Dataset Holdout Blocker

- **`opt_images` (`4` patients: `89, 121, 583, 731`) — Optimization Partition:** Used exclusively inside the `1,200-NFE` objective (`TRAINING_ATTACKS`, 8 attacks).
- **`val_images` (`4` patients: `116, 245, 631, 811`) — Development and Algorithm-Selection Partition:** Untouched inside optimization and Stage 1 screening; serves as the primary Round 2 selection partition (`VALIDATION_ATTACKS`, 6 attacks).
- **`test_images` (`12` patients: `459..1286`) — Exposed Exploratory Partition:** Previously evaluated in Stage 1 (`300 NFE`) and Round 1 (`1,200 NFE`). **Blocked as an untouched final test set** because all 20 pilot images in `data/chestxray14/images/` are already allocated (`4 + 4 + 12 = 20`) and modifying existing `data/` files or splits violates `AGENTS.md` Rule 7.
- **Stage 3 Independent Final Holdout Plan:** Add new patient-disjoint external data in separate `data/` subfolders ($\ge 50\text{--}100$ unseen NIH ChestX-ray14 patients + BraTS MRI + LIDC-IDRI CT) and evaluate the frozen Round 2 winner **once** after all optimization/selection is complete.

---

## 3. Verified Multi-Objective Normalization, Reference Point & Frozen Selection Rules

- **Objective Vector (`[f_qual, f_rec, f_rob]` in [objective.py](file:///home/raghuldpr/Desktop/Research/src/optimization/objective.py)):**
  - $f_{\text{qual}} = 1 - \tfrac{1}{2}(\operatorname{clip}((\overline{\text{PSNR}} - 35)/20, 0, 1) + \overline{\text{SSIM}})$: for any feasible point ($\overline{\text{PSNR}} \ge 38\text{ dB}$, $\overline{\text{SSIM}} \ge 0.90$), $f_{\text{qual}} \le 1 - \tfrac{1}{2}(0.15 + 0.90) = 0.475 < 1.0$.
  - $f_{\text{rec}} = \tfrac{1}{2}(1 - \overline{\text{pNC}}_{\text{clean}}) + \tfrac{1}{2}\overline{\text{BER}}_{\text{clean}} \in [0, 1]$ (observed Round 1 range `[0.00046, 0.00194]`).
  - $f_{\text{rob}} = 1 - (0.75\,\overline{\text{pNC}}_{\text{att}} + 0.25\,\min_a \overline{\text{pNC}}_a) \in [0, 1]$ (observed Round 1 range `[0.32281, 0.76528]`).
  - **Reference Point `(1.0, 1.0, 1.0)`:** Strictly bounds all feasible non-trivial Pareto points ($f_i < 1.0$); verified exact in `compute_hypervolume_3d` and `compute_hypervolume_2d` ([comparison.py](file:///home/raghuldpr/Desktop/Research/src/optimization/comparison.py)).
- **Frozen Dual Selection Rules (No Post-Hoc Changes):**
  1. `select_knee_point`: Normalized $L_2$ distance to archive ideal (baseline multi-objective knee).
  2. `select_constrained_operating_point(psnr_min=41.5, ssim_min=0.95)`: Selects minimum $f_{\text{rob}}$ among feasible Pareto points achieving diagnostic quality floors **`PSNR >= 41.5 dB`** and **`SSIM >= 0.95`**, matching the ~`41.8 dB` single-objective quality operating band (where Round 1 knee defaulted to `45.6 dB` and sacrificed ~`0.11` val pNC).

---

## 4. Measured Hardware Reality (Colab T4 vs. Local CPU)

| Hardware Target | CPU `ObjectiveEvaluator` | Hybrid PyTorch `GpuObjectiveEvaluator` | Measured Peak VRAM | Speedup | Max Obj Diff vs. CPU Ref |
|---|---:|---:|---:|---:|---:|
| **Colab Tesla T4** (`14.56 GB` VRAM, 2 vCPU, `hardware_benchmark_account_1.json`) | `0.5485 s/NFE` | **`0.1512 s/NFE`** (`cuda`) | `642.16 MB` | **`3.627×`** | `0.00041` |
| **Local Laptop** (`12` logical cores, no CUDA GPU, `hardware_benchmark.json`) | **`0.2870 s/NFE`** | `1.1008 s/NFE` (`cpu`) | `0.0 MB` | `0.261×` (CPU ref wins) | `0.00044` |

- **Estimated Colab T4 Session Durations (based on measured `189.1–193.6s` per `1,200-NFE` run):**
  - Account 1 (`21` runs): `~67 min` optimization + `~4 min` setup/checks = **~71 min**.
  - Account 2 (`23` runs): `~74 min` optimization + `~4 min` setup/checks = **~78 min**.
  - Ablation screening (`18` runs, `6 × 3` seeds, post-Round-2): `~57 min` total (`~29 min` per account if split).

---

## 5. Ablation & Final Check Verification

- **6 `SFC-LSHADE` Ablation Configs Verified in [experiment_runner.py](file:///home/raghuldpr/Desktop/Research/src/optimization/experiment_runner.py):** `Abl_LSHADE_Vanilla` `(F,F,F)`, `Abl_LSHADE_L2Only` `(T,F,F)`, `Abl_LSHADE_DebOnly` `(F,T,F)`, `Abl_LSHADE_AdaptiveOnly` `(F,F,T)`, `Abl_LSHADE_L2_Deb` `(T,T,F)`, `Abl_SFC_LSHADE_Full` `(T,T,T)` — all mapping 1-to-1 to implemented booleans in [sfc_lshade.py](file:///home/raghuldpr/Desktop/Research/src/optimization/sfc_lshade.py) and evaluating `val_images` cleanly.
- **Checks Executed After Final Edits:**
  - `.venv/bin/ruff check src/ tests/` → Passed
  - `.venv/bin/pytest -q tests/` → **76 passed**
  - `data/` SHA-256 → **20/20 unchanged**
