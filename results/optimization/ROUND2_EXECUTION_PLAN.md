# Stage 2 Round 2: Finalist Validation & Execution Plan

> **Status:** **Prepared & Verified (NOT Launched — Zero Colab Compute Consumed)**  
> **Target Design:** `10` paired seeds (**`42–51`**) at **`1,200 NFE`** across `4` single-objective algorithms (`CMA-ES`, `PSO`, `SFC-LSHADE`, `L-SHADE`) and `2` multi-objective algorithms (`C-MOEA/D-L2`, `MOEA/D`).  
> **Workload Summary:** Out of `60` required runs, **`16` valid `1,200-NFE` runs already exist** and are reused verbatim; **`44` new runs** are balanced across Colab Account 1 (`21` runs, ~`67 min`) and Colab Account 2 (`23` runs, ~`74 min`).

---

## 1. Verified Inventory of Existing Checkpoints (`Section 1`)

Every existing checkpoint on disk was inspected directly via file timestamps, NFE budgets, feasibility flags, and git commit history (`b23ac6f` / `8918684`); full per-run rows are recorded in [ROUND2_RUN_INVENTORY.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/ROUND2_RUN_INVENTORY.csv).

| Algorithm | Target Role | Target Seeds | Existing Valid `1,200-NFE` Seeds | Source Directory | Opt Eval Env | Missing Seeds (`1,200 NFE`) |
|---|---|---|---:|---|---|---|
| **`CMA-ES`** | Single-Obj Finalist | `42–51` | **`42, 43, 44`** (`3`) | [account_1/checkpoints/full/](file:///home/raghuldpr/Desktop/Research/results/optimization/full/account_1/checkpoints/full) | Colab T4 GPU (`8918684`) | **`45–51` (`7` runs)** |
| **`PSO`** | Single-Obj Finalist | `42–51` | **`42, 43, 44`** (`3`) | [account_2/checkpoints/full/](file:///home/raghuldpr/Desktop/Research/results/optimization/full/account_2/checkpoints/full) | Colab T4 GPU (`8918684`) | **`45–51` (`7` runs)** |
| **`SFC-LSHADE`** | Proposed Single-Obj | `42–51` | **`42, 43, 44, 45`** (`4`) | [full/checkpoints/](file:///home/raghuldpr/Desktop/Research/results/optimization/full/checkpoints) | Colab T4 GPU (`task-293` follow-up) | **`46–51` (`6` runs)** |
| **`L-SHADE`** | Single-Obj Control | `42–51` | **`42, 43, 44`** (`3`) | [account_1/checkpoints/full/](file:///home/raghuldpr/Desktop/Research/results/optimization/full/account_1/checkpoints/full) | Colab T4 GPU (`8918684`) | **`45–51` (`7` runs)** |
| **`C-MOEA/D-L2`** | Multi-Obj Finalist | `42–51` | **`42, 43, 44`** (`3`) | [account_2/checkpoints/full/](file:///home/raghuldpr/Desktop/Research/results/optimization/full/account_2/checkpoints/full) | Colab T4 GPU (`8918684`) | **`45–51` (`7` runs)** |
| **`MOEA/D`** | Multi-Obj Control | `42–51` | **`0`** *(only `42–44` at `300 NFE` in `screening/`)* | [screening/checkpoints/](file:///home/raghuldpr/Desktop/Research/results/optimization/screening/checkpoints) | N/A (`300 NFE` only) | **`42–51` (`10` runs)** |
| **Totals** | **6 algorithms** | **60 runs** | **`16` valid reused** | — | — | **`44` new runs** |

### Preserved Non-Finalist Reference Runs (Never Overwritten, Excluded from Round 2 Expansion)
- `AttackAware-SFC-LSHADE` (`42, 43, 44` at `1,200 NFE` in `account_1`) — **not promoted** as an optimizer winner due to `-1.0 dB` validation PSNR drop, `0.838 dB` PSNR variance, worse worst-case cropping (`0.1596` vs `0.1825`), and non-stationary adaptive weights; retained strictly for reference.
- `Constrained-BO` (`42, 43, 44` at `1,200 NFE` in `account_1`) and `DE` (`42, 43, 44` at `1,200 NFE` in `account_2`) — preserved in [stage2_execution_log.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/stage2_execution_log.csv).

---

## 2. Scientific Validation Protocol & Independent Holdout Blocker (`Section 3`)

### 2.1 Shared Evaluation & Consistency Guarantees
- **Parameter vector & bounds:** $\alpha = [\alpha_{\text{LL}}, \alpha_{\text{LH}}, \alpha_{\text{HL}}, \alpha_{\text{HH}}]$ with LL $\in [0.003, 0.015]$ and LH/HL/HH $\in [0.003, 0.025]$ across all 6 algorithms.
- **Constraints:** `PSNR >= 38.0 dB` and `SSIM >= 0.90` via unified dimensionless violation $\phi(\alpha)$.
- **Optimization vs. Validation vs. Exploratory Partitions ([patient_splits.json](file:///home/raghuldpr/Desktop/Research/results/optimization/patient_splits.json)):**
  - `opt_images` (**optimization partition**, 4 patients: `89, 121, 583, 731`) × `TRAINING_ATTACKS` (8 attacks): used strictly inside the `1,200-NFE` search loop.
  - `val_images` (**development and algorithm-selection partition**, 4 patients: `116, 245, 631, 811`) × `VALIDATION_ATTACKS` (6 attacks): untouched inside optimization; used for Round 2 candidate comparison and finalist selection.
  - Previously evaluated `test_images` (**exposed exploratory partition**, 12 patients: `459..1286`) × `TEST_ATTACKS` + `GEOMETRIC_TEST_ATTACKS`: already observed in Stage 1 and Round 1; reported only as exposed exploratory evidence, **not** an untouched final test set.
- **Unified Local CPU Reference Post-Evaluation:** Every optimization checkpoint (whether produced on Colab T4 GPU or locally) is post-evaluated on the **exact same local CPU reference environment** via `--stage round1_report --recompute-eval` (`0` optimization NFEs) before final comparison tables or statistical tests are generated. This eliminates the OpenBLAS/LAPACK `crop_border_15` discrepancy discovered in Round 1 and keeps optimization objective curves strictly separate from validation metrics.

### 2.2 Explicit Blocker: Independent Final Holdout Inside the 20-Image Pilot
> [!CAUTION]
> **Blocker Reported — Cannot Construct a Genuinely Untouched Final Test Set Inside Existing `data/`:**  
> Inspection of `data/chestxray14/images/` confirms there are **exactly 20 images** total (`20` unique patient IDs), and all 20 are already assigned (`4 opt + 4 val + 12 test`). Furthermore, the `12` `test_images` were **already evaluated and inspected** during Stage 1 screening (`300 NFE`) and Stage 2 Round 1 (`1,200 NFE`).  
> Therefore, per Round 2 rules:
> 1. The existing `test_images` (`12` patients) **MUST be treated as exploratory / previously exposed**, not as an untouched final holdout.
> 2. We **do not** modify or re-slice the existing `20` files inside `data/` (`AGENTS.md` Rule 7).
> 3. **Recommendation for a genuinely independent final test set (Stage 3):** Keep the existing `data/chestxray14/` pilot untouched, and add a new **disjoint external holdout cohort** (without touching `opt`/`val` splits): (a) $\ge 50\text{--}100$ new NIH ChestX-ray14 patient IDs disjoint from all 20 pilot IDs, plus (b) cross-modality medical slices from **BraTS (MRI)** and **LIDC-IDRI (CT)** in separate `data/` subdirectories, evaluated **once** on the frozen Round 2 winner.

---

## 3. Multi-Objective & Decoder-Fusion Protocol (`Section 5`)

- **Compared Algorithms:** `C-MOEA/D-L2` (`42–51`) vs. standard `MOEA/D` (`42–51`), sharing identical `pop_size=30`, `n_neighbors=6`, `max_replace=2`, `delta_nbr=0.9`, `f_de=0.5`, Das-Dennis weight vectors, paired LHS initialization, and `1,200 NFE`.
- **Pareto Quality Metrics (Fixed Normalization & Reference Point `(1, 1, 1)`):**
  - 3D Hypervolume `hv_3d` over `[f_qual, f_rec, f_rob]` and 2D Hypervolume `hv_2d` over `[f_qual, f_rob]`.
  - Feasible archive size (`pareto_size`), Schott spacing (`pareto_spacing`), front extent (`pareto_extent`), and `feasibility_rate`.
- **Pre-Specified Reproducible Solution-Selection Rules (Pre-Registered Before Viewing Round 2 Results):**
  1. **Normalized Knee (`select_knee_point`):** Min-max normalizes the feasible Pareto archive over `[f_qual, f_rec, f_rob]` and picks the point with minimum $L_2$ distance to the archive ideal (documented in Round 1 as favoring high PSNR ~`45.6 dB`).
  2. **Constrained Operating-Point Rule (`PSNR >= 41.5 dB` Robustness-Max):** Filters the feasible Pareto archive to solutions satisfying `psnr_mean >= 41.5 dB` and `ssim_mean >= 0.95` on optimization images, then selects the point minimizing `f_rob` (maximizing attack robustness within diagnostic quality bounds — enabling direct matched-quality comparison against single-objective solutions around ~`41.8 dB`).
  Both rules are evaluated on `val_images` via the common local CPU reference stack.
- **Decoder Fusion (`--stage fusion`, `0` Optimization NFEs):**
  - Updated in [experiment_runner.py](file:///home/raghuldpr/Desktop/Research/src/optimization/experiment_runner.py) to read merged Round 2 mean $\alpha$ vectors (`CMA-ES`, `PSO`, `SFC-LSHADE`, `L-SHADE`, `C-MOEA/D-L2`, `MOEA/D`) plus baselines (`baseline_uniform_0.010`, `baseline_two_tier`) and compare all 6 `FUSION_METHODS` (`equal`, `alpha_sq`, `median`, `trimmed_mean`, `reliability_fisher`, `reliability_fisher_centered`) on `val_images` (`decoder_fusion_comparison.csv`) using zero extra optimization NFEs.

---

## 4. Balanced Colab Account Configurations & Provenance (`Section 6`)

Both configs use explicit per-algorithm `"run_specs"` (now supported natively by [experiment_runner.py](file:///home/raghuldpr/Desktop/Research/src/optimization/experiment_runner.py) and [colab_stage2_runner.ipynb](file:///home/raghuldpr/Desktop/Research/notebooks/colab_stage2_runner.ipynb)) so existing `42–44` / `42–45` checkpoints are **never rerun or overwritten**:

| Colab Account | Config File | Assigned Runs (`run_specs`) | New Runs | Est. T4 Runtime (`~3.2 min/run`) | Isolated Drive Paths |
|---|---|---|---:|---:|---|
| **Account 1** | [colab_account_1.json](file:///home/raghuldpr/Desktop/Research/notebooks/configs/colab_account_1.json) | `CMA-ES` (`45–51`: 7)<br>`L-SHADE` (`45–51`: 7)<br>`C-MOEA/D-L2` (`45–51`: 7) | **`21`** | **~67 min** (+3–5 min setup) | `MyDrive/Medical-Watermarking/account_1/{checkpoints,results}/full/` |
| **Account 2** | [colab_account_2.json](file:///home/raghuldpr/Desktop/Research/notebooks/configs/colab_account_2.json) | `PSO` (`45–51`: 7)<br>`SFC-LSHADE` (`46–51`: 6)<br>`MOEA/D` (`42–51`: 10) | **`23`** | **~74 min** (+3–5 min setup) | `MyDrive/Medical-Watermarking/account_2/{checkpoints,results}/full/` |

- **Provenance & Recovery:**
  - Every new checkpoint records `seed`, `max_nfe`, `algo_kwargs`, `code_version` (`git rev-parse --short HEAD`), `account_id`, `wall_time_sec`, and `eval_env` inside both `experiment_config` and `summary`.
  - `_run_parallel_tasks` checks both local `/content/` checkpoints and Drive backups before launching any seed, restores valid completed runs automatically, resumes `SFC-LSHADE` mid-run checkpoints every `100` NFE, and never overwrites completed JSONs.
  - Because each account fits well under even a `110-minute` (`1h 50m`) Colab free-tier T4 session, both can run simultaneously (or sequentially on one account into isolated `account_1/` and `account_2/` folders).

---

## 5. Planned Post-Run Merge & Analysis Workflow (Do Not Execute Until Both Accounts Finish)

1. Copy downloaded `account_1/` and `account_2/` outputs into [results/optimization/full/](file:///home/raghuldpr/Desktop/Research/results/optimization/full).
2. Run unified local CPU reference post-evaluation (`0` optimization NFEs) across all merged checkpoints:
   ```bash
   .venv/bin/python -m src.optimization.experiment_runner \
     --stage round1_report --workers 3 --recompute-eval \
     --extra-ckpt-dirs results/optimization/full/account_1/checkpoints/full results/optimization/full/account_2/checkpoints/full
   ```
3. Run decoder-fusion comparison (`0` optimization NFEs):
   ```bash
   .venv/bin/python -m src.optimization.experiment_runner --stage fusion
   ```
4. Execute the controlled 3-seed `SFC-LSHADE` ablation screening documented in [ROUND2_ABLATION_PLAN.md](file:///home/raghuldpr/Desktop/Research/results/optimization/ROUND2_ABLATION_PLAN.md).
5. Run 10-seed Friedman + Holm-Bonferroni + paired Wilcoxon + rank-biserial statistical tests on `val_images` (and separately report `C-MOEA/D-L2` vs. `MOEA/D` hypervolume/Pareto comparisons).
