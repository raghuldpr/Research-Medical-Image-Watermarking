# Project Research & Experimental Summary

**Title:** Enhancing Image Watermarking Through Optimisation Techniques  
**Workspace:** `/home/raghuldpr/Desktop/Research`  
**Repository:** `https://github.com/raghuldpr/Research-Medical-Image-Watermarking.git`  
**Latest Verified Snapshot:** 2026-12-26 (`76 / 76` unit tests passing, `ruff` clean, raw `data/` `20 / 20` SHA-256 unchanged)

---

## 1. Project Information & Research Architecture

### 1.1 Research Goal & Scope
This project investigates **imperceptible, attack-resilient medical image watermarking** using **1-level 2D Haar Discrete Wavelet Transform (DWT)** and **Principal-Component Singular Value Decomposition (PC-SVD)** across four embedding sub-band weights:
$$\boldsymbol{\alpha} = [\alpha_{\text{LL}},\, \alpha_{\text{LH}},\, \alpha_{\text{HL}},\, \alpha_{\text{HH}}]$$
subject to explicit image-quality feasibility floors:
$$\overline{\text{PSNR}}(\boldsymbol{\alpha}) \ge 38.0\text{ dB}, \qquad \overline{\text{SSIM}}(\boldsymbol{\alpha}) \ge 0.90$$

- **Target Clinical Modalities (Long-Term Architecture):** NIH ChestX-ray14 (Chest X-ray PNG), BraTS (Brain MRI NIfTI), and LIDC-IDRI (Lung CT DICOM).
- **Current Experimental Pilot Cohort:** **20 unmodified 8-bit grayscale PNG radiographs** (`1024 × 1024`, 1 image per patient across `20` unique patient IDs) under `data/chestxray14/images/`, with patient-wise non-overlapping partitioning ([patient_splits.json](file:///home/raghuldpr/Desktop/Research/results/optimization/patient_splits.json)):
  - **Optimization partition (`opt_images`):** `4` patients (`89, 121, 583, 731`) × `TRAINING_ATTACKS` (`8` attacks).
  - **Development & selection partition (`val_images`):** `4` patients (`116, 245, 631, 811`) × `VALIDATION_ATTACKS` (`6` attacks — strictly untouched in optimization and Stage 1).
  - **Exposed exploratory partition (`test_images`):** `12` patients (`459..1286`) × `TEST_ATTACKS` (`12` attacks) + `GEOMETRIC_TEST_ATTACKS` (`4` attacks with alignment/registration). *Because `test_images` were inspected during Stage 1 & Round 1, they are strictly labeled exploratory, not an untouched final holdout.*

### 1.2 Mandatory Governance Rules ([AGENTS.md](file:///home/raghuldpr/Desktop/Research/AGENTS.md))
1. Implement and validate fixed-alpha DWT-SVD baseline before metaheuristics.
2. Never modify original files inside `data/` (enforced by read-only guards + SHA-256 verification).
3. Maintain strict patient-wise splitting, fixed seeds (`42..51`), equal NFE budgets (`1,200 NFE`), and zero fabricated metrics/novelty.

### 1.3 Watermarking Pipeline & Core Modules
- **Watermark Payload:** $64 \times 64$ binary watermark (`seed=42`) scaled by `255.0`, Kronecker-expanded ($8 \times 8$) to $512 \times 512$, decomposed via SVD ($W_{\text{exp}} = U_{we} S_{we} V_{we}^T$, principal component $P_{we} = U_{we} S_{we}$, rank $\le 64$).
- **Embedding ([embedding.py](file:///home/raghuldpr/Desktop/Research/src/embedding.py), [dwt.py](file:///home/raghuldpr/Desktop/Research/src/dwt.py), [svd.py](file:///home/raghuldpr/Desktop/Research/src/svd.py)):** Singular-value addition $S_k^{(1)} = S_k + \alpha_k P_{we}$ per active band, reconstructed via $U_k S_k^{(1)} V_k^T$ (avoiding Liu-Tan re-SVD ambiguity), 1-level Haar IDWT, and `uint8` rounding/clipping (`np.rint` + `[0, 255]`).
- **Non-Blind Extraction ([extraction.py](file:///home/raghuldpr/Desktop/Research/src/extraction.py)):** Sub-band projection $\hat{P}_{we,k} = U_k^T (Y_k^* - Y_k) V_k / \alpha_k$, $\hat{W}_{\text{exp},k} = \hat{P}_{we,k} V_{we}^T$, $8\times 8$ block pooling, multi-band fusion ([decoder_fusion.py](file:///home/raghuldpr/Desktop/Research/src/decoder_fusion.py)), and thresholding at `127.5`.
- **Attack Suite ([attacks.py](file:///home/raghuldpr/Desktop/Research/src/attacks.py)):** Separately partitions `TRAINING_ATTACKS` (`jpeg_qf70`, `jpeg_qf50`, `gaussian_noise_002`, `salt_pepper_01`, `median_3x3`, `gaussian_blur_08`, `resize_050`, `crop_center_10`), `VALIDATION_ATTACKS` (`jpeg_qf60`, `gaussian_noise_003`, `salt_pepper_02`, `gaussian_blur_12`, `resize_075`, `crop_border_15`), `TEST_ATTACKS` (`12` attacks), and `GEOMETRIC_TEST_ATTACKS` (`rotate_pos2`, `rotate_neg5`, `translate_5_5`, `translate_neg8_4`).

---

## 2. Work Completed Chronologically Across All Phases

### Phase 1: Fixed-Alpha Baseline Implementation & Validation ([baseline_implementation_report.md](file:///home/raghuldpr/Desktop/Research/results/baseline/baseline_implementation_report.md))
- Implemented full DWT-SVD pipeline (`src/{preprocessing,dwt,svd,watermark,embedding,extraction,metrics,experiments,main}.py`) with `16/16` passing unit tests.
- Executed `1,640` baseline runs across `20` pilot radiographs (`9` uniform 4-band sweeps `0.002..0.050`, `6` two-tier/detail-only ablations, `67` independent/marginal/corner sub-band sweeps) + `1,080` FPP security trials at $\tau_{\text{pNC}} = 0.50$ (runtime `1082.56s`):
  - **Clean lossless algebraic check:** Pre-quantization `ber_float_mean == 0.0` across all `1,640` runs.
  - **Uniform `uint8` sweet spot:** `uniform_0.010` achieved `PSNR = 43.10 ± 0.15 dB`, `SSIM = 0.9656 ± 0.0067`, `pNC = 0.9975`, `BER = 0.00009` (`0` FRR across 20 genuine trials, `0` FAR across 1,000 clustered and 20 unique forged trials).
  - **Box-bound vs. joint-feasibility finding:** Asymmetric corner sweeps (`corner_LL0.015_detail0.025`: `PSNR = 36.08 dB`, `SSIM = 0.8744`) failed feasibility, proving explicit constraints are required alongside box bounds $\Omega = [0.003, 0.015] \times [0.003, 0.025]^3$.

### Phase 2: Literature Synthesis & Algorithm Formulation
Authored domain & optimization design documents under `literature/`:
- [optimization_algorithm_landscape.md](file:///home/raghuldpr/Desktop/Research/literature/optimization/optimization_algorithm_landscape.md)
- [limitations_of_existing_algorithms.md](file:///home/raghuldpr/Desktop/Research/literature/optimization/limitations_of_existing_algorithms.md)
- [proposed_algorithm_designs.md](file:///home/raghuldpr/Desktop/Research/literature/optimization/proposed_algorithm_designs.md)
- [selected_algorithm_and_mathematical_formulation.md](file:///home/raghuldpr/Desktop/Research/literature/optimization/selected_algorithm_and_mathematical_formulation.md)
- [experimental_framework.md](file:///home/raghuldpr/Desktop/Research/literature/optimization/experimental_framework.md)

Verified the orthonormal Haar analytical $L_2$-ball projection (`L2BallProjector`, [l2_bounds_verification.json](file:///home/raghuldpr/Desktop/Research/results/optimization/l2_bounds_verification.json)): pre-quantization float PSNR prediction matched exact `embed_watermark` within `1.42e-14 dB` with `0` false rejections of feasible points.

### Phase 3 — Part A: Full Portfolio Implementation & Stage 1 Screening (`45` Runs)
- Implemented **13 optimization algorithms** (`PSO`, `DE`, `JADE`, `L-SHADE`, `CLPSO`, `CMA-ES`, `NSGA-II`, `MOEA/D`, `MOPSO`, `SFC-LSHADE`, `SS-CLPSO`, `C-MOEA/D-L2`, `Constrained-BO`), plus **2 methodology extensions** (`AttackAware-SFC-LSHADE` adaptive attack weighting, `Recovery-SFC-LSHADE` clean-recovery focus, and 6-mode `decoder_fusion.py`).
- Executed **Stage 1 Screening** (`15` configurations × `3` paired seeds `42–44` at `300 NFE` = `45` runs locally on CPU, [screening_runs.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/screening/screening_runs.csv)):
  - Confirmed `Recovery-SFC-LSHADE` (`52.64 dB`, `0.281` test attack pNC) sacrifices attack robustness when optimizing clean recovery alone.
  - Identified top `1,200-NFE` Stage 2 candidates: `CMA-ES` (`0.63059`), `Constrained-BO` (`0.63056`), `PSO` (`0.63054`), `SFC-LSHADE` (`0.63034`), `L-SHADE` (`0.63019`), `DE` (`0.62974`), `AttackAware-SFC-LSHADE` (`0.65233` dynamic scale), and `C-MOEA/D-L2` (`hv_3d = 0.55171`).

### Phase 3 — Part B: Google Colab T4 Hybrid Migration
Built reproducible Colab infrastructure ([colab_stage2_runner.ipynb](file:///home/raghuldpr/Desktop/Research/notebooks/colab_stage2_runner.ipynb), [gpu_backend.py](file:///home/raghuldpr/Desktop/Research/src/gpu_backend.py), [benchmark_hardware.py](file:///home/raghuldpr/Desktop/Research/src/benchmark_hardware.py), [checkpointing.py](file:///home/raghuldpr/Desktop/Research/src/optimization/checkpointing.py)):
- **What Actually Runs on T4 CUDA (`GpuObjectiveEvaluator`):** Batched float32 `1024×1024` embedding, `uint8` rounding/clipping, PSNR/SSIM (`avg_pool2d`), `6/8` training attacks (`gaussian_noise`, `salt_pepper`, `gaussian_blur`, `median`, `resize`, `crop`), Haar subband slicing, `torch.einsum` projections, and batched `pNC`/`uNC`/`BER`.
- **What Stays on CPU:** Host `np.linalg.svd` + PyWavelets startup precomputation (`torch_cuda_svd` is `2.15×` slower than NumPy CPU SVD), `2/8` JPEG attacks (`cv2.imencode` in a `ThreadPoolExecutor`), optimizer state updates, and post-run `val_images`/`test_images` evaluations.
- **Measured Benchmark ([hardware_benchmark_account_1.json](file:///home/raghuldpr/Desktop/Research/results/optimization/full/account_1/results/hardware_benchmark_account_1.json)):** Colab Tesla T4 (`14.563 GB` VRAM, CUDA `13.0`, 2 vCPUs, `12.671 GB` RAM) achieved **`0.1512 s/NFE`** vs. Colab 2-vCPU **`0.5485 s/NFE`** (**`3.627×` speedup**, `642.16 MB` peak VRAM, `max_abs_objective_diff = 0.00041`). By contrast, on the local 12-core laptop (`7.127 GB` RAM, CPU-only, [hardware_benchmark.json](file:///home/raghuldpr/Desktop/Research/results/optimization/hardware_benchmark.json)), native NumPy/OpenCV `ObjectiveEvaluator` (`0.2870 s/NFE`) outperformed PyTorch CPU (`1.1008 s/NFE`).

### Phase 3 — Part C: Stage 2 Round 1 (`25` Runs) & Pre-Launch Validation
- Combined `4` valid pre-existing `SFC-LSHADE` runs (`42–45`, `1,200 NFE`, ~`190.6s`/run) with `12` Colab Account 1 runs (`AttackAware-SFC-LSHADE`, `CMA-ES`, `Constrained-BO`, `L-SHADE`, seeds `42–44`) and `9` Colab Account 2 runs (`PSO`, `DE`, `C-MOEA/D-L2`, seeds `42–44`) = **`25` runs** ([stage2_round1_summary.md](file:///home/raghuldpr/Desktop/Research/results/optimization/stage2_round1_summary.md)).
- Eliminated `Constrained-BO` (`682.06s` = `3.6×` slower, lowest `best_objective = 0.631903`, lowest `feasibility = 0.9814`), `DE` (slower early convergence than `PSO`/`CMA-ES`, no proposed mechanism), and did **not** promote `AttackAware-SFC-LSHADE` (trades `-1.0 dB` PSNR, `0.838 dB` seed variance, and degraded `crop_border_15` `0.1596` vs `0.1825` for `+0.021` mean pNC under a non-stationary objective).
- Detected and fixed a Colab-vs-local OpenBLAS SVD post-evaluation artifact on `00000116_015.png` (`crop_border_15`) via `--recompute-eval` so all checkpoints are evaluated on the identical local CPU reference stack.
- Completed pre-launch audit ([ROUND2_PRELAUNCH_VALIDATION.md](file:///home/raghuldpr/Desktop/Research/results/optimization/ROUND2_PRELAUNCH_VALIDATION.md), commit `d7bfa84`): confirmed old `SFC-LSHADE` seeds `42–45` had `0` core code changes and 16-digit `NFE=30` determinism (`0.6270642274818543`), froze `select_knee_point` and `select_constrained_operating_point(psnr_min=41.5, ssim_min=0.95)` in [comparison.py](file:///home/raghuldpr/Desktop/Research/src/optimization/comparison.py), and documented the `test_images` exploratory holdout blocker.

---

## 3. Colab Runs Executed & Verified Round 2 Results (`69` Runs Total)

### 3.1 Colab Execution Summary (`44` New Round 2 Runs + `25` Round 1 Runs)
- **Round 1 Account 1 (`12` runs):** `AttackAware-SFC-LSHADE`, `CMA-ES`, `Constrained-BO`, `L-SHADE` (seeds `42–44`, `1,200 NFE`).
- **Round 1 Account 2 (`9` runs):** `PSO`, `DE`, `C-MOEA/D-L2` (seeds `42–44`, `1,200 NFE`).
- **Initial `task-293` follow-up (`4` runs):** `SFC-LSHADE` (seeds `42–45`, `1,200 NFE`).
- **Round 2 Account 1 (`21` runs, commit `d7bfa84`):** `CMA-ES` (`45–51`), `L-SHADE` (`45–51`), `C-MOEA/D-L2` (`45–51`).
- **Round 2 Account 2 (`23` runs, commit `d7bfa84`):** `PSO` (`45–51`), `SFC-LSHADE` (`46–51`), `MOEA/D` (`42–51`).

All **69 unique `1,200-NFE` runs** (`60` across the 6 Round 2 algorithms × `10` paired seeds `42–51`, plus `9` preserved Round 1 reference runs) achieved `budget_used = 1200`, `feasible_found = True`, and zero duplicates ([ROUND2_RUN_INVENTORY.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/ROUND2_RUN_INVENTORY.csv)).

### 3.2 Single-Objective 10-Seed Results (`42–51`, Unified Local CPU Stack)

| Algorithm | $n$ | `best_objective` (`opt_images`) | `val_psnr_mean` (dB) | `val_pnc_attack_mean` [95% CI] | `val_pnc_attack_worst` | `feasibility_rate` | Colab Wall Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`CMA-ES`** | 10 | **`0.631945 ± 0.000008`** | `41.855 ± 0.042` | **`0.65162 ± 0.00136`** `[0.6509, 0.6525]` | `0.18247 ± 0.00013` | `0.9980 ± 0.0008` | `195.87 ± 4.69` |
| **`PSO`** | 10 | `0.631936 ± 0.000009` | `41.859 ± 0.023` | `0.65154 ± 0.00076` `[0.6511, 0.6520]` | **`0.18254 ± 0.00003`** | **`0.9982 ± 0.0008`** | **`190.86 ± 1.41`** |
| **`SFC-LSHADE`** | 10 | `0.631939 ± 0.000007` | `41.864 ± 0.022` | `0.65145 ± 0.00077` `[0.6510, 0.6519]` | `0.18234 ± 0.00018` | `0.9961 ± 0.0023` | `192.38 ± 2.17` |
| **`L-SHADE`** | 10 | `0.631944 ± 0.000003` | **`41.868 ± 0.023`** | `0.65128 ± 0.00084` `[0.6507, 0.6518]` | `0.18243 ± 0.00008` | `0.9963 ± 0.0021` | `196.02 ± 3.37` |

- **Statistical Findings (`n = 10` paired seeds):**
  - `val_pnc_attack_mean` (Friedman $p = 0.4936$) and `val_psnr_mean` ($p = 0.6685$): **no statistically significant difference** across the 4 algorithms (all converged near $\alpha \approx [0.0150, 0.0104, 0.0105, 0.0094]$; `val_detection_rate = 0.750`, `val_frr_clean = 0.0`, `val_far_forged = 0.0`).
  - `PSO` leads `val_pnc_attack_worst` ($p_{\text{holm}} = 0.0059$ vs. `SFC-LSHADE`), `feasibility_rate` ($p_{\text{holm}} = 0.0117$), and runtime (`190.86s`).
  - `CMA-ES` leads `best_objective` (Friedman $p = 0.0152$; $p_{\text{holm}} \le 0.039$ vs. `PSO`/`SFC-LSHADE`) and `60–150 NFE` convergence (`0.63160` at `150 NFE`).
  - **`SFC-LSHADE` vs. `L-SHADE`:** Slightly faster at `60–300 NFE` (`0.62997` vs `0.62945` at `150 NFE`), **no significant improvement at `1,200 NFE`** (`p_holm >= 0.074`).
- **Exposed Exploratory `test_images` (`12` patients):** Mean attack pNC `0.63668–0.63706` (Friedman $p = 0.7819$), clean `pNC = 0.99739`, geometric registered mean `0.83963–0.83979`, `test_frr_clean = 0.0`, `test_far_forged = 0.0`.

### 3.3 Multi-Objective 10-Seed Results (`C-MOEA/D-L2` vs. `MOEA/D`)
- **`feasibility_rate`:** **`C-MOEA/D-L2` (`0.95550 ± 0.00998`) significantly outperforms `MOEA/D` (`0.92258 ± 0.01007`)** on `10/10` paired seeds (Wilcoxon **$p = 0.00195$**).
- **`hv_3d` / `pareto_spacing` / `pareto_extent`:** `hv_3d = 0.56246` vs. `0.56283` ($p = 0.131$), spacing `0.00340` vs. `0.00338` ($p = 0.846$), extent `0.60304` vs. `0.60443` ($p = 0.084$).
- **Frozen Operating-Point Selector (`PSNR >= 41.5 dB, SSIM >= 0.95`):** Found feasible operating points on **`20/20` runs (`0` fallbacks)**, giving **`val_pnc_attack_mean = 0.65818 ± 0.00380`** at `41.67 dB` PSNR (`C-MOEA/D-L2`) vs. `0.5500` at `45.41 dB` under the unguided normalized knee.

### 3.4 Zero-NFE Decoder-Aware Fusion Breakthrough (`--stage fusion` on `val_images`)
Evaluated across `54` `(alpha_config, fusion_method)` combinations in [decoder_fusion_comparison.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/decoder_fusion_comparison.csv):
- Across all converged single-objective $\alpha$ profiles (`41.86 dB`, `0.9563` SSIM), **`reliability_fisher_centered`** outperforms `equal` decoding without consuming any optimization budget:
  - `pnc_attack_mean`: **`0.635` → `0.788` (`+0.153`)** (`0.7881` on `CMA-ES`/`PSO`)
  - `pnc_attack_worst`: **`0.166` → `0.303` (`+0.136`)**
  - `ber_attack_mean`: **`0.275` → `0.0755` (`3.6×` error reduction)**
  - Even on high-PSNR `C-MOEA/D-L2` knee (`45.41 dB`, `0.9793` SSIM), `reliability_fisher_centered` raises mean attack pNC from `0.5285` to **`0.6764`** (`ber_attack_mean` `0.3122` → `0.1260`).

---

## 4. Key Result & Planning Files Index

- **Master Round 2 Report:** [STAGE2_ROUND2_REPORT.md](file:///home/raghuldpr/Desktop/Research/results/optimization/STAGE2_ROUND2_REPORT.md)
- **Round 1 Confirmation Summary:** [stage2_round1_summary.md](file:///home/raghuldpr/Desktop/Research/results/optimization/stage2_round1_summary.md)
- **Pre-Launch Audit:** [ROUND2_PRELAUNCH_VALIDATION.md](file:///home/raghuldpr/Desktop/Research/results/optimization/ROUND2_PRELAUNCH_VALIDATION.md)
- **Step 1 Baseline Report:** [baseline_implementation_report.md](file:///home/raghuldpr/Desktop/Research/results/baseline/baseline_implementation_report.md)
- **69-Run Inventory:** [ROUND2_RUN_INVENTORY.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/ROUND2_RUN_INVENTORY.csv)
- **Aggregated Tables:** [stage2_algorithm_comparison.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/stage2_algorithm_comparison.csv), [stage2_pareto_summary.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/stage2_pareto_summary.csv), [stage2_execution_log.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/stage2_execution_log.csv), [stage2_convergence.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/stage2_convergence.csv), [stage2_attack_results.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/stage2_attack_results.csv), [round2_mo_constrained_op_eval.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/round2_mo_constrained_op_eval.csv), [decoder_fusion_comparison.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/decoder_fusion_comparison.csv)
- **Ablation & Execution Plans:** [ROUND2_ABLATION_PLAN.md](file:///home/raghuldpr/Desktop/Research/results/optimization/ROUND2_ABLATION_PLAN.md), [ROUND2_EXECUTION_PLAN.md](file:///home/raghuldpr/Desktop/Research/results/optimization/ROUND2_EXECUTION_PLAN.md)

---

## 5. Limitations & Recommended Next Work

1. **Pilot Dataset Holdout Blocker:** All `20` NIH ChestX-ray14 pilot patients are allocated (`4 + 4 + 12 = 20`) and `test_images` was exposed during Stage 1/Round 1. True unexposed external validation requires new disjoint-patient cohorts (Full NIH ChestX-ray14, BraTS MRI, LIDC-IDRI CT) evaluated **once** in Stage 3 without modifying the existing pilot dataset.
2. **`SFC-LSHADE` Ablation Screening (Pending):** Execute the staged 3-seed ablation matrix (`6` configs × seeds `42–44` = `18` runs, ~`57 min` T4) in [ROUND2_ABLATION_PLAN.md](file:///home/raghuldpr/Desktop/Research/results/optimization/ROUND2_ABLATION_PLAN.md) to isolate which mechanism drives early acceleration (`60–300 NFE`).
3. **Combined System Candidate for Thesis/Paper:** **`C-MOEA/D-L2` (`p = 0.00195` feasibility advantage) + Constrained Operating-Point Selection (`PSNR >= 41.5 dB, SSIM >= 0.95`) + `reliability_fisher_centered` Decoder Fusion (`+0.153` pNC, `3.6×` BER reduction)**, benchmarked against `PSO` and `CMA-ES`.
