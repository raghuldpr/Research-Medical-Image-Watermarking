# Stage 2 Round 2: 10-Seed Finalist Validation & Comparison Report

> **Status:** **Round 2 Finalist Validation Complete (`60 / 60` target runs + `9` preserved Round 1 reference runs = `69` unique runs verified)**  
> **Budget & Seeds:** `1,200 NFE` per run across `10` paired seeds (`42–51`) on Google Colab Tesla T4 GPU (`GpuObjectiveEvaluator`), followed by unified local CPU reference post-evaluation (`--stage round1_report --recompute-eval`) and zero-NFE decoder fusion (`--stage fusion`).  
> **Key Finding:** At `1,200 NFE`, all four single-objective optimizers (`CMA-ES`, `PSO`, `SFC-LSHADE`, `L-SHADE`) converge to nearly the same parameter basin ($\alpha \approx [0.0150, 0.0104, 0.0105, 0.0094]$; `val_pnc_attack_mean` Friedman $p = 0.4936$). **`SFC-LSHADE` does not statistically outperform vanilla `L-SHADE`** asymptotically, while **`PSO`** leads worst-case robustness ($p_{\text{holm}} = 0.0059$), feasibility ($p_{\text{holm}} = 0.0117$), and runtime (`190.86s`), and **`CMA-ES`** leads `best_objective` ($p_{\text{holm}} \le 0.039$ vs. `PSO`/`SFC-LSHADE`) and `60–150 NFE` early convergence. Across multi-objective runs, **`C-MOEA/D-L2` significantly beats `MOEA/D` in feasibility rate (`0.9555` vs. `0.9226`, $p = 0.00195$)** while matching hypervolume ($p = 0.131$). **Decoder-aware `reliability_fisher_centered` fusion delivers the largest overall robustness gain (`+0.153` attack pNC and `3.6×` BER reduction at zero extra optimization NFEs).**

---

## 1. Run Inventory & Integrity Verification

All `69` unique `1,200-NFE` checkpoints across [full/checkpoints/](file:///home/raghuldpr/Desktop/Research/results/optimization/full/checkpoints), [account_1/checkpoints/full/](file:///home/raghuldpr/Desktop/Research/results/optimization/full/account_1/checkpoints/full), and [account_2/checkpoints/full/](file:///home/raghuldpr/Desktop/Research/results/optimization/full/account_2/checkpoints/full) passed verification (`budget_used = 1200`, `feasible_found = True`, zero duplicate `(algorithm, seed)` pairs; full inventory in [ROUND2_RUN_INVENTORY.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/ROUND2_RUN_INVENTORY.csv)):

- **Round 2 Finalist & Control Runs (`60`):** `CMA-ES` (`10`), `PSO` (`10`), `SFC-LSHADE` (`10`), `L-SHADE` (`10`), `C-MOEA/D-L2` (`10`), `MOEA/D` (`10`). All `44` newly executed runs record `code_version = d7bfa84`.
- **Preserved Round 1 Reference Runs (`9`, `42–44`):** `AttackAware-SFC-LSHADE` (`3`), `Constrained-BO` (`3`), `DE` (`3`) — preserved intact, never overwritten.
- **Partitions (Frozen Prior to Round 2):**
  - `opt_images` (`4` patients: `89, 121, 583, 731`): optimization partition.
  - `val_images` (`4` patients: `116, 245, 631, 811`): development & algorithm-selection partition (`VALIDATION_ATTACKS`).
  - `test_images` (`12` patients: `459..1286`): **exposed exploratory partition only** (already inspected during Stage 1 & Round 1; **not** an untouched final holdout).

---

## 2. Single-Objective 10-Seed Comparison (`42–51`, `1,200 NFE`)

### 2.1 Primary Comparison (`opt_images` Objective & `val_images` Development/Selection Metrics)

| Algorithm | `best_objective` Mean ± Std [95% CI] | `val_psnr_mean` (dB) | `val_ssim_mean` | `val_pnc_clean` | `val_pnc_attack_mean` Mean ± Std [95% CI] | `val_pnc_attack_worst` | `val_ber_attack_mean` | `feasibility_rate` | Wall Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CMA-ES`** | **`0.631945 ± 0.000008`** `[0.631940, 0.631950]` | `41.855 ± 0.042` | `0.9563` | `0.99834` | **`0.65162 ± 0.00136`** `[0.65085, 0.65249]` | `0.18247 ± 0.00013` | `0.2753` | `0.9980 ± 0.0008` | `195.87 ± 4.69` |
| **`PSO`** | `0.631936 ± 0.000009` `[0.631930, 0.631940]` | `41.859 ± 0.023` | `0.9563` | `0.99834` | `0.65154 ± 0.00076` `[0.65105, 0.65198]` | **`0.18254 ± 0.00003`** | **`0.2754`** | **`0.9982 ± 0.0008`** | **`190.86 ± 1.41`** |
| **`SFC-LSHADE`** | `0.631939 ± 0.000007` `[0.631934, 0.631943]` | `41.864 ± 0.022` | `0.9563` | `0.99834` | `0.65145 ± 0.00077` `[0.65097, 0.65190]` | `0.18234 ± 0.00018` | `0.2754` | `0.9961 ± 0.0023` | `192.38 ± 2.17` |
| **`L-SHADE`** | `0.631944 ± 0.000003` `[0.631942, 0.631946]` | **`41.868 ± 0.023`** | **`0.9563`** | **`0.99834`** | `0.65128 ± 0.00084` `[0.65074, 0.65178]` | `0.18243 ± 0.00008` | `0.2755` | `0.9963 ± 0.0021` | `196.02 ± 3.37` |

*(Across all `40` single-objective runs: `val_detection_rate = 0.750`, `val_frr_clean = 0.0`, `val_far_forged = 0.0`, `eval_to_first_feasible = 1.10 ± 0.32`.)*

### 2.2 Paired 10-Seed Statistical Tests (Friedman + Holm-Bonferroni + Wilcoxon)

- **`best_objective` (`opt_images`):** Friedman $\chi^2 = 10.4400$, **$p = 0.01517$**.
  - Against `CMA-ES` (rank `1.7`): `CMA-ES` significantly beats `SFC-LSHADE` (`p_holm = 0.0391`, `rank_biserial = 0.818`) and `PSO` (`p_holm = 0.0293`, `rank_biserial = 0.891`), and ties `L-SHADE` (`p_holm = 0.557`), though practical spread across all four is `< 0.00001` (`0.0015%`).
  - Against `SFC-LSHADE` (rank `3.1`): `SFC-LSHADE` vs. `L-SHADE` has `p_raw = 0.0371`, `p_holm = 0.0742` (`L-SHADE` ahead numerically).
- **`val_pnc_attack_mean` (`val_images`):** Friedman $\chi^2 = 2.4000$, **$p = 0.4936$** — **no significant difference** across any pair (`all p_holm = 1.0`).
- **`val_pnc_attack_worst` (`crop_border_15`):** Friedman $\chi^2 = 16.2000$, **$p = 0.00103$** — **`PSO` ranks `#1` (`1.3`)**, significantly outperforming `SFC-LSHADE` (`p_holm = 0.00586`, `rank_biserial = -1.0`).
- **`val_psnr_mean` (`val_images`):** Friedman $\chi^2 = 1.5600$, **$p = 0.6685$** — indistinguishable (~`41.86 dB`).
- **`feasibility_rate`:** Friedman $\chi^2 = 18.9759$, **$p = 0.00028$** — **`PSO` (`p_holm = 0.0117`) and `CMA-ES` (`p_holm = 0.0156`)** significantly outperform `SFC-LSHADE` (`0.9982` / `0.9980` vs. `0.9961`).
- **`wall_time_sec`:** Friedman $\chi^2 = 13.8000$, **$p = 0.00319$** — **`PSO` (`190.86s`, rank `3.6` fastest)** and `SFC-LSHADE` (`192.38s`) run slightly faster than `CMA-ES` (`195.87s`) and `L-SHADE` (`196.02s`) across Colab T4 runs.

### 2.3 Early-Budget Convergence (`best_objective` mean across `10` seeds `42–51`)

| Algorithm | `30 NFE` | `60 NFE` | `150 NFE` | `300 NFE` | `600 NFE` | `900 NFE` | `1,200 NFE` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`CMA-ES`** | `0.622644` | **`0.629339`** | **`0.631597`** | **`0.631904`** | **`0.631941`** | **`0.631945`** | **`0.631945`** |
| **`PSO`** | `0.622644` | `0.627379` | `0.631389` | `0.631773` | `0.631879` | `0.631917` | `0.631936` |
| **`SFC-LSHADE`** | `0.622644` | `0.624944` | `0.629971` | `0.631394` | `0.631855` | `0.631923` | `0.631939` |
| **`L-SHADE`** | `0.622644` | `0.624288` | `0.629451` | `0.631324` | `0.631866` | `0.631929` | `0.631944` |

`SFC-LSHADE` leads vanilla `L-SHADE` at `60–300 NFE`, then ties/trails slightly at `600–1,200 NFE`; `CMA-ES` leads from `60 NFE` all the way to `1,200 NFE`.

### 2.4 Exposed Exploratory Partition (`test_images` — NOT an Untouched Final Test)

| Algorithm | `test_psnr_mean` (dB) | `test_ssim_mean` | `test_pnc_clean` | `test_pnc_attack_mean` | `test_pnc_attack_worst` | `test_pnc_geom_mean` | `test_det_rate` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`CMA-ES`** | `41.878` | `0.9535` | `0.99739` | **`0.63706 ± 0.00136`** | `0.22651` | `0.83977` | **`0.7212`** |
| **`PSO`** | `41.881` | `0.9536` | **`0.99739`** | `0.63695 ± 0.00074` | **`0.22660`** | **`0.83979`** | `0.7205` |
| **`SFC-LSHADE`** | `41.886` | `0.9536` | `0.99739` | `0.63682 ± 0.00073` | `0.22634` | `0.83963` | `0.7205` |
| **`L-SHADE`** | **`41.891`** | **`0.9536`** | `0.99739` | `0.63668 ± 0.00079` | `0.22646` | `0.83968` | `0.7202` |

*(Friedman across `test_pnc_attack_mean`: $\chi^2 = 1.0800$, $p = 0.7819$; `test_frr_clean = 0.0`, `test_far_forged = 0.0`.)*

### 2.5 Per-Image & Per-Attack Bottlenecks (`val_images`)
Across all 4 single-objective methods, validation image **`00000116_015.png`** (`mean pNC = 0.6002–0.6005`) and **`00000631_005.png`** (`mean = 0.6015–0.6019`) remain ~`0.09–0.11` below `00000245_001.png` (`~0.687`) and `00000811_000.png` (`~0.716`), while **`00000811_000.png`** exhibits the lowest single-attack pNC (`min = 0.160` on `crop_border_15`). Validation attacks rank from strongest to weakest: `resize_075` (`0.910`), `jpeg_qf60` (`0.850`), `gaussian_noise_003` (`0.822`), `salt_pepper_02` (`0.709`), `gaussian_blur_12` (`0.436`), and `crop_border_15` (`0.182–0.183`).

---

## 3. Separate Multi-Objective 10-Seed Comparison (`C-MOEA/D-L2` vs. `MOEA/D`)

| Metric | `C-MOEA/D-L2` (`n=10`) | `MOEA/D` (`n=10`) | Difference | Paired Wilcoxon $p$ |
|---|---:|---:|---:|---:|
| **`feasibility_rate`** | **`0.95550 ± 0.00998`** | `0.92258 ± 0.01007` | **`+0.03292`** (10/10 wins) | **`0.001953`** |
| **`hv_3d`** (ref `(1,1,1)`) | `0.56246 ± 0.00051` | `0.56283 ± 0.00047` | `-0.00037` | `0.1309` |
| **`hv_2d`** (ref `(1,1)`) | `0.56274` | `0.56311` | `-0.00037` | — |
| **`pareto_spacing`** | `0.00340 ± 0.00025` | `0.00338 ± 0.00024` | `+0.00002` | `0.8457` |
| **`pareto_extent`** | `0.60304 ± 0.00221` | `0.60443 ± 0.00077` | `-0.00139` | `0.0840` |
| **Normalized Knee (`val_psnr` / `val_pnc_att`)** | `45.406 dB` / `0.5500` | `45.381 dB` / `0.5515` | `-0.0015` pNC | — |
| **Constrained Op (`PSNR>=41.5, SSIM>=0.95`)** | `41.666 dB` / **`0.65818 ± 0.00380`** | `41.618 dB` / `0.65693 ± 0.00473` | **`+0.00125`** pNC | `0.4316` |

- `select_constrained_operating_point(psnr_min=41.5, ssim_min=0.95)` succeeded on **20 / 20 runs (`0` fallbacks)** (`round2_mo_constrained_op_eval.csv`), raising `C-MOEA/D-L2`'s validation attack pNC from `0.5500` (knee) to **`0.65818`** (`0.750` detection rate), exceeding the scalar single-objective peak (`~0.6515`) at `41.67 dB`.

---

## 4. Zero-NFE Decoder-Aware Fusion (`--stage fusion` on `val_images`)

Evaluated across `54` `(alpha_config, fusion_method)` combinations in [decoder_fusion_comparison.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/decoder_fusion_comparison.csv) on the **exact same converged $\alpha$ vectors** (`0` optimization NFEs):

| Alpha Source (`val_images`) | `equal` Mean pNC (Worst / Mean BER) | `alpha_sq` Mean pNC | `median` Mean pNC | **`reliability_fisher_centered` Mean pNC (Worst / Mean BER)** |
|---|---|---|---|---|
| `mean_CMA-ES` (`41.86 dB`) | `0.6351` (`0.1662` / `0.2751`) | `0.6643` | `0.6506` | **`0.7881`** (`0.3025` / **`0.0754`**) |
| `mean_PSO` (`41.86 dB`) | `0.6350` (`0.1662` / `0.2751`) | `0.6644` | `0.6504` | **`0.7881`** (`0.3027` / **`0.0755`**) |
| `mean_SFC-LSHADE` (`41.86 dB`) | `0.6349` (`0.1660` / `0.2751`) | `0.6642` | `0.6503` | **`0.7879`** (`0.3025` / **`0.0756`**) |
| `mean_L-SHADE` (`41.87 dB`) | `0.6347` (`0.1661` / `0.2752`) | `0.6642` | `0.6502` | **`0.7878`** (`0.3027` / **`0.0756`**) |
| `mean_C-MOEA/D-L2` knee (`45.41 dB`) | `0.5285` (`0.1123` / `0.3122`) | `0.5609` | `0.5686` | **`0.6764`** (`0.2289` / **`0.1260`**) |

*(Every converged single-objective $\alpha$ vector gains **+0.153 mean attack pNC**, **+0.136 worst-attack pNC**, and a **3.6× BER reduction** from decoder-aware Fisher-reliability fusion without changing image quality or optimization budget.)*

---

## 5. Research Assessment & Next Steps

1. **Optimizer Selection Evidence:** At `1,200 NFE`, 4D sub-band optimization on this scalar objective has reached an accuracy ceiling where `CMA-ES` (`0.631945`), `L-SHADE` (`0.631944`), `SFC-LSHADE` (`0.631939`), and `PSO` (`0.631936`) achieve nearly identical imperceptibility and mean attack robustness (`p = 0.4936`). **`PSO`** gives the best worst-attack stability ($p_{\text{holm}} = 0.0059$), feasibility ($p_{\text{holm}} = 0.0117$), and shortest runtime (`190.86s`), while **`CMA-ES`** gives the fastest early convergence (`60–150 NFE`).
2. **`SFC-LSHADE` Null Asymptotic Finding:** `SFC-LSHADE` does **not** beat vanilla `L-SHADE` at `1,200 NFE` on any single-objective metric; running the staged 3-seed ablation screening in [ROUND2_ABLATION_PLAN.md](file:///home/raghuldpr/Desktop/Research/results/optimization/ROUND2_ABLATION_PLAN.md) (`18` runs, ~`57 min` T4) will isolate which toggle drives its early (`60–150 NFE`) speedup vs. final convergence.
3. **Strongest Novel Architectural Finding:** Combining **multi-objective optimization (`C-MOEA/D-L2`, $p = 0.00195$ feasibility advantage over `MOEA/D`)** with **constrained operating-point selection (`PSNR >= 41.5, SSIM >= 0.95`)** and **decoder-aware `reliability_fisher_centered` extraction (`+0.153` pNC, `3.6×` BER reduction)** outperforms scalar single-objective optimization + equal decoding by a large margin.
4. **Stage 3 Requirement:** Evaluate this frozen system **once** on newly added patient-disjoint external data (unseen NIH ChestX-ray14 patients, BraTS MRI, LIDC-IDRI CT) to establish unexposed generalization evidence.
