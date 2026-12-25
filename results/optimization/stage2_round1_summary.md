# Stage 2 Round 1 Reduced Confirmation Summary (`1,200 NFE`)

> **Status:** **Round 1 Complete (`25 / 25` runs verified)** | **Round 2 Status:** **Not Launched (Awaiting Approval)**  
> **Scope:** 8 optimization configurations (`SFC-LSHADE`, `L-SHADE`, `CMA-ES`, `PSO`, `DE`, `Constrained-BO`, `AttackAware-SFC-LSHADE`, and multi-objective `C-MOEA/D-L2`) evaluated at `1,200 NFE` on paired seeds `42, 43, 44` (`+45` preserved for `SFC-LSHADE`), using Tesla T4 GPU acceleration on Google Colab.  
> **Key Finding:** All 6 fixed-objective single-objective optimizers converge to virtually the same parameter ridge ($\alpha \approx [0.0150,\, 0.0104,\, 0.0105,\, 0.0094]$, `best_objective` $\in [0.631903,\, 0.631943]$), with **no statistically significant final-metric difference across $n=3$ paired seeds** (Friedman $p = 0.121\text{--}0.361$, Holm-adjusted Wilcoxon $p = 1.0$). Differences emerge primarily in **early-budget efficiency (`60–150 NFE`)**, **wall-clock runtime**, and **quality-vs-robustness trade-offs** (`AttackAware-SFC-LSHADE`, `C-MOEA/D-L2`).

---

## 1. Execution & Data-Integrity Verification

1. **Preserved Existing Checkpoints (`4` runs):** `SFC-LSHADE` seeds `42, 43, 44, 45` (`1,200 NFE`) in [full/checkpoints/](file:///home/raghuldpr/Desktop/Research/results/optimization/full/checkpoints) were verified valid and **reused without rerunning**.
2. **Colab Account 1 (`12` runs):** `AttackAware-SFC-LSHADE`, `CMA-ES`, `Constrained-BO`, `L-SHADE` (seeds `42–44`, `1,200 NFE`) completed in [account_1/checkpoints/full/](file:///home/raghuldpr/Desktop/Research/results/optimization/full/account_1/checkpoints/full).
3. **Colab Account 2 (`9` runs):** `PSO`, `DE`, `C-MOEA/D-L2` (seeds `42–44`, `1,200 NFE`) completed in [account_2/checkpoints/full/](file:///home/raghuldpr/Desktop/Research/results/optimization/full/account_2/checkpoints/full).
4. **Cross-Environment Normalization Fix (`--recompute-eval`):** When initially merging `SFC-LSHADE` (evaluated locally during `round1_report` backfill) against the 21 Colab-evaluated runs, a tiny OpenBLAS/LAPACK SVD basis difference on flat border regions of validation image `00000116_015.png` caused a systematic artifact on `crop_border_15` (`0.1823` locally vs. `0.1664` on Colab for virtually identical $\alpha$ vectors). To guarantee strictly apples-to-apples comparisons, all `25` final $\alpha$ solutions were re-evaluated (`0` optimization NFEs) on the **identical local CPU reference environment** via `--stage round1_report --recompute-eval`, while preserving all original Colab optimization trajectories, `best_objective`, `feasibility_rate`, and `wall_time_sec` untouched.
5. **Dataset Integrity:** All 20 pilot images in `data/` passed SHA-256 verification before and after report generation.

---

## 2. Leakage-Protection Partitioning

| Partition | Patients ([patient_splits.json](file:///home/raghuldpr/Desktop/Research/results/optimization/patient_splits.json)) | Attacks ([attacks.py](file:///home/raghuldpr/Desktop/Research/src/attacks.py)) | Role in Round 1 |
|---|---|---|---|
| **Optimization (`opt_images`)** | 4 patients (`89, 121, 583, 731`) | `TRAINING_ATTACKS` (8: `jpeg_qf70`, `jpeg_qf50`, `gaussian_noise_002`, `salt_pepper_01`, `median_3x3`, `gaussian_blur_08`, `resize_050`, `crop_center_10`) | Optimization partition (inside `1,200-NFE` search) |
| **Development & Selection (`val_images`)** | 4 patients (`116, 245, 631, 811`) | `VALIDATION_ATTACKS` (6: `jpeg_qf60`, `gaussian_noise_003`, `salt_pepper_02`, `gaussian_blur_12`, `resize_075`, `crop_border_15`) | **Development & algorithm-selection partition** (untouched in Stage 1) |
| **Exposed Exploratory (`test_images`)** | 12 patients (`459..1286`) | `TEST_ATTACKS` (12) + `GEOMETRIC_TEST_ATTACKS` (4) | **Exposed exploratory partition only** (NOT an untouched final test set) |

> [!WARNING]
> **Stage 1 Screening Exposure Caveat:** Stage 1 ([screening_runs.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/screening/screening_runs.csv), 45 runs at `300 NFE`) reported `test_pnc_attack_mean` on `test_images`, creating mild screening exposure on `test_images`. `val_images` (`116, 245, 631, 811`) and `VALIDATION_ATTACKS` were **never evaluated** during Stage 1 and are kept separate from `test_*` metrics below.

---

## 3. Single-Objective Comparison (Paired Seeds `42, 43, 44`, `1,200 NFE`)

### 3.1 Optimization & Held-Out Validation Partition (`val_images` × `VALIDATION_ATTACKS`)

*(Exact unified metrics from [stage2_execution_log.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/stage2_execution_log.csv) and [stage2_algorithm_comparison.csv](file:///home/raghuldpr/Desktop/Research/results/optimization/stage2_algorithm_comparison.csv); `SFC-LSHADE` shown on paired seeds `42–44` for statistical parity, with `n=4` (`42–45`) noted in parentheses.)*

| Algorithm | $n$ | `best_objective` Mean ± Std | `val_psnr_mean` (dB) | `val_ssim_mean` | `val_pnc_clean` | `val_pnc_attack_mean` Mean ± Std [95% CI] | `val_pnc_attack_worst` | `val_ber_attack_mean` | `val_det_rate` | `feas_rate` | Runtime Mean (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CMA-ES** | 3 | `0.631940 ± 0.000009` | `41.830 ± 0.070` | `0.9561` | `0.99833` | **`0.65240 ± 0.00219`** `[0.6501, 0.6545]` | `0.18246` | `0.2750` | `0.750` | **`0.9981`** | **`189.09`** |
| **PSO** | 3 | `0.631938 ± 0.000012` | `41.839 ± 0.016` | `0.9561` | `0.99834` | `0.65219 ± 0.00039` `[0.6519, 0.6526]` | `0.18255` | `0.2751` | `0.750` | **`0.9981`** | `189.94` |
| **Constrained-BO** | 3 | `0.631903 ± 0.000016` | `41.840 ± 0.030` | `0.9562` | `0.99834` | `0.65208 ± 0.00095` `[0.6510, 0.6527]` | **`0.18256`** | `0.2751` | `0.750` | `0.9814` | `682.06` |
| **DE** | 3 | `0.631936 ± 0.000005` | `41.843 ± 0.014` | `0.9561` | `0.99834` | `0.65207 ± 0.00040` `[0.6518, 0.6525]` | `0.18252` | `0.2752` | `0.750` | `0.9906` | `190.29` |
| **L-SHADE** | 3 | **`0.631943 ± 0.000004`** | `41.872 ± 0.034` | **`0.9564`** | **`0.99834`** | `0.65116 ± 0.00115` `[0.6498, 0.6519]` | `0.18245` | `0.2756` | `0.750` | `0.9964` | `191.17` |
| **SFC-LSHADE** *(paired)* | 3 | `0.631937 ± 0.000002` | **`41.874 ± 0.025`** | `0.9564` | `0.99834` | `0.65115 ± 0.00096` `[0.6501, 0.6518]` | `0.18231` | `0.2756` | `0.750` | `0.9969` | `190.32` |
| *(SFC-LSHADE all 4 seeds)* | *4* | *`0.631934 ± 0.000007`* | *`41.861 ± 0.033`* | *`0.9563`* | *`0.99834`* | *`0.65153 ± 0.00109`* | *`0.18235`* | *`0.2754`* | *`0.750`* | *`0.9969`* | *`190.62`* |
| **AttackAware-SFC-LSHADE**\* | 3 | *`0.653228 ± 0.008665`*\* | `40.831 ± 0.838` | `0.9467` | `0.99820` | `0.67305 ± 0.01476` `[0.6566, 0.6852]` | `0.15955` | `0.2647` | `0.750` | `0.9953` | `189.93` |

\* **`AttackAware-SFC-LSHADE` Note:** Uses time-varying adaptive attack weights inside $r_{\text{rob}}$ (`attack_aware=True`), so its `best_objective` (`0.653228`) is on a **different objective definition** than the 6 fixed-objective methods and must not be ranked by scalar `best_objective`. On validation, it shifts toward higher detail-band strength ($\alpha \approx [0.0126,\, 0.0127,\, 0.0138,\, 0.0130]$), raising mean attack pNC by `+0.021` at the expense of `-1.0 dB` mean PSNR (min validation image `39.886 dB`), higher cross-seed variance, and degraded worst-case cropping (`0.1596` vs. `0.1825`).

- **Clean FRR & Forged FAR:** Across all **25** runs on both `validation` and `test` partitions, `frr_clean = 0.0` (100% clean detection) and `far_forged = 0.0` (0 false accepts across 5 unique forged keys per image).

### 3.2 Exposed Exploratory Partition (`test_images` × `TEST_ATTACKS` + `GEOMETRIC_TEST_ATTACKS`)

*(Reported strictly as exposed exploratory results — NOT an untouched final test set; unified local CPU evaluation across seeds `42–44`.)*

| Algorithm | `test_psnr_mean` (dB) | `test_psnr_min` (dB) | `test_ssim_mean` | `test_ssim_min` | `test_pnc_clean` | `test_unc_clean` | `test_ber_clean` | `test_pnc_attack_mean` | `test_pnc_attack_worst` | `test_pnc_geom_mean` | `test_det_rate` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CMA-ES** | `41.853` | `41.682` | `0.9534` | `0.9182` | `0.99738` | `0.99857` | `0.000034` | **`0.63784`** | `0.22648` | **`0.84009`** | **`0.7233`** |
| **PSO** | `41.861` | `41.691` | `0.9534` | `0.9181` | `0.99739` | `0.99858` | `0.000027` | `0.63761` | **`0.22662`** | `0.84000` | `0.7222` |
| **Constrained-BO** | `41.863` | `41.692` | `0.9534` | `0.9182` | `0.99739` | `0.99858` | `0.000034` | `0.63751` | `0.22661` | `0.83987` | `0.7222` |
| **DE** | `41.865` | `41.696` | `0.9534` | `0.9182` | `0.99739` | `0.99858` | `0.000027` | `0.63747` | `0.22658` | `0.83994` | `0.7222` |
| **L-SHADE** | **`41.894`** | **`41.725`** | **`0.9537`** | **`0.9184`** | **`0.99739`** | **`0.99858`** | **`0.000020`** | `0.63655` | `0.22649` | `0.83966` | `0.7201` |
| **SFC-LSHADE** *(paired)* | `41.896` | `41.728` | `0.9537` | `0.9185` | `0.99739` | `0.99858` | `0.000020` | `0.63651` | `0.22630` | `0.83957` | `0.7201` |
| **AttackAware-SFC-LSHADE**\* | `40.865` | `40.647` | `0.9447` | `0.9132` | `0.99667` | `0.99821` | `0.000258` | `0.65174` | `0.19584` | `0.82812` | `0.7415` |

---

## 4. Separate Multi-Objective Evaluation (`C-MOEA/D-L2`)

Per Section 3, `C-MOEA/D-L2` is evaluated independently on its feasible 3-objective Pareto front `[f_qual, f_rec, f_rob]` using fixed reference point `(1, 1, 1)`:

- **Archive Metrics (`n = 3` seeds `42–44`):**
  - `pareto_size_mean`: `100.0` feasible non-dominated points/run (`300` total)
  - `hv_3d`: **`0.56237 ± 0.00055`** | `hv_2d`: **`0.56265`**
  - `pareto_spacing_mean`: `0.00342` | `pareto_extent_mean`: `0.602` (`0.5990–0.6041`)
  - `feasibility_rate_mean`: `0.9450` | `analytical_projections`: `42.67` mean (`34–52`) | `wall_time_sec`: `193.61s`
- **Full Pareto Front Span vs. Knee Selection:**
  - Across all `300` archive solutions, `psnr_mean` spans **`38.039–52.964 dB`**, `ssim_mean` spans **`0.9189–0.9963`**, and `opt` `pnc_attack_mean` spans **`0.2813–0.7782`** (`0.7779` at `38.10 dB` PSNR in seed 44 — substantially higher robustness than the scalarized single-objective ceiling of `0.694`, achieved when relaxing PSNR from `41.8 dB` down toward `38.1 dB`).
  - However, the default normalized knee selector chooses high imperceptibility (`val_psnr_mean = 45.607 dB`, `val_ssim_mean = 0.9801`) at lower attack robustness (`val_pnc_attack_mean = 0.5445`, `val_pnc_attack_worst = 0.1232`, `test_pnc_attack_mean = 0.5189`, `test_det_rate = 0.5481`). Thus, `C-MOEA/D-L2` proves strong trade-off coverage when a user picks an explicit PSNR operating budget, whereas a single unweighted knee sacrifices attack recovery.

---

## 5. Convergence Speed, Feasibility & Hardware Benchmarks

### 5.1 Early-Budget Convergence (`best_objective` mean across seeds `42–44`)

| Algorithm | `30 NFE` | `60 NFE` | `150 NFE` | `300 NFE` | `450 NFE` | `600 NFE` | `900 NFE` | `1,200 NFE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Constrained-BO** | `0.623446` | **`0.629592`** | **`0.631831`** | `0.631861` | `0.631885` | `0.631897` | `0.631903` | `0.631903` |
| **CMA-ES** | `0.623446` | `0.628513` | `0.631757` | **`0.631909`** | **`0.631930`** | **`0.631938`** | **`0.631939`** | `0.631940` |
| **PSO** | `0.623446` | `0.627154` | `0.631544` | `0.631785` | `0.631857` | `0.631876` | `0.631915` | `0.631938` |
| **SFC-LSHADE** | `0.623446` | `0.623446` | `0.630165` | `0.631427` | `0.631772` | `0.631864` | `0.631914` | `0.631937` |
| **L-SHADE** | `0.623446` | `0.623446` | `0.629475` | `0.631153` | `0.631755` | `0.631855` | `0.631929` | **`0.631943`** |
| **DE** | `0.623446` | `0.623566` | `0.628242` | `0.631576` | `0.631797` | `0.631885` | `0.631926` | `0.631936` |
| **C-MOEA/D-L2** *(MO scalar proj.)* | `0.623446` | `0.624283` | `0.626862` | `0.630878` | `0.630878` | `0.631363` | `0.631388` | `0.631566` |

- Every algorithm reached its first feasible point within `1.25–1.33` NFEs on average.
- `Constrained-BO` reaches `99.98%` of its final value by `150 NFE` and `CMA-ES` reaches `99.97%` by `150 NFE` (leading from `300` to `900 NFE`), while `SFC-LSHADE` temporarily outpaces vanilla `L-SHADE` at `150–450 NFE` before `L-SHADE` catches up at `900–1,200 NFE`.

### 5.2 Colab T4 Hardware Benchmark ([hardware_benchmark_account_1.json](file:///home/raghuldpr/Desktop/Research/results/optimization/full/account_1/results/hardware_benchmark_account_1.json))

- **Assigned Hardware (both Account 1 & Account 2 sessions):** NVIDIA Tesla T4 (`14.563 GB` VRAM, CUDA `13.0`), `2` x86_64 logical CPU cores, `12.671 GB` RAM (`PyTorch 2.14.1+cu130`).
- **Measured Throughput:** CPU reference `0.5485 s/NFE` (`171.72 MB` RAM delta) vs. T4 GPU `0.1512 s/NFE` (`642.16 MB` peak VRAM, **`3.627×` speedup**, `max_abs_objective_diff = 0.00041`).
- **Per-Run Wall Time (`1,200 NFE`):** Evolutionary/swarm runs all finished in **`189.1–193.6s` (`~3.2 min`)**, whereas `Constrained-BO` took **`682.1s` (median `687.4s`, `3.6×` slower)** due to CPU `sklearn` GP Cholesky fits up to $N=1,200$.

---

## 6. Per-Attack & Per-Image Failure Modes (No Hidden Poor Performers)

### 6.1 Validation Per-Attack Mean pNC (`val_images` × `VALIDATION_ATTACKS`, seeds `42–44`)

| Algorithm | `clean_u8` | `resize_075` | `jpeg_qf60` | `gaussian_noise_003` | `salt_pepper_02` | `gaussian_blur_12` | `crop_border_15` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CMA-ES** | `0.9983` | `0.9107` | `0.8502` | `0.8230` | `0.7104` | `0.4376` | `0.1825` |
| **PSO** | `0.9983` | `0.9105` | `0.8502` | `0.8229` | `0.7101` | `0.4369` | **`0.1826`** |
| **Constrained-BO** | `0.9983` | `0.9104` | `0.8499` | `0.8228` | `0.7100` | `0.4368` | **`0.1826`** |
| **DE** | `0.9983` | `0.9104` | `0.8501` | `0.8227` | `0.7099` | `0.4368` | `0.1825` |
| **L-SHADE** | `0.9983` | `0.9100` | `0.8495` | `0.8213` | `0.7081` | `0.4356` | `0.1824` |
| **SFC-LSHADE** | `0.9983` | `0.9100` | `0.8495` | `0.8213` | `0.7081` | `0.4357` | `0.1823` |
| **AttackAware-SFC-LSHADE** | `0.9982` | **`0.9248`** | **`0.8652`** | **`0.8586`** | **`0.7587`** | **`0.4716`** | `0.1596` |
| **C-MOEA/D-L2** *(knee)* | `0.9983` | `0.8533` | `0.7130` | `0.6893` | `0.5550` | `0.3328` | `0.1232` |

### 6.2 Per-Image Validation Performance (`val_attacks`)

Individual patient images vary substantially even under identical $\alpha$ (mean pNC / minimum single-attack pNC on `CMA-ES`, representative of the 6 fixed-objective methods):
- `00000116_015.png`: mean `0.6013`, min `0.1700` (`crop_border_15`)
- `00000631_005.png`: mean `0.6027`, min `0.1949` (`crop_border_15`)
- `00000245_001.png`: mean `0.6885`, min `0.2038` (`crop_border_15`)
- `00000811_000.png`: mean `0.7171`, **overall worst min `0.1601`** (`crop_border_15`; drops further to `0.1292` under `AttackAware-SFC-LSHADE` and `0.0916` under `C-MOEA/D-L2` knee)

On unseen `test_images`, the weakest attacks across all fixed-objective methods are `resize_025` (`~0.252`), `crop_corner_20` (`~0.317`), `median_5x5` (`~0.361`), and `mean_3x3` (`~0.371`), while `jpeg_qf85` (`~0.937`), `speckle_005` (`~0.910`), and geometric registration attacks (`translate_neg8_4`: `~0.915`, `translate_5_5`: `~0.891`, `rotate_pos2`: `~0.806`, `rotate_neg5`: `~0.747`) recover strongly.

---

## 7. Statistical Tests (Friedman, Holm-Bonferroni, Paired Wilcoxon, Rank-Biserial)

Across `n = 3` paired seeds (`42, 43, 44`):
- **6 Fixed-Objective Methods (`k = 6`):**
  - `best_objective`: Friedman $\chi^2 = 7.7619$, $p = 0.1699$ (not significant; all Holm-adjusted Wilcoxon $p = 1.0$).
  - `val_pnc_attack_mean`: Friedman $\chi^2 = 8.7143$, $p = 0.1210$ (`CMA-ES` and `PSO` tie for Friedman rank `#1` at `2.00` vs. `SFC-LSHADE` `5.33`; raw Wilcoxon $p = 0.25$, Holm $p = 1.0$).
  - `val_pnc_attack_worst`: Friedman $\chi^2 = 5.4762$, $p = 0.3606$.
  - `val_psnr_mean`: Friedman $\chi^2 = 7.0000$, $p = 0.2206$.
  - `test_pnc_attack_mean`: Friedman $\chi^2 = 7.0000$, $p = 0.2206$.
- **7 Single-Objective Runs Including `AttackAware-SFC-LSHADE` (`k = 7`):**
  - `val_pnc_attack_mean`: Friedman $\chi^2 = 13.2857$, $p = 0.0387$ (`AttackAware` rank `1.00`, `CMA-ES`/`PSO` `3.00`, `SFC-LSHADE` `6.33`; due to $n=3$ discrete blocks, pairwise minimum raw Wilcoxon $p = 0.25$ and Holm $p = 1.0$).
  - **Statistical Limitation:** With $n = 3$ paired blocks, a two-sided Wilcoxon signed-rank test has minimum possible raw $p = 2/2^3 = 0.25$, so **statistically powered significance testing requires the Round 2 expansion to 10 paired seeds (`42–51`)**.

---

## 8. Answers to Section 11 Questions

1. **Does `SFC-LSHADE` outperform vanilla `L-SHADE`?**  
   Only in **early evaluations (`150–450 NFE`)** (`0.6302` vs. `0.6295` at `150 NFE`). At the full `1,200 NFE` budget, `SFC-LSHADE` (`0.631937`) and `L-SHADE` (`0.631943`) tie within `0.000006` (`val_pnc_attack_mean = 0.65115` vs. `0.65116`), with no statistically significant difference.
2. **Does `AttackAware-SFC-LSHADE` retain its Stage 1 advantage?**  
   Partially — it improves **mean** validation (`0.67305`) and test (`0.65174`) attack pNC via stronger detail-band embedding, **but** sacrifices `-1.0 dB` validation PSNR (std `0.838 dB`, min image `39.89 dB`) and worsens `crop_border_15` (`0.1596` vs. `0.1825`), `crop_corner_20`, `clahe_20`, and `gamma_12`. It acts as a **robustness-tilted objective variant**, not a free optimization gain.
3. **Does `CMA-ES` outperform the proposed evolutionary method (`SFC-LSHADE`)?**  
   Numerically yes on validation mean pNC (`0.65240` vs. `0.65115`), test mean pNC (`0.63784` vs. `0.63651`), `150–900 NFE` convergence (`0.63176` vs. `0.63017` at `150 NFE`), feasibility (`0.9981`), and runtime (`189.09s`), though the $n=3$ difference is not statistically significant (`p_holm = 1.0`).
4. **Is `Constrained-BO` competitive?**  
   Only in **sample efficiency (`60–150 NFE`)** where it hits `0.63183` at `150 NFE`. At `1,200 NFE`, it finishes last in `best_objective` (`0.631903`), has the lowest feasibility rate (`98.14%`), and takes **`682.06s` (`3.6×` slower)**.
5. **Does standard `PSO` or `DE` remain competitive?**  
   **Yes — `PSO` is co-#1 on validation performance** (`val_pnc_attack_mean = 0.65219` with 5.6× lower seed std than `CMA-ES`: `0.00039` vs. `0.00219`, `#1` `val_pnc_attack_worst = 0.18255`, `99.81%` feasibility, `189.94s`). `DE` also reaches `0.631936`, though slower at `60–150 NFE`.
6. **Does `C-MOEA/D-L2` provide a meaningful Pareto improvement?**  
   **Yes across the full trade-off front** (`hv_3d = 0.56237`, `100` feasible points spanning `38.04–52.96 dB` PSNR and up to `0.778` opt attack pNC), though an unguided normalized knee selects high imperceptibility (`45.61 dB`) over robustness (`0.5445` val pNC).
7. **Which candidates deserve ten-seed (`42–51`) Round 2 validation?**  
   See Section 9 below.
8. **Which candidates can be eliminated from further investigation?**  
   - **Eliminate `Constrained-BO`** from 10-seed `1,200-NFE` benchmarking (`3.6×` runtime cost, worst `best_objective`, worst feasibility).
   - **Eliminate standard `DE`** from 10-seed benchmarking (slower early convergence than `PSO`/`CMA-ES`, identical asymptotic basin, no proposed mechanism).
   - **Do not promote `AttackAware-SFC-LSHADE` as an optimizer winner** (keep separate strictly if evaluating methodology variants on fixed $\alpha$ / multi-objective trade-offs).

---

## 9. Recommended Round 2 Plan (10 Paired Seeds `42–51`, Not Yet Launched)

To achieve proper paired statistical power ($n = 10$ blocks) while keeping Colab compute strictly minimal:

1. **Two Strongest Single-Objective Finalists:**
   - **`CMA-ES`** — run **7 missing seeds (`45–51`)** (reuse `42–44`).
   - **`PSO`** — run **7 missing seeds (`45–51`)** (reuse `42–44`).
2. **Proposed Single-Objective Benchmark & Strict Ablation Controls (paired against `CMA-ES` / `PSO`):**
   - **`SFC-LSHADE`** — run **6 missing seeds (`46–51`)** (reuse valid `42–45`).
   - **`L-SHADE`** — run **7 missing seeds (`45–51`)** (reuse `42–44`) as the vanilla control for `SFC-LSHADE`, plus `SFC-LSHADE` mechanism ablations (`Abl_LSHADE_L2Only`, `Abl_LSHADE_DebOnly`, `Abl_LSHADE_L2_Deb`) over seeds `42–46` (`15` runs) to isolate why `SFC-LSHADE` accelerates early (`150 NFE`) yet ties asymptotically.
3. **One Strongest Multi-Objective Finalist + Control:**
   - **`C-MOEA/D-L2`** — run **7 missing seeds (`45–51`)** (reuse `42–44`), plus **`MOEA/D`** (or `C-MOEA/D-L2` ablation controls) across paired seeds to verify whether L2 feasibility + constraint decomposition improves hypervolume over vanilla `MOEA/D`.
4. **Methodology Extension Check (Zero Optimization Budget):**
   - Run `--stage fusion` across the converged 10-seed $\alpha$ vectors to test whether reliability-weighted decoder fusion improves extraction without extra NFE cost.

**Total New Single/Multi-Objective 10-Seed Finalist Runs Needed:** `7 (CMA-ES) + 7 (PSO) + 6 (SFC-LSHADE) + 7 (L-SHADE) + 7 (C-MOEA/D-L2) = 34 runs` (~`110 min` on a single Colab T4 GPU session, or ~`55 min` split across two accounts), **before** or **alongside** targeted mechanism ablations once approved.
