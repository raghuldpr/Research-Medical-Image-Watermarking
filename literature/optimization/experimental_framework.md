# Phase 2 Experimental Framework & Medical Diagnostic Preservation Plan

> **Rule Compliance (`AGENTS.md`):** Baseline (`results/baseline/`), PSO (`results/pso/`), DE (`results/de/`), and improved-optimizer (`results/sfc_lshade/`, `results/c_moead/`) experiments remain strictly separated. Original data in `data/` is read-only and verified via SHA-256. No algorithms are implemented in this planning document.

---

## 1. Fair Benchmark Suite & Budget Parity

### 1.1 Algorithms Under Comparison (All Using Identical Watermarking Kernel)
1. **Fixed-Alpha Baselines (Already Implemented in Step 1):**
   - `uniform_0.010`: $[0.010, 0.010, 0.010, 0.010]$
   - `two_tier_0.005_0.015`: $[0.005, 0.015, 0.015, 0.015]$
   - `detail_only_0.015`: $[0.000, 0.015, 0.015, 0.015]$
2. **Standard PSO:** $N=30$, linear inertia $w: 0.9 \to 0.4$, $c_1=c_2=2.0$, $v_{\max} = 0.2(\boldsymbol{\alpha}_{\max}-\boldsymbol{\alpha}_{\min})$, static penalty $P_{\text{feas}}$.
3. **Standard DE (`DE/rand/1/bin`):** $N=30$, $F=0.5$, $CR=0.7$, static penalty $P_{\text{feas}}$.
4. **Canonical `CLPSO` (Improved Swarm Benchmark):** $N=30$, $w: 0.9 \to 0.4$, $c=1.49445$, refresh gap $m_g=5$, static penalty $P_{\text{feas}}$.
5. **Vanilla `L-SHADE` (Strict Ablation Control):** $NP_{\text{init}}=32 \to NP_{\min}=8$, $H=5$, $p=0.2$, static penalty $P_{\text{feas}}$ (**no** $\Pi_{L_2}$, **no** Deb feasibility rules).
6. **Proposed `SFC-LSHADE`:** $NP_{\text{init}}=32 \to NP_{\min}=8$, $H=5$, $p=0.2$, **0-NFE analytical $\Pi_{L_2}$ projection + Deb feasibility-first selection**.
7. **Alternative Multi-Objective Track (`C-MOEA/D-L2`):** $N=30$ subproblems, $T_{\text{nbr}}=6$, Constrained Tchebycheff + $\Pi_{L_2}$ (evaluated via Hypervolume + knee point).

### 1.2 Equal Evaluation Budget & Paired Reproducibility Protocol
- **Exact Budget Cap:** $B_{\text{total}} = 1{,}200\text{ NFE}$ per optimization run, counted strictly inside one shared `BudgetTracker` wrapper wrapping `evaluate_fitness(alpha)` (including initial population evaluation).
- **Paired Initializations & Seeds:** $R = 10$ independent runs (minimum $R = 5$ if compute exceeds time budget on large patient cohorts), using paired seeds `seed in {42, 43, ..., 51}`. For fixed-$N=30$ optimizers, run `r` shares the exact same 30 initial LHS vectors (for `NP_init=32` runs, the first 30 match identically + 2 deterministic LHS points from the same stream).
- **Identical Parameter Box:** $\alpha_{\text{LL}} \in [0.003, 0.015]$, $\alpha_{\text{LH}},\alpha_{\text{HL}},\alpha_{\text{HH}} \in [0.003, 0.025]$ (plus a controlled `[0.003, 0.025]^4` symmetric-box check if needed).
- **Patient-Wise Splitting (Zero Data Leakage):**
  - *Stage 2A (20-image pilot verification):* Patient-wise 5-fold cross-validation (`16` train-opt / `4` held-out test patients per fold) to stress-test generalization with **zero overfitting claims**, or `12` opt / `8` held-out test patients across multiple seeds.
  - *Stage 2B (Full ChestX-ray14 benchmark):* Disjoint optimization subset (`100` patients sampled from `train_val_list.txt`) and held-out test set from `test_list.txt` (`2,797` patients / `25,596` images, or rare-class-stratified `>= 1,000` patients preserving all `Hernia` test patients).

---

## 2. Attack Suite Design (Seen Optimization Attacks vs. Unseen Generalization Attacks)

To prevent overfitting to training distortions, split image attacks into **seen training attacks ($\mathcal{A}_{\text{train}}$, inside fitness)** and **unseen held-out attacks ($\mathcal{A}_{\text{test}}$, evaluated strictly post-optimization)**:

| Attack Category | Seen Training Attacks ($\mathcal{A}_{\text{train}}$) | Unseen Generalization Attacks ($\mathcal{A}_{\text{test}}$) | Alignment / Registration Policy |
|---|---|---|---|
| **JPEG Compression** | JPEG `QF = 70`, JPEG `QF = 50` | JPEG `QF = 85`, JPEG `QF = 30` | Grid-aligned (uint8 PNG -> JPEG -> decode) |
| **Additive Noise** | Gaussian noise ($\sigma^2 = 0.002$), Salt & Pepper ($d = 0.01$) | Gaussian ($\sigma^2 = 0.005$), Salt & Pepper ($d = 0.03$), Speckle ($\sigma^2 = 0.005$) | Grid-aligned |
| **Spatial Filtering** | Median filter (`3x3`), Gaussian blur ($\sigma = 0.8$) | Mean filter (`3x3`), Wiener filter (`3x3`), Median (`5x5`) | Grid-aligned |
| **Cropping** | Center/border zero crop (`10%` area) | Asymmetric corner/quadrant crop (`15%`, `25%` area) | Size-preserving in-place mask (`1024x1024`) |
| **Resizing** | Downscale `0.5x` -> bilinear upscale `2.0x` | Downscale `0.75x` / `0.25x` -> bicubic upscale to `1024x1024` | Grid-aligned |
| **Contrast Adjustment** | Gamma correction ($\gamma = 1.2$) | CLAHE (clip limit `2.0`), Histogram Equalization | Grid-aligned |
| **Geometric Transforms** | *Excluded from primary fitness loop* | Rotation ($\pm 2^\circ, \pm 5^\circ$), Translation ($\Delta x=5, \Delta y=5$), Shear | **Isolated Track:** Non-blind extraction requires **post-attack registration** to host $I$ (ORB/ECC affine alignment) before DWT-SVD extraction; reported separately with registration residual error! |

---

## 3. Evaluation Metrics & Statistical Testing Protocol

1. **Image Fidelity:** `PSNR` (dB), `SSIM` (`data_range=255.0`), clipping fraction, constraint satisfaction rate (% runs with $\phi(\boldsymbol{\alpha}^*) = 0$).
2. **Watermark Recovery & Security:** `pNC` (zero-mean Pearson NC, primary), `uNC` (cosine NC, comparability), `BER`, and FPP audit using non-reused per-patient forged keys ($\tau_{\text{pNC}} = 0.50$, 95% Clopper-Pearson & Wilson CIs).
3. **Optimization Efficiency & Convergence:** Best feasible $J(\boldsymbol{\alpha})$ vs. NFE curves (`NFE = 30, 150, 300, 600, 900, 1200`), Any-Time Area Under Convergence Curve (AUCC), NFE-to-95%-optimum, fraction of infeasible trials wasted, and CPU wall-clock time.
4. **Statistical Significance Testing ([Derrac et al., 2011](https://doi.org/10.1016/j.swevo.2011.02.002)):**
   - Across $R$ seeds and across held-out test images/attacks: **Friedman test** across all competing algorithms, followed by **Holm–Bonferroni post-hoc step-down** and **paired two-sided Wilcoxon signed-rank tests** ($\alpha_{\text{sig}} = 0.05$) comparing `SFC-LSHADE` against each competitor.
   - Report median, IQR, mean $\pm$ SD, and rank-biserial correlation effect size; never rely solely on mean comparisons.

---

## 4. Downstream Medical AI Diagnostic Preservation Plan (Stage 3)

**Critical Distinction:** High PSNR ($\ge 38\text{ dB}$) and SSIM ($\ge 0.90$) **do not automatically prove clinical safety** (as demonstrated by [Apostolidis & Papakostas, 2022](https://doi.org/10.3390/jimaging8060155), where severe CNN drops occurred even at SSIM $0.83\text{–}0.99$ under localized dither patterns). Conversely, [Mohammed et al. (2024)](https://doi.org/10.1109/ACCESS.2024.3486757) and [Zedan et al. (2026)](https://doi.org/10.3390/biomimetics11070475) observed $<0.5\%$ drops for global transform-domain schemes under no-attack conditions. We therefore adopt a **post-hoc diagnostic audit first** across all three datasets before considering in-loop clinical constraints:

| Modality & Dataset | Task & Pretrained Frozen AI Model | Primary Diagnostic Metrics | Label/Calibration Drift Metrics | Clinical Split & Nuances |
|---|---|---|---|---|
| **X-ray: NIH ChestX-ray14** ([Wang et al., 2017](https://doi.org/10.1109/CVPR.2017.369)) | 14-class multi-label thoracic pathology classification (`torchxrayvision` DenseNet-121 `densenet121-res224-nih` / `all`, [Cohen et al., 2022](https://doi.org/10.48550/arXiv.2111.00595)) | **14-class Macro-AUROC**, per-pathology $\Delta\text{AUROC}$ (specifically checking rare `Hernia`, `Pneumonia`, `Fibrosis`) | Mean & 99th-percentile probability drift $|\hat{p}_{\text{wm}} - \hat{p}_{\text{clean}}|$, Youden-threshold label flip rate (%) | Official `test_list.txt` (`2,797` patients / `25,596` scans) or rare-class-stratified `>= 1,000` test patients with patient-clustered bootstrap 95% CIs; evaluate on both clean watermarked and attacked (`QF=70`, noise) scans |
| **MRI: BraTS** ([Menze et al., 2015](https://doi.org/10.1109/TMI.2014.2377694)) | 3D multi-modal brain tumor segmentation (MONAI SegResNet / SwinUNETR bundle) | **Dice Similarity Coefficient (DSC)** and **95th-percentile Hausdorff Distance (HD95 in mm)** for Whole Tumor (`WT`), Tumor Core (`TC`), Enhancing Tumor (`ET`) | Volume relative error ($\Delta V / V$), mask boundary IoU shift | Patient-wise split; 2D axial-slice watermarking vs 3D volume consistency; scale $\boldsymbol{\alpha}$ relative to normalized/16-bit MRI dynamic range (not raw `255` integer assumptions) |
| **CT: LIDC-IDRI** ([Armato et al., 2011](https://doi.org/10.1118/1.3528204)) | Lung nodule segmentation (`pylidc` radiologist consensus) and/or nodule detection ([Setio et al., 2017](https://doi.org/10.1007/s11548-017-1605-5)) | **DSC, HD95 (mm), mIoU** (segmentation); **FROC / Competition Performance Metric (CPM)** across 7 FP/scan rates (detection) | Nodule diameter/volume shift, false-positive nodule drift | Patient/scan-wise split; preserve Hounsfield Unit (`HU`) window integrity (`uint16` / `int16` DICOM adaptation required—never clip diagnostic CT HU ranges blindly to `uint8`!) |
