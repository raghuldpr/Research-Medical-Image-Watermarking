# Optimization & Evaluation Methodology: PSO vs. DE (Final Technical Audit)

## 1. Twenty-Image ChestX-ray14 Pilot Reassessment of $\alpha$ Bounds

To ground our search bounds in real image physics rather than arbitrary guesses, we evaluated uniform 4-band embedding ($\alpha_{LL}=\alpha_{LH}=\alpha_{HL}=\alpha_{HH}=\alpha$) with Kronecker-expanded $W_{255} \in \{0, 255\}^{64\times 64}$ and `uint8` PNG rounding across **all 20 images** in `data/chestxray14/images/` (read-only). **No statistical generality is claimed from this 20-image pipeline pilot.**

### 1.1 Summary Across All 20 Pilot Images (Uniform 4-Band Sweep)

| Uniform $\alpha$ | PSNR (min / mean / max, dB) | SSIM (min / mean / max) | Pearson NC (min / mean / max) | Uncentered NC (min / mean / max) | BER (min / mean / max) | Pilot Assessment |
|---:|---|---|---|---|---|---|
| `0.002` | 56.48 / 57.12 / 57.52 | 0.99761 / 0.99846 / 0.99880 | 0.9507 / 0.9770 / 0.9888 | — | 0.0000 / 0.0030 / 0.0398 | Quantization errors appear (`BER` up to `3.98%`) |
| `0.003` | 52.63 / 52.94 / 53.28 | 0.99327 / 0.99595 / 0.99668 | 0.9735 / 0.9948 / 0.9981 | 0.9863 / 0.9972 / 0.9991 | 0.0000 / 0.0004 / 0.0073 | Clean lower-bound candidate |
| `0.005` | 48.63 / 48.78 / 49.22 | 0.98226 / 0.98970 / 0.99166 | 0.9776 / 0.9973 / 0.9996 | 0.9884 / 0.9985 / 0.9998 | 0.0000 / 0.0002 / 0.0032 | High fidelity, minimal clipping |
| `0.010` | 42.93 / 43.10 / 43.56 | 0.94180 / 0.96560 / 0.97300 | 0.9786 / 0.9975 / 0.9999 | 0.9888 / 0.9986 / 0.9999 | 0.0000 / 0.0001 / 0.0017 | Balanced fixed-$\alpha$ baseline |
| `0.015` | 39.47 / 39.66 / 40.12 | 0.89052 / 0.93226 / 0.94715 | 0.9788 / 0.9974 / 1.0000 | 0.9888 / 0.9986 / 1.0000 | 0.0000 / 0.0001 / 0.0017 | Borderline `~40 dB` imperceptibility |
| `0.020` | 36.99 / 37.21 / 37.67 | 0.83581 / 0.89337 / 0.91620 | 0.9789 / 0.9973 / 1.0000 | 0.9887 / 0.9985 / 1.0000 | 0.0000 / 0.0001 / 0.0020 | Moderate distortion (`SSIM < 0.90` mean) |
| `0.025` | 35.07 / 35.30 / 35.75 | 0.78074 / 0.85132 / 0.88177 | 0.9791 / 0.9972 / 1.0000 | 0.9887 / 0.9985 / 1.0000 | 0.0000 / 0.0001 / 0.0020 | High distortion floor (`PSNR ~35 dB`) |
| `0.030` | 33.50 / 33.74 / 34.19 | 0.72752 / 0.80778 / 0.84773 | 0.9791 / 0.9971 / 0.9999 | 0.9886 / 0.9984 / 1.0000 | 0.0000 / 0.0001 / 0.0020 | Excessive distortion (`PSNR < 35 dB`) |
| `0.050` | 29.12 / 29.41 / 29.97 | 0.54540 / 0.63887 / 0.70818 | 0.9796 / 0.9968 / 0.9998 | 0.9885 / 0.9981 / 0.9999 | 0.0000 / 0.0001 / 0.0017 | **Unacceptable** (prior `0.050` bound too high!) |

### 1.2 Image-Wise Pilot Results at Key Operating Points (`0.005`, `0.010`, `0.020`, `0.050`)

| Image | $\alpha=0.005$ (PSNR / SSIM / pNC / BER) | $\alpha=0.010$ (PSNR / SSIM / pNC / BER) | $\alpha=0.020$ (PSNR / SSIM / pNC / BER) | $\alpha=0.050$ (PSNR / SSIM / pNC / BER) |
|---|---|---|---|---|
| `00000089_000.png` | 48.81 / 0.99099 / 0.9981 / 0.0000 | 43.10 / 0.97083 / 0.9984 / 0.0000 | 37.19 / 0.91425 / 0.9983 / 0.0000 | 29.36 / 0.70818 / 0.9978 / 0.0002 |
| `00000116_015.png` | 48.91 / 0.98917 / 0.9948 / 0.0000 | 43.19 / 0.96431 / 0.9954 / 0.0000 | 37.28 / 0.89358 / 0.9955 / 0.0000 | 29.53 / 0.64832 / 0.9955 / 0.0000 |
| `00000121_007.png` | 48.71 / 0.99075 / 0.9991 / 0.0000 | 43.02 / 0.96894 / 0.9993 / 0.0000 | 37.10 / 0.90008 / 0.9994 / 0.0000 | 29.31 / 0.63852 / 0.9991 / 0.0000 |
| `00000245_001.png` | 48.72 / 0.99111 / 0.9992 / 0.0000 | 43.06 / 0.96978 / 0.9992 / 0.0000 | 37.20 / 0.90074 / 0.9988 / 0.0000 | 29.38 / 0.63734 / 0.9978 / 0.0000 |
| `00000459_053.png` | 48.78 / 0.99014 / 0.9979 / 0.0000 | 43.06 / 0.96632 / 0.9983 / 0.0000 | 37.15 / 0.89151 / 0.9983 / 0.0000 | 29.38 / 0.61377 / 0.9981 / 0.0000 |
| `00000583_047.png` | 48.70 / 0.98861 / 0.9976 / 0.0000 | 43.01 / 0.96148 / 0.9977 / 0.0000 | 37.11 / 0.88015 / 0.9975 / 0.0000 | 29.26 / 0.61078 / 0.9973 / 0.0000 |
| `00000631_005.png` | 48.78 / 0.99011 / 0.9986 / 0.0000 | 43.16 / 0.96726 / 0.9987 / 0.0000 | 37.31 / 0.89969 / 0.9982 / 0.0000 | 29.50 / 0.66668 / 0.9975 / 0.0000 |
| `00000731_005.png` | 48.74 / 0.99166 / 0.9992 / 0.0000 | 43.07 / 0.97300 / 0.9994 / 0.0000 | 37.18 / 0.91620 / 0.9992 / 0.0000 | 29.39 / 0.68717 / 0.9988 / 0.0000 |
| `00000811_000.png` | 48.63 / 0.98916 / 0.9996 / 0.0000 | 42.93 / 0.96267 / 0.9999 / 0.0000 | 37.01 / 0.87654 / 0.9999 / 0.0000 | 29.17 / 0.57146 / 0.9998 / 0.0000 |
| `00000830_002.png` | 48.65 / 0.98803 / 0.9994 / 0.0000 | 42.95 / 0.95929 / 0.9996 / 0.0000 | 37.03 / 0.87298 / 0.9996 / 0.0000 | 29.18 / 0.59122 / 0.9992 / 0.0000 |
| `00000869_009.png` | 48.80 / 0.99087 / 0.9983 / 0.0000 | 43.13 / 0.96911 / 0.9984 / 0.0000 | 37.25 / 0.89983 / 0.9981 / 0.0000 | 29.47 / 0.63376 / 0.9973 / 0.0000 |
| `00000911_000.png` | 48.66 / 0.99045 / 0.9995 / 0.0000 | 42.93 / 0.96744 / 0.9999 / 0.0000 | 36.99 / 0.89732 / 1.0000 / 0.0000 | 29.12 / 0.65534 / 0.9998 / 0.0000 |
| `00000949_004.png` | 48.79 / 0.99151 / 0.9982 / 0.0000 | 43.11 / 0.97166 / 0.9981 / 0.0000 | 37.20 / 0.91081 / 0.9978 / 0.0000 | 29.36 / 0.67844 / 0.9971 / 0.0000 |
| `00001057_001.png` | 49.22 / 0.98226 / 0.9776 / 0.0032 | 43.56 / 0.94180 / 0.9786 / 0.0017 | 37.67 / 0.83581 / 0.9789 / 0.0020 | 29.83 / 0.54540 / 0.9796 / 0.0017 |
| `00001075_000.png` | 49.04 / 0.99049 / 0.9958 / 0.0000 | 43.37 / 0.96974 / 0.9954 / 0.0000 | 37.56 / 0.91166 / 0.9945 / 0.0000 | 29.97 / 0.69232 / 0.9927 / 0.0000 |
| `00001088_021.png` | 48.78 / 0.98887 / 0.9976 / 0.0000 | 43.12 / 0.96250 / 0.9972 / 0.0000 | 37.22 / 0.88422 / 0.9963 / 0.0000 | 29.39 / 0.63195 / 0.9953 / 0.0005 |
| `00001151_006.png` | 48.72 / 0.98856 / 0.9989 / 0.0000 | 43.06 / 0.96287 / 0.9993 / 0.0000 | 37.17 / 0.89219 / 0.9991 / 0.0000 | 29.28 / 0.65724 / 0.9986 / 0.0000 |
| `00001213_002.png` | 48.74 / 0.99109 / 0.9991 / 0.0000 | 43.07 / 0.96942 / 0.9993 / 0.0000 | 37.21 / 0.89914 / 0.9992 / 0.0000 | 29.45 / 0.63236 / 0.9985 / 0.0000 |
| `00001232_004.png` | 48.71 / 0.98999 / 0.9990 / 0.0000 | 43.04 / 0.96666 / 0.9993 / 0.0000 | 37.16 / 0.89521 / 0.9992 / 0.0000 | 29.41 / 0.63298 / 0.9988 / 0.0000 |
| `00001286_001.png` | 48.69 / 0.99010 / 0.9991 / 0.0000 | 43.04 / 0.96685 / 0.9993 / 0.0000 | 37.17 / 0.89543 / 0.9990 / 0.0000 | 29.45 / 0.64424 / 0.9980 / 0.0000 |

### 1.3 Candidate Decision Variables, Provisional Search Bounds & Validation Plan
- **Decision Vector:** $\boldsymbol{\alpha} = [\alpha_{LL}, \alpha_{LH}, \alpha_{HL}, \alpha_{HH}] \in \mathbb{R}^4$ (with 1-D scalar $\alpha$ and 3-D detail-only $[\alpha_{LH}, \alpha_{HL}, \alpha_{HH}]$ ablations).
- **Provisional Search Bounds (Unvalidated Hypotheses Pending Independent-Band Testing):**
  - Candidate asymmetric bounds: $\alpha_{LL} \in [0.003, 0.015]$ and $\alpha_{LH}, \alpha_{HL}, \alpha_{HH} \in [0.003, 0.025]$.
  - **Status:** Because the 20-image pilot tested **uniform** $\alpha$ across all four sub-bands simultaneously, these individual per-sub-band bounds are **not yet validated** for independent sub-band perturbations or asymmetric corners.
- **Controlled Experiments Required to Validate Individual Bounds (Stage 2 Pre-Optimization Step):**
  1. **Experiment A — Isolated Single-Band Sweeps (OFAT, $\alpha_{j\neq k}=0$):** Sweep $\alpha_k \in \{0.003, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040\}$ independently for each $k \in \{LL, LH, HL, HH\}$ while keeping the other three sub-bands unmodified, recording PSNR, SSIM, clean pNC/BER, and attack pNC/BER under $A_{\text{train}}$.
  2. **Experiment B — Marginal Perturbation Around Baseline ($\alpha_{j\neq k}=0.010$):** Fix three sub-bands at $0.010$ and vary the fourth sub-band $\alpha_k \in \{0.003, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030\}$ to quantify marginal distortion vs. marginal attack-robustness gain.
  3. **Experiment C — Asymmetric Corner Checks:** Evaluate corner points of the candidate box—$(\alpha_{LL}=0.015, \alpha_{\text{detail}}=0.025)$, $(\alpha_{LL}=0.003, \alpha_{\text{detail}}=0.025)$, and $(\alpha_{LL}=0.015, \alpha_{\text{detail}}=0.003)$—on the 20 pilot images and validation patients to verify feasibility against the PSNR/SSIM constraints before locking PSO/DE bounds.

---

## 2. Fitness Function, Normalization & Weight Sensitivity Analysis

### 2.1 Literature-Established vs. Proposed Formulations
- **Literature-Established:**
  - [Cui et al. (2018)](https://doi.org/10.1371/journal.pone.0196306) Eq. 14: unweighted $f = \text{NC}(W, W') + \text{NC}(I, I')$ (50:50 split between extraction fidelity and host fidelity).
  - [Wang & Ji (2022)](https://doi.org/10.3390/electronics11132027) Eq. 15: $f = w_1 (\text{PSNR}/\beta) + (1 - w_1)\overline{\text{NC}}$ with $\beta = 37\text{ dB}$.
  - [Kumar et al. (2023)](https://doi.org/10.3390/app13137673) Eq. 12: equal-weighted combination of PSNR deviation, $(1-\overline{\text{NC}})$, and $(1-\overline{\text{SSIM}})$.
- **Proposed Normalized Scalarization (Not Literature-Proven Optimal):**
  $$\widetilde{\text{PSNR}}(\boldsymbol{\alpha}) = \operatorname{clip}\left(\frac{\overline{\text{PSNR}}(\boldsymbol{\alpha}) - 35}{55 - 35},\, 0,\, 1\right)$$
  $$\text{Maximize } J(\boldsymbol{\alpha}) = w_1\,\widetilde{\text{PSNR}}(\boldsymbol{\alpha}) + w_2\,\overline{\text{SSIM}}(\boldsymbol{\alpha}) + w_3\,\overline{\text{pNC}}_{A_{\text{train}}}(\boldsymbol{\alpha}) - P_{\text{feas}}(\boldsymbol{\alpha})$$
  where $\widetilde{\text{PSNR}}, \overline{\text{SSIM}}, \overline{\text{pNC}} \in [0, 1]$, and $P_{\text{feas}}$ applies a large penalty if $\overline{\text{PSNR}} < 38\text{ dB}$ or $\overline{\text{SSIM}} < 0.90$.

- **Reconciled SSIM Feasibility Threshold ($\overline{\text{SSIM}} \ge 0.90$, replacing earlier `0.95`):**
  - *Pilot Justification:* On the 20 ChestX-ray14 pilot images, uniform $\alpha = 0.010$ achieved mean $\text{SSIM} = 0.96560$ (min $0.94180$ on `00001057_001.png`, PSNR $43.10\text{ dB}$), and $\alpha = 0.015$ achieved mean $\text{SSIM} = 0.93226$ (min $0.89052$, PSNR $39.66\text{ dB}$), whereas $\alpha = 0.020$ fell to mean $\text{SSIM} = 0.89337$ (PSNR $37.21\text{ dB}$). An earlier `0.95` mean SSIM floor would prematurely eliminate $\alpha \in [0.012, 0.025]$ and collapse optimization toward weak $\alpha \le 0.011$. Setting the single consistent feasibility floor at **$\overline{\text{SSIM}} \ge 0.90$** (with $\overline{\text{PSNR}} \ge 38\text{ dB}$) preserves the $\alpha \approx 0.003$–$0.015+$ operating band while rejecting severe structural degradation ($\alpha \ge 0.020$). Higher-fidelity solutions ($\overline{\text{SSIM}} \ge 0.95$) remain accessible via the fidelity-oriented weight sensitivity profile $(0.35, 0.35, 0.30)$.

### 2.2 Justification of Weights & Mandatory Sensitivity Analysis
- **Proposed Default Weights:** $(w_1, w_2, w_3) = (0.25, 0.25, 0.50)$, allocating $50\%$ total weight to imperceptibility ($25\%$ pixel PSNR + $25\%$ structural SSIM) and $50\%$ to attack robustness ($\overline{\text{pNC}}_{A_{\text{train}}}$), echoing the balanced 50:50 trade-off of [Cui et al. (2018)](https://doi.org/10.1371/journal.pone.0196306) while preventing raw PSNR magnitudes ($\sim 40$) from swamping NC ($\sim 0.95$).
- **Mandatory Sensitivity Analysis (To Be Executed on Validation Split):** Because $(0.25, 0.25, 0.50)$ is a proposed baseline setting rather than a proven optimum, Stage 2 will test three weight profiles on the validation split:
  - Fidelity-oriented: $(0.35, 0.35, 0.30)$
  - Balanced default: $(0.25, 0.25, 0.50)$
  - Robustness-oriented: $(0.15, 0.15, 0.70)$

---

## 3. Exact Equal-NFE Counting Convention for PSO and DE

- **Unit of Budget:** $1\text{ NFE} \equiv 1$ call to `evaluate_fitness(alpha)` over the validation subset and $A_{\text{train}}$.
- **Strictly Equal Total Budget:** **$B_{\text{total}} = 1{,}200$ NFE** per run (including initialization):
  - **Initialization ($t=0$):** Population size $N = 30 \implies \mathbf{30\text{ NFE}}$. Both PSO and DE start from the **exact same initial population** per seed (paired initialization) to reduce Monte Carlo variance.
  - **Main Loop ($t = 1 \dots 39$):** $39$ iterations/generations $\times 30$ evaluations $= \mathbf{1{,}170\text{ NFE}}$.
  - **Total:** $30 + 39 \times 30 = \mathbf{1{,}200\text{ NFE}}$ enforced by a hard evaluation counter.
- **Canonical Algorithm Settings (Literature Defaults, Not Claimed Optimal):**
  - **PSO:** $N = 30$, linear inertia decay $w: 0.9 \to 0.4$, $c_1 = c_2 = 2.0$, $v_{\max} = 0.2(\alpha_{\max}-\alpha_{\min})$.
  - **DE (`DE/rand/1/bin`):** $N = 30$, $F = 0.5$, $CR = 0.7$.
  - **Repeated Runs:** $5$ independent runs per optimizer using fixed seeds (`42, 43, 44, 45, 46`), reporting mean $\pm$ SD, median/IQR, convergence curves vs. NFE, and wall-clock runtime.

---

## 4. NIH ChestX-ray14 Sample Size & Class Imbalance Review

Inspecting the official metadata (`Data_Entry_2017_v2020.csv`: **112,120 images** across **30,805 unique patients**) reveals severe multi-label imbalance across the 14 pathologies:
- **High-prevalence findings:** `Infiltration` (`19,894` images / `8,035` patients, `26.08%`), `Effusion` (`13,317` / `4,275`, `13.88%`), `Atelectasis` (`11,559` / `4,981`, `16.17%`), `No Finding` (`60,361` / `24,907`, `80.85%`).
- **Low-prevalence findings:** `Hernia` (**`227` images / `134` unique patients, `0.43%`**), `Pneumonia` (`1,431` / `1,008`, `3.27%`), `Fibrosis` (`1,686` / `1,260`, `4.09%`), `Edema` (`2,303` / `1,073`, `3.48%`), `Emphysema` (`2,516` / `1,046`, `3.40%`).

**Implications for Dataset Splitting (No Invented Power Claims):**
1. **20-Image Pilot (`data/chestxray14/`, 20 patients):** Valid **only** for pipeline verification, `uint8` rounding checks, FPP tests, and attack runtime profiling. **Zero diagnostic or AUROC claims may be drawn from 20 images.**
2. **Why a uniform 500-patient test sample is insufficient:** Under uniform sampling (`1.62%` of patients), `Hernia` (`0.43%` patient prevalence) yields only $\approx 2$ expected positive patients, making per-class AUROC and macro-AUROC highly unstable.
3. **Recommended Patient-Wise Design:**
   - **Optimization / Validation Split (disjoint from test):** Select $100$–$200$ patients from `train_val_list.txt` ($86{,}524$ images / $28{,}008$ patients) to optimize $\boldsymbol{\alpha}$ via PSO and DE.
   - **Diagnostic Evaluation Split:** Prefer evaluating **post-hoc** on the **full official `test_list.txt`** ([Wang et al., 2017](https://doi.org/10.1109/CVPR.2017.369): `25,596` images across `2,797` patients), which preserves all rare pathologies at benchmark prevalence and aligns with `torchxrayvision` DenseNet-121 reference evaluations ([Cohen et al., 2022](https://doi.org/10.48550/arXiv.2111.00595)).
   - **Rare-Class-Stratified Patient-Wise Subset Protocol (If Full `test_list.txt` Compute/Storage Is Infeasible):**
     1. *Patient-level label aggregation:* Within `test_list.txt` only (preserving strict zero overlap with `train_val_list.txt`), group all scans by `Patient ID` (`Data_Entry_2017_v2020.csv`: `1`–`184` scans/patient, mean `3.64`) and form each patient's binary multi-label vector $y_p \in \{0, 1\}^{14}$, where $y_{p,c} = 1$ if any scan of patient $p$ has pathology $c$.
     2. *Rare-class-first iterative greedy selection:* Because `Hernia` occurs in only `134` of `30,805` patients (`0.43%`, `227` positive scans across `985` total scans of those patients), select **all** `Hernia`-positive patients present in `test_list.txt` first, then iteratively satisfy minimum patient quotas for the next rarest labels (`Pneumonia`, `Fibrosis`, `Edema`, `Emphysema`, `Cardiomegaly`, etc.) using multi-label iterative stratification, and fill remaining capacity up to target $N_p \ge 1{,}000$ patients proportionally from common/`No Finding` patients.
     3. *Handling multiple scans per patient & reporting:* Include all scans of selected test patients (or specify 1 deterministic index scan per patient if equal patient weighting is preferred—never splitting one patient across sets). Because rare-class oversampling alters overall dataset prevalence, report **per-class AUROCs** alongside 14-class **macro-AUROC** (both unweighted and prevalence-reweighted where appropriate) with **patient-clustered bootstrap 95% confidence intervals**. Explicitly do **not** claim formal statistical power without a variance/power calculation.
   - **Metrics:** Macro-AUROC, per-pathology AUROC ($\Delta\text{AUROC}$), and **prediction probability drift** ($\mathbb{E}[|\hat{p}_{\text{wm}} - \hat{p}_{\text{clean}}|]$, max drift, threshold label-flip rate).
   - **Post-Hoc First Policy:** Diagnostic preservation is evaluated **post-hoc** first; adding a clinical loss term into PSO/DE is deferred unless empirical drift under robustness-optimized $\boldsymbol{\alpha}$ justifies it.

---

## 5. Later Modalities, Assumptions, Limitations & Unresolved Decisions

- **Later Datasets:** **BraTS** ([Menze et al., 2015](https://doi.org/10.1109/TMI.2014.2377694)) evaluated via MONAI **DSC** and **HD95 (mm with voxel spacing)** across WT/TC/ET; **LIDC-IDRI** ([Armato et al., 2011](https://doi.org/10.1118/1.3528204)) evaluated via multi-radiologist consensus **DSC/HD95/mIoU** (`pylidc`) or **FROC/CPM** detection.
- **Core Assumptions & Limitations:** Non-blind extraction (requires host reference); unaligned geometric attacks (rotation/translation) separated from initial non-aligned robustness suite; `uint8` saturation/clipping slightly affects extreme-intensity pixels (`00001057_001.png`); current bounds are calibrated for 8-bit $1024\times 1024$ PNGs and must be rescaled for 16-bit/float DICOM and NIfTI volumes.
- **Unresolved Decisions Requiring Faculty Confirmation:**
  1. Confirm **non-blind provenance model** (host reference retained at PACS verifier).
  2. Confirm **primary sub-band mode** (`all-4` vs. `detail-only` after baseline ablation).
  3. Confirm **ChestX-ray14 evaluation scale**: full official `test_list.txt` (`2,797` patients / `25,596` images) vs. rare-class-stratified patient-wise subset ($\ge 1{,}000$ patients).
  4. Confirm **post-hoc diagnostic evaluation first**, with in-loop diagnostic penalty added only if drift exceeds an agreed clinical tolerance.
  5. Confirm **watermark payload format** ($64\times 64$ binary logo/patient-ID matrix vs. SHA-256-committed payload).
