# Baseline Methodology (Final Technically Audited Specification)

This document defines the audited mathematical specification for our **1-level Haar DWT-SVD** baseline using Kronecker-expanded principal-component embedding. All equations were verified algebraically and checked numerically in read-only memory across the 20 NIH ChestX-ray14 pilot images (`data/chestxray14/images/`, $1024 \times 1024$, 8-bit `uint8`).

---

## 1. Established Literature Basis

| Component | Published Support | Verification Status |
|---|---|---|
| **1-level 2D Haar DWT** | [Ganic & Eskicioglu (2004](https://doi.org/10.1145/1022431.1022461), [2005)](https://doi.org/10.1117/1.2137650); [Lai & Tsai (2010)](https://doi.org/10.1109/TIM.2010.2066770); [Zermi et al. (2021)](https://doi.org/10.1007/s11042-021-10712-7) Eqs. 1–4; [Wang & Ji (2022)](https://doi.org/10.3390/electronics11132027) Eq. 3 | **Full-text verified** (Zermi 2021, Wang & Ji 2022) |
| **4-sub-band embedding (`LL, LH, HL, HH`)** | [Ganic & Eskicioglu (2004](https://doi.org/10.1145/1022431.1022461), [2005)](https://doi.org/10.1117/1.2137650); [Aslantas et al. (2008)](https://doi.org/10.1109/ICME.2008.4607416); [Cui et al. (2018)](https://doi.org/10.1371/journal.pone.0196306) Eqs. 16–19 | **Full-text verified** (Cui 2018) |
| **Principal-component embedding ($U_w S_w$) for FPP prevention** | [Jain, Arora & Panigrahi (2008)](https://arxiv.org/abs/0808.0309) Eqs. 10–17; [Guo & Prasetyo (2014)](https://doi.org/10.1016/j.jvcir.2014.03.012); [Moulick et al. (2015)](https://arxiv.org/abs/1503.01934) Eqs. 1–7; [Safizadeh & Ahmadi (2023)](https://doi.org/10.1007/s11042-023-15248-6) | **Full-text verified** (Jain 2008, Moulick 2015) |
| **Kronecker $8\times 8$ watermark expansion** | *Proposed dimensional adaptation* for matching $64\times 64$ binary watermarks to $512\times 512$ 1-level DWT sub-bands | **Mathematically & numerically verified** |

---

## 2. Mathematically Consistent Embedding & Extraction Equations

### 2.1 Preprocessing & Watermark Expansion
1. **Host Image ($I$):** Cast 8-bit grayscale PNG $I \in \{0, \dots, 255\}^{1024 \times 1024}$ to `float64` $I \in \mathbb{R}^{1024 \times 1024}$ (without modifying raw files in `data/`).
2. **Amplitude-Scaled Watermark ($W_{255}$):** Let $W_{\text{bin}} \in \{0, 1\}^{64 \times 64}$. Scale to $W_{255} = 255 \cdot W_{\text{bin}} \in \{0, 255\}^{64 \times 64}$.
   *(Unscaled $\{0, 1\}$ watermarks were numerically verified to vanish under `uint8` PNG rounding at $\alpha \le 0.20$.)*
3. **Kronecker Expansion ($W_{\text{exp}}$):** Expand $W_{255}$ to match the $(1024/2) \times (1024/2) = 512 \times 512$ sub-band dimensions:
   $$W_{\text{exp}} = W_{255} \otimes \mathbf{1}_{8 \times 8} \in \mathbb{R}^{512 \times 512}, \qquad (W_{\text{exp}})_{8i+u,\, 8j+v} = (W_{255})_{i,j} \quad \forall u, v \in \{0,\dots,7\}$$

### 2.2 Embedding Procedure
1. **1-Level 2D Haar DWT:**
   $$\{Y_{LL}, Y_{LH}, Y_{HL}, Y_{HH}\} = \text{DWT}_{\text{Haar}, 1}(I), \qquad Y_k \in \mathbb{R}^{512 \times 512}$$
2. **SVD of Each Active Host Sub-Band $Y_k$** ($k \in \{LL, LH, HL, HH\}$):
   $$Y_k = U_k S_k V_k^T, \qquad U_k, S_k, V_k \in \mathbb{R}^{512 \times 512}$$
3. **SVD of Expanded Watermark $W_{\text{exp}}$ and Principal Component $P_{we}$:**
   $$W_{\text{exp}} = U_{we} S_{we} V_{we}^T, \qquad P_{we} = U_{we} S_{we} \in \mathbb{R}^{512 \times 512}$$
   *(Note: Because $W_{\text{exp}} = W_{255} \otimes \mathbf{1}_{8\times 8}$, $\operatorname{rank}(W_{\text{exp}}) = \operatorname{rank}(W_{255}) \le 64$; columns $65\dots 512$ of $P_{we}$ are zero. Verified numerically on random $64\times 64$ binary $W$: $\operatorname{rank}=64$, reconstruction error $\|P_{we} V_{we}^T - W_{\text{exp}}\|_\infty = 6.36 \times 10^{-12}$.)*
4. **Principal-Component Modification (No Second SVD):**
   $$S_k^{(1)} = S_k + \alpha_k P_{we}, \qquad Y_{k,w} = U_k S_k^{(1)} V_k^T \in \mathbb{R}^{512 \times 512}$$
5. **Inverse 1-Level 2D Haar DWT & 8-Bit Storage Quantization:**
   $$I_w = \text{IDWT}_{\text{Haar}, 1}(Y_{LL,w}, Y_{LH,w}, Y_{HL,w}, Y_{HH,w}), \qquad I_{w,\text{u8}} = \operatorname{clip}(\operatorname{round}(I_w),\, 0,\, 255) = I_w + \epsilon_q$$

### 2.3 Extraction Procedure (Non-Blind)
Given a possibly distorted image $I_w^* \in \mathbb{R}^{1024 \times 1024}$ aligned with $I$:
1. **1-Level 2D Haar DWT:**
   $$\{Y_{LL}^*, Y_{LH}^*, Y_{HL}^*, Y_{HH}^*\} = \text{DWT}_{\text{Haar}, 1}(I_w^*)$$
2. **Principal-Component Recovery:** Using stored $(U_k, V_k, Y_k)$ (recomputable from original host $I$) and $\alpha_k > 0$:
   $$\hat{P}_{we,k} = \frac{U_k^T \left(Y_k^* - Y_k\right) V_k}{\alpha_k}$$
3. **Watermark Reconstruction & $8\times 8$ Mean-Pooling:** Using secret right singular vector matrix $V_{we}^T$:
   $$\hat{W}_{\text{exp},k} = \hat{P}_{we,k} V_{we}^T, \qquad (\hat{W}_{255,k})_{i,j} = \frac{1}{64}\sum_{u=0}^{7}\sum_{v=0}^{7} (\hat{W}_{\text{exp},k})_{8i+u,\, 8j+v}$$
4. **Multi-Band Fusion (for 4-band embedding):**
   $$\hat{W}_{\text{fused}} = \frac{1}{|K|}\sum_{k \in K} \hat{W}_{255,k}, \qquad \hat{W}_{\text{bin}} = \mathbb{I}(\hat{W}_{\text{fused}} > 127.5)$$
   *(During attack evaluation, per-band $\hat{W}_{255,k}$ and adaptive best-band / weighted fusion can also be reported alongside mean fusion.)*

### 2.4 Proof of Mathematical Consistency
In the absence of quantization/attack ($Y_k^* = Y_{k,w}$):
$$\hat{P}_{we,k} = \frac{U_k^T \left(U_k (S_k + \alpha_k P_{we}) V_k^T - U_k S_k V_k^T\right) V_k}{\alpha_k} = \frac{\alpha_k (U_k^T U_k) P_{we} (V_k^T V_k)}{\alpha_k} = P_{we}$$
$$\implies \hat{W}_{\text{exp},k} = P_{we} V_{we}^T = U_{we} S_{we} V_{we}^T = W_{\text{exp}} \implies (\hat{W}_{255,k})_{i,j} = \frac{1}{64}\sum_{u=0}^7\sum_{v=0}^7 (W_{255})_{i,j} = (W_{255})_{i,j}.$$
Under 8-bit PNG storage ($I_{w,\text{u8}} = I_w + \epsilon_q$), $\hat{P}_{we,k} = P_{we} + U_k^T \Delta Y_{k,q} V_k / \alpha_k$, so quantization error scales inversely with $\alpha_k$; $8\times 8$ mean-pooling attenuates zero-mean rounding noise across $64$ pixels per watermark bit.

---

## 3. Why Alternative Dimension-Matching Strategies Were Compared & Rejected/Deferred

| Strategy | Outcome | Technical Reason |
|---|---|---|
| **Option A: Full-Matrix PC SVD + Kronecker $8\times 8$ Expansion** | **Selected** | Mathematically exact across all 4 sub-bands; zero singular-value ordering errors; $64\times$ spatial redundancy resists `uint8` rounding. Trade-off: **non-blind** (requires $I$ or $(U_k, V_k, Y_k)$) and assumes $N/2$ is divisible by $64$ (for BraTS $240\times 240$ later, requires padding/resizing $W$). |
| **Option B: Block-Wise PC SVD ($8\times 8$ blocks $\to \sigma_1$)** ([Guo & Prasetyo, 2014](https://doi.org/10.1016/j.jvcir.2014.03.012)) | **Rejected for 4-band DWT-SVD** | $P_w$ has large negative entries (`[-1362, +575]`), whereas `LH/HL/HH` blocks and dark X-ray borders have $\sigma_1 \approx 0$. Pilot test on `00000089_000.png` showed `971/4096` singular-value order inversions in `HL` ($\alpha=0.05$), collapsing recovery (`BER = 0.483`). |
| **Option C: Multi-Level Haar DWT ($k=4 \to 64\times 64$ `LL4`)** ([Wang & Ji, 2022](https://doi.org/10.3390/electronics11132027)) | **Deferred** | Eliminates expansion, **but** drops 1-level 4-sub-band structure (`LL1, LH1, HL1, HH1`) and concentrates all distortion into low frequencies. |

---

## 4. Sub-Band Selection & Fixed-Alpha Baseline Configurations

- **Primary Baseline:** All 4 sub-bands (`LL, LH, HL, HH`), evaluated with:
  1. **Uniform fixed $\alpha$:** $\alpha_{LL} = \alpha_{LH} = \alpha_{HL} = \alpha_{HH} = 0.010$ (pilot mean PSNR $= 43.10\text{ dB}$, mean SSIM $= 0.9656$).
  2. **Two-tier fixed $\alpha$:** $\alpha_{LL} = 0.005, \; \alpha_{LH} = \alpha_{HL} = \alpha_{HH} = 0.015$ (protects low-frequency clinical luminance while keeping detail robustness).
- **Mandatory Baseline Ablations (Before Optimization):** Compare `all-4` vs. `detail-only (LH, HL, HH)` vs. `single-band (HL or HH)` at matched total MSE/PSNR to verify whether including `LL` provides net attack robustness justifying its higher perceptual/contrast impact.

---

## 5. False-Positive Problem (FPP) Verification Protocol

To empirically verify FPP immunity rather than assuming it from theory:
1. **Metric & Threshold:** Use **zero-mean Pearson Normalized Correlation (`pNC`)** (avoiding uncentered cosine NC, which inflates binary $\{0, 1\}$ positive correlations toward $\sim 0.5$) and **BER**. Set initial detection threshold $\tau = 0.50$ (and sweep $\tau \in [0.2, 0.8]$ for ROC/FAR curves).
2. **Test Conditions (per experiment):**
   - **True Positives (TP):** $N_{\text{test}}$ watermarked images extracted with the authentic key $V_{we}^T$.
   - **Forged-Key Attacks (Fake Ownership):** For each watermarked image, test $K = 50$ independent random forged watermarks $W_{\text{fake}, m}$ (with forged $V_{\text{fake}, m}^T$) plus structured medical-logo forged keys ($N_{\text{test}} \times 50$ forged trials).
   - **Negative Controls:**
     1. Unwatermarked host images $I$ queried with the true key $V_{we}^T$ (and with forged keys).
     2. Cross-image mismatch controls: unrelated patient images $I_{\text{other}} \neq I$ queried against reference $I$'s key (verifying whether anatomical mismatch triggers false acceptance).
3. **Reported FPP Metrics & Statistical Reporting Rules:**
   - Report min/mean/max `pNC` and `BER` across TP, forged-key, and negative-control groups; **False Acceptance Rate ($\text{FAR}@\tau$)**; **False Rejection Rate ($\text{FRR}@\tau$)**; and separation margin ($\min \text{pNC}_{\text{TP}} - \max \text{pNC}_{\text{forged}}$).
   - **Confidence Intervals & Independence Requirement:** Never claim the true FAR is zero when `0` false acceptances are observed. Always report an exact **95% Clopper–Pearson (and/or Wilson) confidence interval** alongside the observed count, and account for trial clustering:
     - *Pilot Check ($\alpha = 0.010$, 20 images $\times$ 50 shared forged keys = 1,000 trials):* Observed `0/1000` forged-key false acceptances ($\text{pNC}$: min $-0.0295$, mean $0.0195$, max $0.0690$ vs. TP min $0.9786$, mean $0.9975$; unwatermarked same-image control max $0.0000$).
     - Under a nominal i.i.d. binomial assumption ($k=0, n=1000$), the 95% Clopper–Pearson interval is $[0,\, 0.00368]$ (one-sided 95% upper bound $\le 0.00299$; Wilson 95% CI $[0,\, 0.00383]$).
     - **Independence Caveat:** Because the `1,000` pilot trials come from a $20 \times 50$ crossing of `20` host images and `50` shared forged watermarks, trials sharing the same image or forged key are **not statistically independent** (effective sample size is bounded by cluster counts: e.g., across $n=50$ unique keys, 95% Clopper–Pearson upper bound is $0.0711$; across $n=20$ unique images, $0.1684$). In Stage 2 evaluation, generate **independent, non-reused forged keys per patient/image** (plus cross-image negative controls) and report cluster-adjusted CIs.

---

## 6. Geometric Attacks & Non-Blind Alignment Policy

Because extraction computes $\hat{P}_{we,k} = U_k^T (Y_k^* - Y_k) V_k / \alpha_k$, **spatial grid alignment between $I_w^*$ and $I$ is mandatory**: even a 1-pixel shift or small rotation desynchronizes $Y_k^*$ relative to $U_k, V_k, Y_k$.
- **Included in Initial Robustness Suite (Grid-Aligned):**
  - Signal processing & intensity attacks: JPEG compression, Gaussian noise, Salt & Pepper noise, Speckle noise, Median/Gaussian/Wiener/Average filtering, Histogram equalization / CLAHE.
  - Size-preserving cropping (zero/mean-filled in-place crop) and downscale-then-upscale resizing (interpolated back to $1024 \times 1024$ grid).
- **Separated from Initial Robustness Evaluation (Unaligned Geometric Attacks):**
  - Rotation ($\theta \neq 0^\circ$), spatial translation, and shearing require explicit image registration (e.g., intensity/feature-based affine alignment against reference $I$) before extraction. To avoid confounding registration inaccuracy with watermarking robustness, unaligned geometric attacks are **excluded from the initial PSO/DE robustness fitness and baseline table** and isolated as a dedicated **registration-coupled robustness extension** if required later.

---

## 7. Assumptions, Limitations & Unresolved Decisions
- **Assumptions:** Hospital/PACS verifier has access to the original host image $I$ (or $(U_k, V_k, Y_k)$) and secret key $V_{we}^T$; initial stage assumes $1024\times 1024$ 8-bit grayscale ChestX-ray14 images.
- **Limitations:** Non-blind storage overhead; sensitivity to unaligned geometric transforms without pre-registration; `uint8` boundary clipping (`[0, 255]`) on near-saturated images (observed on `00001057_001.png` with slight BER $= 0.0017$ at $\alpha=0.010$).
- **Unresolved Decisions:** (1) Faculty sign-off on non-blind provenance model; (2) confirmation of `all-4` vs. `detail-only` primary configuration after baseline ablation; (3) adaptation rule for BraTS ($240\times 240$) and LIDC-IDRI ($512\times 512$) sub-band sizes in later stages.
