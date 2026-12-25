# Literature Review: Medical Image Watermarking Using DWT-SVD, PSO, and DE

> **Verification Standard:** All DOIs and arXiv IDs were verified against OpenAlex / publisher metadata. Every entry in Section 4 is tagged as **Full-text verified** (equations, datasets, and experiments directly read from open-access PDF/XML), **Abstract/metadata verified** (bibliographic metadata and abstract verified, paywalled full text), or **Unverified/inaccessible**.

---

## 1. Foundations of Fixed-Alpha 1-Level Haar DWT-SVD Watermarking

### 1.1 Haar DWT Decomposition on Medical Images
In 1-level 2D Haar DWT (full-text verified in [Zermi et al., 2021](https://doi.org/10.1007/s11042-021-10712-7) Eqs. 1–4; [Wang & Ji, 2022](https://doi.org/10.3390/electronics11132027) Eq. 3), a grayscale medical image $I \in \mathbb{R}^{N \times N}$ is decomposed into four $(N/2) \times (N/2)$ sub-bands:
- $LL_1$ (low-frequency approximation): carries dominant anatomical intensity/contrast.
- $LH_1, HL_1$ (mid-frequency horizontal/vertical details): capture structural edges and boundaries.
- $HH_1$ (high-frequency diagonal detail): contains fine texture and noise; most imperceptible to human observers, yet most attenuated by JPEG compression and low-pass filtering.

### 1.2 Sub-Band Selection & Per-Sub-Band Scaling Factors
- **All four sub-bands ($LL, LH, HL, HH$):** Introduced by [Ganic & Eskicioglu (2004](https://doi.org/10.1145/1022431.1022461), [2005)](https://doi.org/10.1117/1.2137650) and extended with separate 4-D scaling factors $[\alpha_{LL}, \alpha_{LH}, \alpha_{HL}, \alpha_{HH}]$ via PSO ([Aslantas et al., 2008](https://doi.org/10.1109/ICME.2008.4607416)) and DE ([Cui et al., 2018](https://doi.org/10.1371/journal.pone.0196306), Eqs. 16–19).
- **Detail-only or single-band selection:** [Lai & Tsai (2010)](https://doi.org/10.1109/TIM.2010.2066770) embed in $LH$ and $HL$ to spare $LL$; [Zedan et al. (2026)](https://doi.org/10.3390/biomimetics11070475) Algorithm 3 embeds in $HH_1$ ($\alpha = 0.02$) to minimize segmentation mask distortion; [Mohammed et al. (2024)](https://doi.org/10.1109/ACCESS.2024.3486757) Algorithm 1 embeds redundantly in `mLL1` ($\alpha_1=0.1$) and `mHH1` ($\alpha_2=1.0$) after RDWT-MSVD on the blue RGB channel so at least one copy survives both high-pass and low-pass attacks.

### 1.3 Principal-Component Embedding & False-Positive Problem (FPP)
Classical SVD watermarking ([Liu & Tan, 2002](https://doi.org/10.1109/6046.985560); [Ganic & Eskicioglu, 2005](https://doi.org/10.1117/1.2137650); [Cui et al., 2018](https://doi.org/10.1371/journal.pone.0196306) Eqs. 17–21; [Zedan et al., 2026](https://doi.org/10.3390/biomimetics11070475) Alg. 3) adds the watermark directly to host singular values ($C_k = S_k + \alpha_k W$), applies a second SVD ($C_k = U_{wk} S_{wk} V_{wk}^T$), and retains $U_{wk}, V_{wk}$ as detection keys. As demonstrated by [Zhang & Li (2005)](https://doi.org/10.1109/TMM.2005.843357) and surveyed by [Makbol et al. (2018)](https://doi.org/10.1007/s11042-018-5891-y), [Alshoura et al. (2021)](https://doi.org/10.1109/ACCESS.2021.3060861), and [Safizadeh & Ahmadi (2023)](https://doi.org/10.1007/s11042-023-15248-6), this causes the **False-Positive Problem (FPP)**: supplying forged orthogonal matrices extracts an arbitrary fake watermark from any image.

[Jain, Arora, & Panigrahi (2008)](https://arxiv.org/abs/0808.0309) (full-text verified, Eqs. 10–17) and [Guo & Prasetyo (2014)](https://doi.org/10.1016/j.jvcir.2014.03.012) mitigate FPP by embedding the watermark's **principal component** $P_w = U_w S_w$ directly without a second SVD, storing $V_w^T$ as the complementary key. Crucially, as verified in [Jain et al. (2008)](https://arxiv.org/abs/0808.0309) Eqs. 14–16 and [Moulick et al. (2015)](https://arxiv.org/abs/1503.01934) Eqs. 5–7, full-matrix principal-component extraction is **non-blind** (requiring the original host reference $Y_k$ or $(U_k, S_k, V_k)$) because $S_k + \alpha_k P_w$ is non-diagonal.

---

## 2. Optimization & ROI-Aware Watermarking Literature

- **PSO in DWT-SVD:** [Aslantas et al. (2008)](https://doi.org/10.1109/ICME.2008.4607416) optimized 4 sub-band scaling factors; [Tsai et al. (2012)](https://doi.org/10.1016/j.asoc.2012.02.021) combined DWT `LL` principal components with SVR and PSO; [Zhang & Wei (2019)](https://doi.org/10.1007/s11042-019-07902-9), [Thakkar & Srivastava (2021)](https://doi.org/10.1007/s11042-020-10220-0), and [Wang & Ji (2022)](https://doi.org/10.3390/electronics11132027) (full-text verified: $N=50, T=100, w=0.5, c_1=c_2=2.0$) optimized scalar $\alpha$ in hybrid DWT-HMD-SVD. Recent medical PSO schemes ([Kumar et al., 2023](https://doi.org/10.3390/app13137673); [Pallaw et al., 2025](https://doi.org/10.7759/s44389-025-04552-x)) evaluate ultrasound/X-ray images via PSNR/SSIM/NC only.
- **DE in DWT-SVD:** [Aslantas (2009)](https://doi.org/10.1016/j.optcom.2008.11.024), [Ali & Ahn (2014)](https://doi.org/10.1016/j.sigpro.2013.07.024), [Ali et al. (2014)](https://doi.org/10.1016/j.engappai.2013.07.009), [Lei et al. (2014)](https://doi.org/10.1016/j.eswa.2013.11.019) (medical reversible QIM), [Cui et al. (2018)](https://doi.org/10.1371/journal.pone.0196306) (full-text verified: `DE/rand/1/bin`, $NP=150, F=0.5, CR=0.5$, 4-D $q$), and [Vali et al. (2018)](https://doi.org/10.1016/j.eswa.2018.07.004) optimize scaling/quantization factors via DE/SDE.
- **ROI-Aware Medical Watermarking:** [Swaraja et al. (2020)](https://doi.org/10.1016/j.bspc.2019.101665) and [Balasamy & Suganyadevi (2021)](https://doi.org/10.1007/s11042-020-09981-5) separate ROI authentication from RONI robust embedding.

---

## 3. Deep-Dive Audit of Diagnostic-Impact Benchmark Papers

### 3.1 Mohammed et al. (2024) — *IEEE Access* (`10.1109/ACCESS.2024.3486757`, Full-text verified)
- **Datasets:** (1) Brain Tumor MRI (combined Figshare, SARTAJ, Br35H: 10,183 images across 4 classes: Glioma, Meningioma, Notumor, Pituitary; 80/20 split); (2) Histopathologic Cancer Detection (Kaggle/PCam: 220,025 patches across 2 classes: Metastatic, No cancer; 80/20 split). Neither ChestX-ray14, BraTS segmentation, nor LIDC-IDRI was used.
- **Watermarking Algorithms:** Proposed 1-level **RDWT-MSVD + Arnold Cat Map** on the blue channel (non-blind subtraction in Alg. 2, embedding two $64 \times 64$ binary watermarks in `mLL1` and `mHH1`), benchmarked against 4-level DWT (PSNR $43$–$48\text{ dB}$) and Canny-edge LSB (PSNR $\sim 59$–$61\text{ dB}$).
- **Diagnostic Models & Metrics:** 6 CNNs (custom 6-layer Light-weight CNN, AlexNet, VGG16, VGG19, DarkNet-19, ResNet-50) evaluated using **Accuracy, Precision, Recall, F1-score, and Confusion Matrices** (no AUROC, no calibration/probability drift, no significance test).
- **Optimization:** **None** (no PSO, DE, or metaheuristic). Scaling factors were chosen via a manual 4–6 point sweep ($\alpha_1 \in \{0.001, 0.01, 0.1, 0.5, 1.0, 1.5, 2.5\}$, $\alpha_2 \in \{0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.5\}$).
- **Key Findings & Limitations:** Even when degrading PSNR down to $\approx 35\text{ dB}$ ($\alpha_1=2.5, \alpha_2=3.5$), classification accuracy dropped by at most $0\%$–$0.23\%$ (and $0\%$–$0.15\%$ at $\alpha_1=0.1, \alpha_2=1.0$). Limitations: non-blind host-subband subtraction, no FPP protection, no patient-level split verification on the merged MRI dataset, no evaluation on attacked watermarked test images, and single-label accuracy only.

### 3.2 Zedan et al. (2026) — *Biomimetics* (`10.3390/biomimetics11070475`, Full-text verified)
- **Datasets:** **BRISC** (brain MRI tumor segmentation) and **LIDC-IDRI** (14,131 lung nodule CT samples with radiologist masks); resized to $128\times 128$, 80/20 split.
- **Watermarking Algorithms:** Spatial LSB, 1/4-level DWT ($\alpha_1=0.001, \alpha_2=0.1$), and 1-level Haar DWT-SVD embedding into `HH1` at fixed $\alpha = 0.02$ (Alg. 3, classical SV modification $[U_1, S_1, V_1] = \text{SVD}(S + \alpha W_s)$, PSNR $50$–$51\text{ dB}$).
- **Diagnostic Models & Metrics:** U-Net, ResUNet++, SegNet, FCDenseNet, TernausNet, and proposed AGFR-Net evaluated using **mIoU, DSC, Specificity, Sensitivity, HD95**, and Wilcoxon signed-rank tests (5 seeds).
- **Optimization:** **None** (fixed $\alpha = 0.02$ in DWT-SVD; manual 3-level $\alpha$ sensitivity check in DWT only, Tables 6–7).
- **Key Findings & Limitations:** Under no-attack conditions, DWT-SVD caused only $0.145\%$ mIoU and $0.011\%$ DSC drop on BRISC (and similarly tiny drops on LIDC-IDRI, all $p > 0.05$). Limitations: watermark robustness under attacks was **not** tested, Algorithm 3 is FPP-vulnerable, no PSO/DE optimization, and no BraTS or ChestX-ray14 evaluation.

---

## 4. Literature Comparison Table

| Paper | Year | Method | Dataset | Optimization | Metrics | Limitations | Verification & DOI / Source |
|---|---:|---|---|---|---|---|---|
| Liu & Tan | 2002 | Pure SVD ($S + \alpha W$) | Natural grayscale | Fixed $\alpha$ | PSNR, NC | FPP-vulnerable; non-blind | Abstract/metadata verified ([DOI](https://doi.org/10.1109/6046.985560)) |
| Ganic & Eskicioglu | 2004 / 2005 | 1-level DWT-SVD (`LL, LH, HL, HH`) | Natural grayscale | Fixed $\alpha$ (LL vs detail) | PSNR, NC | FPP-vulnerable; non-blind | Abstract/metadata verified ([2004](https://doi.org/10.1145/1022431.1022461), [2005](https://doi.org/10.1117/1.2137650)) |
| Zhang & Li | 2005 | Security critique of Liu & Tan SVD | Natural grayscale | N/A (Attack) | Visual/NC proof | Proves FPP in SV-only SVD | Abstract/metadata verified ([DOI](https://doi.org/10.1109/TMM.2005.843357)) |
| Jain, Arora & Panigrahi | 2008 | SVD principal-component embedding ($U_w S_w$) | Natural grayscale | Fixed $\alpha$ | Visual/FPP test | Non-blind; no DWT or optimizer | **Full-text verified** ([arXiv:0808.0309](https://arxiv.org/abs/0808.0309)) |
| Aslantas et al. | 2008 | 1-level DWT-SVD (`LL, LH, HL, HH`) | Natural images | PSO (4 sub-band $\alpha$) | PSNR, NC | FPP-vulnerable; non-medical; per-image tuning | Abstract/metadata verified ([DOI](https://doi.org/10.1109/ICME.2008.4607416)) |
| Aslantas | 2009 | SVD watermarking | Natural grayscale | DE | PSNR, NC | Pure spatial SVD; non-medical | Abstract/metadata verified ([DOI](https://doi.org/10.1016/j.optcom.2008.11.024)) |
| Lai & Tsai | 2010 | 1-level Haar DWT-SVD (`LH, HL`) | Natural grayscale | Fixed $\alpha$ | PSNR, NC | Half-band only; FPP-vulnerable | Abstract/metadata verified ([DOI](https://doi.org/10.1109/TIM.2010.2066770)) |
| Tsai et al. | 2012 | DWT-SVD (`LL` PC) + SVR | Natural images | PSO | PSNR, NC | SVR overhead; non-medical | Abstract/metadata verified ([DOI](https://doi.org/10.1016/j.asoc.2012.02.021)) |
| Ali & Ahn | 2014 | DWT-SVD | Natural grayscale | Self-adaptive DE | PSNR, SSIM, NC | Non-medical; no PSO benchmark | Abstract/metadata verified ([DOI](https://doi.org/10.1016/j.sigpro.2013.07.024)) |
| Guo & Prasetyo | 2014 | Block SVD principal-component embedding | Natural grayscale | Fixed/block | PSNR, NC, FPP | Spatial block SVD; non-medical | Abstract/metadata verified ([DOI](https://doi.org/10.1016/j.jvcir.2014.03.012)) |
| Lei et al. | 2014 | Reversible IWT-SVD medical watermarking | Medical images | DE (quantization steps) | PSNR, SSIM, NC | Reversible QIM focus; no AI check | Abstract/metadata verified ([DOI](https://doi.org/10.1016/j.eswa.2013.11.019)) |
| Moulick et al. | 2015 | SVD PC ($U_w S_w$) + hash XOR | Natural & color | Fixed $\alpha$ | ROM security proof | Non-blind; no DWT or optimizer | **Full-text verified** ([arXiv:1503.01934](https://arxiv.org/abs/1503.01934)) |
| Thakkar & Srivastava | 2017 | Blind DWT-SVD block thresholding | Medical images | Fixed threshold | PSNR, NC, BER | No optimizer; no AI check | Abstract/metadata verified ([DOI](https://doi.org/10.1007/s11042-016-3928-7)) |
| Cui et al. | 2018 | YIQ 3-level DWT-SVD (`LL, LH, HL, HH`) | Color natural | Standard DE ($NP=150$, 4-D $q$) | PSNR, NC | Non-blind; FPP-vulnerable; non-medical | **Full-text verified** ([DOI](https://doi.org/10.1371/journal.pone.0196306)) |
| Vali et al. | 2018 | RDWT-SVD | Natural images | Self-adaptive DE | PSNR, SSIM, NC | High RDWT cost; non-medical | Abstract/metadata verified ([DOI](https://doi.org/10.1016/j.eswa.2018.07.004)) |
| Makbol et al. | 2018 | FPP security analyses in wavelet-SVD | Natural images | Analytical review | FPP security proofs | No medical dataset or optimizer | Abstract/metadata verified ([DOI](https://doi.org/10.1007/s11042-018-5891-y)) |
| Balasamy & Suganyadevi | 2021 | Fuzzy ROI selection + DWT-SVD | Medical images | Fuzzy ROI rules | PSNR, SSIM, NC | No PSO/DE; no AI check | Abstract/metadata verified ([DOI](https://doi.org/10.1007/s11042-020-09981-5)) |
| Zermi et al. | 2021 | 1-level Haar DWT-SVD (`LL, LH, HL`) parity | TCIA CT, COVID X-ray, US | None (parity rules) | PSNR, MSE, SSIM, NPCR, BPP, NCC | Fragile parity rules; no optimizer | **Full-text verified** ([DOI](https://doi.org/10.1007/s11042-021-10712-7)) |
| Wang & Ji | 2022 | $k$-level Haar DWT-HMD-SVD + Arnold/Logistic | 9 natural images | PSO (1-D $\alpha$) | PSNR, NC | Scalar $\alpha$; non-medical | **Full-text verified** ([DOI](https://doi.org/10.3390/electronics11132027)) |
| Apostolidis & Papakostas | 2022 | Local Krawtchouk-moment dither watermarking | X-ray, Brain MRI, COVID CT | Manual parameter sweep | SSIM, CNN Accuracy | Large CNN drops (up to ~50%) at high SSIM; no extraction | **Full-text verified** ([DOI](https://doi.org/10.3390/jimaging8060155)) |
| Kumar et al. | 2023 | LWT + Hessenberg + Arnold | MedPix Ultrasound | Multi-obj PSO (1-D $\Delta$) | PSNR, SSIM, NC | No SVD; extraction threshold unclear | **Full-text verified** ([DOI](https://doi.org/10.3390/app13137673)) |
| Safizadeh & Ahmadi | 2023 | Comprehensive SVD FPP survey | Natural images | Review | FPP taxonomy | Analytical only; non-medical | Abstract/metadata verified ([DOI](https://doi.org/10.1007/s11042-023-15248-6)) |
| Wei et al. | 2023 | MIAD-MARK visible adversarial logo + PGD | Messidor, ISIC2019, BTMRI | Heuristic evolutionary + PGD | Accuracy, ROC-AUC, SSIM, PSNR | Designed to *deceive* AI, not preserve diagnosis | **Full-text verified** ([arXiv:2303.09858](https://arxiv.org/abs/2303.09858)) |
| Mohammed et al. | 2024 | RDWT-MSVD-ACM (`mLL1, mHH1`), 4-DWT, LSB | Brain Tumor MRI, Histopath. | None (manual $\alpha$ grid) | PSNR, NC, Acc, Prec, Rec, F1 | Non-blind/FPP-open; no AUROC; no attacks on test CNNs; no PSO/DE | **Full-text verified** ([DOI](https://doi.org/10.1109/ACCESS.2024.3486757)) |
| Latreche et al. | 2025 | Dual-layer LWT-HD-SVD + Logistic | NIH ChestX-ray14, BraTS, Messidor-2 | Fixed parameters | PSNR, SSIM, NC | Uses ChestX-ray14 & BraTS, but no PSO/DE and no AUROC/Dice | Abstract/metadata verified ([DOI](https://doi.org/10.1007/s11042-024-20331-7)) |
| Pallaw et al. | 2025 | LWT + PSO | MedPix X-ray | PSO (embed & extract) | PSNR, SSIM, NC | Omits embedding equations; runs PSO at extraction | **Full-text verified** ([DOI](https://doi.org/10.7759/s44389-025-04552-x)) |
| Zedan et al. | 2026 | LSB, DWT, 1-level Haar DWT-SVD (`HH1`) | LIDC-IDRI (CT), BRISC (MRI) | Fixed $\alpha=0.02$ | mIoU, DSC, Spec, Sens, HD95, PSNR, NC | No attack testing; FPP-vulnerable Alg. 3; no PSO/DE | **Full-text verified** ([DOI](https://doi.org/10.3390/biomimetics11070475)) |
