# Research Gap Analysis (Audited & Corrected)

## 1. Ground Rules & Honest Literature Assessment
Per `AGENTS.md` and Stage 1 methodology auditing rules, **we must not claim that evaluating diagnostic preservation after watermarking is unexplored, nor force a clinical-degradation narrative where empirical evidence contradicts it.**

---

## 2. Established Research Areas

1. **Transform-Domain DWT-SVD & FPP-Free Principal-Component Watermarking:**
   - Multi-band DWT-SVD ([Ganic & Eskicioglu, 2005](https://doi.org/10.1117/1.2137650)), 1-level Haar DWT-SVD ([Lai & Tsai, 2010](https://doi.org/10.1109/TIM.2010.2066770); [Zermi et al., 2021](https://doi.org/10.1007/s11042-021-10712-7)), and principal-component SVD to eliminate the False-Positive Problem (FPP) ([Jain et al., 2008](https://arxiv.org/abs/0808.0309); [Guo & Prasetyo, 2014](https://doi.org/10.1016/j.jvcir.2014.03.012); [Safizadeh & Ahmadi, 2023](https://doi.org/10.1007/s11042-023-15248-6)) are mature, well-established foundations.
2. **Metaheuristic Optimization of Watermarking Scaling Factors:**
   - PSO ([Aslantas et al., 2008](https://doi.org/10.1109/ICME.2008.4607416); [Wang & Ji, 2022](https://doi.org/10.3390/electronics11132027); [Kumar et al., 2023](https://doi.org/10.3390/app13137673)) and DE / self-adaptive DE ([Aslantas, 2009](https://doi.org/10.1016/j.optcom.2008.11.024); [Ali & Ahn, 2014](https://doi.org/10.1016/j.sigpro.2013.07.024); [Lei et al., 2014](https://doi.org/10.1016/j.eswa.2013.11.019); [Cui et al., 2018](https://doi.org/10.1371/journal.pone.0196306)) are well established for tuning single or multi-band $\alpha$ parameters to maximize PSNR/SSIM and NC.
3. **Evaluating Deep Learning Diagnostic Impact After Fixed Watermarking:**
   - **Already established** by two recent full-text-verified studies:
     - [Mohammed et al. (2024)](https://doi.org/10.1109/ACCESS.2024.3486757): Evaluated RDWT-MSVD, 4-level DWT, and LSB across 6 CNNs on Brain Tumor MRI (10,183 images) and Histopathologic Cancer (220,025 patches). Found **0%–0.15% accuracy drop** at optimal manual scaling ($\alpha_1=0.1, \alpha_2=1.0$, PSNR 61–68 dB) and **0%–0.23% drop** even when pushed to PSNR $\approx 35\text{ dB}$.
     - [Zedan et al. (2026)](https://doi.org/10.3390/biomimetics11070475): Evaluated LSB, DWT, and 1-level Haar DWT-SVD (`HH1`, $\alpha=0.02$) across 6 segmentation models on LIDC-IDRI and BRISC. Found **0.145%–0.44% mIoU drop** ($p > 0.05$, statistically insignificant).
   - **Conversely**, [Apostolidis & Papakostas (2022)](https://doi.org/10.3390/jimaging8060155) showed that *localized Krawtchouk-moment dither watermarking* can drop DenseNet/MobileNet accuracy by up to ~41–50% on CT/X-ray even at SSIM $0.83$–$0.99$.

---

## 3. Already Published Combinations (Must Not Be Claimed as Novel)

| Combination | Published Status | Reference |
|---|---|---|
| 1-level DWT-SVD across `LL, LH, HL, HH` | Published (2004/2005) | [Ganic & Eskicioglu (2005)](https://doi.org/10.1117/1.2137650) |
| DWT-SVD + PSO (4 sub-band $\alpha$) | Published (2008) | [Aslantas et al. (2008)](https://doi.org/10.1109/ICME.2008.4607416) |
| DWT-SVD + DE / Self-adaptive DE (4 sub-band $\alpha$) | Published (2014/2018) | [Ali & Ahn (2014)](https://doi.org/10.1016/j.sigpro.2013.07.024); [Cui et al. (2018)](https://doi.org/10.1371/journal.pone.0196306) |
| Medical watermarking on **NIH ChestX-ray14** and **BraTS** | Published (2025, LWT-HD-SVD, non-optimized) | [Latreche et al. (2025)](https://doi.org/10.1007/s11042-024-20331-7) |
| Passive medical classification / segmentation check after fixed DWT-SVD | Published (2024/2026) | [Mohammed et al. (2024)](https://doi.org/10.1109/ACCESS.2024.3486757); [Zedan et al. (2026)](https://doi.org/10.3390/biomimetics11070475) |

---

## 4. Evidence Supporting vs. Contradicting Our Narrower Research Gap

We specifically audited the narrower hypothesis:
> **"Optimizing watermark robustness while explicitly preserving downstream medical diagnostic performance using PSO and DE."**

- **Does this specific combination already exist?**
  No primary paper was found in our verified OpenAlex/IEEE/MDPI/Springer/PMC/arXiv search that combines **(a) FPP-free principal-component DWT-SVD**, **(b) fair equal-NFE PSO vs. DE optimization**, and **(c) explicit downstream diagnostic-preservation evaluation/constraints (ChestX-ray14 multi-label AUROC, BraTS Dice/HD95, LIDC-IDRI)**.
- **Evidence SUPPORTING this gap:**
  1. [Mohammed et al. (2024)](https://doi.org/10.1109/ACCESS.2024.3486757) and [Zedan et al. (2026)](https://doi.org/10.3390/biomimetics11070475) used **no optimization** (fixed/manual $\alpha$), tested **no multi-label thoracic pathology AUROC** on ChestX-ray14, did **not** measure **probability/logit drift** or calibration stability, and [Zedan et al. (2026)](https://doi.org/10.3390/biomimetics11070475) never tested watermark extraction robustness under attacks.
  2. [Latreche et al. (2025)](https://doi.org/10.1007/s11042-024-20331-7) used ChestX-ray14 and BraTS, but tested **no** PSO/DE and **no** downstream clinical AI metrics.
  3. Existing PSO and DE watermarking studies ([Aslantas et al., 2008](https://doi.org/10.1109/ICME.2008.4607416); [Cui et al., 2018](https://doi.org/10.1371/journal.pone.0196306); [Wang & Ji, 2022](https://doi.org/10.3390/electronics11132027)) suffer from per-image test overfitting, unequal optimization budgets, and FPP-vulnerable embedding.
- **Evidence CONTRADICTING / CAUTIONING against assuming diagnostic collapse:**
  1. Both [Mohammed et al. (2024)](https://doi.org/10.1109/ACCESS.2024.3486757) (even at PSNR $\approx 35\text{ dB}$!) and [Zedan et al. (2026)](https://doi.org/10.3390/biomimetics11070475) report **near-zero ($\le 0.44\%$) degradation** under transform-domain watermarking on clean test sets.
  2. Therefore, **we cannot assume a priori that DWT-SVD watermarking will severely degrade ChestX-ray14 AUROC or BraTS Dice**—nor can we justify putting a heavy CNN inference term inside every PSO/DE fitness call unless empirical baseline/optimization experiments first demonstrate meaningful diagnostic drift (e.g., at strong robustness budgets or `LL`-band embedding)!

---

## 5. Defensible Potential Contribution (Evidence-Based Framing)

1. **Primary Methodological Contribution (Always Defensible):**
   - A mathematically verified, **FPP-free 1-level Haar principal-component DWT-SVD** pipeline with **patient-wise train/validation/test generalization** (eliminating per-image test overfitting) and a **strictly fair equal-NFE benchmark of PSO vs. DE** across seen and unseen attacks on medical modalities (starting with NIH ChestX-ray14, followed by BraTS and LIDC-IDRI).
2. **Primary Empirical Contribution (Diagnostic-Preservation Audit):**
   - Conducting **post-hoc downstream clinical evaluation** on the converged baseline, PSO, and DE test outputs—measuring **macro-AUROC** and **prediction probability drift** (via frozen `torchxrayvision` DenseNet-121 on a powered patient-wise ChestX-ray14 split, plus Dice/HD95 on BraTS/LIDC-IDRI).
3. **Conditional Algorithmic Extension (Only If Empirical Drift Warrants It):**
   - **If** post-hoc evaluation reveals that robustness-optimized $\alpha$ (especially in `LL` or high-strength regimes) induces measurable AUROC/probability drift or segmentation boundary shift, introduce a **diagnostic-preserving constraint/penalty** in PSO/DE and test whether it yields a strictly superior Robustness–Diagnostic-Utility Pareto front.
   - **If** diagnostic drift remains negligible across all robustness regimes (confirming [Mohammed et al., 2024](https://doi.org/10.1109/ACCESS.2024.3486757) and [Zedan et al., 2026](https://doi.org/10.3390/biomimetics11070475) even under optimized multi-band $\alpha$), report that **empirically as a clinical safety bound** and focus the optimization contribution on **patient-wise generalization, sub-band sensitivity (`LL` vs. detail), FPP security, and equal-budget PSO vs. DE trade-offs**.
