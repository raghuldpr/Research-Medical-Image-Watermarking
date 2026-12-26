# Exploratory Post-Hoc Evaluation: `llheavy` vs Frozen `pso_alpha`

> [!IMPORTANT]
> **Exploratory, Post-Hoc Analysis Notice:** This evaluation was designed and executed *after* inspecting the frozen 100-patient evaluation results. Neither [`configs/final_evaluation_frozen.json`](file:///home/raghuldpr/Desktop/Research/configs/final_evaluation_frozen.json) nor [`results/final_evaluation/`](file:///home/raghuldpr/Desktop/Research/results/final_evaluation/) nor `data/` was modified. Both `llheavy` and `pso_alpha` were evaluated side-by-side in the same local CPU runtime environment so that paired differences (`llheavy - pso_alpha`) contain zero cross-environment variance.

## 1. Configuration & Integrity

- **Runner script:** [`run_exploratory_llheavy.py`](file:///home/raghuldpr/Desktop/Research/results/exploratory_llheavy/run_exploratory_llheavy.py)
- **Frozen config SHA-256 (verified unchanged):** `8987be0f4e4dcb208b39d70a31dc8872581bd21d9e5c002b3e0f1e6f292cebc7`
- **Compared $\alpha$ vectors:**
  - `llheavy` (exploratory post-hoc): `[0.016, 0.0105, 0.0105, 0.0105]` ($\|\alpha\|_2 \approx 0.024223$)
  - `pso_alpha` (frozen Seed 50): `[0.01601260864351979, 0.010597462781419886, 0.01107797513259937, 0.009640964739061305]` ($\|\alpha\|_2 \approx 0.024169$)
- **Decoders:** `equal_centered`, `reliability_fisher_centered`
- **Protocol:** Identical 20 genuine keys (10 balanced, 5 `sparse_20`, 5 `dense_80`), 30 attacked conditions + 1 `clean` condition (31 conditions total in [`per_attack_summary.csv`](file:///home/raghuldpr/Desktop/Research/results/exploratory_llheavy/full/per_attack_summary.csv)).

## 2. Two-Image Smoke Test (`n = 2`)

- **Output directory:** [`smoke/`](file:///home/raghuldpr/Desktop/Research/results/exploratory_llheavy/smoke/) ([`exploratory_summary.json`](file:///home/raghuldpr/Desktop/Research/results/exploratory_llheavy/smoke/exploratory_summary.json))
- **Parity check:** Matched the frozen local smoke reference on `pso_alpha` with `max |delta pNC| = 0.000e+00`.
- **Runtime:** `35.10 s/patient` (`70.19 s` total CPU).
- **Smoke results (`n = 2`):**
  - **PSNR:** `llheavy` `41.8598 dB` vs `pso_alpha` `41.8774 dB`
  - **SSIM:** `llheavy` `0.95891` vs `pso_alpha` `0.95919`
  - **Attacked `equal_centered`:** pNC `0.535403` vs `0.535410`; BER `0.187349` vs `0.187214`; detection `0.454167` vs `0.453333`
  - **Attacked `reliability_fisher_centered`:** pNC `0.692202` vs `0.693109`; BER `0.156735` vs `0.156633`; detection `0.698333` vs `0.703333`
  - **Clean:** detection `1.000` for both arms and decoders.

## 3. Full 100-Patient Paired Results (`N = 100` Fresh Patients)

- **Output directory:** [`full/`](file:///home/raghuldpr/Desktop/Research/results/exploratory_llheavy/full/) ([`paired_statistics.csv`](file:///home/raghuldpr/Desktop/Research/results/exploratory_llheavy/full/paired_statistics.csv), [`exploratory_summary.json`](file:///home/raghuldpr/Desktop/Research/results/exploratory_llheavy/full/exploratory_summary.json))
- **Runtime:** `mean = 47.61 s/patient`, `median = 45.83 s/patient`, `total CPU = 4761.23 s` across 3 workers (`100 / 100` patients completed).

### 3.1 Image Quality (`N = 100`, paired `llheavy - pso_alpha`)

| Metric | `llheavy` Mean (95% CI) | `pso_alpha` Mean (95% CI) | Paired Diff `llheavy - pso_alpha` (95% CI) | Rank-Biserial $r$ | Holm $p$ |
|---|---|---|---|---:|---:|
| **PSNR (dB)** | `41.8205` (`[41.8015, 41.8405]`) | `41.8402` (`[41.8211, 41.8605]`) | `-0.0198` (`[-0.0207, -0.0189]`) | `-1.0000` | `7.79e-18` |
| **SSIM** | `0.95494` (`[0.95421, 0.95567]`) | `0.95528` (`[0.95454, 0.95601]`) | `-0.000335` (`[-0.000382, -0.000289]`) | `-0.9747` | `2.63e-17` |

### 3.2 Attacked Recovery (`N = 100`, averaged over 30 attacks & 20 keys per patient)

| Decoder | Metric | `llheavy` Mean (95% CI) | `pso_alpha` Mean (95% CI) | Paired Diff `llheavy - pso_alpha` (95% CI) | Rank-Biserial $r$ | Holm $p$ |
|---|---|---:|---:|---:|---:|---:|
| `equal_centered` | **pNC** | `0.514888` (`[0.504744, 0.524441]`) | `0.515253` (`[0.505169, 0.524741]`) | `-0.000365` (`[-0.000540, -0.000197]`) | `-0.3343` | `1.48e-02` |
| `equal_centered` | **BER** | `0.197952` (`[0.194996, 0.200923]`) | `0.197790` (`[0.194853, 0.200741]`) | `+0.000162` (`[+0.000129, +0.000196]`) | `+0.8242` | `5.01e-12` |
| `equal_centered` | **Detection** | `0.474183` (`[0.459283, 0.489034]`) | `0.474533` (`[0.459600, 0.489451]`) | `-0.000350` (`[-0.000917, +0.000133]`) | `-0.1175` | `4.86e-01` |
| `reliability_fisher_centered` | **pNC** | `0.660410` (`[0.646185, 0.674144]`) | `0.659804` (`[0.645521, 0.673588]`) | `+0.000606` (`[+0.000330, +0.000881]`) | `+0.4582` | `3.47e-04` |
| `reliability_fisher_centered` | **BER** | `0.167848` (`[0.162470, 0.173390]`) | `0.167983` (`[0.162572, 0.173524]`) | `-0.000135` (`[-0.000259, -0.000018]`) | `-0.1756` | `2.55e-01` |
| `reliability_fisher_centered` | **Detection** | `0.677000` (`[0.660100, 0.693267]`) | `0.676300` (`[0.659232, 0.692784]`) | `+0.000700` (`[+0.000017, +0.001417]`) | `+0.2554` | `1.46e-01` |

### 3.3 Clean Recovery (`N = 100`, averaged over 20 keys per patient)

| Decoder | Metric | `llheavy` Mean (95% CI) | `pso_alpha` Mean (95% CI) | Paired Diff `llheavy - pso_alpha` (95% CI) | Holm $p$ |
|---|---|---:|---:|---:|---:|
| `equal_centered` | **pNC** | `0.998534` (`[0.997596, 0.999210]`) | `0.998532` (`[0.997595, 0.999208]`) | `+1.12e-06` (`[-1.91e-06, +3.73e-06]`) | `6.86e-04` |
| `equal_centered` | **BER** | `0.000649` (`[0.000129, 0.001364]`) | `0.000649` (`[0.000128, 0.001365]`) | `+1.22e-07` (`[-1.71e-06, +1.95e-06]`) | `1.000` |
| `equal_centered` | **Detection** | `1.000000` (`[1.000000, 1.000000]`) | `1.000000` (`[1.000000, 1.000000]`) | `0.000000` (`[0.000000, 0.000000]`) | `1.000` |
| `reliability_fisher_centered` | **pNC** | `0.998526` (`[0.997395, 0.999328]`) | `0.998516` (`[0.997377, 0.999317]`) | `+1.07e-05` (`[+3.98e-06, +1.85e-05]`) | `4.12e-06` |
| `reliability_fisher_centered` | **BER** | `0.000708` (`[0.000160, 0.001462]`) | `0.000709` (`[0.000161, 0.001463]`) | `-6.10e-07` (`[-3.78e-06, +2.69e-06]`) | `1.000` |
| `reliability_fisher_centered` | **Detection** | `1.000000` (`[1.000000, 1.000000]`) | `1.000000` (`[1.000000, 1.000000]`) | `0.000000` (`[0.000000, 0.000000]`) | `1.000` |

### 3.4 Attacked Mean vs. Worst-Case Attack (`per_attack_summary.csv`, 30 Attacks)

| Arm | Mean pNC | Worst-Case Attack pNC | Mean BER | Worst-Case Attack BER | Mean Detection |
|---|---:|---|---:|---|---:|
| `llheavy` + `equal_centered` | `0.514888` | `0.079109` (`comb_crop10_jpeg50`) | `0.197952` | `0.391136` (`comb_resize50_gnoise002`) | `0.474183` |
| `pso_alpha` + `equal_centered` | `0.515253` | `0.079356` (`comb_crop10_jpeg50`) | `0.197790` | `0.391970` (`comb_resize50_gnoise002`) | `0.474533` |
| `llheavy` + `reliability_fisher_centered` | `0.660410` | `0.077417` (`comb_crop10_jpeg50`) | `0.167848` | `0.384839` (`curve_gblur_20`) | `0.677000` |
| `pso_alpha` + `reliability_fisher_centered` | `0.659804` | `0.078329` (`comb_crop10_jpeg50`) | `0.167983` | `0.384194` (`curve_gblur_20`) | `0.676300` |

Under `reliability_fisher_centered`, the largest positive per-attack pNC differences (`llheavy - pso_alpha`) occur on cropping (`curve_crop_20`: `+0.006732`, `curve_crop_15`: `+0.006649`, `curve_crop_30`: `+0.004712`, `curve_crop_10`: `+0.002376`, `curve_crop_05`: `+0.002369`), while the largest negative differences occur on resizing and blur (`curve_resize_35`: `-0.002052`, `curve_resize_75`: `-0.001490`, `curve_gblur_08`: `-0.001444`, `comb_jpeg50_gnoise002`: `-0.001323`, `comb_resize50_gnoise002`: `-0.001206`).

## 4. Scientific Interpretation

1. **Embedding Energy & Quality Cost:** `llheavy = [0.016, 0.0105, 0.0105, 0.0105]` has slightly higher total L2 embedding norm ($\|\alpha\|_2 \approx 0.024223$) than `pso_alpha` ($\|\alpha\|_2 \approx 0.024169$) primarily because $\alpha_{HH} = 0.0105 > 0.009641$. As a direct physical consequence, `llheavy` has slightly lower imperceptibility across all 100 patients (`-0.0198 dB` PSNR, rank-biserial $r = -1.0000$; `-0.000335` SSIM).
2. **Practically Equivalent Recovery:** With `reliability_fisher_centered`, `llheavy` achieves a tiny `+0.000606` mean pNC difference (`p_holm = 3.47e-04`) driven by higher `HH` energy under moderate cropping, whereas attacked BER (`-0.000135`, `p_holm = 0.255`) and detection rate (`+0.000700`, `p_holm = 0.146`) are statistically indistinguishable. With `equal_centered`, `llheavy` is slightly worse in pNC (`-0.000365`, `p_holm = 0.0148`) and BER (`+0.000162`, `p_holm = 5.01e-12`).
3. **Research Takeaway (Post-Hoc Limitation):** A clean manual setting (`LL = 0.016`, `LH = HL = HH = 0.0105`) performs practically identically to `pso_alpha` (`< 0.001` pNC difference at `-0.02 dB` PSNR). However, because `llheavy` was chosen post-hoc after observing PSO's discovered allocation (`LL ≈ 0.016`, detail `≈ 0.0106`), it demonstrates that **the structural insight ("concentrate energy in LL near ~0.016 and keep detail sub-bands near ~0.0105") captures nearly all of PSO's benefit**, rather than showing an a priori superiority of manual tuning over optimization.
