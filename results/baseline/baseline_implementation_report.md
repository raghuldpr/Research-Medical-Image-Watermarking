# Fixed-Alpha 1-Level Haar DWT-SVD Watermarking Baseline Implementation Report

**Project:** Enhancing Image Watermarking Through Optimisation Techniques  
**Stage:** Step 1 — Fixed-Alpha DWT-SVD Baseline Implementation & Pilot Validation  
**Date:** 2026-12-25  
**Seed:** `42`  
**Status:** Implemented, unit-tested (16/16 passed), linted (`ruff` clean), and executed on all 20 NIH ChestX-ray14 pilot images (`0` failed images; raw dataset SHA-256 verified unchanged).

---

## 1. Implemented Architecture

The baseline implements a **non-blind, 1-level 2D Haar Discrete Wavelet Transform + Singular Value Decomposition (DWT-SVD)** watermarking pipeline with **Kronecker-expanded principal-component (PC) embedding** across up to four DWT sub-bands ($\text{LL}, \text{LH}, \text{HL}, \text{HH}$), matching the methodology specified in [`literature/baseline/baseline_methodology.md`](file:///home/raghuldpr/Desktop/Research/literature/baseline/baseline_methodology.md) and [`literature/optimization/pso_de_comparison.md`](file:///home/raghuldpr/Desktop/Research/literature/optimization/pso_de_comparison.md).

High-level dataflow:
1. Load a $1024 \times 1024$ 8-bit grayscale host image as `float64` in $[0, 255]$ without modifying raw files in `data/`.
2. Apply 1-level 2D Haar DWT (`pywt.dwt2(..., 'haar')`) to obtain four $512 \times 512$ sub-bands: $Y_k \in \{\text{LL}, \text{LH}, \text{HL}, \text{HH}\}$.
3. Compute full SVD of each host sub-band: $Y_k = U_k S_k V_k^T$.
4. Generate a reproducible $64 \times 64$ binary watermark $W_{\text{bin}} \in \{0, 1\}^{64 \times 64}$, scale to $W_{255} = 255 W_{\text{bin}}$, Kronecker-expand by $8 \times 8$ to $W_{\text{exp}} \in \mathbb{R}^{512 \times 512}$, and compute its SVD $W_{\text{exp}} = U_{we} S_{we} V_{we}^T$ and principal component $P_{we} = U_{we} S_{we}$ (rank $\le 64$).
5. Embed $P_{we}$ into each active sub-band $k$ ($\alpha_k > 0$) via singular-value-domain addition $S_k^{(1)} = S_k + \alpha_k P_{we}$, reconstruct $Y_{k,w} = U_k S_k^{(1)} V_k^T$, apply 1-level Haar IDWT, and explicitly clip/round to `uint8` (`np.rint` + `np.clip(..., 0, 255)`).
6. Extract non-blindly using the stored host singular vectors $(U_k, V_k)$, host sub-bands $Y_k$, scaling vector $\alpha$, and watermark right singular vectors $V_{we}^T$, followed by $8 \times 8$ block mean-pooling, multi-band equal-weight averaging, and thresholding at $127.5$.

No matrix-dimension mismatch exists because Kronecker expansion maps $64 \times 64 \to 512 \times 512$, matching the exact $512 \times 512$ sub-band dimensions produced by 1-level Haar DWT on $1024 \times 1024$ radiographs.

---

## 2. Mathematical Equations Actually Implemented

Let $X \in [0, 255]^{1024 \times 1024}$ be the `float64` host image, $W_{\text{bin}} \in \{0, 1\}^{64 \times 64}$ be the binary watermark, and $\mathbf{1}_{8 \times 8}$ be the $8 \times 8$ all-ones matrix.

### 2.1 Watermark Scaling, Expansion, and SVD
$$W_{255} = 255 \, W_{\text{bin}} \in \{0, 255\}^{64 \times 64}$$
$$W_{\text{exp}} = W_{255} \otimes \mathbf{1}_{8 \times 8} \in \mathbb{R}^{512 \times 512}$$
$$W_{\text{exp}} = U_{we} \, S_{we} \, V_{we}^T, \qquad P_{we} = U_{we} \, S_{we} \in \mathbb{R}^{512 \times 512}$$

### 2.2 Embedding and Quantization
For each sub-band $k \in \{\text{LL}, \text{LH}, \text{HL}, \text{HH}\}$ with orthogonal 1-level 2D Haar DWT sub-band $Y_k \in \mathbb{R}^{512 \times 512}$:
$$Y_k = U_k \, S_k \, V_k^T$$
$$S_k^{(1)} = S_k + \alpha_k \, P_{we}$$
$$Y_{k,w} = \begin{cases} U_k \, S_k^{(1)} \, V_k^T, & \alpha_k > 0 \\ Y_k, & \alpha_k = 0 \end{cases}$$
$$X_{w,\text{float}} = \text{IDWT}_{\text{Haar}}^{(1)}(Y_{\text{LL},w}, Y_{\text{LH},w}, Y_{\text{HL},w}, Y_{\text{HH},w})$$
$$X_{w,\text{u8}} = \text{clip}\!\left(\text{round}(X_{w,\text{float}}),\, 0,\, 255\right) \in \{0, \dots, 255\}^{1024 \times 1024}$$

Note: $S_k^{(1)}$ is a general non-diagonal $512 \times 512$ matrix containing both host singular values and the rotated watermark principal component; no re-SVD of $S_k^{(1)}$ is performed (avoiding the Liu-Tan ambiguity flaw).

### 2.3 Non-Blind Extraction
Given a suspect image $X^*$ (`float64` or `uint8` cast to `float64`), transform $X^*$ with 1-level Haar DWT to obtain $Y_k^*$. For each active band $k \in \mathcal{B}_{\text{active}} = \{k : \alpha_k > 0\}$:
$$\hat{P}_{we,k} = \frac{U_k^T \left(Y_k^* - Y_k\right) V_k}{\alpha_k}$$
$$\hat{W}_{\text{exp},k} = \hat{P}_{we,k} \, V_{we}^T \in \mathbb{R}^{512 \times 512}$$
Block mean-pooling ($8 \times 8$ non-overlapping blocks):
$$\hat{W}_{255,k}[r, c] = \frac{1}{64} \sum_{p=0}^{7} \sum_{q=0}^{7} \hat{W}_{\text{exp},k}[8r + p,\, 8c + q], \qquad 0 \le r,c < 64$$
Multi-band equal-weight fusion and binary recovery:
$$\hat{W}_{255} = \frac{1}{|\mathcal{B}_{\text{active}}|} \sum_{k \in \mathcal{B}_{\text{active}}} \hat{W}_{255,k}, \qquad \hat{W}_{\text{bin}} = \mathbb{I}\!\left(\hat{W}_{255} \ge 127.5\right)$$

### 2.4 Evaluation Metrics and Confidence Intervals
- **PSNR (dB):** $10 \log_{10}(255^2 / \text{MSE})$, returning `inf` when $\text{MSE} = 0$.
- **SSIM:** `skimage.metrics.structural_similarity(..., data_range=255.0)`.
- **Pearson NC ($\text{pNC}$):** Zero-mean normalized cross-correlation (reported as primary FPP metric):
  $$\text{pNC}(W, \hat{W}) = \frac{\sum (W - \bar{W})(\hat{W} - \bar{\hat{W}})}{\sqrt{\sum (W - \bar{W})^2} \sqrt{\sum (\hat{W} - \bar{\hat{W}})^2}}$$
- **Uncentered NC ($\text{uNC}$):** Cosine similarity $\sum W \hat{W} / (\|W\|_F \|\hat{W}\|_F)$ (reported alongside `pNC` for comparison with older studies).
- **BER:** Fraction of differing bits $\frac{1}{64 \times 64} \sum |W_{\text{bin}} - \hat{W}_{\text{bin}}|$.
- **Binomial 95% CIs (FPP):** Exact two-sided Clopper-Pearson (`scipy.stats.beta.ppf`) and Wilson score (`scipy.stats.norm.ppf`) intervals, with explicit boundary clamping at `k=0` and `k=n`.

---

## 3. Module Descriptions

| Module | Responsibility | Link |
|---|---|---|
| `src/preprocessing.py` | Read-only 8-bit grayscale PNG loading (`float64`), explicit `uint8` rounding/clipping, write-guard preventing writes inside `data/` | [`src/preprocessing.py`](file:///home/raghuldpr/Desktop/Research/src/preprocessing.py) |
| `src/dwt.py` | 1-level 2D Haar DWT (`haar_dwt2`) and IDWT (`haar_idwt2`) with strict shape/evenness validation | [`src/dwt.py`](file:///home/raghuldpr/Desktop/Research/src/dwt.py) |
| `src/svd.py` | Full matrix SVD (`svd_decompose`, `svd_reconstruct`) with validation | [`src/svd.py`](file:///home/raghuldpr/Desktop/Research/src/svd.py) |
| `src/watermark.py` | Seeded binary watermark generation (`generate_binary_watermark`), `255` scaling, Kronecker $8\times 8$ expansion/mean-pooling, and `WatermarkPayload` SVD preparation | [`src/watermark.py`](file:///home/raghuldpr/Desktop/Research/src/watermark.py) |
| `src/embedding.py` | Host DWT-SVD caching (`HostReference`, `precompute_host_svd`), alpha validation (`normalize_alphas`), PC-SVD embedding, float & `uint8` outputs (`EmbeddingResult`) | [`src/embedding.py`](file:///home/raghuldpr/Desktop/Research/src/embedding.py) |
| `src/extraction.py` | Non-blind active-band PC-SVD extraction, $8\times 8$ mean-pooling, multi-band fusion, binary thresholding (`ExtractionResult`) | [`src/extraction.py`](file:///home/raghuldpr/Desktop/Research/src/extraction.py) |
| `src/metrics.py` | PSNR, SSIM, Pearson NC, uncentered NC, BER, Clopper-Pearson CI, Wilson CI | [`src/metrics.py`](file:///home/raghuldpr/Desktop/Research/src/metrics.py) |
| `src/experiments.py` | Full baseline suite runner, SHA-256 dataset snapshot/verification, CSV/JSON/log serialization, FPP protocol, and 4 publication plots | [`src/experiments.py`](file:///home/raghuldpr/Desktop/Research/src/experiments.py) |
| `src/main.py` | CLI entrypoint (`python -m src.main --seed 42`) | [`src/main.py`](file:///home/raghuldpr/Desktop/Research/src/main.py) |

---

## 4. Dataset Details

- **Source directory:** `data/chestxray14/images/` (raw files read-only; never modified).
- **Count:** **20** unmodified 8-bit grayscale PNG images (`1024 x 1024`, 1 image per patient across 20 unique patients).
- **Integrity check:** SHA-256 digests were recorded before and after execution inside [`experiment_config.json`](file:///home/raghuldpr/Desktop/Research/results/baseline/experiment_config.json) (`"dataset_sha256_verified_unchanged": true`) and independently verified afterward with `sha256sum -c` (20/20 `OK`).
- **Dynamic range note:** Several pilot radiographs already contain pixel intensities at the boundaries `0` and/or `255` (e.g., `00001057_001.png` has saturated background/border regions), which influences post-IDWT clipping fractions.

---

## 5. Experimental Configurations

All experiments used `seed=42`, $64 \times 64$ watermark scaled by `255.0` and Kronecker-expanded ($8 \times 8$), and evaluated both pre-quantization (`float64`) and realistic post-storage (`uint8`) watermarked images:

1. **Uniform 4-Band Sweep (9 configs × 20 images = 180 runs):**  
   $\alpha_{\text{LL}}=\alpha_{\text{LH}}=\alpha_{\text{HL}}=\alpha_{\text{HH}} \in \{0.002, 0.003, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.050\}$. Watermarked PNGs saved for all 9 levels.
2. **Two-Tier HVS & Detail-Only Ablations (6 configs × 20 images = 120 runs):**  
   - Two-tier HVS baseline: `LL=0.005, LH=HL=HH=0.015` (20 PNGs saved).  
   - Detail-only (`LL=0.0`): $\alpha_{\text{detail}} \in \{0.005, 0.010, 0.015, 0.020, 0.025\}$.
3. **Independent Sub-Band Sweeps (67 configs × 20 images = 1,340 runs):**  
   - **Experiment A (Isolated single-band OFAT, 36 configs):** One band in $\{0.003, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050\}$, remaining three set to `0.0`.
   - **Experiment B (Marginal sensitivity around `0.010`, 28 configs):** One band varied over $\{0.003, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030\}$, others fixed at `0.010`.
   - **Experiment C (Asymmetric corners, 3 configs):** `(0.015, 0.025, 0.025, 0.025)`, `(0.003, 0.025, 0.025, 0.025)`, and `(0.015, 0.003, 0.003, 0.003)`.
4. **Preliminary False-Positive Verification (`1,080` trials at uniform $\alpha = 0.010$, threshold $\tau_{\text{pNC}} = 0.50$):**  
   - Genuine key: `20` trials.  
   - Forged keys (clustered `20 images x 50 shared keys`, seeds `1000..1049`): `1,000` trials.  
   - Forged keys (unique non-reused key per image, seeds `2000..2019`): `20` trials.  
   - Unwatermarked negative control: `20` trials.  
   - Cross-image negative control: `20` trials.

Total wall-clock runtime (`run_all_baseline_experiments`): **1082.56 s** (mean host DWT-SVD precomputation: **0.3501 s/image**).

---

## 6. Results and Aggregate Statistics

All metrics below are directly observed from the generated CSV and JSON summaries under `results/baseline/`. Across **all 1,640** quality-sweep runs prior to `uint8` quantization, pre-quantization `ber_float_mean == 0.0` (exact lossless mathematical inversion), confirming the implementation is free of algebraic or dimensional bugs.

### 6.1 Uniform 4-Band Sweep (20 Pilot Images, `uint8`-Quantized)

| Config | $\alpha$ | PSNR (dB) Mean ± Std [Min] | SSIM Mean ± Std [Min] | Pearson NC Mean [Min] | Uncentered NC Mean | BER Mean [Max] | Clip Frac Mean [Max] |
|---|---:|---|---|---|---|---|---|
| `uniform_0.002` | 0.002 | 57.12 ± 0.30 [56.48] | 0.9985 ± 0.0003 [0.9976] | 0.9770 [0.9507] | 0.9865 | 0.00295 [0.0398] | 0.0136 [0.1025] |
| `uniform_0.003` | 0.003 | 52.94 ± 0.18 [52.63] | 0.9959 ± 0.0007 [0.9933] | 0.9948 [0.9735] | 0.9972 | 0.00037 [0.0073] | 0.0139 [0.1025] |
| `uniform_0.005` | 0.005 | 48.78 ± 0.14 [48.63] | 0.9897 ± 0.0020 [0.9823] | 0.9973 [0.9776] | 0.9985 | 0.00016 [0.0032] | 0.0144 [0.1025] |
| `uniform_0.010` | 0.010 | 43.10 ± 0.15 [42.93] | 0.9656 ± 0.0067 [0.9418] | 0.9975 [0.9786] | 0.9986 | 0.00009 [0.0017] | 0.0161 [0.1027] |
| `uniform_0.015` | 0.015 | 39.66 ± 0.15 [39.47] | 0.9323 ± 0.0123 [0.8905] | 0.9974 [0.9788] | 0.9986 | 0.00009 [0.0017] | 0.0178 [0.1029] |
| `uniform_0.020` | 0.020 | 37.21 ± 0.16 [36.99] | 0.8934 ± 0.0179 [0.8358] | 0.9973 [0.9789] | 0.9985 | 0.00010 [0.0020] | 0.0195 [0.1030] |
| `uniform_0.025` | 0.025 | 35.30 ± 0.17 [35.07] | 0.8513 ± 0.0232 [0.7807] | 0.9972 [0.9791] | 0.9984 | 0.00010 [0.0020] | 0.0211 [0.1033] |
| `uniform_0.030` | 0.030 | 33.74 ± 0.18 [33.50] | 0.8078 ± 0.0279 [0.7275] | 0.9971 [0.9791] | 0.9984 | 0.00012 [0.0020] | 0.0226 [0.1036] |
| `uniform_0.050` | 0.050 | 29.41 ± 0.20 [29.12] | 0.6389 ± 0.0399 [0.5454] | 0.9968 [0.9796] | 0.9981 | 0.00012 [0.0017] | 0.0281 [0.1058] |

**Key uniform findings:**
- Against the methodological feasibility floors ($\text{PSNR} \ge 38\text{ dB}$, $\text{SSIM} \ge 0.90$), mean quality passes up through $\alpha = 0.015$ (`PSNR=39.66 dB`, `SSIM=0.9323`, though worst-case `00001057_001.png` reaches `SSIM=0.8905`) and fails at $\alpha = 0.020$ (`PSNR=37.21 dB`, `SSIM=0.8934`).
- Under `uint8` quantization without external attacks, optimal fidelity–recovery balance among uniform settings lies near $\alpha \approx 0.010$ (`PSNR=43.10 dB`, `SSIM=0.9656`, `pNC=0.9975`, `BER=0.000085`). At `uniform_0.010`, 19/20 images achieved exact `BER = 0.0`, while `00001057_001.png` had `clip_fraction = 0.1027` (`~10.27%` clipped pixels) yielding `pNC = 0.9786`, `BER = 0.001709`.
- Per-image embedding/extraction times across uniform runs averaged ~0.044–0.173 s (embedding) and ~0.058–0.394 s (extraction).

### 6.2 Two-Tier HVS & Detail-Only Ablation

| Config | $\alpha_{\text{LL}}$ | $\alpha_{\text{detail}}$ | PSNR (dB) Mean [Min] | SSIM Mean [Min] | Pearson NC Mean [Min] | BER Mean [Max] |
|---|---:|---:|---|---|---|---|
| `two_tier_0.005_0.015` | 0.005 | 0.015 | 40.78 [40.55] | 0.9474 [0.9280] | 0.9932 [0.9206] | 0.00228 [0.0427] |
| `detail_only_0.005` | 0.000 | 0.005 | 50.03 [49.81] | 0.9923 [0.9904] | 0.9955 [0.9546] | 0.00289 [0.0579] |
| `detail_only_0.010` | 0.000 | 0.010 | 44.35 [44.14] | 0.9743 [0.9675] | 0.9961 [0.9571] | 0.00282 [0.0564] |
| `detail_only_0.015` | 0.000 | 0.015 | 40.94 [40.70] | 0.9497 [0.9358] | 0.9960 [0.9582] | 0.00282 [0.0564] |
| `detail_only_0.020` | 0.000 | 0.020 | 38.50 [38.23] | 0.9208 [0.8994] | 0.9960 [0.9589] | 0.00273 [0.0547] |
| `detail_only_0.025` | 0.000 | 0.025 | 36.60 [36.32] | 0.8893 [0.8599] | 0.9959 [0.9596] | 0.00275 [0.0549] |

Notice that reducing or removing $\text{LL}$ embedding (`two_tier_0.005_0.015` vs `uniform_0.015`) improves mean and worst-case SSIM (`0.9474` / min `0.9280` vs `0.9323` / min `0.8905`) and PSNR (`+1.11 dB`), at the cost of higher worst-case clipping-induced BER on saturated radiographs (`0.0427` vs `0.0017` when $\text{LL}$ contributes to averaging).

### 6.3 Independent Sub-Band Sweeps (Experiments A, B, and C)

**Experiment A (Isolated single sub-band OFAT at $\alpha_k = 0.030$, illustrative comparison):**
Because 1-level Haar DWT is orthonormal, pre-quantization float PSNR is mathematically identical across all four bands at any equal $\alpha_k$ (`39.5140 dB` at `0.030`; `49.0564 dB` at `0.010`), and post-`uint8` PSNR stays within ~0.36 dB across bands (`39.55–39.90 dB` at `0.030`). However, **SSIM and quantization BER differ distinctly by sub-band**:
- **HL:** Highest SSIM preservation (`0.9549`, min `0.9330` at `0.030`; even at `0.040`, min SSIM stays `0.9011`, though PSNR drops to `37.51 dB`), but detail-band quantization BER plateaus near `0.00287` (`pNC=0.9914`).
- **HH:** Second-highest SSIM preservation (`0.9428`, min `0.9193` at `0.030`; BER `0.00273`).
- **LL:** Lowest `uint8` BER among all bands at $\alpha_k \ge 0.005$ (`0.00012` at `0.030`, `pNC=0.9964`), but stronger SSIM drop (`0.9293`, min `0.8626` at `0.030`; min drops below `0.90` at `0.025` with `0.8905`).
- **LH:** Lowest mean SSIM among the four bands at $\alpha_k \ge 0.010$ (`0.9263`, min `0.8927` at `0.030`), with BER `0.00270` (`pNC=0.9949`).

**Experiment B (Marginal sweeps around `0.010`):**
All 28 marginal runs ($\alpha_k \in [0.003, 0.030]$ with other three bands at `0.010`) satisfy $\text{PSNR}_{\text{mean}} \ge 38.35\text{ dB}$ and $\text{SSIM}_{\text{mean}} \ge 0.9079$, confirming the marginal steepness ordering $\text{LH} \approx \text{LL} > \text{HH} > \text{HL}$ for SSIM degradation.

**Experiment C (Asymmetric corners):**
- `corner_LL0.015_detail0.025`: `PSNR = 36.08 dB`, `SSIM = 0.8744` (min `0.8198`), `pNC = 0.9962`, `BER = 0.00054` — **infeasible** under $\text{PSNR} \ge 38\text{ dB}$ and $\text{SSIM} \ge 0.90$.
- `corner_LL0.003_detail0.025`: `PSNR = 36.57 dB`, `SSIM = 0.8885` (min `0.8563`), `pNC = 0.9674`, `BER = 0.00703` — **infeasible**.
- `corner_LL0.015_detail0.003`: `PSNR = 44.94 dB`, `SSIM = 0.9764` (min `0.9436`), `pNC = 0.9973`, `BER = 0.000012` — **feasible**.

This confirms that independent upper bounds (e.g., $\alpha_k \le 0.025$) define a hyperbox whose upper corners exceed the joint distortion budget; PSO/DE must therefore enforce explicit quality feasibility constraints or penalties rather than relying on box bounds alone.

### 6.4 Preliminary False-Positive Verification ($\alpha = 0.010$, $\tau_{\text{pNC}} = 0.50$)

| Trial Category | Trials ($n$) | Accepted ($\text{pNC} \ge 0.50$) | Rate (FRR / FAR) | Clopper-Pearson 95% CI | Wilson 95% CI | pNC [Min, Mean, Max] | Uncentered NC Max |
|---|---:|---:|---:|---|---|---|---|
| `genuine` | 20 | 20 | FRR = 0.0000 | [0.0000, 0.1684] | [0.0000, 0.1611] | [0.9786, 0.9975, 0.9999] | 0.9999 |
| `forged_clustered` | 1000 | 0 | FAR = 0.0000 | [0.0000, 0.0037]* | [0.0000, 0.0038]* | [-0.0407, 0.0143, 0.0777] | 0.5710 |
| `forged_unique_per_image` | 20 | 0 | FAR = 0.0000 | [0.0000, 0.1684] | [0.0000, 0.1611] | [-0.0307, 0.0115, 0.0505] | 0.5271 |
| `neg_control_unwatermarked` | 20 | 0 | FAR = 0.0000 | [0.0000, 0.1684] | [0.0000, 0.1611] | [0.0000, 0.0000, 0.0000] | 0.0000 |
| `neg_control_cross_image` | 20 | 0 | FAR = 0.0000 | [0.0000, 0.1684] | [0.0000, 0.1611] | [-0.0318, 0.0205, 0.0530] | 0.3349 |

*\*Clustering caveat:* `forged_clustered` evaluates 20 images × 50 shared forged keys = 1,000 clustered trials and must **not** be interpreted as 1,000 statistically independent Bernoulli draws; `forged_unique_per_image` ($n=20$ unique keys on 20 distinct patient images) provides the independent-trial upper bound (`0.1684` Clopper-Pearson). Uncentered NC reached `0.5710` on forged keys (reflecting non-zero binary DC correlation), whereas zero-mean `pNC` stayed bounded at $\le 0.0777$, empirically validating `pNC` over `uNC` for false-positive separation.

---

## 7. Generated Artifacts, CSVs, and Figures

- **Execution configuration & hashes:** [`results/baseline/experiment_config.json`](file:///home/raghuldpr/Desktop/Research/results/baseline/experiment_config.json)
- **Execution log:** [`results/logs/baseline_run.log`](file:///home/raghuldpr/Desktop/Research/results/logs/baseline_run.log)
- **CSV tables (all verified 0 NaNs, 0 Infs):**
  - [`results/baseline/uniform_4band_per_image.csv`](file:///home/raghuldpr/Desktop/Research/results/baseline/uniform_4band_per_image.csv) (180 rows) & [`uniform_4band_summary.csv`](file:///home/raghuldpr/Desktop/Research/results/baseline/uniform_4band_summary.csv) (9 rows)
  - [`results/baseline/subband_ablation_per_image.csv`](file:///home/raghuldpr/Desktop/Research/results/baseline/subband_ablation_per_image.csv) (120 rows) & [`subband_ablation_summary.csv`](file:///home/raghuldpr/Desktop/Research/results/baseline/subband_ablation_summary.csv) (6 rows)
  - [`results/baseline/independent_subband_per_image.csv`](file:///home/raghuldpr/Desktop/Research/results/baseline/independent_subband_per_image.csv) (1,340 rows) & [`independent_subband_summary.csv`](file:///home/raghuldpr/Desktop/Research/results/baseline/independent_subband_summary.csv) (67 rows)
  - [`results/baseline/fpp_trials.csv`](file:///home/raghuldpr/Desktop/Research/results/baseline/fpp_trials.csv) (1,080 rows) & [`fpp_summary.json`](file:///home/raghuldpr/Desktop/Research/results/baseline/fpp_summary.json)
- **Watermarked PNGs:** `200` images stored under `results/baseline/watermarked_images/` (`uniform_0.002` .. `uniform_0.050` and `two_tier_0.005_0.015`).
- **Figures:**
  - [`results/figures/uniform_alpha_curves.png`](file:///home/raghuldpr/Desktop/Research/results/figures/uniform_alpha_curves.png)
  - [`results/figures/subband_independent_comparison.png`](file:///home/raghuldpr/Desktop/Research/results/figures/subband_independent_comparison.png)
  - [`results/figures/marginal_and_detail_comparison.png`](file:///home/raghuldpr/Desktop/Research/results/figures/marginal_and_detail_comparison.png)
  - [`results/figures/fpp_correlation_distribution.png`](file:///home/raghuldpr/Desktop/Research/results/figures/fpp_correlation_distribution.png)

---

## 8. Unit-Test & Lint Results

- **Linter (`.venv/bin/ruff check src/ tests/`):** `All checks passed!`
- **Unit Tests (`.venv/bin/pytest -v tests/`):** **16 / 16 passed** in `1.09 s` across 5 test modules:
  - [`tests/test_dwt.py`](file:///home/raghuldpr/Desktop/Research/tests/test_dwt.py) (3 passed: Haar DWT/IDWT reconstruction error $< 10^{-11}$, input validation)
  - [`tests/test_svd.py`](file:///home/raghuldpr/Desktop/Research/tests/test_svd.py) (2 passed: SVD decomposition/reconstruction error $< 10^{-11}$, orthogonality, validation)
  - [`tests/test_watermark.py`](file:///home/raghuldpr/Desktop/Research/tests/test_watermark.py) (4 passed: seed reproducibility, exact Kronecker expand/pool roundtrip, rank $\le 64$ PC SVD identity, validation)
  - [`tests/test_embedding_extraction.py`](file:///home/raghuldpr/Desktop/Research/tests/test_embedding_extraction.py) (4 passed: exact float roundtrip `BER = 0.0`, `uint8` recovery & forged-key rejection, single-band isolation leaving inactive sub-bands unchanged, `data/` write protection)
  - [`tests/test_metrics.py`](file:///home/raghuldpr/Desktop/Research/tests/test_metrics.py) (3 passed: PSNR/SSIM identities, `pNC`/`uNC`/`BER`, Clopper-Pearson & Wilson binomial CIs including `k=0` exact lower bound)

---

## 9. Limitations and Observed Edge Cases

1. **Pilot Sample Scope ($N = 20$):** Results cover only the 20-image NIH ChestX-ray14 validation pilot under clean `uint8` PNG storage. No statistical generality, robustness under external image attacks, or downstream clinical diagnostic safety is claimed from this stage.
2. **Boundary Clipping on Saturated Radiographs:** Images with large pure-black or pure-white regions (notably `00001057_001.png`, where `10.27%–14.63%` of pixels clip to `[0, 255]`) exhibit noticeable detail-band BER (`~0.055–0.066` when `LL=0.0`), whereas `LL` or 4-band averaging reduces `00001057_001.png` BER to `0.0017` at `uniform_0.010`.
3. **Preliminary Attack-Free Evaluation:** External signal-processing attacks (JPEG compression, Gaussian noise, median filtering, salt-and-pepper, histogram equalization, scaling/cropping) are not yet applied in Step 1; robustness trade-offs will drive PSO/DE fitness evaluation in Step 2.
4. **Clustered FPP Independence Caveat:** The `1,000` clustered forged trials share 50 keys across 20 images; only the `20` unique-per-image trials and `20` cross-image trials represent distinct image–key pairs.
5. **Runtime Consideration:** Evaluating 1,640 runs (each computing both `float64` and `uint8` SSIM on $1024 \times 1024$ images) plus 1,080 FPP trials required `~1082.6 s` (~18 min) on CPU.

---

## 10. Recommendations for Step 2 (PSO and DE Optimization)

1. **Enforce Joint Quality Constraints Explicitly:** Because corner configs like `(0.003, 0.025, 0.025, 0.025)` and `(0.015, 0.025, 0.025, 0.025)` fall below `PSNR = 38 dB` and `SSIM = 0.90`, the PSO/DE objective must include hard feasibility penalties whenever `PSNR < 38.0 dB` or `SSIM < 0.90`, rather than relying on box bounds alone.
2. **Keep 4D Per-Sub-Band Bounds Informed by Independent Results:** Sub-band asymmetries clearly exist between SSIM preservation (`HL > HH > LL > LH` at equal $\alpha_k$) and `uint8` BER recovery (`LL` markedly lower error than `LH/HL/HH`), supporting 4D $\alpha = (\alpha_{\text{LL}}, \alpha_{\text{LH}}, \alpha_{\text{HL}}, \alpha_{\text{HH}})$ search over $[0.003, 0.025]^4$ (or upper bound `0.025` subject to joint feasibility penalties).
3. **Integrate Attack Suite & Precompute Optimizations:** Reuse `precompute_host_svd` across all candidate evaluations of PSO and DE (with equal exact total function evaluations, e.g., $N_{\text{pop}} \times (1 + T_{\max})$), and implement non-geometric signal-processing attacks first while keeping `results/baseline/` completely separated from `results/pso/` and `results/de/`.
