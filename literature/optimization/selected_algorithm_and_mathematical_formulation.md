# Selected Optimization Direction & Exact Mathematical Problem Formulation

> **Research Integrity Notice:** All mathematical identities tied to the watermarking pipeline are verified against [`src/embedding.py`](file:///home/raghuldpr/Desktop/Research/src/embedding.py) and [`src/extraction.py`](file:///home/raghuldpr/Desktop/Research/src/extraction.py). Constraints ($\text{PSNR} \ge 38.0\text{ dB}$, $\text{SSIM} \ge 0.90$) are provisional research thresholds grounded in the 20-image ChestX-ray14 pilot, not universal clinical safety claims.

---

## 1. Exact Mathematical Problem Formulation

### 1.1 Decision Vector and Domain Bounds
We seek the 4-dimensional sub-band scaling vector:
$$\boldsymbol{\alpha} = \begin{bmatrix} \alpha_{\text{LL}} \\ \alpha_{\text{LH}} \\ \alpha_{\text{HL}} \\ \alpha_{\text{HH}} \end{bmatrix} \in \Omega = \prod_{k \in \{\text{LL},\text{LH},\text{HL},\text{HH}\}} [\alpha_k^{\min}, \alpha_k^{\max}]$$
Guided by the Step 1 independent sub-band and corner ablations (`results/baseline/independent_subband_summary.csv`):
- **Lower bound $\alpha_k^{\min} = 0.003$:** Below `0.003`, `uint8` rounding noise increases clean BER (`uniform_0.002` reached `BER_max = 0.0398`), and small $\alpha_k$ amplifies extraction noise via $1/\alpha_k$ inside equal-weight band averaging (`corner_LL0.003_detail0.025` suffered `BER_max = 0.1001` on `00001057_001.png`).
- **Upper bound:** $\alpha_{\text{LL}}^{\max} = 0.015$ and $\alpha_{\text{LH}}^{\max} = \alpha_{\text{HL}}^{\max} = \alpha_{\text{HH}}^{\max} = 0.025$ (with `[0.003, 0.025]^4` also evaluated in bounds sensitivity checks). As proved by Experiment C (`corner_LL0.015_detail0.025`: `PSNR = 36.08 dB`, `SSIM = 0.8744`), box bounds alone do not guarantee feasibility; explicit constraints are mandatory.

### 1.2 Shared Watermarking Evaluation Kernel (Fixed Across All Optimizers)
To ensure all optimizer gains reflect better $\boldsymbol{\alpha}$ vectors rather than decoder changes, all optimizers invoke the identical Step 1 kernel (`embed_watermark` + `extract_watermark` on `float64`/`uint8` with precomputed `HostReference` SVD cache):
- Given validation dataset $\mathcal{D}_{\text{val}} = \{I_1, \dots, I_M\}$ (strictly patient-disjoint from test) and training attack suite $\mathcal{A}_{\text{train}} = \{a_1, \dots, a_K\}$ (plus clean `uint8` identity $a_0$):
  1. Compute watermarked `uint8` image $I_{m,w}(\boldsymbol{\alpha}) = \operatorname{clip}(\operatorname{round}(\operatorname{Embed}(I_m, \boldsymbol{\alpha})), 0, 255)$.
  2. Compute batch imperceptibility:
     $$\overline{\text{PSNR}}(\boldsymbol{\alpha}) = \frac{1}{M}\sum_{m=1}^{M}\text{PSNR}(I_m, I_{m,w}(\boldsymbol{\alpha})), \qquad \overline{\text{SSIM}}(\boldsymbol{\alpha}) = \frac{1}{M}\sum_{m=1}^{M}\text{SSIM}(I_m, I_{m,w}(\boldsymbol{\alpha}))$$
  3. For each attack $a \in \{a_0\} \cup \mathcal{A}_{\text{train}}$ and image $m$, extract $\hat{W}_{m,a}(\boldsymbol{\alpha}) = \operatorname{Extract}(a(I_{m,w}(\boldsymbol{\alpha})), \text{ref}_m, \boldsymbol{\alpha}, V_{we}^T)$ and record Pearson Normalized Correlation $\text{pNC}_{m,a}(\boldsymbol{\alpha})$ and $\text{BER}_{m,a}(\boldsymbol{\alpha})$.

### 1.3 Constraint Set & Violation Function
Provisional imperceptibility feasibility conditions:
$$g_1(\boldsymbol{\alpha}) = 38.0 - \overline{\text{PSNR}}(\boldsymbol{\alpha}) \le 0, \qquad g_2(\boldsymbol{\alpha}) = 0.90 - \overline{\text{SSIM}}(\boldsymbol{\alpha}) \le 0$$
Unified dimensionless constraint violation:
$$\phi(\boldsymbol{\alpha}) = \max\!\left(0,\, \frac{38.0 - \overline{\text{PSNR}}(\boldsymbol{\alpha})}{38.0}\right) + \max\!\left(0,\, \frac{0.90 - \overline{\text{SSIM}}(\boldsymbol{\alpha})}{0.10}\right)$$
($\phi(\boldsymbol{\alpha}) = 0 \iff \boldsymbol{\alpha} \in \mathcal{F}$). Notice `PSNR_float` yields an exact 0-NFE radial pre-screen:
$$R_{\max} = \sqrt{\frac{255^2}{c_0 \cdot 10^{(38.0 - 0.5)/10}}}, \qquad c_0 = \frac{\|W_{\text{exp}}\|_F^2}{N_{\text{pix}}}$$
where candidates violating $\|\boldsymbol{\alpha}\|_2 > R_{\max}$ are projected onto the $L_2$-ball before calling `evaluate_fitness`.

### 1.4 Primary Objective vs. Multi-Objective Formulation
- **Constrained Single-Objective Formulation (for `SFC-LSHADE` and scalar benchmarks):**
  To avoid masking catastrophic single-attack failure behind a flat mean, we parameterize robustness as a convex combination of mean attack pNC and worst-attack pNC (with sensitivity check against unweighted mean):
  $$R_{\text{rob}}(\boldsymbol{\alpha}) = (1 - \lambda_{\text{wc}})\,\overline{\text{pNC}}_{\mathcal{A}_{\text{train}}}(\boldsymbol{\alpha}) + \lambda_{\text{wc}}\,\min_{a \in \mathcal{A}_{\text{train}}} \overline{\text{pNC}}_a(\boldsymbol{\alpha}), \qquad \lambda_{\text{wc}} \in \{0.0, 0.25\}$$
  Combined with normalized imperceptibility $\widetilde{\text{PSNR}}(\boldsymbol{\alpha}) = \operatorname{clip}((\overline{\text{PSNR}}(\boldsymbol{\alpha}) - 38)/(55 - 38),\, 0,\, 1)$:
  $$\max_{\boldsymbol{\alpha} \in \Omega} J(\boldsymbol{\alpha}) = w_1 \widetilde{\text{PSNR}}(\boldsymbol{\alpha}) + w_2 \overline{\text{SSIM}}(\boldsymbol{\alpha}) + w_3 R_{\text{rob}}(\boldsymbol{\alpha}) \quad \text{s.t. } \phi(\boldsymbol{\alpha}) = 0$$
  using Deb's parameter-free feasibility-first comparison (`(phi==0, J)` for `SFC-LSHADE`) vs. fixed additive penalty $P_{\text{feas}}(\boldsymbol{\alpha}) = 10 + 100\,\phi(\boldsymbol{\alpha})$ in standard penalty benchmarks. Weight sensitivity runs evaluate $(w_1,w_2,w_3) \in \{(0.35,0.35,0.30),\,(0.25,0.25,0.50),\,(0.15,0.15,0.70)\}$.
- **Multi-Objective Decomposition Formulation (Alternative `C-MOEA/D-L2`):**
  Simultaneously minimize $f_1(\boldsymbol{\alpha}) = 1 - \frac{1}{2}(\widetilde{\text{PSNR}} + \overline{\text{SSIM}})$ and $f_2(\boldsymbol{\alpha}) = 1 - R_{\text{rob}}(\boldsymbol{\alpha})$ subject to $\phi(\boldsymbol{\alpha}) = 0$, evaluated by Pareto Hypervolume (`HV`) inside $\mathcal{F}$.

---

## 2. Candidate Strategy Comparison

| Criterion | `SFC-LSHADE` (Proposed Primary) | `SS-CLPSO` (Swarm Variant) | `C-MOEA/D-L2` (Multi-Obj Alt.) | Standard PSO | Standard DE (`rand/1/bin`) |
|---|---|---|---|---|---|
| **Scientific Novelty Potential** | **Moderate–High** (exact DWT-SVD $L_2$-ball projection + Deb feasibility + LPSR in medical PC-SVD) | Moderate (horizon-adapted CLPSO + Deb + $L_2$ projection) | Moderate–High (eliminates subjective weights on constrained medical front) | None (2008 baseline) | None (2018 baseline) |
| **Suitability for 4-D Medical Watermarking** | **Highest** — exploits orthonormal MSE geometry & anisotropic SSIM/robustness | High diversity across sub-bands, slower diagonal tracking | High clinical policy flexibility (`SSIM >= 0.95` vs `0.90` knees) | Prone to radial `gbest` collapse | Wastes ~30–50% NFE on infeasible corners |
| **Expected $B=1{,}200$ NFE Performance** | **Highest** (~62 generations via $32 \to 8$ LPSR + `current-to-pbest/1`) | Moderate–High (fixed `39` gens limits tail refinement) | Moderate peak scalar (splits 1,200 NFE across 30 subproblems); highest HV | Weakest tail stability | Moderate convergence, high seed spread |
| **Implementation Complexity** | Moderate (~180 LoC Python, zero external solver deps) | Moderate (~160 LoC) | Moderate–High (~220 LoC + archive/HV tools) | Low | Low |
| **Computational Cost** | `1,200 NFE` exact parity (~$O(N\log N)$ overhead $<0.1\%$) | `1,200 NFE` exact parity | `1,200 NFE` exact parity | `1,200 NFE` | `1,200 NFE` |
| **Strength of Research Contribution** | Proves causal gain over *both* canonical DE/PSO and **ablation control Vanilla L-SHADE** | Clean swarm diversity mechanism | Strong Pareto/clinical-tier narrative if scalar weights remain contested | Benchmark only | Benchmark only |

---

## 3. Final Selection & Research Justification

### 3.1 Final Recommendations
1. **Primary Proposed Algorithm:** **`SFC-LSHADE`** (Sensitivity-/Physics-Informed Feasibility-Constrained L-SHADE with 0-NFE Orthonormal $L_2$-Ball Pre-Projection, Deb Feasibility-First Selection, and Worst-Attack-Aware Objective).
2. **Two Established Improved Benchmark Algorithms** *(in addition to Fixed-Alpha Baseline, Standard PSO, and Standard DE)*:
   - **Vanilla `L-SHADE`** ([Tanabe & Fukunaga, 2014](https://doi.org/10.1109/CEC.2014.6900380)) with standard static penalty — acts as the **strict ablation control** proving whether the 0-NFE $L_2$-ball projection + Deb feasibility-first rules outperform off-the-shelf L-SHADE.
   - **Canonical `CLPSO`** ([Liang et al., 2006](https://doi.org/10.1109/TEVC.2005.857610)) with standard static penalty — acts as a strong modern **improved swarm intelligence** benchmark beyond 1995/2008 canonical PSO.
3. **Alternative Research Direction:** **`C-MOEA/D-L2`** (Constrained Multi-Objective Evolutionary Algorithm Based on Decomposition for Pareto Imperceptibility–Robustness Frontiers), recommended as a parallel/contingency study if weight sensitivity analysis reveals large trade-off shifts or if Stage 3 medical AI evaluation necessitates explicit multi-regime clinical vs. archival fronts.

### 3.2 Why `SFC-LSHADE` Is the Strongest Candidate
- **Domain-specific mathematical grounding:** Unlike arbitrary PSO-DE hybrids, `SFC-LSHADE` directly exploits a mathematically proved property of our implemented 1-level Haar PC-SVD architecture (radial $L_2$ pre-quantization MSE isotropy) to prune PSNR-infeasible trials at zero NFE cost.
- **Sample efficiency at `B = 1,200 NFE`:** Because 20-image SSIM + multi-attack evaluation costs ~0.4 s/NFE, evaluation budget is our primary bottleneck. Linear population size reduction ($32 \to 8$) expands optimization depth from 39 to ~62 generations without raising NFE.
- **Honest novelty defense:** We explicitly acknowledge that `SHADE`/`L-SHADE` ([`10.1109/CEC.2014.6900380`](https://doi.org/10.1109/CEC.2014.6900380)) is an established evolutionary algorithm already applied outside medical PC-SVD (`SHADE-DWT-DCT-Schur`, 2026). Our contribution is therefore framed rigorously around **orthonormal physics-projected constrained L-SHADE (`SFC-LSHADE`)** + **patient-wise medical generalization** + **strict equal-NFE ablation against Vanilla L-SHADE, CLPSO, DE, and PSO**, never claiming we invented SHADE itself.
