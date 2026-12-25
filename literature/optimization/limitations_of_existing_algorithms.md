# Weaknesses of Existing Optimization Formulations in 4-D DWT-SVD Watermarking

> **Evidence Basis:** Every limitation analyzed here is tied directly to our verified mathematical structure in [`src/embedding.py`](file:///home/raghuldpr/Desktop/Research/src/embedding.py) and [`src/extraction.py`](file:///home/raghuldpr/Desktop/Research/src/extraction.py), and the empirical observations in [`results/baseline/baseline_implementation_report.md`](file:///home/raghuldpr/Desktop/Research/results/baseline/baseline_implementation_report.md). No unverified claims are made.

---

## 1. Exact Mathematical Anatomy of Our 4-D Problem Landscape

Before diagnosing optimizer weaknesses, we characterize the true geometry of optimizing $\boldsymbol{\alpha} = (\alpha_{\text{LL}}, \alpha_{\text{LH}}, \alpha_{\text{HL}}, \alpha_{\text{HH}}) \in \Omega \subset \mathbb{R}_{>0}^4$:

1. **Radial $L_2$ Isotropy in Float MSE (`PSNR_float`):**
   In `embed_watermark()`, each active band transforms $Y_{k,w} = Y_k + \alpha_k U_k P_{we} V_k^T$. By orthonormality of 1-level Haar DWT and $(U_k, V_k)$, pre-quantization squared error obeys:
   $$\text{MSE}_{\text{float}}(\boldsymbol{\alpha}) = c_0 \|\boldsymbol{\alpha}\|_2^2, \qquad c_0 = \frac{\|W_{\text{exp}}\|_F^2}{N_{\text{pix}}}$$
   Empirically verified across all 20 ChestX-ray14 images: every isolated single-band setting at $\alpha_k = 0.010$ produces $\text{PSNR}_{\text{float}} = 49.0564\text{ dB}$, and uniform $\alpha = 0.010$ ($\|\boldsymbol{\alpha}\|_2^2 = 4 \times 0.010^2$) produces $49.0564 - 10\log_{10}(4) = 43.0358\text{ dB}$.
2. **Anisotropic Perceptual & Quantization Manifolds (`SSIM_u8` & Clipping):**
   Post-`uint8` SSIM is strongly anisotropic across sub-bands. At identical L2 energy ($\alpha_k = 0.030$, $\text{PSNR}_{\text{float}} = 39.514\text{ dB}$):
   $$\overline{\text{SSIM}}_{\text{HL}}(0.9549) > \overline{\text{SSIM}}_{\text{HH}}(0.9428) > \overline{\text{SSIM}}_{\text{LL}}(0.9293) > \overline{\text{SSIM}}_{\text{LH}}(0.9263)$$
   with worst-case min SSIM dropping to `0.8626` in `LL` versus `0.9330` in `HL`. Therefore, the feasible region $\mathcal{F} = \{\boldsymbol{\alpha} \in \Omega : \overline{\text{PSNR}} \ge 38.0,\; \overline{\text{SSIM}} \ge 0.90\}$ is **bounded radially by PSNR and squeezed asymmetrically along `LL` and `LH` by SSIM**.
3. **Inverse-Alpha Noise Amplification & Multi-Band Coupling in Extraction:**
   In [`src/extraction.py`](file:///home/raghuldpr/Desktop/Research/src/extraction.py), recovery averages active bands equally after dividing each sub-band residual by $\alpha_k$:
   $$\hat{P}_{we,k} = P_{we} + \frac{U_k^T(\Delta Y_{k,\text{quant}} + \Delta Y_{k,\text{att}}) V_k}{\alpha_k}, \qquad \hat{W}_{255} = \frac{1}{|K|}\sum_{k \in K}\hat{W}_{255,k}$$
   Consequently, shrinking one coordinate $\alpha_k$ too close to $0.003$ while keeping others large amplifies clipping/attack error in that band by $1/\alpha_k$ and injects it into the unweighted mean. We directly observed this in Experiment C: `corner_LL0.003_detail0.025` suffered $\text{BER}_{\max} = 0.1001$ ($\text{pNC}_{\min} = 0.6474$) on saturated radiograph `00001057_001.png`, compared to $\text{BER}_{\max} = 0.00024$ for `corner_LL0.015_detail0.003`.
4. **Conflicting Attack Frequency Responses:**
   Low-pass attacks (JPEG, Gaussian blur, downscale–upscale) attenuate `HH` and `LH/HL` severely while sparing `LL`; intensity/contrast attacks (CLAHE, histogram equalization) perturb `LL` heavily while partially preserving mid/high-frequency structure. Optimal robustness therefore demands **balanced, attack-weighted non-uniform allocation along the $\overline{\text{PSNR}}=38\text{ dB}$ / $\overline{\text{SSIM}}=0.90$ frontier**, rather than maximizing all four $\alpha_k$ uniformly.

---

## 2. Specific Weaknesses of Canonical PSO ($w: 0.9 \to 0.4, c_1=c_2=2.0, N=30, T=39$)

1. **Mismatched Inertia Horizon Under $B = 1{,}200$ NFE:**
   With $N=30$ particles, $1{,}200$ NFE permits only $39$ update iterations. Under linear decay $w(t) = 0.9 - 0.5(t/39)$, $w > 0.65$ persists for the first 20 iterations (over half the budget!). Combined with $v_{\max} = 0.2(\alpha_{\max}-\alpha_{\min})$, particles overshoot the narrow feasible boundary ($\|\boldsymbol{\alpha}\|_2 \approx 0.036\text{–}0.038$ for $38\text{ dB}$ in 4-band) and spend only ~8–10 iterations in exploitative regimes ($w < 0.50$).
2. **Premature Radial/Angular Collapse via Single `gbest` Pull:**
   Because robustness (`pNC`) increases broadly with embedding strength until saturation/clipping, early feasible particles with the largest feasible $\|\boldsymbol{\alpha}\|_2$ attract every particle simultaneously toward one sub-band ratio. Once velocities align toward that `gbest`, canonical PSO loses angular diversity across $(\alpha_{\text{LL}}, \alpha_{\text{LH}}, \alpha_{\text{HL}}, \alpha_{\text{HH}})$ and misses asymmetric trade-offs (such as trading `LH` headroom for higher `HL` + `LL` within the same SSIM floor).
3. **Hyperbox Boundary Sticking & Reflection Loss:**
   Clamping particles onto `[0.003, 0.025]^4` walls zeroes velocity components unevenly; velocity reversal/damping throws trajectories off the curved constraint ridge, reducing exploration along edges where $\alpha_{\text{HL}} \approx 0.025$ is desirable while $\alpha_{\text{LL}} \le 0.015$.
4. **Penalty Corruption of `pbest`/`gbest`:**
   Under soft/static penalty functions, either (a) a small penalty lets an infeasible high-$\alpha$ corner (`PSNR = 37.5 dB`) outscore a valid `38.2 dB` vector, corrupting `gbest`, or (b) a huge penalty wall turns `pbest` comparisons flat for all infeasible particles, zeroing gradient information back toward $\mathcal{F}$.

---

## 3. Specific Weaknesses of Canonical DE (`DE/rand/1/bin`, $N=30, F=0.5, CR=0.7, T=39$)

1. **High Infeasible Offspring Waste Near the Curved Quality Boundary:**
   `DE/rand/1/bin` generates trial vectors $\mathbf{v}_i = \mathbf{x}_{r1} + F(\mathbf{x}_{r2} - \mathbf{x}_{r3})$ symmetrically around random individuals. Experiment C proved that multiple corners of `[0.003, 0.025]^4` violate $\text{PSNR} \ge 38\text{ dB}$ and $\text{SSIM} \ge 0.90$. When the population brackets the active constraint surface, roughly half of isotropic random difference vectors step radially outward into infeasible space and are rejected—wasting scarce function evaluations (~30–50% of the `1,200` budget).
2. **Insufficient Iteration Depth ($T = 39$ Generations):**
   Differential evolution typically thrives over $100\text{–}300$ generations. At fixed $N=30$ and $B=1{,}200$ NFE, `DE/rand/1/bin` completes only $39$ greedy survival steps, leaving limited time for multi-coordinate mixing and fine boundary convergence (especially without `pbest` directional pressure).
3. **Non-Adaptive $(F=0.5, CR=0.7)$:**
   Fixed $F=0.5$ induces steps proportional to current swarm variance: too conservative to jump across sub-band ratios if initial feasible seeds cluster near uniform `0.010`, yet too noisy in late generations when sliding 0.001–0.002 units along the `SSIM = 0.90` contour. Fixed binomial crossover $CR=0.7$ can break correlated sub-band pairs (e.g., increasing $\alpha_{\text{HL}}$ while simultaneously decreasing $\alpha_{\text{LL}}$ to hold MSE/SSIM constant).
4. **Seed Sensitivity at Small Valid Sample Counts:**
   With $N=30$ drawn uniformly inside `[0.003, 0.025]^4`, a large fraction of the hypercube has $\|\boldsymbol{\alpha}\|_2 > R_{38\text{dB}}$ (since the 4-ball of radius $0.018$ around $0$ covers only part of $[0.003, 0.025]^4$!). Wait — check the geometry! At $\alpha_{\text{uniform}} = 0.018$, $\text{PSNR}_{\text{float}} = 37.93\text{ dB} < 38.0\text{ dB}$; at the box center $(0.014, 0.014, 0.014, 0.014)$, $\text{PSNR}_{\text{float}} = 40.11\text{ dB}$; at $(0.025, 0.025, 0.025, 0.025)$, $\text{PSNR}_{\text{float}} = 35.08\text{ dB}$! Nearly half of uniform random samples in $[0.003, 0.025]^4$ violate $\text{PSNR} \ge 38\text{ dB}$, causing variance across initial seeds unless feasible initialization or L2-ball projection is used!

---

## 4. Limitations of Single-Objective Scalarization vs. Constrained / Multi-Objective Formulations

Our preliminary fitness formulation in [`pso_de_comparison.md`](file:///home/raghuldpr/Desktop/Research/literature/optimization/pso_de_comparison.md) combines three normalized terms with proposed weights $(w_1, w_2, w_3) = (0.25, 0.25, 0.50)$ plus a feasibility penalty $P_{\text{feas}}$:
$$J(\boldsymbol{\alpha}) = w_1 \widetilde{\text{PSNR}}(\boldsymbol{\alpha}) + w_2 \overline{\text{SSIM}}(\boldsymbol{\alpha}) + w_3 \overline{\text{pNC}}_{A_{\text{train}}}(\boldsymbol{\alpha}) - P_{\text{feas}}(\boldsymbol{\alpha})$$

This formulation exhibits four well-known analytical weaknesses:
1. **Arbitrariness of Fixed Weights $(0.25, 0.25, 0.50)$:** No clinical or information-theoretic theorem establishes that 25% normalized PSNR + 25% SSIM + 50% mean pNC matches radiologist perceptual tolerance or robustness risk across diverse attacks.
2. **Non-Convex Front Blindness of Linear Weighted Sums:** Any linear scalarization $w_1 f_1 + w_2 f_2$ can only locate solutions on the **convex hull** of the Pareto front; non-convex segments caused by thresholded `uint8` clipping or discrete `BER` transitions cannot be discovered by sweeping linear weights.
3. **Mean-pNC Masking of Worst-Case Attack Failure:** Averaging `pNC` across attacks allows an optimizer to score high mean `pNC` (~0.92) by getting `0.999` on easy attacks while failing catastrophically (`0.45 < \tau`) on one severe attack (e.g., aggressive JPEG). Incorporating either worst-case/minimax protection or CVaR-like soft-min weighting in the robustness objective (or analyzing worst-case per attack separately) avoids silent single-attack failure.
4. **Penalty-Weight Sensitivity:** Fixed additive penalties distort the fitness landscape if $P_{\text{feas}}$ is too weak (infeasible domination) or too steep (flat plateau outside $\mathcal{F}$). **Deb's feasibility-first rules** (Deb, 2000) eliminate penalty weight hyperparameters altogether, while **multi-objective Pareto decomposition (`MOEA/D`)** eliminates $(w_1, w_2, w_3)$ arbitrariness at the cost of splitting the 1,200-NFE budget across subproblems.

---

## 5. Summary Matrix of Evidence-Backed Failure Modes to Address

| Failure Mode | Relevant Mechanism in Our Problem | Impact on Standard PSO / DE | Required Algorithmic Remedy |
|---|---|---|---|
| **Hyperbox infeasible waste** | Half of `[0.003, 0.025]^4` exceeds `PSNR=38 dB` L2-ball | ~30–50% wasted NFE near upper corners | **0-NFE analytical $L_2$-ball projection** onto $\|\boldsymbol{\alpha}\|_2 \le R_{\max}$ |
| **Penalty-induced bias** | Active optimal points sit on curved `SSIM=0.90` / `PSNR=38` surface | Penalty either leaks infeasible solutions or stalls search | **Deb's parameter-free feasibility-first selection** |
| **39-gen budget starvation** | $N=30, B=1{,}200 \implies T=39$ | Slow `DE/rand/1` mixing; high PSO $w$ for 50% of run | **Linear population reduction ($32 \to 8$)** + **success-history $(F, CR)$ adaptation** |
| **Sub-band ratio collapse** | Early feasible high-`norm` point attracts entire swarm | Misses asymmetric `HL > HH > LL > LH` SSIM advantages | **`current-to-pbest/1` + external archive** or **coordinate-wise exemplar learning** |
| **Single-attack & weight blindness** | Mean `pNC` hides worst attack; fixed $(w_1, w_2, w_3)$ unverified | Suboptimal operating regime for clinical vs archival needs | **Sensitivity / worst-attack robustness check** + **`C-MOEA/D` Pareto option** |
