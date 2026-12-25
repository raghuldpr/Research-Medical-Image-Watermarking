# Optimization Algorithm Landscape for Medical Image Watermarking

> **Scope & Verification Policy:** This document surveys optimization algorithm families relevant to 4-dimensional scaling-factor optimization ($\boldsymbol{\alpha} = [\alpha_{\text{LL}}, \alpha_{\text{LH}}, \alpha_{\text{HL}}, \alpha_{\text{HH}}]$) in 1-level Haar DWT-SVD medical image watermarking. Primary methodological papers and watermarking applications were verified via DOI / publisher metadata; no citations, DOIs, or performance claims are fabricated.

---

## 1. Problem Context from Step 1 Baseline Findings

In our implemented Step 1 baseline ([`baseline_implementation_report.md`](file:///home/raghuldpr/Desktop/Research/results/baseline/baseline_implementation_report.md)) over the 20 NIH ChestX-ray14 pilot images (`1024 × 1024` uint8 PNGs, `seed=42`):
- **Decision vector:** $\boldsymbol{\alpha} = [\alpha_{\text{LL}}, \alpha_{\text{LH}}, \alpha_{\text{HL}}, \alpha_{\text{HH}}] \in \mathbb{R}_{>0}^4$ (bounded provisionally around $[0.003, 0.025]^4$).
- **Exact pre-quantization $L_2$ behavior:** Because 1-level 2D Haar DWT and host SVD factors $(U_k, V_k)$ are orthonormal, pre-quantization mean squared distortion depends strictly on $\|\boldsymbol{\alpha}\|_2^2$ (e.g., $\text{PSNR}_{\text{float}} = 49.0564\text{ dB}$ identically for every isolated single band at $\alpha_k = 0.010$, and $43.0358\text{ dB}$ at uniform $\alpha = 0.010$).
- **Sub-band asymmetry after `uint8` quantization & SSIM:** At $\alpha_k = 0.030$, isolated sub-band SSIM spans `HL` (`0.9549`, min `0.9330`) $>$ `HH` (`0.9428`, min `0.9193`) $>$ `LL` (`0.9293`, min `0.8626`) $>$ `LH` (`0.9263`, min `0.8927`), while `LL` provides substantially lower `uint8` quantization BER (`0.00012` vs. `~0.0027` in detail bands) and protects unweighted multi-band averaging on border-saturated scans (`00001057_001.png`).
- **Curved joint constraint boundary:** Box corners `(0.015, 0.025, 0.025, 0.025)` (`PSNR = 36.08 dB`, `SSIM = 0.8744`) and `(0.003, 0.025, 0.025, 0.025)` (`PSNR = 36.57 dB`, `SSIM = 0.8885`) both violate the provisional feasibility floor ($\overline{\text{PSNR}} \ge 38.0\text{ dB}$, $\overline{\text{SSIM}} \ge 0.90$).
- **Expensive objective evaluation:** Computing host embedding, attack suite extraction, and $1024 \times 1024$ SSIM makes each evaluation slow (~0.033 s/image clean; ~0.3–0.6 s per NFE on a 20-image validation batch with attacks), dictating a tight evaluation budget ($B = 1{,}200$ NFE).

Any candidate optimizer must therefore excel at **low-dimensional ($D=4$), strictly low-budget ($B \le 1{,}200$ NFE), nonlinearly constrained continuous optimization** where optimal solutions sit near the curved active quality boundary.

---

## 2. Family A: Improved Swarm Intelligence

### 2.1 Adaptive Particle Swarm Optimization (APSO)
- **Reference:** Zhan, Zhang, Li, & Chung (2009), *IEEE Trans. Systems, Man, and Cybernetics, Part B*, DOI: [`10.1109/TSMCB.2009.2015956`](https://doi.org/10.1109/TSMCB.2009.2015956).
- **1. Core working principle:** Dynamically identifies four evolutionary states (Exploration, Exploitation, Convergence, Jumping Out) from normalized Euclidean distances among particles and adapts inertia weight $w$ and acceleration coefficients $(c_1, c_2)$ online, coupled with an elitist learning strategy (Gaussian perturbation of `gbest`).
- **2. Search mechanism:** Computes evolutionary factor $f \in [0, 1]$ each generation from mean inter-particle distance $d_i$, classifies state via fuzzy membership, shifts $(w, c_1, c_2)$ smoothly, and applies 1-D Gaussian jumps on `gbest` to escape local optima.
- **3. Strengths:** Faster convergence than fixed or linear-decay PSO; balances early global search with late local refinement; low overhead ($O(N^2 D)$ distance matrix, negligible for $N=30, D=4$).
- **4. Limitations:** Distance-based state estimation can misclassify progress when particles cluster along a constraint wall rather than a single unconstrained optimum; elitist Gaussian jump uses `1` extra NFE per iteration and can jump out of curved feasible regions.
- **5. Computational cost:** $O(N^2 D)$ per iteration (~$3{,}600$ flops for $N=30, D=4$), negligible relative to image transforms.
- **6. Suitability for 4-D $\boldsymbol{\alpha}$ optimization:** High — fast adaptation helps within $39$ iterations, provided constraint handling prevents infeasible points from hijacking `gbest`.
- **7. Existing use in watermarking:** Adaptive/dynamic PSO variants (e.g., GDPSO, adaptive SWT-SVD PSO [`10.11591/ijeecs.v18.i2.pp917-926`](https://doi.org/10.11591/ijeecs.v18.i2.pp917-926), PSO-enhanced orthogonal SVD [`10.1007/s10586-025-05581-w`](https://doi.org/10.1007/s10586-025-05581-w)) are used in transform-domain watermarking.
- **8. Closest existing work:** Teoh et al. (2025, [`10.1007/s10586-025-05581-w`](https://doi.org/10.1007/s10586-025-05581-w)) and Wang & Ji (2022, [`10.3390/electronics11132027`](https://doi.org/10.3390/electronics11132027)) apply PSO variants to scaling-factor tuning, though primarily for 1-D scalar factors or natural images without patient-wise medical splits.

### 2.2 Comprehensive Learning Particle Swarm Optimization (CLPSO)
- **Reference:** Liang, Qin, Suganthan, & Baskar (2006), *IEEE Trans. Evolutionary Computation*, DOI: [`10.1109/TEVC.2005.857610`](https://doi.org/10.1109/TEVC.2005.857610).
- **1. Core working principle:** Eliminates `gbest` attraction during velocity updates; instead, every dimension $d \in \{1,\dots,D\}$ of particle $i$ learns from either its own `pbest_{i,d}` or a tournament-selected peer's `pbest_{fi(d),d}` with learning probability $P_{c_i}$.
- **2. Search mechanism:** Dimension-wise exemplar assignment refreshed only after $m_g$ (refresh gap) consecutive stagnant iterations. Preserves multi-swarm-like diversity across coordinates.
- **3. Strengths:** Strongly resists premature collapse on multimodal or non-uniformly coupled landscapes; preserves coordinate diversity across `(LL, LH, HL, HH)` rather than collapsing radially toward one early feasible point.
- **4. Limitations:** Intentionally slower local convergence speed in late iterations because no `gbest` pull concentrates the swarm onto the optimal point — a significant handicap under a $1{,}200$-NFE budget unless paired with an exploitative tail or constraint-aware update.
- **5. Computational cost:** $O(ND)$ per iteration; negligible overhead.
- **6. Suitability for 4-D $\boldsymbol{\alpha}$ optimization:** Moderate-to-High as an improved swarm benchmark and diversity-preserving backbone, especially when adapted with Deb's constraint rules (`pbest` feasibility preservation).
- **7. Existing use in watermarking:** Rarely cited by the exact `CLPSO` acronym in medical DWT-SVD watermarking; search primarily found standard/dynamic/guided PSO variants instead.
- **8. Closest existing work:** Guided Dynamic PSO in DWT-SVD and comprehensive learning schemes in general signal/image optimization.

### 2.3 Quantum-Behaved Particle Swarm Optimization (QPSO)
- **Reference:** Sun, Feng, & Xu (2004), *IEEE CEC*, DOI: [`10.1109/CEC.2004.1330875`](https://doi.org/10.1109/CEC.2004.1330875).
- **1. Core working principle:** Replaces Newtonian position–velocity trajectories with a delta potential well model centered on a local attractor $\mathbf{p}_i$ between `pbest_i` and `gbest`, sampling next positions via an exponential wave-function distribution around the mean best position $\mathbf{mbest}$.
- **2. Search mechanism:** Uses a single contraction–expansion parameter $\beta$ (often linearly decayed $1.0 \to 0.5$) and $u \sim U(0,1)$ to sample step size $\pm \beta |\mathbf{mbest} - \mathbf{x}_i| \ln(1/u)$.
- **3. Strengths:** Fewer hyperparameters (only $\beta$, no velocity clamping $v_{\max}$); unbounded support in principle allows particles to escape local traps.
- **4. Limitations:** Heavy-tailed $\ln(1/u)$ steps frequently overshoot tight bounded domains like $[0.003, 0.025]^4$, clamping many samples against box walls and struggling to slide cleanly along diagonal curved constraints.
- **5. Computational cost:** $O(ND)$ per iteration.
- **6. Suitability for 4-D $\boldsymbol{\alpha}$ optimization:** Moderate; simplicity is attractive, but $\ln(1/u)$ boundary clamping degrades precision on narrow $\alpha \in [0.003, 0.025]$ intervals.
- **7. Existing use in watermarking:** Weighted QPSO (WQPSO) has been applied to medical image watermarking with DWT/DCT/SVD/AQIM ([`10.1201/9781003053262`](https://doi.org/10.1201/9781003053262)).
- **8. Closest existing work:** WQPSO for SVD/AQIM medical image watermarking (`10.1201/9781003053262`).

### 2.4 Bare-Bones Particle Swarm Optimization (BBPSO)
- **Reference:** Kennedy (2003), *IEEE SIS*, DOI: [`10.1109/SIS.2003.1202251`](https://doi.org/10.1109/SIS.2003.1202251).
- **1. Core working principle:** Eliminates velocity altogether, sampling coordinate $x_{i,d}^{(t+1)} \sim \mathcal{N}\!\left(\frac{p_{i,d}+g_d}{2},\, |p_{i,d}-g_d|^2\right)$ (or with 50% coordinate retention in BBExp).
- **2. Search mechanism:** Axis-aligned Gaussian sampling centered midway between personal best and global best.
- **3. Strengths:** Zero algorithmic tuning parameters; fast exploitation once `pbest` and `gbest` bracket a basin.
- **4. Limitations:** Axis-aligned variance collapses to zero whenever `pbest_i == gbest`, stalling search if diversity drops early; diagonal constraint ridges ($\alpha_{\text{LH}}+\alpha_{\text{HL}}+\alpha_{\text{HH}}$ trade-offs) are hard to traverse via purely axis-aligned independent Gaussians.
- **5. Computational cost:** $O(ND)$ per iteration.
- **6. Suitability for 4-D $\boldsymbol{\alpha}$ optimization:** Low-to-Moderate; vulnerable to collapse at $N=30$ without mutation/restart.
- **7. Existing use in watermarking:** Minimal direct adoption in DWT-SVD watermarking compared to canonical PSO/QPSO.

---

## 3. Family B: Improved Evolutionary Algorithms (Adaptive DE Variants)

### 3.1 Self-Adapting DE (`jDE`) & Strategy-Adaptive DE (`SaDE`)
- **References:** Brest et al. (2006), *IEEE TEVC*, DOI: [`10.1109/TEVC.2006.872133`](https://doi.org/10.1109/TEVC.2006.872133); Qin, Huang, & Suganthan (2009), *IEEE TEVC*, DOI: [`10.1109/TEVC.2008.927706`](https://doi.org/10.1109/TEVC.2008.927706).
- **1. Core working principle:** `jDE` assigns per-individual $(F_i, CR_i)$ refreshed randomly with probabilities $\tau_1, \tau_2 = 0.1$; `SaDE` adapts selection probabilities over 4 trial-vector mutation strategies (`rand/1/bin`, `rand-to-best/2/bin`, `rand/2/bin`, `current-to-rand/1`) using a learning period $LP=50$ generations.
- **2. Strengths / Limitations:** `jDE` adapts step sizes simply, but lacks directional `pbest` guidance; `SaDE` needs $LP$ generations to calibrate strategy probabilities — with only $39$ generations at $B=1{,}200$ NFE ($N=30$), `SaDE`'s 50-generation warm-up exceeds the entire run!
- **3. Existing watermarking use:** Self-adaptive DE has been applied directly to DWT-SVD (`Ali & Ahn, 2014`, [`10.1016/j.sigpro.2013.07.024`](https://doi.org/10.1016/j.sigpro.2013.07.024)) and RDWT-SVD (`Vali et al., 2018`, [`10.1016/j.eswa.2018.07.004`](https://doi.org/10.1016/j.eswa.2018.07.004)) watermarking.

### 3.2 `JADE`, `SHADE`, and `L-SHADE`
- **References:**
  - `JADE`: Zhang & Sanderson (2009), *IEEE TEVC*, DOI: [`10.1109/TEVC.2009.2014613`](https://doi.org/10.1109/TEVC.2009.2014613).
  - `SHADE`: Tanabe & Fukunaga (2013), *IEEE CEC*, DOI: [`10.1109/CEC.2013.6557555`](https://doi.org/10.1109/CEC.2013.6557555).
  - `L-SHADE`: Tanabe & Fukunaga (2014), *IEEE CEC*, DOI: [`10.1109/CEC.2014.6900380`](https://doi.org/10.1109/CEC.2014.6900380).
- **1. Core working principle:**
  - `JADE` introduces the greedy-yet-diverse `DE/current-to-pbest/1` mutation with an external archive $\mathcal{A}$ of recently replaced inferior solutions, sampling $F_i \sim \text{Cauchy}(\mu_F, 0.1)$ and $CR_i \sim \mathcal{N}(\mu_{CR}, 0.1)$ from single running means.
  - `SHADE` replaces single $(\mu_F, \mu_{CR})$ means with a **historical memory** $(M_F, M_{CR})$ of size $H$ updated via weighted **Lehmer means** (weighting by fitness improvement $\Delta f_k$), preventing a single noisy generation from corrupting parameter settings.
  - `L-SHADE` adds **Linear Population Size Reduction (LPSR)** from $NP_{\text{init}}$ down to $NP_{\min} = 4$ as NFEs accumulate, allocating broad diversity early and rapid sequential generations late.
- **2. Search mechanism:** Uses difference vector $\mathbf{x}_{pbest} - \mathbf{x}_i$ (directional pull toward multiple top feasible candidates) plus archive vector $\mathbf{x}_{r1} - \tilde{\mathbf{x}}_{r2}$ (maintaining rotational/non-axis-aligned spread along tilted trade-off manifolds).
- **3. Strengths:** Empirically among the top-performing continuous black-box optimizers across CEC benchmarks; scale-invariant `current-to-pbest/1` naturally aligns with curved diagonal constraint frontiers; LPSR increases total generations within a fixed NFE cap (crucial at $1{,}200$ NFE, per Piotrowski 2017 [`10.1016/j.swevo.2016.05.003`](https://doi.org/10.1016/j.swevo.2016.05.003)).
- **4. Limitations:** Standard L-SHADE has **no native constraint-handling mechanism** (relying on ad-hoc penalty weights); furthermore, aggressive population shrinkage to $NP_{\min}=4$ can starve $D=4$ diversity if feasible-boundary noise occurs across multi-image validation batches.
- **5. Computational cost:** $O(N \log N + ND)$ per generation; negligible compared to 2D DWT-SVD.
- **6. Suitability for 4-D $\boldsymbol{\alpha}$ optimization:** **Very High** — especially if upgraded with parameter-free constraint handling and DWT-SVD $L_2$-norm physics pre-screening.
- **7. Existing use in watermarking:** `SHADE` has appeared in Chinese-language transform watermarking (`SHADE-DWT-DCT-Schur`, 2026, [`10.16740/j.cnki.cn43-1421/n.20260901.002`](https://doi.org/10.16740/j.cnki.cn43-1421/n.20260901.002)), while self-adaptive DE (`Ali & Ahn 2014`, `Vali et al. 2018`) is established in DWT/RDWT-SVD. No verified study integrates **L-SHADE + orthonormal $L_2$-ball pre-projection + Deb feasibility rules** for medical principal-component DWT-SVD.

---

## 4. Family C: Hybrid Swarm–Evolutionary & Constraint-Aware Approaches

### 4.1 PSO–DE Hybrids (`DEPSO`, `DE-PSO`, `HPSO`)
- **References:** Zhang & Xie (2003), *DEPSO*, DOI: [`10.1109/ICSMC.2003.1244483`](https://doi.org/10.1109/ICSMC.2003.1244483); Pant, Thangaraj, & Abraham (2011), *DE-PSO*, DOI: [`10.1142/S179300571100192X`](https://doi.org/10.1142/S179300571100192X); Tao et al. (2012), *HPSO*, DOI: [`10.5897/IJPS11.1203`](https://doi.org/10.5897/IJPS11.1203).
- **1. Core working principle:** Alternates or probabilistically blends PSO velocity updates (`pbest/gbest` momentum) with DE mutation/crossover (`DE/rand/1` or `pbest` perturbation) to combine PSO exploitation with DE population diversity.
- **2. Search mechanism:** `DEPSO` applies DE crossover to `pbest` or current swarm positions when stagnation occurs or on alternate steps.
- **3. Strengths:** Mitigates pure-PSO premature collapse while accelerating pure `DE/rand/1`.
- **4. Limitations:** **Critical caveat:** Many PSO-DE hybrids simply concatenate two update loops, doubling parameters $(w, c_1, c_2, F, CR)$ and often hiding extra evaluations inside mutation + PSO steps if NFE accounting is careless. Without a principled division of labor or adaptive parameter control, a naive PSO-DE hybrid often underperforms a modern single-paradigm adaptive algorithm like SHADE/L-SHADE while failing Sörensen's (2015, [`10.1111/itor.12001`](https://doi.org/10.1111/itor.12001)) parsimony test.
- **5. Suitability for 4-D $\boldsymbol{\alpha}$ optimization:** Moderate — justifiable only if each component serves a distinct non-redundant structural role and strictly obeys the shared `1,200 NFE` budget.

### 4.2 Constraint-Handling Techniques (CHTs) for Quality-Constrained Watermarking
- **References:** Deb (2000), *Comput. Methods Appl. Mech. Eng.*, DOI: [`10.1016/S0045-7825(99)00389-8`](https://doi.org/10.1016/S0045-7825(99)00389-8); Takahama & Sakai (2006), *IEEE CEC*, DOI: [`10.1109/CEC.2006.1688283`](https://doi.org/10.1109/CEC.2006.1688283).
- **Key mechanism:** Deb's feasibility-first pairwise tournament eliminates penalty weight tuning: (1) any feasible solution beats any infeasible solution; (2) between two feasible solutions, higher objective wins; (3) between two infeasible solutions, lower total normalized constraint violation wins. $\epsilon$-constrained selection relaxes tolerance early ($\epsilon(t) \to 0$) so the swarm can traverse infeasible bridges to reach curved boundaries.

---

## 5. Family D: Multi-Objective Optimization

### 5.1 `NSGA-II` and `NSGA-III`
- **References:** Deb et al. (2002), *IEEE TEVC*, DOI: [`10.1109/4235.996017`](https://doi.org/10.1109/4235.996017); Deb & Jain (2014), *IEEE TEVC*, DOI: [`10.1109/TEVC.2013.2281535`](https://doi.org/10.1109/TEVC.2013.2281535).
- **1. Core working principle:** Non-dominated sorting ranks solutions into Pareto fronts $F_1, F_2, \dots$; `NSGA-II` preserves diversity via crowding distance (ideal for 2–3 objectives), while `NSGA-III` uses structured reference points for $\ge 4$ objectives (many-objective).
- **2. Strengths / Limitations:** Returns the full Imperceptibility–Robustness Pareto trade-off without weight assumptions. However, for 2–3 objectives (`PSNR/SSIM` vs. `pNC`), `NSGA-II` or `MOEA/D` is more suitable than `NSGA-III` (whose reference-plane mechanics add unnecessary complexity for $M \le 3$), and at $B=1{,}200$ NFE ($N=30$, 39 generations), Pareto genetic operators (`SBX` + polynomial mutation) explore more slowly than DE-based multi-objective search.
- **3. Existing watermarking use:** `NSGA-II` is already used in blind Shearlet+MLP (`10.1016/j.asoc.2020.107029`), RGB SVD (`10.1109/SITIS.2011.16`), and medical IWT-SVD watermarking.

### 5.2 `MOEA/D` (Decomposition) & `MOPSO`
- **References:** Zhang & Li (2007), *IEEE TEVC*, DOI: [`10.1109/TEVC.2007.892759`](https://doi.org/10.1109/TEVC.2007.892759); Coello Coello, Pulido, & Lechuga (2004), *IEEE TEVC*, DOI: [`10.1109/TEVC.2004.826067`](https://doi.org/10.1109/TEVC.2004.826067).
- **1. Core working principle:** `MOEA/D` decomposes a multi-objective problem into $N$ scalar subproblems via uniform weight vectors $\boldsymbol{\lambda}^1, \dots, \boldsymbol{\lambda}^N$ (e.g., Tchebycheff aggregation) and optimizes each subproblem collaboratively using neighboring solutions + DE/GA operators. `MOPSO` stores non-dominated leaders in an external grid repository to guide particle velocities.
- **2. Strengths / Limitations:** `MOEA/D` pairs naturally with DE trial generation and constraint-domination replacement, typically achieving better uniform boundary coverage than `MOPSO` under small populations ($N=30$). Still, spreading `1,200` NFE across $N=30$ subproblems yields shallower convergence per operating point than a single-objective solver when a single deployment configuration is ultimately needed.
- **3. Existing watermarking use:** `MOEA/D` was applied to blind image watermarking by Mun & Son (2020, [`10.1049/iet-ipr.2019.1551`](https://doi.org/10.1049/iet-ipr.2019.1551)), and `MOPSO` to medical ultrasound LWT-Hessenberg (`Kumar et al., 2023`, [`10.3390/app13137673`](https://doi.org/10.3390/app13137673)).

---

## 6. Family E: Other Relevant Methods & Methodological Benchmarks

### 6.1 `CMA-ES` (Covariance Matrix Adaptation Evolution Strategy)
- **References:** Hansen & Ostermeier (2001), *Evol. Comput.*, DOI: [`10.1162/106365601750190398`](https://doi.org/10.1162/106365601750190398); Hansen et al. (2003), DOI: [`10.1162/106365603321828970`](https://doi.org/10.1162/106365603321828970).
- **1. Core working principle:** Learns a full $D \times D$ multivariate Gaussian sampling covariance matrix $\mathbf{C}$ and cumulative step-size path $\mathbf{p}_\sigma$ using ranked $\mu$-weighted offspring selection ($\lambda = 4 + \lfloor 3 \ln D \rfloor = 8$ for $D=4$).
- **2. Strengths & Suitability for 4-D $\boldsymbol{\alpha}$:** On smooth unconstrained $D=4$ landscapes, `CMA-ES` is rotationally invariant and very sample-efficient (~150 generations at $\lambda=8$ inside $1{,}200$ NFE!).
- **3. Limitations for our problem:** Standard `CMA-ES` handles hard box/nonlinear constraints via resampling or death/adaptive penalties, which can distort covariance adaptation along curved non-convex SSIM/clipping boundaries when invalid offspring occur frequently. Still, it is a mathematically principled, metaphor-free reference solver worth recognizing against nature-inspired alternatives.

### 6.2 Caution Against Unjustified "Novel Metaphor" Algorithms
- **Reference:** Sörensen (2015), *Intl. Trans. Operational Research*, DOI: [`10.1111/itor.12001`](https://doi.org/10.1111/itor.12001).
- Bio-inspired metaphors (e.g., Firefly [`10.1007/s42452-024-06066-y`](https://doi.org/10.1007/s42452-024-06066-y)) frequently rebrand PSO- or DE-like attraction/mutation equations without solving constraint handling or low-budget sample efficiency. Following Sörensen's methodological critique, Phase 2 rejects superficial metaphor algorithms in favor of mathematically grounded, mechanism-driven optimization designs.

---

## 7. Comparative Suitability Summary for 4-D Medical DWT-SVD Optimization ($B = 1{,}200$ NFE)

| Algorithm | Family | Adaptation Mechanism | Constraint Native? | Cost Overhead | 4-D / 1,200-NFE Fit | Already Used in DWT-SVD Watermarking? |
|---|---|---|---|---|---|---|
| **Standard PSO** | Swarm | Linear $w$ decay | No (penalty) | $O(ND)$ | Low–Moderate (slow early $w$, radial collapse) | Yes ([Aslantas et al., 2008](https://doi.org/10.1109/ICME.2008.4607416); [Wang & Ji, 2022](https://doi.org/10.3390/electronics11132027)) |
| **APSO** | Swarm | State-based $(w, c_1, c_2)$ + jump | No | $O(N^2 D)$ | High (watch constraint wall states) | Related adaptive PSO ([Teoh et al., 2025](https://doi.org/10.1007/s10586-025-05581-w)) |
| **CLPSO** | Swarm | Dimension-wise peer `pbest` learning | No | $O(ND)$ | Moderate (high diversity, slow tail convergence) | Not established in medical DWT-SVD |
| **QPSO** | Swarm | Wave-function $\ln(1/u)$ sampling | No | $O(ND)$ | Moderate (overshoots tight box bounds) | Yes (WQPSO book ch., [`10.1201/9781003053262`](https://doi.org/10.1201/9781003053262)) |
| **Standard DE** | Evolutionary | Fixed `rand/1/bin` ($F, CR$) | No | $O(ND)$ | Moderate (slow $39$-gen convergence, infeasible waste) | Yes ([Cui et al., 2018](https://doi.org/10.1371/journal.pone.0196306)) |
| **JADE / SHADE** | Evolutionary | `current-to-pbest/1` + archive + $M_F, M_{CR}$ | No | $O(N\log N)$ | High | SHADE in non-medical DWT-DCT-Schur (`CNKI 2026`); SaDE in DWT-SVD ([Ali & Ahn, 2014](https://doi.org/10.1016/j.sigpro.2013.07.024)) |
| **L-SHADE** | Evolutionary | SHADE + Linear Pop Reduction | No | $O(N\log N)$ | **Very High** (if paired with CHT + $L_2$ pre-projection) | Not established for medical PC DWT-SVD |
| **DEPSO / PSO-DE** | Hybrid | Combined velocity + DE perturbation | No | $O(ND)$ | Moderate (parameter bloat risk) | Partial (`HPSO`, `DE-PSO`) |
| **NSGA-II** | Multi-Obj | Non-dominated sort + crowding | Via CDP | $O(M N^2)$ | Moderate at 1,200 NFE | Yes (Shearlet [`10.1016/j.asoc.2020.107029`](https://doi.org/10.1016/j.asoc.2020.107029), IWT-SVD) |
| **MOEA/D** | Multi-Obj | Tchebycheff subproblems + neighborhood | Via CDP/$\epsilon$ | $O(M N T_{\text{nbr}})$ | Moderate–High (best Pareto choice) | Yes (blind image [`10.1049/iet-ipr.2019.1551`](https://doi.org/10.1049/iet-ipr.2019.1551)) |
| **CMA-ES** | Evol. Strategy | Full $D\times D$ covariance adaptation | Penalty/resample | $O(D^3)$ ($D=4$ trivial) | High on unconstrained; tricky on curved hard boundaries | Minimal in watermarking |
