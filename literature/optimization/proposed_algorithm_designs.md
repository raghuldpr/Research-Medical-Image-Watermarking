# Candidate Optimization Algorithm Designs for 4-D Medical DWT-SVD Watermarking

> **Design Principle:** Rather than renaming existing optimizers or stacking PSO and DE without justification, each candidate below introduces identifiable algorithmic mechanisms tailored specifically to the verified mathematical properties of our 4-D Haar PC-SVD problem under a strict $B = 1{,}200$ NFE budget. All three candidates remain design proposals until implemented and empirically validated in Step 2.

---

## Candidate 1: Physics-Informed Feasibility-Constrained L-SHADE (`SFC-LSHADE`)

### 1. Proposed Name
**Sensitivity- and Physics-Informed Feasibility-Constrained L-SHADE (`SFC-LSHADE`)**

### 2. Research Motivation
Standard L-SHADE ([Tanabe & Fukunaga, 2014](https://doi.org/10.1109/CEC.2014.6900380)) excels in unconstrained low-dimensional continuous benchmarks via history-based $(F, CR)$ adaptation and linear population size reduction (LPSR), but wastes scarce NFEs on PSNR-infeasible hypercube corners and lacks parameter-free constraint handling for the curved `SSIM >= 0.90` boundary. Our baseline proof showed that pre-quantization MSE is strictly isotropic in $\|\boldsymbol{\alpha}\|_2^2$ ($\text{PSNR}_{\text{float}} = 10\log_{10}(255^2 / (c_0 \|\boldsymbol{\alpha}\|_2^2))$). Exploiting this exact closed-form identity **before** image evaluation lets us constrain search vectors to the PSNR-safe radial region at **zero NFE cost**, freeing L-SHADE's budget to refine asymmetric `[LL, LH, HL, HH]` ratios along the nonlinear SSIM–robustness frontier via Deb's feasibility rules.

### 3. Mathematical Formulation
- **Analytical 0-NFE $L_2$-Ball Radius:** Let $c_0 = \|W_{\text{exp}}\|_F^2 / N_{\text{pix}}$ (constant for a given payload and image dimensions). Target minimum float PSNR $P_{\text{cap}} = \text{PSNR}_{\min} - \delta_{\text{u8}}$ (with safety slack $\delta_{\text{u8}} = 0.5\text{ dB}$, i.e., allowing `37.5 dB` float since `uint8` rounding/clipping can vary PSNR by $\sim \pm 0.3\text{ dB}$). Then:
  $$R_{\max} = \sqrt{\frac{255^2}{c_0 \cdot 10^{P_{\text{cap}}/10}}}$$
  Any trial vector $\mathbf{u}$ with $\|\mathbf{u}\|_2 > R_{\max}$ is radially projected **prior to fitness evaluation**:
  $$\Pi_{L_2}(\mathbf{u}) = \begin{cases} \mathbf{u}, & \|\mathbf{u}\|_2 \le R_{\max} \\ \operatorname{clip}\!\left(\frac{R_{\max}}{\|\mathbf{u}\|_2}\mathbf{u},\; \boldsymbol{\alpha}_{\min},\; \boldsymbol{\alpha}_{\max}\right), & \|\mathbf{u}\|_2 > R_{\max} \end{cases}$$
- **Constraint Violation Function:** Evaluated strictly on realistic `uint8` outputs across the validation batch:
  $$\phi(\boldsymbol{\alpha}) = \max\!\left(0,\, \frac{38.0 - \overline{\text{PSNR}}_{\text{u8}}(\boldsymbol{\alpha})}{38.0}\right) + \max\!\left(0,\, \frac{0.90 - \overline{\text{SSIM}}_{\text{u8}}(\boldsymbol{\alpha})}{0.10}\right)$$
- **Feasibility-First Deb Selection:** Individual $\mathbf{u}_i$ replaces $\mathbf{x}_i$ iff $(\phi(\mathbf{u}_i) = 0 \land \phi(\mathbf{x}_i) > 0)$, or $(\phi(\mathbf{u}_i) = \phi(\mathbf{x}_i) = 0 \land J(\mathbf{u}_i) > J(\mathbf{x}_i))$, or $(\phi(\mathbf{u}_i) > 0 \land \phi(\mathbf{x}_i) > 0 \land \phi(\mathbf{u}_i) < \phi(\mathbf{x}_i))$.

### 4. Detailed Algorithmic Workflow
1. Compute $c_0$ and $R_{\max}$ once from `payload.w_exp` (0 image evaluations).
2. Initialize population $P^{(0)}$ of size $NP_{\text{init}} = 32$ using Latin Hypercube / Halton stratified sampling inside $[\boldsymbol{\alpha}_{\min}, \boldsymbol{\alpha}_{\max}]$, apply $\Pi_{L_2}$, evaluate (`32 NFE`), initialize memory $M_F = 0.5, M_{CR} = 0.5$ of size $H = 5$, archive $\mathcal{A} = \emptyset$.
3. While `nfe < 1200`:
   - Determine current $NP$ linearly from $32 \to NP_{\min} = 8$ using `nfe / 1200`.
   - Rank population by Deb's feasibility-first order (all feasible ranked by $J$ descending; infeasible appended ranked by $\phi$ ascending) so `pbest` pool is always drawn preferentially from feasible elites (or least-violating if none feasible yet).
   - For each $i \in \{1 \dots NP\}$ (while `nfe < 1200`): sample memory slot $r_i \in \{1\dots H\}$, generate $F_i \sim \text{Cauchy}(M_{F,r_i}, 0.1)$ and $CR_i \sim \mathcal{N}(M_{CR,r_i}, 0.1)$, apply `DE/current-to-pbest/1/bin` with archive $\mathcal{A}$, apply box clip + 0-NFE $\Pi_{L_2}$ projection, evaluate `u_i` (`nfe += 1`).
   - Apply Deb selection; push replaced parents to $\mathcal{A}$ and record successful $(F_i, CR_i, \Delta J_i)$ (or $\Delta \phi_i$ if both infeasible).
   - Update $(M_F, M_{CR})$ using weighted Lehmer mean; shrink $P$ and $\mathcal{A}$ to target $NP$ for next generation.

### 5. Pseudocode
```text
Algorithm 1: SFC-LSHADE(N_init=32, N_min=8, B_max=1200, H=5, p=0.2)
1. Compute R_max analytically from ||W_exp||_F^2 and P_cap = 37.5 dB  [0 NFE]
2. Sample P of N_init vectors via stratified LHS in [alpha_min, alpha_max]; apply Pi_L2
3. Evaluate (J, phi) for each x in P; nfe <- N_init; M_F <- [0.5]*H; M_CR <- [0.5]*H; A <- empty
4. while nfe < B_max:
5.   Sort P using Deb feasibility-first rule (feasible by J desc, then infeasible by phi asc)
6.   S_F <- empty; S_CR <- empty; weights <- empty
7.   for i = 1 to |P| while nfe < B_max:
8.     r <- RandInt(1, H); F_i <- SampleCauchyPos(M_F[r], 0.1); CR_i <- Clip(Normal(M_CR[r], 0.1), 0, 1)
9.     Select x_pbest uniformly from top max(2, ceil(p * |P|)) of sorted P
10.    Select distinct x_r1 from P and x_r2 from P union A
11.    v_i <- x_i + F_i * (x_pbest - x_i) + F_i * (x_r1 - x_r2)
12.    u_i <- BinomialCrossover(x_i, v_i, CR_i) with midpoint repair on box violations
13.    u_i <- Pi_L2(u_i)                                           [0 NFE pre-projection!]
14.    (J_u, phi_u) <- EvaluateFitness(u_i); nfe <- nfe + 1
15.    if DebBetter((J_u, phi_u), (J_i, phi_i)):
16.      Record (F_i, CR_i, Delta_score); A.append(x_i); x_i <- u_i
17.  Update M_F[k], M_CR[k] via weighted Lehmer mean if S_F non-empty; k <- (k mod H) + 1
18.  N_next <- max(N_min, round((N_min - N_init) * (nfe / B_max) + N_init))
19.  Keep top N_next from sorted P; trim A to size N_next
20. Return best feasible (or min-phi) x* in P
```

### 6. Population Initialization
Stratified Latin Hypercube Sampling (LHS) across `[alpha_min, alpha_max]^4` passed through $\Pi_{L_2}$, guaranteeing uniform coordinate coverage without clustering in infeasible corners.

### 7. Parameter Adaptation Mechanism
Historical memory size $H=5$, weighted Lehmer mean for $M_F$ and weighted arithmetic/Lehmer mean for $M_{CR}$, with $CR_i = 0$ sentinel handling if no coordinate updated (`F_i` regenerated if $\le 0$, truncated at `1.0`). Linear population reduction $32 \to 8$ gives **~62 generations** inside `1,200 NFE` vs. `39` for fixed `NP=30`.

### 8. Constraint-Handling Mechanism
Two-stage: (i) **exact analytical 0-NFE $\Pi_{L_2}$ projection** eliminates gross MSE/PSNR overshoot; (ii) **Deb's parameter-free feasibility-first selection** enforces empirical `PSNR_u8 >= 38.0 dB` and anisotropic `SSIM_u8 >= 0.90` without tuning penalty constants.

### 9. Stopping Criteria
Hard stop at `nfe == 1200` (exact budget parity).

### 10. Computational Complexity
Algorithmic overhead per generation: $O(NP \log NP + NP \cdot D) \ll 10^{-4}\text{ s}$, negligible compared to image evaluation (~0.4 s/NFE). Total runtime ~7–9 minutes per run on 20 images with attack suite.

### 11. Expected Advantages
Eliminates ~30–50% infeasible waste; gains ~23 extra generations via LPSR; zero penalty-weight tuning; invariant to anisotropic scaling between `LL` and detail bands via difference vectors.

### 12. Potential Disadvantages
If $P_{\text{cap}}$ is set too conservatively (e.g., $38.5\text{ dB}$), $\Pi_{L_2}$ could clip a valid boundary solution whose `uint8` rounding raises PSNR slightly; if $NP_{\min}=8$ shrinks too aggressively, late diversity drops if validation attack noise causes tiny tie fluctuations.

### 13. Experimental Validation Requirements
Must prove statistically significant gain (Wilcoxon signed-rank across runs/images) over **both** canonical DE (`DE/rand/1/bin`) and **Vanilla L-SHADE** (ablation isolating $\Pi_{L_2}$ + Deb rules).

---

## Candidate 2: Sub-Band-Stratified Feasibility-Constrained CLPSO (`SS-CLPSO`)

### 1. Proposed Name
**Sub-Band-Stratified Feasibility-Constrained Comprehensive Learning PSO (`SS-CLPSO`)**

### 2. Research Motivation
Standard PSO collapses angular diversity across `[LL, LH, HL, HH]` by pulling every particle toward a single scalar `gbest`. Conversely, canonical CLPSO ([Liang et al., 2006](https://doi.org/10.1109/TEVC.2005.857610)) preserves coordinate diversity via dimension-level exemplar learning, but converges too slowly in a 39-iteration budget and can have infeasible trials corrupt `pbest` under weak penalties. `SS-CLPSO` adapts CLPSO specifically for short-horizon constrained 4-D sub-band tuning.

### 3. Mathematical Formulation
For particle $i \in \{1 \dots N\}$ and sub-band coordinate $k \in \{1, 2, 3, 4\}$ (`LL, LH, HL, HH`), velocity update is:
$$v_{i,k}^{(t+1)} = w(t)\, v_{i,k}^{(t)} + c\, r_{i,k}^{(t)} \left(\text{pbest}_{f_i(k), k}^{(t)} - \alpha_{i,k}^{(t)}\right)$$
where exemplar index $f_i(k)$ is chosen via binary tournament between two peers' `pbest` solutions (ranked via Deb's feasibility order) with probability $P_{c_i}$, or defaults to $i$ with probability $1 - P_{c_i}$. After position step $\tilde{\mathbf{x}}_i = \boldsymbol{\alpha}_i + \mathbf{v}_i$, apply box clamping + 0-NFE $\Pi_{L_2}(\tilde{\mathbf{x}}_i)$ **and** adjust velocity consistently ($\mathbf{v}_i \leftarrow \boldsymbol{\alpha}_i^{(t+1)} - \boldsymbol{\alpha}_i^{(t)}$) to avoid phantom momentum.

### 4. Detailed Algorithmic Workflow
1. Compute $R_{\max}$ analytically (0 NFE).
2. Initialize $N=30$ LHS positions + zero/small velocities, apply $\Pi_{L_2}$, evaluate (`30 NFE`), initialize `pbest_i`.
3. Assign ranked learning probabilities $P_{c_i} = 0.05 + 0.45 \frac{\exp(10(i-1)/(N-1)) - 1}{\exp(10)-1}$.
4. Over $t = 1 \dots 39$:
   - Linearly decay inertia $w(t)$ aggressively from $0.75 \to 0.30$ (calibrated for $T=39$ rather than $T=100$), $c = 1.49445$.
   - For the top 20% feasible particles in the final 25% of budget (`t >= 30`), switch exemplar bias toward top feasible elite coordinates (`elitist CLPSO tail`) to accelerate boundary convergence.
   - Update positions, apply $\Pi_{L_2}$, evaluate (`nfe += 1`), and update `pbest_i` strictly using **Deb's feasibility rules**.
   - Reassign exemplars for any particle stagnant for $m_g = 3$ iterations (reduced from standard $m_g=7$ for short $39$-iteration horizon).

### 5. Pseudocode
```text
Algorithm 2: SS-CLPSO(N=30, B_max=1200, m_g=3, c=1.49445)
1. Compute R_max analytically [0 NFE]; sample P via LHS + Pi_L2; evaluate P -> pbest[1..N]; nfe <- N
2. Assign Pc[i] across i=1..N; assign initial exemplars f_i[1..4]; stagnate[1..N] <- 0
3. t <- 0; T_est <- (B_max - N) / N
4. while nfe < B_max:
5.   t <- t + 1; w <- 0.75 - 0.45 * min(1.0, t / T_est)
6.   for i = 1 to N while nfe < B_max:
7.     if stagnate[i] >= m_g: ReassignExemplars(i, Pc[i], pbest using Deb rank); stagnate[i] <- 0
8.     for k = 1..4:
9.       target_k <- pbest[f_i[k]][k]  (in last 25% of budget, mix elite coordinate with prob 0.5)
10.      v[i][k] <- Clip(w * v[i][k] + c * Rand(0,1) * (target_k - x[i][k]), -v_max[k], v_max[k])
11.    x_new <- Pi_L2(BoxClip(x[i] + v[i]))                      [0 NFE]
12.    v[i] <- x_new - x[i]; x[i] <- x_new
13.    EvaluateFitness(x[i]); nfe <- nfe + 1
14.    if DebBetter(x[i], pbest[i]): pbest[i] <- x[i]; stagnate[i] <- 0
15.    else: stagnate[i] <- stagnate[i] + 1
16. Return Deb-best solution across pbest[1..N]
```

### 6. Population Initialization
Stratified LHS in $[\boldsymbol{\alpha}_{\min}, \boldsymbol{\alpha}_{\max}]$ with $\Pi_{L_2}$ projection (`30 NFE`).

### 7. Parameter Adaptation Mechanism
Schedule-calibrated $w: 0.75 \to 0.30$ for $T \approx 39$, short refresh gap $m_g = 3$, heterogeneous per-particle $P_{c_i}$, and late-stage 50% elite exemplar mixing in the final 10 iterations.

### 8. Constraint-Handling Mechanism
0-NFE $\Pi_{L_2}$ pre-projection + Deb's feasibility-first `pbest` acceptance + tournament selection only among Deb-ranked exemplars.

### 9. Stopping Criteria
Hard stop at `nfe == 1200`.

### 10. Computational Complexity
$O(ND)$ algorithmic overhead per iteration; identical evaluation cost to Standard PSO ($1{,}200$ NFE).

### 11. Expected Advantages
Strong coordinate-level diversity (`LL` vs `LH/HL/HH` combinations) without premature `gbest` collapse; cleaner swarm alternative to `DE`.

### 12. Potential Disadvantages
Still restricted to $39$ generations at fixed $N=30$ unless population reduction is added; coordinate-wise independent exemplar recombination may lag behind full-vector `current-to-pbest/1` when traversing tilted diagonal ridges ($\alpha_{\text{HL}} \uparrow$ paired with $\alpha_{\text{LL}} \downarrow$).

### 13. Experimental Validation Requirements
Benchmark against Standard PSO and Canonical CLPSO (with penalty) at equal `1,200 NFE` across 5 seeds.

---

## Candidate 3: Constrained Pareto Decomposition (`C-MOEA/D-L2`)

### 1. Proposed Name
**Physics-Projected Constrained Multi-Objective Evolutionary Algorithm Based on Decomposition (`C-MOEA/D-L2`)**

### 2. Research Motivation
Single-objective weighted sums $(w_1, w_2, w_3)$ bake in subjective trade-offs between host image quality and attack recovery. In clinical watermarking, one deployment (e.g., primary diagnostic PACS archiving) may prefer `SSIM >= 0.95`, whereas another (telemedicine transmission over lossy channels) prioritizes maximal attack survival down to `SSIM = 0.90`. Decomposition-based multi-objective search ([Zhang & Li, 2007](https://doi.org/10.1109/TEVC.2007.892759)) returns a discrete approximation of the entire **Quality–Robustness Pareto Front** in one run.

### 3. Mathematical Formulation
Minimize simultaneously two normalized competing objectives subject to hard feasibility constraints:
$$\min_{\boldsymbol{\alpha} \in \Omega} \mathbf{F}(\boldsymbol{\alpha}) = \begin{bmatrix} f_{\text{dist}}(\boldsymbol{\alpha}) \\ f_{\text{loss}}(\boldsymbol{\alpha}) \end{bmatrix} = \begin{bmatrix} 1 - \frac{1}{2}\!\left(\widetilde{\text{PSNR}}(\boldsymbol{\alpha}) + \overline{\text{SSIM}}(\boldsymbol{\alpha})\right) \\ 1 - \overline{\text{pNC}}_{A_{\text{train}}}(\boldsymbol{\alpha}) \end{bmatrix}$$
subject to $\overline{\text{PSNR}}_{\text{u8}}(\boldsymbol{\alpha}) \ge 38.0\text{ dB}$ and $\overline{\text{SSIM}}_{\text{u8}}(\boldsymbol{\alpha}) \ge 0.90$.
Using $N=30$ evenly distributed weight vectors $\boldsymbol{\lambda}^j = (\lambda_1^j, \lambda_2^j)$, each subproblem minimizes the Constrained Augmented Tchebycheff function:
$$g^{\text{te}}(\boldsymbol{\alpha} \mid \boldsymbol{\lambda}^j, \mathbf{z}^*) = \max_{m \in \{1,2\}} \lambda_m^j \left|f_m(\boldsymbol{\alpha}) - z_m^*\right| + 10^{-3} \sum_{m=1}^{2}\left|f_m(\boldsymbol{\alpha}) - z_m^*\right|$$
with constraint-domination replacement (feasible replaces infeasible; feasible replaces feasible if $g^{\text{te}}$ improves; infeasible replaces infeasible if $\phi$ decreases).

### 4. Detailed Algorithmic Workflow
1. Compute $R_{\max}$ analytically (0 NFE); construct $N=30$ uniform weight vectors $\boldsymbol{\lambda}^j = ((j-1)/(N-1),\, 1 - (j-1)/(N-1))$ and $T_{\text{nbr}} = 6$ closest Euclidean neighbors $B(j)$.
2. Initialize $N=30$ LHS solutions with $\Pi_{L_2}$, evaluate (`30 NFE`), initialize ideal point $\mathbf{z}^*$ from feasible (or least-violating) individuals.
3. For each generation ($t = 1\dots 39$) and each subproblem $j = 1\dots 30$:
   - With probability $0.9$, select mating pool from neighborhood $B(j)$, else full population $P$.
   - Apply **DE/rand/1** ($F=0.5$) + polynomial mutation ($\eta_m = 20, p_m = 1/4$) + $\Pi_{L_2}$ projection (`0 NFE`), evaluate (`nfe += 1`).
   - Update ideal point $\mathbf{z}^*$ and update up to $n_r = 2$ neighbors in $B(j)$ via Constrained Tchebycheff comparison.
4. Maintain an external unbounded feasible non-dominated archive `EP` (`0` extra NFE) and output both `EP` and knee-point / constraint-tier representatives (`SSIM >= 0.95` knee and `SSIM >= 0.90` knee).

### 5. Pseudocode
```text
Algorithm 3: C-MOEA/D-L2(N=30, B_max=1200, T_nbr=6, n_r=2, delta=0.9)
1. Compute R_max [0 NFE]; build weight vectors lambda[1..N] and neighbor sets B[1..N]
2. Sample P[1..N] via LHS + Pi_L2; Evaluate (f_dist, f_loss, phi) [30 NFE]; update z* and EP
3. while nfe < B_max:
4.   for j = 1 to N while nfe < B_max:
5.     Pool <- B[j] if Rand() < delta else {1..N}
6.     Generate y via DE/rand/1 (from Pool) + PolyMutation; y <- Pi_L2(BoxClip(y)) [0 NFE]
7.     Evaluate (f_dist(y), f_loss(y), phi(y)); nfe <- nfe + 1
8.     Update z* = min(z*, F(y)) if feasible (or update feasible archive EP)
9.     replaced <- 0
10.    for k in Shuffled(B[j]):
11.      if ConstrainedTchebycheffBetter(y, P[k], lambda[k], z*):
12.        P[k] <- y; replaced <- replaced + 1
13.        if replaced >= n_r: break
14. Return feasible Pareto archive EP (plus knee solution for single-point checks)
```

### 6. Population Initialization
Stratified LHS in $[\boldsymbol{\alpha}_{\min}, \boldsymbol{\alpha}_{\max}]$ with $\Pi_{L_2}$ projection (`30 NFE`).

### 7. Parameter Adaptation Mechanism
Neighborhood mating ($\delta=0.9, T_{\text{nbr}}=6$) provides implicit local parameter/direction adaptation across the Pareto curve without centralized scalarization weights; ideal point $\mathbf{z}^*$ dynamically normalizes ranges.

### 8. Constraint-Handling Mechanism
0-NFE $\Pi_{L_2}$ pre-projection + Constrained Tchebycheff replacement (feasible strictly dominates infeasible; among infeasible, lower $\phi$ wins; among feasible, lower Tchebycheff value wins).

### 9. Stopping Criteria
Hard stop at `nfe == 1200`.

### 10. Computational Complexity
$O(N \cdot T_{\text{nbr}} \cdot M)$ per generation (~180 vector operations); total runtime identical (~`1,200 NFE`).

### 11. Expected Advantages
Eliminates arbitrary $(w_1, w_2, w_3)$ weights; reveals the full non-convex Imperceptibility–Robustness frontier (`Hypervolume`) in a single run; enables seamless clinical vs archival threshold selection.

### 12. Potential Disadvantages
Splits `1,200 NFE` across $N=30$ subproblems, giving shallower exploitation at any single target operating point than `SFC-LSHADE`; harder to integrate cleanly if downstream clinical AI metrics are added later (requires selecting representative Pareto knees for expensive clinical inference).

### 13. Experimental Validation Requirements
Evaluate via **Hypervolume (HV)** (above nadir reference point inside $\mathcal{F}$), **Spacing**, feasible front coverage, and knee-point comparison against single-objective optimizers at equal `1,200 NFE` ([Zitzler & Thiele, 1999](https://doi.org/10.1109/4235.797969)).
