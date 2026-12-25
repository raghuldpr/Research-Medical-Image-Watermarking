# Next-Semester 16-Week Research & Implementation Roadmap

> **Scheduling Basis:** Adjusted for actual software dependencies and validated Step 1 CPU timing (~0.033 s/image clean; ~0.4 s/NFE with multi-attack extraction on 20 images $\implies$ ~8 min per 1,200-NFE run). All code work stays separated by phase (`baseline`, `pso`, `de`, `sfc_lshade`, `c_moead`) per `AGENTS.md`.

---

## Phase Overview & Gantt Dependencies

```text
Weeks 1-2  : Phase 1 — Attack Suite, Budget Tracker & Diagnostic Pilot Check
Weeks 3-4  : Phase 2 — Theoretical Validation & Feasibility Boundary Analysis
Weeks 5-7  : Phase 3 — Benchmark Optimizers (PSO, DE, CLPSO, Vanilla L-SHADE)
Weeks 8-10 : Phase 4 — Proposed Optimizers (SFC-LSHADE & Alt. C-MOEA/D-L2)
Weeks 11-12: Phase 5 — ChestX-ray14 Full-Scale Optimization & Unseen Attack Eval
Weeks 13-14: Phase 6 — Statistical Analysis & Post-Hoc Medical AI Preservation
Weeks 15-16: Phase 7 — BraTS/LIDC Extension Audit & Final Paper Manuscript
```

*(Note: Because Literature Review & Step 1 Baseline are already implemented and unit-tested, Weeks 1–3 shift efficiently from baseline refactoring into attack-suite validation, exact $R_{\max}$ boundary checking, and scaling-budget profiling, giving extra buffer in Weeks 11–16 for multi-seed full-dataset runs and DenseNet-121 clinical preservation audits.)*

---

## Phase 1 (Weeks 1–2): Attack Suite, Budget Wrapper & Feasibility Instrumentation
- **Objectives:** Build reproducible seen ($\mathcal{A}_{\text{train}}$) and unseen ($\mathcal{A}_{\text{test}}$) image attack modules plus unified `BudgetTracker` and constraint evaluation without modifying Step 1 baseline core logic.
- **Tasks:**
  1. Implement deterministic image attack operators (`src/attacks.py`) covering JPEG, Gaussian/S&P/Speckle noise, Median/Gaussian/Wiener/Mean filtering, in-place cropping, resizing, and Gamma/CLAHE (plus separate ECC/ORB geometric registration wrapper for Phase 5).
  2. Implement `ObjectiveEvaluator` (`src/objective.py`) caching `HostReference` SVD factors and enforcing exact `1,200 NFE` tracking.
  3. Profile CPU wall-clock time per NFE on 20 images across $\mathcal{A}_{\text{train}}$; verify memory-only evaluation without slow disk PNG writes inside optimization loops.
- **Expected Deliverables:** `src/attacks.py`, `src/objective.py`, `tests/test_attacks.py`, `tests/test_objective.py`, baseline attack benchmark CSV under `results/baseline/baseline_attacks.csv`.
- **Validation Criteria:** All attack unit tests pass; baseline `uniform_0.010` attack BER/pNC trends verify expected ordering (e.g., JPEG hits `HH` harder than `LL`); NFE counter strictly halts at `1,200`; NFE evaluation time $\le 0.5\text{ s}$ on 20 images.
- **Dependencies:** Step 1 modules (`src/embedding.py`, `src/extraction.py`, `src/metrics.py`).
- **Risks & Mitigation:** Slow `skimage` SSIM on $1024\times 1024$ images inside 1,200-NFE loops $\to$ optimize window dtype/contiguous `float64` arrays and compute SSIM once per NFE (not per attack).

## Phase 2 (Weeks 3–4): Analytical Boundary Check & Candidate Protocol Lock
- **Objectives:** Numerically verify the 0-NFE $R_{\max}$ projection margin $\delta_{\text{u8}}$, weight sensitivity profiles, and cross-validated patient-wise sampling splits.
- **Tasks:**
  1. Empirically measure $\text{PSNR}_{\text{float}} - \text{PSNR}_{\text{u8}}$ discrepancy across all 20 pilot images and extreme clipping cases (`00001057_001.png`) to lock $\delta_{\text{u8}} = 0.5\text{ dB}$ safety margin.
  2. Generate deterministic paired LHS initial populations for seeds `42..51` and save checksummed initial seeds in `results/configs/`.
  3. Prepare ChestX-ray14 official `train_val_list.txt` / `test_list.txt` rare-class-stratified split manifests (without modifying raw `data/`).
- **Expected Deliverables:** Split manifest JSONs, weight-sensitivity protocol config, locked optimizer interface spec (`BaseOptimizer`).
- **Validation Criteria:** Zero $\Pi_{L_2}$ false rejections of valid near-boundary vectors across 1,000 random feasible probes; zero patient overlap across optimization/test manifests.
- **Dependencies:** Phase 1 `ObjectiveEvaluator`.
- **Risks & Mitigation:** Overly tight $\delta_{\text{u8}}$ clipping valid boundary points $\to$ sweep $\delta_{\text{u8}} \in \{0.3, 0.5, 0.8\}\text{ dB}$ on pilot images first.

## Phase 3 (Weeks 5–7): Benchmark Optimizer Implementation (`PSO`, `DE`, `CLPSO`, Vanilla `L-SHADE`)
- **Objectives:** Implement all four established comparison optimizers in isolated modules with exact budget parity.
- **Tasks:**
  1. Implement `src/optimizers/pso.py` (Standard PSO + static penalty).
  2. Implement `src/optimizers/de.py` (`DE/rand/1/bin` + static penalty).
  3. Implement `src/optimizers/clpso.py` (Canonical CLPSO + static penalty).
  4. Implement `src/optimizers/lshade.py` (Vanilla L-SHADE + static penalty).
  5. Write unit tests verifying NFE hard-stop, seed determinism, and box-bound adherence.
- **Expected Deliverables:** Four isolated optimizer modules, unit tests (`tests/test_benchmarks.py`), pilot 5-seed runs in `results/pso/`, `results/de/`, `results/clpso/`, `results/lshade_vanilla/`.
- **Validation Criteria:** Identical initial $t=0$ fitness across paired seeds; exact `nfe == 1200`; zero NaNs or constraint leaks in logs.
- **Dependencies:** Phases 1–2.
- **Risks & Mitigation:** Subtle off-by-one NFE counting in initialization/restart $\to$ centralize all calls through `BudgetTracker` raising `BudgetExhausted` on call `1,201`.

## Phase 4 (Weeks 8–10): Proposed Optimizer (`SFC-LSHADE`) & Alternative (`C-MOEA/D-L2`)
- **Objectives:** Implement `SFC-LSHADE` and `C-MOEA/D-L2` cleanly with full trace logging (convergence history, feasibility fraction, $(F, CR)$ trajectories, Pareto archive).
- **Tasks:**
  1. Implement `src/optimizers/sfc_lshade.py` (0-NFE $\Pi_{L_2}$, Deb feasibility-first ranking & archive, weighted Lehmer $(M_F, M_{CR})$, LPSR $32 \to 8$).
  2. Implement `src/optimizers/c_moead.py` (Tchebycheff weight vectors, neighborhood mating, constrained replacement, Hypervolume tracking).
  3. Execute pilot 20-image cross-validated comparison (`results/sfc_lshade/`, `results/c_moead/`) and weight sensitivity checks `(0.35,0.35,0.30)`, `(0.25,0.25,0.50)`, `(0.15,0.15,0.70)`.
- **Expected Deliverables:** Optimizer modules, unit tests (Deb rules, $\Pi_{L_2}$ projection, Lehmer update, HV calculation), pilot ablation CSV comparing `Vanilla L-SHADE` vs `SFC-LSHADE`.
- **Validation Criteria:** Unit tests verify 100% Deb feasibility ordering and zero $\Pi_{L_2}$ NFE cost; pilot convergence curves show fewer infeasible rejections for `SFC-LSHADE` vs `Vanilla L-SHADE`.
- **Dependencies:** Phase 3 benchmark control.
- **Risks & Mitigation:** If `SFC-LSHADE` shrinks $NP \to 8$ too early on noisy validation batches $\to$ run controlled ablation on $NP_{\min} \in \{4, 8, 12\}$.

## Phase 5 (Weeks 11–12): Full Comparative Experiments & Robustness Evaluation (ChestX-ray14)
- **Objectives:** Run multi-seed comparative optimization on patient-wise ChestX-ray14 validation split (`100` patients) and evaluate converged $\boldsymbol{\alpha}^*$ on held-out test patients under all seen & unseen attacks + registration-coupled geometric test + non-reused FPP audit.
- **Tasks:**
  1. Run 10 paired seeds (`42..51`) across all 5 scalar optimizers + `C-MOEA/D-L2` at `B = 1,200 NFE`.
  2. Evaluate converged $\boldsymbol{\alpha}^*$ vectors on held-out test patients across all seen + unseen attacks ($\mathcal{A}_{\text{train}} \cup \mathcal{A}_{\text{test}}$).
  3. Run isolated registration-coupled geometric evaluation (rotation/translation + ECC/ORB registration).
  4. Run independent per-patient forged-key FPP test (`>= 1,000` independent patient–key pairs).
- **Expected Deliverables:** Complete per-image and aggregate CSVs in separate algorithm directories, convergence trajectories, Pareto front plots, FPP ROC/CI tables.
- **Validation Criteria:** Zero missing runs; test evaluation strictly separated from optimization patients; dataset SHA-256 unchanged.
- **Dependencies:** Phase 4 & user/faculty approval for downloading larger ChestX-ray14 test split.
- **Risks & Mitigation:** CPU compute time for 100 validation patients $\times$ 1,200 NFE $\to$ pre-cache `HostReference` SVDs in memory/SSD or use `N_val = 40` stratified patients during optimization and full `N_test >= 1,000` patients for held-out test evaluation.

## Phase 6 (Weeks 13–14): Statistical Validation & Post-Hoc Medical AI Preservation
- **Objectives:** Perform formal nonparametric hypothesis tests across optimizers and execute post-hoc ChestX-ray14 multi-label DenseNet-121 diagnostic evaluation.
- **Tasks:**
  1. Run Friedman + Holm–Bonferroni + paired Wilcoxon signed-rank tests across seeds and held-out test images ([Derrac et al., 2011](https://doi.org/10.1016/j.swevo.2011.02.002)).
  2. Run frozen `torchxrayvision` DenseNet-121 inference on clean vs watermarked (Baseline, PSO, DE, Vanilla L-SHADE, SFC-LSHADE) ChestX-ray14 test images; compute 14-class macro-AUROC, per-class $\Delta\text{AUROC}$ (with patient-clustered bootstrap 95% CIs), and prediction probability drift.
  3. Inspect whether high-strength `LL` or robustness-optimized $\boldsymbol{\alpha}^*$ causes meaningful probability/AUROC drift; decide empirically whether in-loop clinical constraint is justified.
- **Expected Deliverables:** Statistical significance tables, AUROC & probability-drift report, decision note on clinical penalty necessity.
- **Validation Criteria:** Exact p-values, effect sizes, and bootstrap CIs reported honestly regardless of whether drift is zero or significant.
- **Dependencies:** Phase 5 converged test watermarked outputs.
- **Risks & Mitigation:** Rare `Hernia` test instability $\to$ ensure rare-class-stratified test inclusion and report per-class CIs transparently without fabricated power claims.

## Phase 7 (Weeks 15–16): Multi-Modality Feasibility Audit (BraTS & LIDC-IDRI) & Paper Preparation
- **Objectives:** Adapt scaling/dynamic-range preprocessing for BraTS MRI (`240x240` / padded) and LIDC-IDRI CT (`uint16`/HU), execute pilot cross-modality optimization transfer check, and assemble manuscript drafts under `paper/`.
- **Tasks:**
  1. Design and test dynamic-range-invariant normalization for 16-bit CT / float MRI (`BraTS` MONAI DSC/HD95 pilot; `LIDC-IDRI` DSC/CPM pilot) pending dataset download approval.
  2. Consolidate all verified tables, publication-grade plots, and literature citations (`references.bib`) into manuscript sections under `paper/`.
  3. Run complete repository audit (`pytest`, `ruff`, reproducibility rerun from fixed seed).
- **Expected Deliverables:** Cross-modality adaptation report, complete reproducible code & `results/` archive, draft research manuscript in `paper/`.
- **Validation Criteria:** All numbers in `paper/` traceable directly to CSV/JSON logs in `results/`; all DOIs verified.
- **Dependencies:** Phase 6 completion + dataset availability (`data/brats/`, `data/lidc/`).
- **Risks & Mitigation:** BraTS/LIDC download or CPU segmentation latency $\to$ decouple ChestX-ray14 core paper completion from multi-modality follow-up if compute/storage is constrained.
