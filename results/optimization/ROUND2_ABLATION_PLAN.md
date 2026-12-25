# Round 2 `SFC-LSHADE` Controlled Ablation Plan

> **Status:** **Planned (Not Launched)** | **Primary Code Reference:** [sfc_lshade.py](file:///home/raghuldpr/Desktop/Research/src/optimization/sfc_lshade.py) vs. [lshade.py](file:///home/raghuldpr/Desktop/Research/src/optimization/lshade.py)  
> **Scope:** Isolate the individual contribution of each actually implemented mechanism in `SFC-LSHADE` using a small paired-seed screening study first (`1,200 NFE`, seeds `42, 43, 44`), expanding to 10 paired seeds only if screening demonstrates meaningful mechanism separation.

---

## 1. Exact Mechanism Inspection (`sfc_lshade.py` vs. `lshade.py`)

Comparing [sfc_lshade.py](file:///home/raghuldpr/Desktop/Research/src/optimization/sfc_lshade.py) against [lshade.py](file:///home/raghuldpr/Desktop/Research/src/optimization/lshade.py), `run_sfc_lshade` implements **three** independently toggleable mechanisms on top of L-SHADE (`NP_init=32 -> NP_min=8`, `H=5`, `current-to-pbest/1` with archive, weighted Lehmer mean update, midpoint bound repair):

| Mechanism Flag | Implemented Code Behavior (`sfc_lshade.py`) | Vanilla `lshade.py` Behavior (`False`) |
|---|---|---|
| **`use_l2_projection`** | Initializes `L2BallProjector` ($R_{\max}$ from Haar energy conservation, `psnr_min=38.0`, `delta_u8=0.5`) and projects initial LHS candidates + every newly generated trial vector before `tracker.evaluate(trial)`. | No analytical projection (`box bounds` via `midpoint_repair` only). |
| **`use_deb_selection`** | Uses Deb's parameter-free feasibility-first comparison (`deb_is_better`, `deb_rank_indices`) for `pbest_pool`, parent-vs-trial survival, feasibility-aware Lehmer $\Delta$ weights, and LPSR pruning. | Uses static additive penalty (`penalty_score = objective - 10 - 100*phi`) and `argsort(-pens)`. |
| **`use_adaptive_search`** | (a) Linearly decays greedy fraction `eff_p = 0.25 - 0.15 * (nfe / max_nfe)` (`0.25 -> 0.10`), and (b) injects `N(0, 0.04) * span` diversity jitter onto non-top-2 mutants when `stagnant_gens >= 5` and normalized population std `< 0.015`. | Fixed `p_best_frac = 0.20`, no stagnation jitter. |

*(Implementation note: `run_lshade` replaces equal-penalty ties `elif rec.penalty_score == pens[i]: next_pop[i] = trial`, whereas `run_sfc_lshade(..., False, False, False)` uses strict `>` (`_is_better`). Including `Abl_LSHADE_Vanilla` inside the unified `run_sfc_lshade` harness eliminates even that tiny tie-breaking difference across single-factor toggles, while `L-SHADE` seeds `42–51` provide the canonical standalone baseline.)*

---

## 2. Controlled One-Mechanism-at-a-Time Ablation Matrix

All 6 configurations execute inside the exact same `run_sfc_lshade` code path, with identical initial LHS pools (`seed`), `NP_init=32 -> NP_min=8`, `1,200 NFE` budget, `opt_images` objective, and held-out `val_images` post-evaluation (added to the `ablations` stage in [experiment_runner.py](file:///home/raghuldpr/Desktop/Research/src/optimization/experiment_runner.py)):

| Config Name (`algorithm_name`) | `use_l2_projection` | `use_deb_selection` | `use_adaptive_search` | Purpose / Mechanism Isolated |
|---|---:|---:|---:|---|
| `Abl_LSHADE_Vanilla` | `False` | `False` | `False` | Unified-harness vanilla control (static penalty, fixed $p=0.20$, no $L_2$) |
| `Abl_LSHADE_L2Only` | `True` | `False` | `False` | **+1 Mechanism:** Physics-informed $L_2$-ball projection only |
| `Abl_LSHADE_DebOnly` | `False` | `True` | `False` | **+1 Mechanism:** Deb feasibility-first selection only |
| `Abl_LSHADE_AdaptiveOnly` | `False` | `False` | `True` | **+1 Mechanism:** Dynamic $p$-best decay + stagnation jitter only |
| `Abl_LSHADE_L2_Deb` | `True` | `True` | `False` | **Pairwise core:** $L_2$ + Deb without adaptive search (isolates whether `use_adaptive_search` helps or hurts constrained core) |
| `Abl_SFC_LSHADE_Full` | `True` | `True` | `True` | Complete `SFC-LSHADE` (`algorithm_name` produces identical optimization trajectory to `SFC-LSHADE` for matching seeds) |

---

## 3. Staged Budget & Expansion Gate (Screening First)

### Stage 2A — Paired 3-Seed Ablation Screening (`1,200 NFE`, NOT Launched)
- **Seeds:** `42, 43, 44` (matching Round 1 and Round 2 seeds).
- **Workload:** `6 configs × 3 seeds = 18` runs (or `15` new runs if `Abl_SFC_LSHADE_Full` `42–44` reuses the bit-identical `SFC-LSHADE` `42–44` checkpoints; running all `6` inside the dedicated `ablations/` folder guarantees isolated provenance and takes ~`57 min` total on T4 GPU, or ~`29 min` per Colab account split `3` vs. `3` configs).
- **Primary Evaluation Signals:**
  1. **Early-budget convergence (`60, 150, 300 NFE`):** Round 1 showed `SFC-LSHADE` outpaced `L-SHADE` at `150–450 NFE` (`0.63017` vs `0.62948` at `150 NFE`) before tying at `1,200 NFE`. The screening must identify *which* mechanism drives that early acceleration (`L2Only`, `DebOnly`, or `AdaptiveOnly`).
  2. **Feasibility efficiency:** `feasibility_rate`, `eval_to_first_feasible`, `analytical_projections`.
  3. **Development & algorithm-selection partition (`val_images`):** `val_pnc_attack_mean`, `val_pnc_attack_worst`, `val_psnr_mean`, `val_ssim_mean` recomputed on the identical local CPU reference stack (`test_images` remains strictly labeled as the **exposed exploratory partition**).

### Expansion Gate to 10 Paired Seeds (`42–51`)
Only expand ablations to `45–51` (`+7` seeds/config) if the 3-seed screening satisfies at least one criterion:
1. Any single mechanism improves `150-NFE` or `300-NFE` `best_objective` consistently across all 3 seeds over `Abl_LSHADE_Vanilla` by $\ge 0.0003$ **or** increases `feasibility_rate` cleanly with zero robustness loss; **OR**
2. Removing `use_adaptive_search` (`Abl_LSHADE_L2_Deb` vs. `Abl_SFC_LSHADE_Full`) reveals a consistent improvement or regression (`|delta val_pnc_attack_mean| >= 0.001` or `|delta best_objective_150| >= 0.0003`) worth proving with 10-seed statistical power.

If all 6 ablation variants converge to the same asymptotic ridge with negligible early difference (`p_holm = 1.0` / trivial rank-biserial effect), report that null ablation finding honestly without wasting Colab compute expanding all 6 to 10 seeds.

---

## 4. Planned Execution Command (Do Not Run Until Round 2A Approved)

```bash
.venv/bin/python -m src.optimization.experiment_runner \
  --stage ablations \
  --algos Abl_LSHADE_Vanilla Abl_LSHADE_L2Only Abl_LSHADE_DebOnly Abl_LSHADE_AdaptiveOnly Abl_LSHADE_L2_Deb Abl_SFC_LSHADE_Full \
  --seeds 42 43 44 \
  --max-nfe 1200 \
  --backend auto \
  --workers 1
```
*(In Colab, split 3 configs per account into `checkpoints/ablations/` with `--drive-sync-dir /content/drive/MyDrive/Medical-Watermarking`.)*
