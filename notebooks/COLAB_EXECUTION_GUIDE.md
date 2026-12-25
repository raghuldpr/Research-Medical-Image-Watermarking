# Google Colab Execution & Recovery Guide

This guide documents how to run Stage 2 (`1,200 NFE` × 10 paired seeds `42..51`), mechanism ablations, and results synchronization safely inside temporary Google Colab sessions.

---

## 1. Execution Principles

- **Local `/content/` Compute, Drive Persistence:** Dataset images are extracted once per session into `/content/Research/data/` for fast local I/O. Checkpoints (`*.json`, `mid_*.json`) and merged CSVs are written atomically (`tmp` + `fsync` + `os.replace`) and mirrored immediately to `MyDrive/Medical-Watermarking/checkpoints/` and `MyDrive/Medical-Watermarking/results/`.
- **Automatic Backend Selection:** Section 9 runs `src/benchmark_hardware.py` to compare `ObjectiveEvaluator` (CPU) against `GpuObjectiveEvaluator` (CUDA T4) on your assigned hardware. Keep `BACKEND = "auto"` (or set `"gpu"` / `"cpu"` explicitly based on the measured benchmark).
- **No Unbounded Runs:** The notebook defaults strictly to the configured Stage 2 task (`SFC-LSHADE`, seeds `42–45`, `1,200 NFE`, `task-293` reference) rather than auto-launching all 15 configurations simultaneously.

---

## 2. Recommended Stage 2 Execution Order in Colab

1. **Validate First (Sections 6–9):**
   - Confirm `T4` GPU is detected and `torch.cuda.is_available() == True`.
   - Confirm all 20 pilot PNG SHA-256 checksums pass.
   - Review the measured CPU vs. T4 GPU benchmark table (`max_abs_objective_diff`, `speedup_vs_cpu`, VRAM usage).
   - Run the unit-test parity check (`pytest tests/test_optimizers.py tests/test_optimization_infra.py`).

2. **Reproduce & Complete Initial Stage 2 Task (`task-293`):**
   - Run Section 11 with:
     - `ALGORITHMS = ["SFC-LSHADE"]`
     - `SEEDS = [42, 43, 44, 45]`
     - `MAX_NFE = 1200`
     - `CHECKPOINT_FREQ = 100`
   - Every `100` NFEs, `mid_SFC-LSHADE_seed<seed>.json` saves population, `(M_F, M_CR)`, archive, RNG state, and `BudgetTracker` history atomically.
   - When a seed finishes `1,200` NFE, `SFC-LSHADE_seed<seed>.json` is written atomically and copied to Drive.

3. **Continue Remaining Seeds & Algorithms in Safe Batches:**
   Update `ALGORITHMS` and `SEEDS` in Section 10 and re-run Sections 11–13:
   - `SFC-LSHADE`, seeds `[46, 47, 48, 49, 50, 51]`
   - `L-SHADE`, seeds `[42..51]` (strict ablation control)
   - `PSO`, `DE`, `JADE`, `CLPSO`, `CMA-ES`
   - `NSGA-II`, `MOEA/D`, `MOPSO`, `C-MOEA/D-L2`
   - `Constrained-BO`, `AttackAware-SFC-LSHADE`

4. **Ablation Studies & Decoder Fusion:**
   - Switch `STAGE = "ablations"` for the 14 ablation configs (seeds `42–46` at `1,200` NFE).
   - Run `STAGE = "fusion"` and `STAGE = "analyze"` once all Stage 2 runs are merged.

---

## 3. Resuming After a Colab Timeout or Disconnect

If your Colab session disconnects:
1. Reconnect and re-run **Sections 1–5** (mount Drive, clone repo, install dependencies, extract dataset).
2. Run **Section 11** with the exact same `ALGORITHMS` and `SEEDS`:
   - Completed seeds in `MyDrive/Medical-Watermarking/checkpoints/full/` are restored and **skipped** automatically (never overwritten).
   - Any interrupted `SFC-LSHADE` seed with a `mid_*.json` checkpoint resumes from its last saved `NFE`, RNG state, and population with **zero duplicate evaluations**.
3. Run **Section 13** to merge all checkpoints into duplicate-free CSVs in `MyDrive/Medical-Watermarking/results/full/`.

---

## 4. Bringing Results Back to Local Repository

Download `MyDrive/Medical-Watermarking/results/full/` and `checkpoints/full/` back into `/home/raghuldpr/Desktop/Research/results/optimization/full/`, then run locally:

```bash
.venv/bin/python -m src.optimization.experiment_runner --stage fusion
.venv/bin/python -m src.optimization.experiment_runner --stage analyze
```
