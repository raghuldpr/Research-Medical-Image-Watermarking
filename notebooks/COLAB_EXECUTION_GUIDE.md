# Google Colab Execution & Recovery Guide

This guide documents how to run **Stage 2 Round 2 (`1,200 NFE`, paired seeds `42..51`)**, controlled `SFC-LSHADE` mechanism ablations, and results synchronization safely inside temporary Google Colab sessions.

---

## 1. Execution & Hardware Principles (CUDA vs. CPU Reality)

- **Local `/content/` Compute, Drive Persistence:** Dataset images are extracted once per session into `/content/Research/data/` (`SHA-256` verified). Checkpoints (`*.json`, `mid_*.json`) and merged CSVs are written atomically and mirrored immediately to `MyDrive/Medical-Watermarking/<account_id>/checkpoints/` and `results/`.
- **What Actually Runs on CUDA (`GpuObjectiveEvaluator`, [gpu_backend.py](file:///home/raghuldpr/Desktop/Research/src/gpu_backend.py)):**
  - **Runs on T4 CUDA (`float32`):** Batched `1024×1024` watermark embedding, uint8 rounding/clipping, PSNR & SSIM (`avg_pool2d`), `6/8` optimization training attacks (`gaussian_noise_002`, `salt_pepper_01`, `gaussian_blur_08`, `median_3x3`, `resize_050`, `crop_center_10`), 1-level Haar slicing, `torch.einsum` extraction projections, and batched `pNC`/`uNC`/`BER`.
  - **Measured T4 Hybrid Speedup ([hardware_benchmark_account_1.json](file:///home/raghuldpr/Desktop/Research/results/optimization/full/account_1/results/hardware_benchmark_account_1.json)):** `0.1512 s/NFE` GPU vs. `0.5485 s/NFE` Colab 2-vCPU (`3.627×` speedup, `642.16 MB` peak VRAM, `max_abs_objective_diff = 0.00041`). Note: on a CUDA-less multi-core local laptop, PyTorch CPU is slower (`1.101 s/NFE`) than NumPy/OpenCV CPU (`0.287 s/NFE`), so keep `BACKEND = "auto"` (GPU on T4, CPU locally).
- **What Remains on CPU Even Inside a Colab T4 Session:**
  1. Host `precompute_host_svd` (`np.linalg.svd`) and PyWavelets `haar_idwt2` at startup (`torch_cuda_svd` is `2.15×` slower at `6.87s` vs `3.20s` NumPy).
  2. `2/8` optimization attacks (`jpeg_qf70`, `jpeg_qf50` via OpenCV `libjpeg-turbo` in a CPU `ThreadPoolExecutor`).
  3. Optimizer state updates (`CMA-ES`, `PSO`, `SFC-LSHADE`, `L-SHADE`, `C-MOEA/D-L2`, `MOEA/D`).
  4. All post-run evaluation on `val_images` and `test_images` (`_evaluate_split_streaming`). Because OpenBLAS/LAPACK versions differ slightly between Colab and local Linux on degenerate image borders, final paper tables must run `--stage round1_report --recompute-eval` locally on the unified CPU reference stack.

---

## 2. Round 2 Pre-Launch Manifests (`44` New Runs, `16` Reused)

Update `ACCOUNT_CONFIG_PATH` in **Section 10** of [colab_stage2_runner.ipynb](file:///home/raghuldpr/Desktop/Research/notebooks/colab_stage2_runner.ipynb):

1. **Account 1 (`notebooks/configs/colab_account_1.json` — `21` runs, ~`67 min` + setup on T4):**
   - `CMA-ES`: seeds `45–51` (`7` runs; reuses `42–44`)
   - `L-SHADE`: seeds `45–51` (`7` runs; reuses `42–44`)
   - `C-MOEA/D-L2`: seeds `45–51` (`7` runs; reuses `42–44`)
2. **Account 2 (`notebooks/configs/colab_account_2.json` — `23` runs, ~`74 min` + setup on T4):**
   - `PSO`: seeds `45–51` (`7` runs; reuses `42–44`)
   - `SFC-LSHADE`: seeds `46–51` (`6` runs; reuses verified `42–45`)
   - `MOEA/D`: seeds `42–51` (`10` runs; had only `300-NFE` screening runs)

Both accounts use per-algorithm `"run_specs"` (no duplicate or overwritten seeds) and isolated Drive folders (`account_1/` vs. `account_2/`). After Round 2 finishes, run the staged 3-seed `SFC-LSHADE` ablation screening (`6 configs × seeds 42–44 = 18 runs`, ~`57 min` total) documented in [ROUND2_ABLATION_PLAN.md](file:///home/raghuldpr/Desktop/Research/results/optimization/ROUND2_ABLATION_PLAN.md).

---

## 3. Resuming After a Colab Timeout or Disconnect

If a Colab session disconnects:
1. Reconnect (`T4 GPU`) and re-run **Sections 1–6** (`hw` detection, Drive mount, repo clone, deps, dataset SHA-256 verification).
2. Re-run **Section 10** (`ACCOUNT_CONFIG_PATH`) and **Section 11 — Cell 2**:
   - Completed `<algo>_seed<seed>.json` files in `MyDrive/Medical-Watermarking/<account_id>/checkpoints/full/` are restored and **skipped** automatically.
   - Any interrupted `SFC-LSHADE` seed resumes from its last `mid_*.json` checkpoint (`100-NFE` cadence) with zero duplicate NFE.
3. Run **Sections 13–14** to sync `full_runs.csv` and convergence plots to Drive.

---

## 4. Merging & Unified Reference Evaluation Locally

Download `MyDrive/Medical-Watermarking/account_1/` and `account_2/` locally into [results/optimization/full/](file:///home/raghuldpr/Desktop/Research/results/optimization/full), then run:

```bash
.venv/bin/python -m src.optimization.experiment_runner \
  --stage round1_report --workers 3 --recompute-eval \
  --extra-ckpt-dirs results/optimization/full/account_1/checkpoints/full results/optimization/full/account_2/checkpoints/full
.venv/bin/python -m src.optimization.experiment_runner --stage fusion
```
