# Google Colab Setup Guide

This guide prepares the **Medical Image Watermarking Optimization** repository for reproducible execution on **Google Colab (NVIDIA T4 GPU)** using **GitHub** for source code and **Google Drive** for datasets, checkpoints, and results.

---

## 1. Prepare GitHub Repository (Code & Existing Results Only)

1. Confirm `data/` is ignored by `.gitignore` (never commit medical images to GitHub):
   ```bash
   git status -s
   ```
   Verify `data/` does **not** appear in tracked or untracked files to be committed.
2. Stage and push source code, tests, notebooks, configs, and existing baseline/screening results (`results/baseline/`, `results/optimization/screening/`, `results/optimization/patient_splits.json`):
   ```bash
   git add .gitignore AGENTS.md README.md pyproject.toml requirements.txt requirements-colab.txt \
           configs/ src/ tests/ notebooks/ literature/ results/
   git commit -m "Prepare Stage 2 Colab T4 GPU pipeline and preserve Stage 1 screening"
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
   git push -u origin main
   ```

> **Private Repository Note:** Never hardcode Personal Access Tokens (PATs) inside notebooks or code. The Colab notebook prompts interactively via `getpass.getpass()` at runtime if `USE_PRIVATE_REPO = True`.

---

## 2. Prepare Google Drive Directory Structure

Create the following folders in your Google Drive (`My Drive`):

```text
MyDrive/
└── Medical-Watermarking/
    ├── data/
    │   └── chestxray14_pilot.zip
    ├── checkpoints/
    │   ├── full/
    │   └── ablations/
    └── results/
        ├── full/
        └── ablations/
```

### Package the Pilot Dataset Locally (Read-Only)

Run from `/home/raghuldpr/Desktop/Research` to create a clean ZIP without modifying `data/`:

```bash
cd /home/raghuldpr/Desktop/Research
zip -r /tmp/chestxray14_pilot.zip data/chestxray14/
```

Upload `/tmp/chestxray14_pilot.zip` to `MyDrive/Medical-Watermarking/data/chestxray14_pilot.zip`.

*(When scaling later to full NIH ChestX-ray14, BraTS, or LIDC-IDRI, place those ZIP archives inside `MyDrive/Medical-Watermarking/data/` and update `DATASET_ZIP_NAME` and `DATASET_SUBDIR` in the notebook.)*

---

## 3. Configure Google Colab Runtime

1. Upload or open `notebooks/colab_stage2_runner.ipynb` in Google Colab (`File -> Open notebook -> GitHub` or upload `.ipynb`).
2. Select **Runtime -> Change runtime type -> Hardware accelerator: T4 GPU**.
3. Run Sections **1–9** first to:
   - Mount Google Drive
   - Clone your GitHub repository into `/content/Research`
   - Install `requirements-colab.txt` (preserving Colab's CUDA PyTorch)
   - Extract `chestxray14_pilot.zip` to fast local `/content/Research/data/` and verify all 20 SHA-256 digests
   - Benchmark CPU vs. T4 GPU speed and numerical equivalence (`src/benchmark_hardware.py`)
   - Verify atomic checkpointing and resume behavior before launching full Stage 2 runs.
