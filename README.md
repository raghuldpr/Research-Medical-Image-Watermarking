# Medical Image Watermarking using DWT-SVD with PSO and DE Optimization

## Project Overview

This research project investigates robust and imperceptible medical image watermarking based on **Discrete Wavelet Transform (DWT)** and **Singular Value Decomposition (SVD)**, with embedding strength optimization via **Particle Swarm Optimization (PSO)** and **Differential Evolution (DE)**.

The study targets three medical imaging modalities and benchmark datasets:
- **BraTS** (Brain MRI — NIfTI)
- **NIH ChestX-ray14** (Chest X-ray — PNG/JPG)
- **LIDC-IDRI** (Lung CT — DICOM)

> **Status:** Step 1 fixed-alpha DWT-SVD baseline (`results/baseline/`) and Phase 3 Stage 1 optimization screening (`results/optimization/screening/`, 45 runs across 15 configurations) are completed and preserved. Stage 2 full `1,200-NFE` optimization is configured for Google Colab (NVIDIA T4 GPU) or local multi-worker execution. See [`AGENTS.md`](AGENTS.md) for mandatory reproducibility rules.

---

## Folder Structure

```text
.
├── AGENTS.md               # Mandatory research and reproducibility rules
├── README.md               # Project documentation
├── requirements.txt        # Exact pinned package versions from .venv
├── .gitignore              # Excludes data/, .venv/, caches, checkpoints, temp files
├── .venv/                  # Isolated Python virtual environment (git-ignored)
├── data/                   # Raw datasets (git-ignored, read-only)
│   ├── brats/              # BraTS MRI files
│   ├── chestxray14/        # NIH ChestX-ray14 files
│   └── lidc/               # LIDC-IDRI CT DICOM files
├── src/                    # Source code and environment utilities
│   └── check_env.py        # Environment and dataset validation script
├── notebooks/              # Exploratory analysis notebooks
├── results/                # Experiment configs, metrics, and logs
├── paper/                  # Manuscript drafts, figures, and bibliography
└── tests/                  # Automated unit and integration tests
```

---

## Python Environment Setup

This project uses an isolated Python virtual environment (`.venv`) created with Python 3.12. System-wide packages are never modified.

### Create the Virtual Environment (if setting up fresh)

```bash
python3 -m venv .venv
```

### Activate `.venv`

On Linux/macOS:

```bash
source .venv/bin/activate
```

To deactivate later:

```bash
deactivate
```

---

## Package Installation

With `.venv` activated, upgrade `pip` and install packages from `requirements.txt`:

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

If installing `torch` and `torchvision` from scratch on a CPU-only machine:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy scipy pandas matplotlib seaborn PyWavelets opencv-python \
    scikit-image pillow nibabel pydicom SimpleITK monai scikit-learn \
    statsmodels torchxrayvision jupyterlab ipykernel pytest ruff
```

Verify there are no dependency conflicts:

```bash
pip check
```

---

## Environment Validation

Run `src/check_env.py` inside the activated `.venv` (or directly via `.venv/bin/python`) to verify all installed packages, inspect versions, check dataset directories, and test read-only sample loading:

```bash
.venv/bin/python src/check_env.py
```

Or with `.venv` activated:

```bash
python src/check_env.py
```

---

## Dataset Placement Instructions

Original dataset files placed inside `data/` must never be modified or committed to Git (`data/` is listed in `.gitignore`).

Place each dataset inside its corresponding subdirectory:

- **BraTS (MRI):** Place NIfTI files (`.nii` / `.nii.gz`) or extracted patient folders inside `data/brats/`.
- **NIH ChestX-ray14 (X-ray):** Place X-ray image files (`.png` / `.jpg` / `.jpeg`) and metadata CSVs inside `data/chestxray14/`.
- **LIDC-IDRI (CT):** Place DICOM series/files (`.dcm` / `.dicom`) or patient folders inside `data/lidc/`.

After placing datasets, re-run `python src/check_env.py` to verify sample loading across all three modalities.

---

## Google Colab (T4 GPU) Stage 2 Workflow

To run computationally expensive Stage 2 (`1,200 NFE`) optimization experiments on **Google Colab with an NVIDIA T4 GPU**:

1. **Guides & Configuration:**
   - Setup instructions (GitHub + Google Drive ZIP upload): [`notebooks/COLAB_SETUP_GUIDE.md`](notebooks/COLAB_SETUP_GUIDE.md)
   - Execution, checkpointing & recovery guide: [`notebooks/COLAB_EXECUTION_GUIDE.md`](notebooks/COLAB_EXECUTION_GUIDE.md)
   - Main runner notebook: [`notebooks/colab_stage2_runner.ipynb`](notebooks/colab_stage2_runner.ipynb)
   - Stage 2 experiment config & SHA-256 manifest: [`configs/stage2_colab_config.json`](configs/stage2_colab_config.json)
   - Colab dependency manifest (preserves CUDA PyTorch): [`requirements-colab.txt`](requirements-colab.txt)
2. **Hardware Benchmark & Backend Selection:**
   ```bash
   python -m src.benchmark_hardware --n-evals 6
   ```
   Evaluates CPU (`src/optimization/objective.py`) vs. PyTorch CUDA/hybrid (`src/gpu_backend.py`), checking numerical parity, RAM/VRAM usage, and speedup before selecting the faster backend.
3. **Stage 2 Execution (Example: `SFC-LSHADE`, seeds `42–45`, `1,200 NFE`):**
   ```bash
   python -m src.optimization.experiment_runner \
       --stage full --algos SFC-LSHADE --seeds 42 43 44 45 \
       --max-nfe 1200 --backend auto --checkpoint-freq 100
   ```
   Atomic mid-run (`mid_*.json`) and completed (`*.json`) checkpoints prevent duplicate evaluations on reconnect and preserve existing baseline and Stage 1 screening results.
