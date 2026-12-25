"""Environment and dataset validation script for the Medical Image Watermarking project.

Checks Python runtime, imports and versions for all required libraries,
dataset directory existence, and read-only sample loading across
PNG, JPG, DICOM, and NIfTI formats.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DATASETS: dict[str, Path] = {
    "brats": DATA_DIR / "brats",
    "chestxray14": DATA_DIR / "chestxray14",
    "lidc": DATA_DIR / "lidc",
}

# (distribution_name, import_name)
REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("PyWavelets", "pywt"),
    ("opencv-python", "cv2"),
    ("scikit-image", "skimage"),
    ("pillow", "PIL"),
    ("nibabel", "nibabel"),
    ("pydicom", "pydicom"),
    ("SimpleITK", "SimpleITK"),
    ("monai", "monai"),
    ("scikit-learn", "sklearn"),
    ("statsmodels", "statsmodels"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("torchxrayvision", "torchxrayvision"),
    ("jupyterlab", "jupyterlab"),
    ("ipykernel", "ipykernel"),
    ("pytest", "pytest"),
    ("ruff", "ruff"),
]

SUPPORTED_EXTENSIONS = (".nii.gz", ".nii", ".dcm", ".dicom", ".png", ".jpg", ".jpeg")


def get_package_version(dist_name: str, module: object | None) -> str:
    """Return the installed version from module.__version__ or distribution metadata."""
    if module is not None and hasattr(module, "__version__"):
        return str(module.__version__)
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def check_packages() -> list[tuple[str, bool, str]]:
    """Import every required library and collect PASS/FAIL results with versions."""
    results: list[tuple[str, bool, str]] = []
    for dist_name, import_name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(import_name)
            version = get_package_version(dist_name, module)
            results.append((f"package:{dist_name}", True, f"import={import_name}, version={version}"))
        except Exception as exc:  # noqa: BLE001 - report any import failure cleanly as FAIL
            # ruff is primarily a CLI binary and may or may not expose a top-level importable module
            if dist_name == "ruff":
                try:
                    version = importlib.metadata.version(dist_name)
                    ruff_bin = shutil.which("ruff") or str(Path(sys.executable).parent / "ruff")
                    if Path(ruff_bin).exists():
                        proc = subprocess.run(
                            [ruff_bin, "--version"],
                            capture_output=True,
                            text=True,
                            check=True,
                        )
                        cli_ver = proc.stdout.strip()
                        results.append(
                            (
                                f"package:{dist_name}",
                                True,
                                f"cli={cli_ver}, metadata_version={version} (CLI-only package)",
                            )
                        )
                        continue
                except Exception as cli_exc:  # noqa: BLE001 - report CLI fallback failure as FAIL
                    results.append((f"package:{dist_name}", False, f"{type(exc).__name__}: {exc}; CLI check failed: {cli_exc}"))
                    continue
            results.append((f"package:{dist_name}", False, f"{type(exc).__name__}: {exc}"))
    return results


def find_first_sample(dataset_dir: Path) -> Path | None:
    """Find the first supported medical image file under dataset_dir (read-only)."""
    for root, dirs, files in os.walk(dataset_dir):
        dirs.sort()
        for filename in sorted(files):
            lower = filename.lower()
            if any(lower.endswith(ext) for ext in SUPPORTED_EXTENSIONS):
                return Path(root) / filename
    return None


def load_png_or_jpg(sample_path: Path) -> str:
    """Load a PNG or JPG image in read-only mode using Pillow and OpenCV."""
    import cv2
    from PIL import Image

    with Image.open(sample_path) as img:
        img.verify()
    with Image.open(sample_path) as img:
        size = img.size
        mode = img.mode
    arr = cv2.imread(str(sample_path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"cv2.imread returned None for {sample_path}")
    return f"PIL(size={size}, mode={mode}), cv2(shape={arr.shape}, dtype={arr.dtype})"


def load_dicom(sample_path: Path) -> str:
    """Load a DICOM image in read-only mode using pydicom."""
    import pydicom

    ds = pydicom.dcmread(str(sample_path), force=False)
    modality = getattr(ds, "Modality", "unknown")
    rows = getattr(ds, "Rows", "?")
    cols = getattr(ds, "Columns", "?")
    has_pixels = hasattr(ds, "PixelData")
    pixel_shape = ds.pixel_array.shape if has_pixels else None
    return f"pydicom(modality={modality}, rows={rows}, cols={cols}, pixel_shape={pixel_shape})"


def load_nifti(sample_path: Path) -> str:
    """Load a NIfTI image in read-only mode using nibabel."""
    import nibabel as nib

    img = nib.load(str(sample_path))
    shape = img.shape
    dtype = img.get_data_dtype()
    return f"nibabel(shape={shape}, dtype={dtype})"


def select_loader(sample_path: Path) -> Callable[[Path], str]:
    """Choose the appropriate read-only loader based on file extension."""
    lower = sample_path.name.lower()
    if lower.endswith((".nii.gz", ".nii")):
        return load_nifti
    if lower.endswith((".dcm", ".dicom")):
        return load_dicom
    if lower.endswith((".png", ".jpg", ".jpeg")):
        return load_png_or_jpg
    raise ValueError(f"Unsupported file extension: {sample_path.name}")


def check_datasets() -> list[tuple[str, bool, str]]:
    """Check dataset folder existence and attempt read-only loading of one sample each."""
    results: list[tuple[str, bool, str]] = []
    for name, folder in DATASETS.items():
        if not folder.exists() or not folder.is_dir():
            results.append((f"dataset_dir:{name}", False, f"Missing directory: {folder}"))
            results.append((f"dataset_sample:{name}", False, f"Skipped sample load (missing directory: {folder})"))
            continue

        results.append((f"dataset_dir:{name}", True, f"Exists at {folder}"))

        has_any_files = any(True for _ in folder.rglob("*"))
        if not has_any_files:
            results.append(
                (
                    f"dataset_sample:{name}",
                    False,
                    f"Dataset folder is empty: {folder} (no sample files present)",
                )
            )
            continue

        sample = find_first_sample(folder)
        if sample is None:
            results.append(
                (
                    f"dataset_sample:{name}",
                    False,
                    f"No supported sample file ({', '.join(SUPPORTED_EXTENSIONS)}) found in {folder}",
                )
            )
            continue

        try:
            loader = select_loader(sample)
            details = loader(sample)
            results.append((f"dataset_sample:{name}", True, f"Loaded {sample.relative_to(PROJECT_ROOT)} -> {details}"))
        except Exception as exc:  # noqa: BLE001 - report any dataset read error as FAIL without crashing
            results.append(
                (
                    f"dataset_sample:{name}",
                    False,
                    f"Failed loading {sample.relative_to(PROJECT_ROOT)}: {type(exc).__name__}: {exc}",
                )
            )
    return results


def main() -> int:
    print("=== Environment Validation ===")
    print(f"Python Version : {platform.python_version()} ({sys.version.splitlines()[0]})")
    print(f"Python Binary  : {sys.executable}")
    print(f"OS Platform    : {platform.platform()}")
    print(f"Project Root   : {PROJECT_ROOT}")
    print()

    all_results: list[tuple[str, bool, str]] = []

    print("--- Package Checks ---")
    pkg_results = check_packages()
    all_results.extend(pkg_results)
    for label, passed, detail in pkg_results:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {label}: {detail}")
    print()

    print("--- Dataset Folder & Sample Checks ---")
    ds_results = check_datasets()
    all_results.extend(ds_results)
    for label, passed, detail in ds_results:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {label}: {detail}")
    print()

    passed_count = sum(1 for _, ok, _ in all_results if ok)
    failed_count = sum(1 for _, ok, _ in all_results if not ok)
    print(f"=== Summary: {passed_count} PASS, {failed_count} FAIL (total {len(all_results)}) ===")
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
