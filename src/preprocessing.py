"""Image loading, preprocessing, quantization, and safe read-only I/O utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_grayscale_image(image_path: Path | str) -> np.ndarray:
    """Load a grayscale image in read-only mode as a float64 2D array in [0, 255].

    Parameters
    ----------
    image_path:
        Path to an input image file (for example, 1024x1024 8-bit PNG).

    Returns
    -------
    np.ndarray
        2D float64 array of pixel intensities.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        if img.mode != "L":
            img = img.convert("L")
        arr = np.asarray(img, dtype=np.float64)

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape} for {path}")
    return arr


def quantize_to_uint8(image: np.ndarray) -> np.ndarray:
    """Round and clip a float image array to 8-bit unsigned integer bounds [0, 255]."""
    arr = np.asarray(image, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cannot quantize image containing NaN or Inf values.")
    return np.clip(np.round(arr), 0.0, 255.0).astype(np.uint8)


def save_watermarked_png(image_u8: np.ndarray, output_path: Path | str, data_root: Path | None = None) -> Path:
    """Save a uint8 watermarked image to disk while blocking writes inside data/.

    Parameters
    ----------
    image_u8:
        2D uint8 array to save.
    output_path:
        Destination PNG file path (must reside outside data/).
    data_root:
        Optional explicit path to raw data directory to guard against accidental overwrites.
    """
    out = Path(output_path).resolve()
    resolved_data = (data_root or Path(__file__).resolve().parent.parent / "data").resolve()
    if resolved_data == out or resolved_data in out.parents:
        raise PermissionError(f"Refusing to write inside protected data directory: {out}")

    arr = np.asarray(image_u8)
    if arr.dtype != np.uint8 or arr.ndim != 2:
        raise ValueError(f"Expected 2D uint8 array, got dtype={arr.dtype}, shape={arr.shape}")

    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(out, format="PNG")
    return out
