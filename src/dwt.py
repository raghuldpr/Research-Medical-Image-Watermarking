"""One-level 2D Haar Discrete Wavelet Transform (DWT) and inverse DWT utilities."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pywt

SUBBAND_NAMES: tuple[str, ...] = ("LL", "LH", "HL", "HH")


def haar_dwt2(image: np.ndarray) -> dict[str, np.ndarray]:
    """Compute 1-level 2D Haar DWT returning LL, LH, HL, and HH sub-bands as float64."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image for 2D DWT, got shape {arr.shape}")
    if arr.shape[0] % 2 != 0 or arr.shape[1] % 2 != 0:
        raise ValueError(f"Image dimensions must be even for 1-level Haar DWT, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input image to haar_dwt2 contains NaN or Inf.")

    ll, (lh, hl, hh) = pywt.dwt2(arr, "haar")
    return {
        "LL": np.asarray(ll, dtype=np.float64),
        "LH": np.asarray(lh, dtype=np.float64),
        "HL": np.asarray(hl, dtype=np.float64),
        "HH": np.asarray(hh, dtype=np.float64),
    }


def haar_idwt2(subbands: Mapping[str, np.ndarray]) -> np.ndarray:
    """Reconstruct a 2D image from 1-level Haar DWT sub-bands (LL, LH, HL, HH)."""
    missing = [name for name in SUBBAND_NAMES if name not in subbands]
    if missing:
        raise KeyError(f"Missing sub-bands for inverse Haar DWT: {missing}")

    ll = np.asarray(subbands["LL"], dtype=np.float64)
    lh = np.asarray(subbands["LH"], dtype=np.float64)
    hl = np.asarray(subbands["HL"], dtype=np.float64)
    hh = np.asarray(subbands["HH"], dtype=np.float64)

    expected_shape = ll.shape
    for name, sb in (("LH", lh), ("HL", hl), ("HH", hh)):
        if sb.shape != expected_shape:
            raise ValueError(f"Sub-band {name} shape {sb.shape} does not match LL shape {expected_shape}")

    recon = pywt.idwt2((ll, (lh, hl, hh)), "haar")
    return np.asarray(recon, dtype=np.float64)
