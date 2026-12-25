"""Image quality, watermark recovery, and statistical confidence interval metrics."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta, norm
from skimage.metrics import structural_similarity as ssim


def compute_psnr(original: np.ndarray, test: np.ndarray, data_range: float = 255.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between original and test images."""
    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(test, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for PSNR: {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((data_range ** 2) / mse)


def compute_ssim(original: np.ndarray, test: np.ndarray, data_range: float = 255.0) -> float:
    """Compute Structural Similarity Index Measure (SSIM) between 2D grayscale images."""
    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(test, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for SSIM: {a.shape} vs {b.shape}")
    return float(ssim(a, b, data_range=data_range))


def compute_pearson_nc(w_ref: np.ndarray, w_hat: np.ndarray) -> float:
    """Compute zero-mean Pearson Normalized Correlation in [-1, 1].

    Zero-centering avoids positive correlation bias on binary {0, 1} or {0, 255} matrices.
    """
    a = np.asarray(w_ref, dtype=np.float64)
    b = np.asarray(w_hat, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for Pearson NC: {a.shape} vs {b.shape}")
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom == 0.0:
        return 0.0
    return float(np.sum(a0 * b0) / denom)


def compute_uncentered_nc(w_ref: np.ndarray, w_hat: np.ndarray) -> float:
    """Compute standard uncentered Normalized Cross-Correlation."""
    a = np.asarray(w_ref, dtype=np.float64)
    b = np.asarray(w_hat, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for uncentered NC: {a.shape} vs {b.shape}")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.sum(a * b) / denom)


def compute_ber(w_true_bin: np.ndarray, w_hat_bin: np.ndarray) -> float:
    """Compute Bit Error Rate (fraction of mismatched bits) between binary watermarks."""
    a = np.asarray(w_true_bin, dtype=np.float64) > 0.5
    b = np.asarray(w_hat_bin, dtype=np.float64) > 0.5
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for BER: {a.shape} vs {b.shape}")
    return float(np.mean(a != b))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute exact two-sided Clopper-Pearson binomial confidence interval."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts: k={k}, n={n}")
    lower = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lower, upper


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute two-sided Wilson score binomial confidence interval."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts: k={k}, n={n}")
    z = float(norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    lower = 0.0 if k == 0 else max(0.0, center - half)
    upper = 1.0 if k == n else min(1.0, center + half)
    return lower, upper
