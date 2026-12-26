"""Binary watermark generation, Kronecker expansion, mean-pooling, and principal component prep."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.svd import svd_decompose


@dataclass(frozen=True)
class WatermarkPayload:
    """Container for a binary watermark and its Kronecker-expanded SVD principal component."""

    w_bin: np.ndarray
    w_scaled: np.ndarray
    w_exp: np.ndarray
    p_we: np.ndarray
    v_we_t: np.ndarray
    block_size: int
    scale: float
    svd_rank: int


def generate_binary_watermark(
    shape: tuple[int, int] = (64, 64),
    seed: int = 42,
    ones_prob: float = 0.5,
) -> np.ndarray:
    """Generate a reproducible binary {0.0, 1.0} watermark matrix using a fixed seed.

    When `ones_prob == 0.5`, uses `integers(0, 2)` for bit-exact backward compatibility
    with baseline and optimization runs; otherwise draws Bernoulli(`ones_prob`) bits.
    """
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"Watermark shape must be positive 2D, got {shape}")
    prob = float(ones_prob)
    if not (0.0 < prob < 1.0):
        raise ValueError(f"ones_prob must be in (0, 1), got {ones_prob}")
    rng = np.random.default_rng(seed)
    if prob == 0.5:
        return rng.integers(0, 2, size=shape).astype(np.float64)
    w = (rng.random(shape) < prob).astype(np.float64)
    # Guard against degenerate all-zero or all-one matrices on very small test shapes
    if float(np.min(w)) == float(np.max(w)):
        w.flat[0] = 1.0 - w.flat[0]
    return w


def scale_watermark(w_bin: np.ndarray, scale: float = 255.0) -> np.ndarray:
    """Scale a binary watermark {0, 1} to {0, scale} (default 255.0 for 8-bit hosts)."""
    if scale <= 0:
        raise ValueError(f"Watermark amplitude scale must be positive, got {scale}")
    arr = np.asarray(w_bin, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D watermark matrix, got shape {arr.shape}")
    return arr * scale


def kronecker_expand(w_scaled: np.ndarray, block_size: int = 8) -> np.ndarray:
    """Expand a 2D watermark by an integer block factor via Kronecker product W x 1_{b x b}."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    arr = np.asarray(w_scaled, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D watermark matrix, got shape {arr.shape}")
    ones = np.ones((block_size, block_size), dtype=np.float64)
    return np.kron(arr, ones)


def kronecker_pool(w_exp_hat: np.ndarray, target_shape: tuple[int, int], block_size: int = 8) -> np.ndarray:
    """Inverse of Kronecker expansion via block-wise mean pooling."""
    arr = np.asarray(w_exp_hat, dtype=np.float64)
    expected_shape = (target_shape[0] * block_size, target_shape[1] * block_size)
    if arr.shape != expected_shape:
        raise ValueError(
            f"Expanded watermark shape {arr.shape} does not match expected {expected_shape} "
            f"for target_shape={target_shape}, block_size={block_size}"
        )
    reshaped = arr.reshape(target_shape[0], block_size, target_shape[1], block_size)
    return reshaped.mean(axis=(1, 3))


def prepare_watermark_payload(
    w_bin: np.ndarray,
    subband_shape: tuple[int, int] = (512, 512),
    scale: float = 255.0,
) -> WatermarkPayload:
    """Scale, Kronecker-expand, and compute SVD principal component P_we = U_we @ S_we."""
    w_arr = np.asarray(w_bin, dtype=np.float64)
    if w_arr.ndim != 2:
        raise ValueError(f"Expected 2D binary watermark, got shape {w_arr.shape}")
    if subband_shape[0] % w_arr.shape[0] != 0 or subband_shape[1] % w_arr.shape[1] != 0:
        raise ValueError(
            f"Sub-band shape {subband_shape} is not divisible by watermark shape {w_arr.shape}"
        )
    bx = subband_shape[0] // w_arr.shape[0]
    by = subband_shape[1] // w_arr.shape[1]
    if bx != by or bx <= 0:
        raise ValueError(f"Expected isotropic positive expansion factor, got bx={bx}, by={by}")

    w_scaled = scale_watermark(w_arr, scale=scale)
    w_exp = kronecker_expand(w_scaled, block_size=bx)
    u_we, s_we, v_we_t = svd_decompose(w_exp)
    p_we = u_we @ s_we
    svd_rank = int(np.sum(np.diag(s_we) > 1e-10))

    return WatermarkPayload(
        w_bin=w_arr.copy(),
        w_scaled=w_scaled,
        w_exp=w_exp,
        p_we=p_we,
        v_we_t=v_we_t,
        block_size=bx,
        scale=scale,
        svd_rank=svd_rank,
    )
