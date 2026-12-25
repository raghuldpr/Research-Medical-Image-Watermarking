"""Non-blind principal-component DWT-SVD watermark extraction module."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from src.dwt import SUBBAND_NAMES, haar_dwt2
from src.embedding import HostReference, normalize_alphas
from src.watermark import kronecker_pool


@dataclass(frozen=True)
class ExtractionResult:
    """Output of non-blind principal-component DWT-SVD watermark extraction."""

    per_band_w255: dict[str, np.ndarray]
    fused_w255: np.ndarray
    extracted_bin: np.ndarray
    extract_time_sec: float


def extract_watermark(
    watermarked_image: np.ndarray,
    host_ref: HostReference,
    alphas: Mapping[str, float],
    v_we_t: np.ndarray,
    w_shape: tuple[int, int] = (64, 64),
    block_size: int = 8,
    binary_threshold: float = 127.5,
) -> ExtractionResult:
    """Extract watermark from a host-aligned watermarked image using non-blind host SVD factors.

    Implements:
        P_hat_{we,k} = U_k^T @ (Y_k^* - Y_k) @ V_k / alpha_k
        W_hat_{exp,k} = P_hat_{we,k} @ V_we^T
        W_hat_{255,k} = mean_pool_{b x b}(W_hat_{exp,k})
    """
    arr = np.asarray(watermarked_image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image for extraction, got shape {arr.shape}")
    if (int(arr.shape[0]), int(arr.shape[1])) != host_ref.image_shape:
        raise ValueError(
            f"Watermarked image shape {arr.shape} does not match host reference shape {host_ref.image_shape}"
        )

    norm_alphas = normalize_alphas(alphas)
    v_key = np.asarray(v_we_t, dtype=np.float64)
    t_start = time.perf_counter()

    y_star = haar_dwt2(arr)
    per_band_w255: dict[str, np.ndarray] = {}

    for band in SUBBAND_NAMES:
        alpha_k = norm_alphas[band]
        if alpha_k <= 0.0:
            continue
        u_k = host_ref.u_mats[band]
        v_k_t = host_ref.vt_mats[band]
        y_k = host_ref.subbands[band]

        # v_k_t is V_k^T, so v_k_t.T is V_k
        delta_y = y_star[band] - y_k
        p_hat_k = (u_k.T @ delta_y @ v_k_t.T) / alpha_k
        if p_hat_k.shape[1] != v_key.shape[0]:
            raise ValueError(
                f"Recovered principal component shape {p_hat_k.shape} incompatible with key V_we^T {v_key.shape}"
            )
        w_exp_hat_k = p_hat_k @ v_key
        per_band_w255[band] = kronecker_pool(w_exp_hat_k, target_shape=w_shape, block_size=block_size)

    fused_w255 = np.mean(list(per_band_w255.values()), axis=0)
    extracted_bin = (fused_w255 > binary_threshold).astype(np.float64)
    extract_time_sec = time.perf_counter() - t_start

    return ExtractionResult(
        per_band_w255=per_band_w255,
        fused_w255=fused_w255,
        extracted_bin=extracted_bin,
        extract_time_sec=extract_time_sec,
    )
