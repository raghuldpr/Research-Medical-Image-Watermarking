"""Principal-component DWT-SVD watermark embedding module."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from src.dwt import SUBBAND_NAMES, haar_dwt2, haar_idwt2
from src.preprocessing import quantize_to_uint8
from src.svd import svd_decompose, svd_reconstruct
from src.watermark import WatermarkPayload


@dataclass(frozen=True)
class HostReference:
    """Precomputed host 1-level Haar DWT sub-bands and SVD factors for non-blind extraction."""

    image_shape: tuple[int, int]
    subbands: dict[str, np.ndarray]
    u_mats: dict[str, np.ndarray]
    s_mats: dict[str, np.ndarray]
    vt_mats: dict[str, np.ndarray]


@dataclass(frozen=True)
class EmbeddingResult:
    """Output of principal-component DWT-SVD watermark embedding."""

    watermarked_float: np.ndarray
    watermarked_u8: np.ndarray
    host_ref: HostReference
    alphas: dict[str, float]
    active_bands: tuple[str, ...]
    embed_time_sec: float


def normalize_alphas(alphas: Mapping[str, float]) -> dict[str, float]:
    """Validate and normalize sub-band scaling factor mapping over LL, LH, HL, HH."""
    unknown = set(alphas.keys()) - set(SUBBAND_NAMES)
    if unknown:
        raise KeyError(f"Unknown DWT sub-band(s) in alphas: {sorted(unknown)}")

    normalized: dict[str, float] = {}
    for band in SUBBAND_NAMES:
        val = float(alphas.get(band, 0.0))
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"Scaling factor for {band} must be finite and >= 0, got {val}")
        normalized[band] = val

    if not any(v > 0.0 for v in normalized.values()):
        raise ValueError("At least one sub-band scaling factor must be > 0.")
    return normalized


def precompute_host_svd(host_image: np.ndarray) -> HostReference:
    """Compute 1-level Haar DWT and SVD factors for all four host sub-bands."""
    arr = np.asarray(host_image, dtype=np.float64)
    subbands = haar_dwt2(arr)
    u_mats: dict[str, np.ndarray] = {}
    s_mats: dict[str, np.ndarray] = {}
    vt_mats: dict[str, np.ndarray] = {}
    for band in SUBBAND_NAMES:
        u, s, vt = svd_decompose(subbands[band])
        u_mats[band] = u
        s_mats[band] = s
        vt_mats[band] = vt
    return HostReference(
        image_shape=(int(arr.shape[0]), int(arr.shape[1])),
        subbands=subbands,
        u_mats=u_mats,
        s_mats=s_mats,
        vt_mats=vt_mats,
    )


def embed_watermark(
    host_image: np.ndarray,
    payload: WatermarkPayload,
    alphas: Mapping[str, float],
    host_ref: HostReference | None = None,
) -> EmbeddingResult:
    """Embed watermark principal component P_we into active 1-level Haar DWT sub-bands.

    Implements:
        S_k^(1) = S_k + alpha_k * P_we
        Y_{k,w} = U_k @ S_k^(1) @ V_k^T
        I_w     = IDWT_Haar(Y_{LL,w}, Y_{LH,w}, Y_{HL,w}, Y_{HH,w})
    """
    arr = np.asarray(host_image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale host image, got shape {arr.shape}")

    norm_alphas = normalize_alphas(alphas)
    t_start = time.perf_counter()

    ref = host_ref if host_ref is not None else precompute_host_svd(arr)
    if ref.image_shape != (int(arr.shape[0]), int(arr.shape[1])):
        raise ValueError(
            f"Host image shape {arr.shape} does not match precomputed HostReference {ref.image_shape}"
        )

    modified_subbands: dict[str, np.ndarray] = {}
    active: list[str] = []
    for band in SUBBAND_NAMES:
        alpha_k = norm_alphas[band]
        if alpha_k > 0.0:
            s_k = ref.s_mats[band]
            if s_k.shape != payload.p_we.shape:
                raise ValueError(
                    f"Sub-band {band} singular matrix shape {s_k.shape} does not match "
                    f"expanded principal component shape {payload.p_we.shape}"
                )
            s_k_mod = s_k + alpha_k * payload.p_we
            modified_subbands[band] = svd_reconstruct(ref.u_mats[band], s_k_mod, ref.vt_mats[band])
            active.append(band)
        else:
            modified_subbands[band] = ref.subbands[band]

    watermarked_float = haar_idwt2(modified_subbands)
    watermarked_u8 = quantize_to_uint8(watermarked_float)
    embed_time_sec = time.perf_counter() - t_start

    return EmbeddingResult(
        watermarked_float=watermarked_float,
        watermarked_u8=watermarked_u8,
        host_ref=ref,
        alphas=norm_alphas,
        active_bands=tuple(active),
        embed_time_sec=embed_time_sec,
    )
