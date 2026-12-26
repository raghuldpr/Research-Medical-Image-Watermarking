"""Decoder-aware reliability-weighted sub-band fusion methodology extension.

This module provides an independently testable watermarking-methodology extension at the
decoder stage without altering the optimization search budget or parameter vector.
All fusion strategies consume the exact same per-band extracted watermark estimates
W_hat_{255, k} produced by non-blind PC-SVD extraction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.dwt import SUBBAND_NAMES
from src.embedding import HostReference, normalize_alphas
from src.extraction import extract_watermark

FusionMethod = Literal[
    "equal",
    "equal_centered",
    "alpha_sq",
    "median",
    "trimmed_mean",
    "majority_vote",
    "reliability_fisher",
    "reliability_fisher_centered",
    "single_LL",
    "single_LH",
    "single_HL",
    "single_HH",
]

FUSION_METHODS: tuple[FusionMethod, ...] = (
    "equal",
    "equal_centered",
    "alpha_sq",
    "median",
    "trimmed_mean",
    "reliability_fisher",
    "reliability_fisher_centered",
)

DISCRETE_VOTE_METHODS: tuple[FusionMethod, ...] = ("majority_vote",)

SINGLE_BAND_METHODS: tuple[FusionMethod, ...] = (
    "single_LL",
    "single_LH",
    "single_HL",
    "single_HH",
)

ALL_DECODER_METHODS: tuple[FusionMethod, ...] = (
    *FUSION_METHODS,
    *DISCRETE_VOTE_METHODS,
    *SINGLE_BAND_METHODS,
)


@dataclass(frozen=True)
class FusionExtractionResult:
    """Output of decoder-aware multi-band fusion extraction."""

    method: str
    per_band_w255: dict[str, np.ndarray]
    band_weights: dict[str, float]
    band_reliabilities: dict[str, float]
    fused_w255: np.ndarray
    extracted_bin: np.ndarray
    extract_time_sec: float


def _band_bimodal_fisher_score(w_band: np.ndarray) -> float:
    """Estimate blind bimodal separability of an extracted {0, 255} watermark estimate.

    Uses a 2-step Lloyd/Otsu split initialized at the sample mean (invariant to global DC shifts
    and class imbalance between 0s and 1s) and computes the Fisher discriminant ratio
    (mu_+ - mu_-)^2 / (var_+ + var_-). Subtracting the unimodal Gaussian baseline (~3.5)
    strongly suppresses pure-noise/blurred bands while preserving clean bimodal bands.
    """
    vals = np.asarray(w_band, dtype=np.float64).ravel()
    if vals.size == 0 or not np.all(np.isfinite(vals)):
        return 0.0
    thresh = float(np.mean(vals))
    for _ in range(3):
        hi = vals[vals >= thresh]
        lo = vals[vals < thresh]
        if hi.size < 4 or lo.size < 4:
            return 0.0
        thresh = 0.5 * (float(np.mean(hi)) + float(np.mean(lo)))
    hi = vals[vals >= thresh]
    lo = vals[vals < thresh]
    if hi.size < 4 or lo.size < 4:
        return 0.0
    mu_hi = float(np.mean(hi))
    mu_lo = float(np.mean(lo))
    var_sum = float(np.var(hi) + np.var(lo))
    if var_sum < 1e-6:
        return 1e4 if (mu_hi - mu_lo) > 10.0 else 0.0
    score = ((mu_hi - mu_lo) ** 2) / var_sum
    # Subtract unimodal Gaussian Fisher floor (~3.5) so pure noise gets near-zero reliability
    return float(np.clip(score - 3.5, 0.0, 1e4))


def fuse_per_band_batch(
    per_band_w255: Mapping[str, np.ndarray],
    alphas: Mapping[str, float],
    methods: Sequence[FusionMethod],
    binary_threshold: float = 127.5,
) -> dict[FusionMethod, tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float]]]:
    """Compute multiple fusion methods on one `per_band_w255` dict without redundant Fisher/shift work."""
    active = [b for b in SUBBAND_NAMES if b in per_band_w255]
    if not active:
        raise ValueError("per_band_w255 must contain at least one active sub-band.")

    arrays = [np.asarray(per_band_w255[b], dtype=np.float64) for b in active]
    stack = np.stack(arrays, axis=0)  # (K, H, W)
    k_bands = len(active)

    reliabilities = {b: _band_bimodal_fisher_score(arrays[idx]) for idx, b in enumerate(active)}
    alpha_sq = np.array([float(alphas.get(b, 0.0)) ** 2 for b in active], dtype=np.float64)
    if np.sum(alpha_sq) <= 0.0:
        alpha_sq = np.ones(k_bands, dtype=np.float64)

    need_centered = any(m in ("equal_centered", "reliability_fisher_centered") for m in methods)
    centered_stack = (
        np.stack([stack[idx] + (binary_threshold - float(np.mean(stack[idx]))) for idx in range(k_bands)], axis=0)
        if need_centered
        else None
    )
    equal_weights = np.full(k_bands, 1.0 / k_bands, dtype=np.float64)
    equal_w_map = {b: float(equal_weights[i]) for i, b in enumerate(active)}

    fisher_weights: np.ndarray | None = None
    fisher_w_map: dict[str, float] | None = None
    if any(m in ("reliability_fisher", "reliability_fisher_centered") for m in methods):
        rel_vec = np.array([reliabilities[b] for b in active], dtype=np.float64)
        raw_w = alpha_sq * (rel_vec + 1e-3)
        fisher_weights = (alpha_sq / np.sum(alpha_sq)) if float(np.sum(raw_w)) <= 0.0 else (raw_w / np.sum(raw_w))
        fisher_w_map = {b: float(fisher_weights[i]) for i, b in enumerate(active)}

    results: dict[FusionMethod, tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float]]] = {}
    for method in methods:
        if method in results:
            continue
        if method == "equal":
            w_map = equal_w_map
            fused = np.mean(stack, axis=0)
        elif method == "equal_centered":
            w_map = equal_w_map
            assert centered_stack is not None
            fused = np.mean(centered_stack, axis=0)
        elif method == "alpha_sq":
            w_arr = alpha_sq / np.sum(alpha_sq)
            w_map = {b: float(w_arr[i]) for i, b in enumerate(active)}
            fused = np.tensordot(w_arr, stack, axes=(0, 0))
        elif method == "median":
            w_map = equal_w_map
            fused = np.median(stack, axis=0)
        elif method == "trimmed_mean":
            w_map = equal_w_map
            if k_bands >= 3:
                sorted_s = np.sort(stack, axis=0)
                fused = np.mean(sorted_s[1:-1], axis=0) if k_bands >= 4 else np.median(stack, axis=0)
            else:
                fused = np.mean(stack, axis=0)
        elif method == "majority_vote":
            w_map = equal_w_map
            votes = np.sum(stack > binary_threshold, axis=0)
            mean_tie = np.mean(stack, axis=0) > binary_threshold
            maj = np.where(2 * votes == k_bands, mean_tie, votes > (0.5 * k_bands))
            fused = maj.astype(np.float64) * (2.0 * binary_threshold)
        elif method in SINGLE_BAND_METHODS:
            target_band = method.removeprefix("single_")
            if target_band not in active:
                raise ValueError(f"Requested single band '{target_band}' is inactive for alphas={alphas}.")
            w_map = {b: (1.0 if b == target_band else 0.0) for b in active}
            fused = np.array(per_band_w255[target_band], dtype=np.float64, copy=True)
        elif method in ("reliability_fisher", "reliability_fisher_centered"):
            assert fisher_weights is not None and fisher_w_map is not None
            w_map = fisher_w_map
            if method == "reliability_fisher_centered":
                assert centered_stack is not None
                fused = np.tensordot(fisher_weights, centered_stack, axes=(0, 0))
            else:
                fused = np.tensordot(fisher_weights, stack, axes=(0, 0))
        else:
            raise ValueError(f"Unknown fusion method: {method}")

        extracted_bin = (fused > binary_threshold).astype(np.float64)
        results[method] = (fused, extracted_bin, w_map, reliabilities)
    return results


def fuse_per_band_watermarks(
    per_band_w255: Mapping[str, np.ndarray],
    alphas: Mapping[str, float],
    method: FusionMethod = "equal",
    binary_threshold: float = 127.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float]]:
    """Fuse per-band watermark matrices using a specified decoder fusion strategy."""
    return fuse_per_band_batch(
        per_band_w255,
        alphas,
        methods=(method,),
        binary_threshold=binary_threshold,
    )[method]


def extract_watermark_fused(
    watermarked_image: np.ndarray,
    host_ref: HostReference,
    alphas: Mapping[str, float],
    v_we_t: np.ndarray,
    method: FusionMethod = "equal",
    w_shape: tuple[int, int] = (64, 64),
    block_size: int = 8,
    binary_threshold: float = 127.5,
) -> FusionExtractionResult:
    """Run non-blind extraction and apply a selected decoder fusion method."""
    norm_alphas = normalize_alphas(alphas)
    base_ext = extract_watermark(
        watermarked_image,
        host_ref,
        norm_alphas,
        v_we_t,
        w_shape=w_shape,
        block_size=block_size,
        binary_threshold=binary_threshold,
    )
    fused, ext_bin, w_map, rel_map = fuse_per_band_watermarks(
        base_ext.per_band_w255,
        norm_alphas,
        method=method,
        binary_threshold=binary_threshold,
    )
    return FusionExtractionResult(
        method=method,
        per_band_w255=base_ext.per_band_w255,
        band_weights=w_map,
        band_reliabilities=rel_map,
        fused_w255=fused,
        extracted_bin=ext_bin,
        extract_time_sec=base_ext.extract_time_sec,
    )
