"""Unit tests for decoder-aware reliability-weighted sub-band fusion."""

from __future__ import annotations

import numpy as np
import pytest

from src.attacks import jpeg_compression
from src.decoder_fusion import (
    ALL_DECODER_METHODS,
    DISCRETE_VOTE_METHODS,
    FUSION_METHODS,
    SINGLE_BAND_METHODS,
    extract_watermark_fused,
    fuse_per_band_batch,
    fuse_per_band_watermarks,
)
from src.embedding import embed_watermark, precompute_host_svd
from src.metrics import compute_ber, compute_pearson_nc
from src.watermark import generate_binary_watermark, prepare_watermark_payload


def test_all_fusion_methods_recover_clean_and_handle_corrupted_band() -> None:
    y, x = np.mgrid[0:256, 0:256]
    host = np.clip(128.0 + 50.0 * np.sin(x / 18.0) * np.cos(y / 22.0), 0.0, 255.0)
    w_bin = generate_binary_watermark((32, 32), seed=42)
    payload = prepare_watermark_payload(w_bin, subband_shape=(128, 128), scale=255.0)
    alphas = {"LL": 0.008, "LH": 0.015, "HL": 0.015, "HH": 0.015}
    ref = precompute_host_svd(host)
    emb = embed_watermark(host, payload, alphas, host_ref=ref)
    att_u8 = jpeg_compression(emb.watermarked_u8, quality=80)

    pncs: dict[str, float] = {}
    bers: dict[str, float] = {}
    for method in FUSION_METHODS:
        res_clean = extract_watermark_fused(
            emb.watermarked_u8.astype(np.float64),
            ref,
            alphas,
            payload.v_we_t,
            method=method,
            w_shape=(32, 32),
            block_size=4,
        )
        assert compute_pearson_nc(payload.w_scaled, res_clean.fused_w255) > 0.90
        assert compute_ber(payload.w_bin, res_clean.extracted_bin) < 0.05

        res = extract_watermark_fused(
            att_u8.astype(np.float64),
            ref,
            alphas,
            payload.v_we_t,
            method=method,
            w_shape=(32, 32),
            block_size=4,
        )
        assert res.fused_w255.shape == (32, 32)
        assert np.isclose(sum(res.band_weights.values()), 1.0)
        pncs[method] = compute_pearson_nc(payload.w_scaled, res.fused_w255)
        bers[method] = compute_ber(payload.w_bin, res.extracted_bin)
        assert pncs[method] > 0.70

    assert bers["reliability_fisher_centered"] < 0.15
    assert bers["reliability_fisher_centered"] <= bers["equal"]


def test_single_band_and_majority_vote_behavior() -> None:
    w_bin = generate_binary_watermark((32, 32), seed=11)
    w_255 = w_bin * 255.0
    per_band = {
        "LL": w_255.copy(),
        "LH": w_255.copy(),
        "HL": w_255.copy(),
        "HH": 255.0 - w_255,  # completely inverted noisy HH
    }
    alphas = {"LL": 0.015, "LH": 0.010, "HL": 0.010, "HH": 0.010}
    fused_mv, bin_mv, _, _ = fuse_per_band_watermarks(per_band, alphas, method="majority_vote")
    assert compute_ber(w_bin, bin_mv) == pytest.approx(0.0)
    assert set(np.unique(fused_mv)).issubset({0.0, 255.0})

    for m in SINGLE_BAND_METHODS:
        fused_sb, _, w_map, _ = fuse_per_band_watermarks(per_band, alphas, method=m)
        band = m.removeprefix("single_")
        assert w_map[band] == pytest.approx(1.0)
        assert np.array_equal(fused_sb, per_band[band])
    assert set(ALL_DECODER_METHODS) == set(FUSION_METHODS) | set(DISCRETE_VOTE_METHODS) | set(SINGLE_BAND_METHODS)

    batch = fuse_per_band_batch(per_band, alphas, methods=ALL_DECODER_METHODS)
    for m in ALL_DECODER_METHODS:
        f_ref, b_ref, w_ref, r_ref = fuse_per_band_watermarks(per_band, alphas, method=m)
        f_b, b_b, w_b, r_b = batch[m]
        assert np.array_equal(f_b, f_ref)
        assert np.array_equal(b_b, b_ref)
        assert w_b == w_ref
        assert r_b == r_ref


def test_reliability_fisher_downweights_pure_noise_band() -> None:
    w_bin = generate_binary_watermark((32, 32), seed=5)
    w_255 = w_bin * 255.0
    rng = np.random.default_rng(99)
    per_band = {
        "LL": w_255 + rng.normal(0.0, 5.0, size=(32, 32)),
        "LH": w_255 + rng.normal(0.0, 8.0, size=(32, 32)),
        "HL": w_255 + rng.normal(0.0, 8.0, size=(32, 32)),
        "HH": rng.normal(127.5, 250.0, size=(32, 32)),  # severely corrupted HH band
    }
    alphas = {"LL": 0.010, "LH": 0.015, "HL": 0.015, "HH": 0.020}
    fused_eq, _, _, _ = fuse_per_band_watermarks(per_band, alphas, method="equal")
    fused_rel, bin_rel, weights, _ = fuse_per_band_watermarks(per_band, alphas, method="reliability_fisher")
    assert weights["HH"] < 0.05
    assert compute_pearson_nc(w_255, fused_rel) > compute_pearson_nc(w_255, fused_eq)
    assert compute_ber(w_bin, bin_rel) == pytest.approx(0.0)
