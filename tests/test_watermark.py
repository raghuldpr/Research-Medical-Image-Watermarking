"""Unit tests for watermark generation, Kronecker expansion, and principal component prep."""

from __future__ import annotations

import numpy as np
import pytest

from src.watermark import (
    generate_binary_watermark,
    kronecker_expand,
    kronecker_pool,
    prepare_watermark_payload,
    scale_watermark,
)


def test_binary_watermark_reproducible_and_binary() -> None:
    w1 = generate_binary_watermark((64, 64), seed=42)
    w2 = generate_binary_watermark((64, 64), seed=42)
    assert w1.shape == (64, 64)
    assert np.array_equal(w1, w2)
    assert set(np.unique(w1)).issubset({0.0, 1.0})

    w_sparse = generate_binary_watermark((64, 64), seed=201, ones_prob=0.20)
    w_dense = generate_binary_watermark((64, 64), seed=301, ones_prob=0.80)
    assert 0.15 <= float(np.mean(w_sparse)) <= 0.25
    assert 0.75 <= float(np.mean(w_dense)) <= 0.85


def test_kronecker_expand_and_pool_exact_inverse() -> None:
    w_bin = generate_binary_watermark((64, 64), seed=42)
    w_scaled = scale_watermark(w_bin, 255.0)
    w_exp = kronecker_expand(w_scaled, block_size=8)

    assert w_exp.shape == (512, 512)
    assert np.all(w_exp[:8, :8] == w_scaled[0, 0])

    w_pooled = kronecker_pool(w_exp, target_shape=(64, 64), block_size=8)
    assert np.allclose(w_pooled, w_scaled, atol=1e-12)


def test_prepare_watermark_payload_svd_identity() -> None:
    w_bin = generate_binary_watermark((64, 64), seed=42)
    payload = prepare_watermark_payload(w_bin, subband_shape=(512, 512), scale=255.0)

    assert payload.block_size == 8
    assert payload.p_we.shape == (512, 512)
    assert payload.v_we_t.shape == (512, 512)
    assert payload.svd_rank <= 64

    reconstructed_exp = payload.p_we @ payload.v_we_t
    assert np.allclose(reconstructed_exp, payload.w_exp, atol=1e-9)


def test_watermark_dimension_validation() -> None:
    w_bin = generate_binary_watermark((64, 64), seed=42)
    with pytest.raises(ValueError):
        prepare_watermark_payload(w_bin, subband_shape=(500, 500))
    with pytest.raises(ValueError):
        kronecker_pool(np.zeros((100, 100)), target_shape=(64, 64), block_size=8)
