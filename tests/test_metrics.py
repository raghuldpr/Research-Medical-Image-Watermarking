"""Unit tests for PSNR, SSIM, NC, BER, and binomial confidence intervals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.metrics import (
    clopper_pearson_ci,
    compute_ber,
    compute_pearson_nc,
    compute_psnr,
    compute_ssim,
    compute_uncentered_nc,
    wilson_ci,
)


def test_psnr_and_ssim_identities() -> None:
    img = np.arange(64 * 64, dtype=np.float64).reshape(64, 64) % 256.0
    assert math.isinf(compute_psnr(img, img))
    assert compute_ssim(img, img) == pytest.approx(1.0, abs=1e-12)

    perturbed = img.copy()
    perturbed[0, 0] += 1.0
    expected_mse = 1.0 / (64 * 64)
    expected_psnr = 10.0 * math.log10((255.0 ** 2) / expected_mse)
    assert compute_psnr(img, perturbed) == pytest.approx(expected_psnr, rel=1e-9)


def test_nc_and_ber_behavior() -> None:
    rng = np.random.default_rng(5)
    w1 = rng.integers(0, 2, size=(64, 64)).astype(np.float64)
    w2 = rng.integers(0, 2, size=(64, 64)).astype(np.float64)

    assert compute_pearson_nc(w1, w1) == pytest.approx(1.0, abs=1e-12)
    assert compute_uncentered_nc(w1, w1) == pytest.approx(1.0, abs=1e-12)
    assert compute_ber(w1, w1) == 0.0
    assert compute_ber(w1, 1.0 - w1) == 1.0

    # Zero-mean Pearson NC on independent binary matrices stays near 0, whereas uncentered NC is ~0.5
    assert abs(compute_pearson_nc(w1, w2)) < 0.1
    assert compute_uncentered_nc(w1, w2) > 0.4


def test_binomial_cis_for_zero_successes() -> None:
    lo, hi = clopper_pearson_ci(0, 1000)
    assert lo == 0.0
    assert hi == pytest.approx(0.003682, abs=1e-5)

    w_lo, w_hi = wilson_ci(0, 1000)
    assert w_lo == 0.0
    assert w_hi == pytest.approx(0.003827, abs=1e-5)

    with pytest.raises(ValueError):
        clopper_pearson_ci(-1, 100)
