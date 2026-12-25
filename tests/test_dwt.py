"""Unit tests for 1-level 2D Haar DWT and inverse DWT."""

from __future__ import annotations

import numpy as np
import pytest

from src.dwt import SUBBAND_NAMES, haar_dwt2, haar_idwt2


def test_haar_dwt_idwt_perfect_reconstruction() -> None:
    rng = np.random.default_rng(123)
    img = rng.uniform(0.0, 255.0, size=(128, 128))
    subbands = haar_dwt2(img)

    assert tuple(subbands.keys()) == SUBBAND_NAMES
    for band in SUBBAND_NAMES:
        assert subbands[band].shape == (64, 64)
        assert subbands[band].dtype == np.float64

    recon = haar_idwt2(subbands)
    assert recon.shape == img.shape
    assert np.allclose(recon, img, atol=1e-10)


def test_haar_dwt_rejects_odd_or_non_2d() -> None:
    with pytest.raises(ValueError):
        haar_dwt2(np.zeros((63, 64)))
    with pytest.raises(ValueError):
        haar_dwt2(np.zeros((64, 64, 3)))


def test_haar_idwt_rejects_missing_or_mismatched_band() -> None:
    sb = haar_dwt2(np.zeros((32, 32)))
    with pytest.raises(KeyError):
        haar_idwt2({"LL": sb["LL"], "LH": sb["LH"], "HL": sb["HL"]})
    sb["HH"] = np.zeros((8, 8))
    with pytest.raises(ValueError):
        haar_idwt2(sb)
