"""Unit tests for SVD decomposition and reconstruction."""

from __future__ import annotations

import numpy as np
import pytest

from src.svd import svd_decompose, svd_reconstruct


def test_svd_decompose_and_reconstruct_exact() -> None:
    rng = np.random.default_rng(7)
    mat = rng.normal(100.0, 30.0, size=(64, 64))
    u, s_mat, vt = svd_decompose(mat)

    assert u.shape == (64, 64)
    assert s_mat.shape == (64, 64)
    assert vt.shape == (64, 64)
    assert np.allclose(u.T @ u, np.eye(64), atol=1e-10)
    assert np.allclose(vt @ vt.T, np.eye(64), atol=1e-10)
    assert np.allclose(s_mat, np.diag(np.diag(s_mat)), atol=1e-12)

    recon = svd_reconstruct(u, s_mat, vt)
    assert np.allclose(recon, mat, atol=1e-10)

    recon_1d = svd_reconstruct(u, np.diag(s_mat), vt)
    assert np.allclose(recon_1d, mat, atol=1e-10)


def test_svd_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        svd_decompose(np.ones((4, 4, 2)))
    with pytest.raises(ValueError):
        svd_decompose(np.array([[1.0, np.nan], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        svd_reconstruct(np.eye(4), np.eye(3), np.eye(4))
