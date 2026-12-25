"""Singular Value Decomposition (SVD) and reconstruction helpers."""

from __future__ import annotations

import numpy as np


def svd_decompose(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute thin SVD A = U @ S @ Vt returning (U, S_diag_matrix, Vt)."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix for SVD, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input matrix to svd_decompose contains NaN or Inf.")

    u, s, vt = np.linalg.svd(arr, full_matrices=False)
    return u, np.diag(s), vt


def svd_reconstruct(u: np.ndarray, s: np.ndarray, vt: np.ndarray) -> np.ndarray:
    """Reconstruct matrix A = U @ S @ Vt from SVD factors.

    Accepts either a 1D vector of singular values or a 2D matrix S (diagonal or modified).
    """
    u_arr = np.asarray(u, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    vt_arr = np.asarray(vt, dtype=np.float64)

    if s_arr.ndim == 1:
        s_mat = np.diag(s_arr)
    elif s_arr.ndim == 2:
        s_mat = s_arr
    else:
        raise ValueError(f"Singular value factor S must be 1D or 2D, got ndim={s_arr.ndim}")

    if u_arr.ndim != 2 or vt_arr.ndim != 2:
        raise ValueError(f"U and Vt must be 2D matrices, got U={u_arr.shape}, Vt={vt_arr.shape}")
    if u_arr.shape[1] != s_mat.shape[0] or s_mat.shape[1] != vt_arr.shape[0]:
        raise ValueError(
            f"Incompatible shapes for SVD reconstruction: U={u_arr.shape}, S={s_mat.shape}, Vt={vt_arr.shape}"
        )

    return u_arr @ s_mat @ vt_arr
