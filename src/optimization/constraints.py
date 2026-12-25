"""Constraint handling, domain bounds, Deb feasibility rules, and analytical L2 projection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from src.dwt import SUBBAND_NAMES

DEFAULT_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.003, 0.015),  # LL
    (0.003, 0.025),  # LH
    (0.003, 0.025),  # HL
    (0.003, 0.025),  # HH
)

SYMMETRIC_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.003, 0.025),
    (0.003, 0.025),
    (0.003, 0.025),
    (0.003, 0.025),
)

PSNR_MIN_DEFAULT: float = 38.0
SSIM_MIN_DEFAULT: float = 0.90


def bounds_to_arrays(
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert sequence of (low, high) tuples into lower and upper 1D float64 arrays."""
    lb = np.array([b[0] for b in bounds], dtype=np.float64)
    ub = np.array([b[1] for b in bounds], dtype=np.float64)
    if lb.shape != (4,) or ub.shape != (4,) or np.any(lb >= ub):
        raise ValueError(f"Invalid 4D bounds: {bounds}")
    return lb, ub


def alpha_vec_to_dict(alpha_vec: np.ndarray) -> dict[str, float]:
    """Map a 4-element vector [LL, LH, HL, HH] to a sub-band dictionary."""
    arr = np.asarray(alpha_vec, dtype=np.float64)
    if arr.shape != (4,):
        raise ValueError(f"Expected 4D alpha vector, got shape {arr.shape}")
    return {band: float(arr[idx]) for idx, band in enumerate(SUBBAND_NAMES)}


def clip_to_box(x: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Clip candidate vector strictly to [lb, ub]."""
    return np.clip(np.asarray(x, dtype=np.float64), lb, ub)


def midpoint_repair(x: np.ndarray, parent: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """JADE/L-SHADE midpoint boundary repair for box constraints."""
    out = np.asarray(x, dtype=np.float64).copy()
    p = np.asarray(parent, dtype=np.float64)
    low_mask = out < lb
    high_mask = out > ub
    out[low_mask] = 0.5 * (lb[low_mask] + p[low_mask])
    out[high_mask] = 0.5 * (ub[high_mask] + p[high_mask])
    return np.clip(out, lb, ub)


def compute_constraint_violation(
    psnr_u8: float,
    ssim_u8: float,
    psnr_min: float = PSNR_MIN_DEFAULT,
    ssim_min: float = SSIM_MIN_DEFAULT,
) -> float:
    """Compute dimensionless normalized constraint violation phi(alpha) >= 0."""
    v_psnr = max(0.0, (psnr_min - float(psnr_u8)) / psnr_min)
    v_ssim = max(0.0, (ssim_min - float(ssim_u8)) / (1.0 - ssim_min))
    return float(v_psnr + v_ssim)


def static_penalty_score(objective: float, phi: float, base_penalty: float = 10.0, slope: float = 100.0) -> float:
    """Standard static penalty scalarization for benchmark comparisons."""
    if phi <= 0.0:
        return float(objective)
    return float(objective - (base_penalty + slope * phi))


def deb_is_better(obj_a: float, phi_a: float, obj_b: float, phi_b: float) -> bool:
    """Deb's (2000) parameter-free feasibility-first comparison (maximizing obj, minimizing phi)."""
    feas_a = phi_a <= 0.0
    feas_b = phi_b <= 0.0
    if feas_a and not feas_b:
        return True
    if feas_b and not feas_a:
        return False
    if feas_a and feas_b:
        return obj_a > obj_b
    return phi_a < phi_b


def deb_rank_indices(objectives: np.ndarray, phis: np.ndarray) -> np.ndarray:
    """Sort indices in descending Deb feasibility-first quality order (best first)."""
    n = len(objectives)
    feas = np.where(phis <= 0.0)[0]
    infeas = np.where(phis > 0.0)[0]
    feas_sorted = feas[np.argsort(-objectives[feas], kind="mergesort")] if len(feas) else np.empty(0, dtype=int)
    infeas_sorted = infeas[np.argsort(phis[infeas], kind="mergesort")] if len(infeas) else np.empty(0, dtype=int)
    order = np.concatenate([feas_sorted, infeas_sorted])
    assert len(order) == n
    return order


def dominates_constrained(
    f_a: np.ndarray,
    phi_a: float,
    f_b: np.ndarray,
    phi_b: float,
) -> bool:
    """Constrained Domination Principle (Deb et al., 2002) for minimization objectives."""
    feas_a = phi_a <= 0.0
    feas_b = phi_b <= 0.0
    if feas_a and not feas_b:
        return True
    if feas_b and not feas_a:
        return False
    if not feas_a and not feas_b:
        return phi_a < phi_b
    return bool(np.all(f_a <= f_b) and np.any(f_a < f_b))


@dataclass(frozen=True)
class L2BallProjector:
    """Zero-NFE analytical L2-ball projector derived from orthonormal Haar + SVD identity.

    Pre-quantization MSE obeys:
        MSE_float(alpha) = c0 * ||alpha||_2^2,   c0 = ||W_exp||_F^2 / N_pixels
    Allowing safety slack delta_u8 (default 0.5 dB) around psnr_min gives the float-PSNR ball:
        R_max = sqrt(255^2 / (c0 * 10^((psnr_min - delta_u8) / 10)))
    """

    c0: float
    r_max: float
    psnr_cap_db: float
    lb: np.ndarray
    ub: np.ndarray

    @classmethod
    def from_payload(
        cls,
        w_exp: np.ndarray,
        image_shape: tuple[int, int],
        bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
        psnr_min: float = PSNR_MIN_DEFAULT,
        delta_u8: float = 0.5,
    ) -> L2BallProjector:
        n_pixels = float(image_shape[0] * image_shape[1])
        c0 = float(np.sum(np.asarray(w_exp, dtype=np.float64) ** 2)) / n_pixels
        p_cap = float(psnr_min - delta_u8)
        r_max = math.sqrt((255.0**2) / (c0 * (10.0 ** (p_cap / 10.0))))
        lb, ub = bounds_to_arrays(bounds)
        return cls(c0=c0, r_max=r_max, psnr_cap_db=p_cap, lb=lb, ub=ub)

    def predicted_float_psnr(self, alpha_vec: np.ndarray) -> float:
        """Return exact analytical pre-quantization float PSNR (dB) at zero image evaluations."""
        norm_sq = float(np.sum(np.asarray(alpha_vec, dtype=np.float64) ** 2))
        if norm_sq <= 0.0:
            return float("inf")
        mse = self.c0 * norm_sq
        return 10.0 * math.log10((255.0**2) / mse)

    def project(self, alpha_vec: np.ndarray) -> tuple[np.ndarray, bool]:
        """Exact Euclidean projection onto [lb, ub] intersected with {||x||_2 <= r_max}.

        Returns (projected_vector, was_projected).
        """
        x = clip_to_box(alpha_vec, self.lb, self.ub)
        norm = float(np.linalg.norm(x))
        if norm <= self.r_max + 1e-12:
            return x, False

        # Check if even the lower bound corner exceeds r_max (degenerate guard)
        if float(np.linalg.norm(self.lb)) >= self.r_max:
            return self.lb.copy(), True

        # Solve Euclidean projection onto box intersect L2 ball via exact 1D bisection on lambda >= 0:
        # x*(lambda) = clip(x / (1 + lambda), lb, ub)
        lo = 0.0
        hi = max(1.0, norm / max(self.r_max, 1e-12) - 1.0)
        while float(np.linalg.norm(np.clip(x / (1.0 + hi), self.lb, self.ub))) > self.r_max:
            hi *= 2.0
            if hi > 1e8:
                break

        for _ in range(50):
            mid = 0.5 * (lo + hi)
            cand = np.clip(x / (1.0 + mid), self.lb, self.ub)
            if float(np.linalg.norm(cand)) > self.r_max:
                lo = mid
            else:
                hi = mid

        projected = np.clip(x / (1.0 + hi), self.lb, self.ub)
        return projected, True


def generate_paired_lhs_population(
    n: int,
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    projector: L2BallProjector | None = None,
) -> np.ndarray:
    """Generate deterministic paired Latin Hypercube initial population.

    When n > 30 (e.g., 32 for L-SHADE), generates the first 30 points from a shared
    30-point LHS stream and appends deterministic LHS points from an auxiliary stream
    so that the first 30 points match N=30 optimizers identically for paired seeds.
    """
    lb, ub = bounds_to_arrays(bounds)
    base_n = min(n, 30)
    sampler_main = qmc.LatinHypercube(d=4, seed=seed)
    u_main = sampler_main.random(n=base_n)
    pop = lb + u_main * (ub - lb)

    if n > 30:
        extra = n - 30
        sampler_extra = qmc.LatinHypercube(d=4, seed=seed + 10000)
        u_extra = sampler_extra.random(n=extra)
        pop_extra = lb + u_extra * (ub - lb)
        pop = np.vstack([pop, pop_extra])

    if projector is not None:
        pop = np.array([projector.project(row)[0] for row in pop], dtype=np.float64)
    return pop
