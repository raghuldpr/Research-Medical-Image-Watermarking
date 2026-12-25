"""CMA-ES: Covariance Matrix Adaptation Evolution Strategy (Hansen & Ostermeier, 2001)."""

from __future__ import annotations

import math

import numpy as np

from src.optimization.budget_tracker import (
    BudgetExhaustedError,
    BudgetTracker,
    OptimizationResult,
)
from src.optimization.constraints import (
    DEFAULT_BOUNDS,
    bounds_to_arrays,
    clip_to_box,
    deb_rank_indices,
    generate_paired_lhs_population,
)


def run_cma_es(
    tracker: BudgetTracker,
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    use_deb: bool = True,
    init_lhs_n: int = 30,
) -> OptimizationResult:
    """Run (mu/mu_w, lambda)-CMA-ES on normalized [0, 1]^4 domain with paired LHS warm-start.

    Normalizing [lb, ub] -> [0, 1]^4 avoids scale bias between LL (0.003..0.015) and
    detail bands (0.003..0.025). Evaluates the paired 30-point LHS initial pool first for
    fair initialization parity, then runs CMA-ES generations from the top feasible/best mean.
    """
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)
    span = ub - lb
    dim = 4

    lam = 4 + math.floor(3.0 * math.log(dim))  # 8
    mu = lam // 2  # 4
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=np.float64))
    weights /= np.sum(weights)
    mu_eff = float(1.0 / np.sum(weights**2))

    # Standard Hansen strategy parameters
    cc = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
    cs = (mu_eff + 2.0) / (dim + mu_eff + 5.0)
    c1 = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
    cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dim + 2.0) ** 2 + mu_eff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (dim + 1.0)) - 1.0) + cs
    chi_n = math.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))

    init_pop = generate_paired_lhs_population(init_lhs_n, bounds=bounds, seed=seed)
    init_objs = np.full(init_lhs_n, -np.inf, dtype=np.float64)
    init_phis = np.full(init_lhs_n, np.inf, dtype=np.float64)
    init_pens = np.full(init_lhs_n, -np.inf, dtype=np.float64)

    try:
        for i in range(init_lhs_n):
            rec = tracker.evaluate(init_pop[i])
            init_objs[i] = rec.objective
            init_phis[i] = rec.phi
            init_pens[i] = rec.penalty_score

        if use_deb:
            init_order = deb_rank_indices(init_objs, init_phis)
        else:
            init_order = np.argsort(-init_pens, kind="mergesort")

        # Initialize normalized mean from weighted top mu points of paired LHS
        top_norm = (init_pop[init_order[:mu]] - lb) / span
        xmean = np.sum(weights[:, None] * top_norm, axis=0)
        sigma = 0.25
        c_mat = np.eye(dim, dtype=np.float64)
        pc = np.zeros(dim, dtype=np.float64)
        ps = np.zeros(dim, dtype=np.float64)
        b_mat = np.eye(dim, dtype=np.float64)
        d_vec = np.ones(dim, dtype=np.float64)
        invsqrt_c = np.eye(dim, dtype=np.float64)
        eigen_eval = 0
        count_eval = 0

        while tracker.remaining > 0:
            arz = rng.normal(0.0, 1.0, size=(lam, dim))
            ary = arz @ (b_mat * d_vec).T
            arx_norm = np.clip(xmean + sigma * ary, 0.0, 1.0)
            arx_real = np.array([clip_to_box(lb + row * span, lb, ub) for row in arx_norm], dtype=np.float64)

            eval_objs = np.full(lam, -np.inf, dtype=np.float64)
            eval_phis = np.full(lam, np.inf, dtype=np.float64)
            eval_pens = np.full(lam, -np.inf, dtype=np.float64)
            n_eval = 0

            for k in range(lam):
                if tracker.remaining <= 0:
                    break
                rec = tracker.evaluate(arx_real[k])
                eval_objs[k] = rec.objective
                eval_phis[k] = rec.phi
                eval_pens[k] = rec.penalty_score
                n_eval += 1
                count_eval += 1

            if n_eval < mu:
                break

            if use_deb:
                order = deb_rank_indices(eval_objs[:n_eval], eval_phis[:n_eval])
            else:
                order = np.argsort(-eval_pens[:n_eval], kind="mergesort")

            sel_norm = (arx_real[order[:mu]] - lb) / span
            xold = xmean.copy()
            xmean = np.sum(weights[:, None] * sel_norm, axis=0)
            y_w = (xmean - xold) / max(sigma, 1e-12)

            ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mu_eff) * (invsqrt_c @ y_w)
            norm_ps = float(np.linalg.norm(ps))
            hsig = (
                1.0
                if norm_ps / math.sqrt(max(1e-12, 1.0 - (1.0 - cs) ** (2.0 * count_eval / lam)))
                < (1.4 + 2.0 / (dim + 1.0)) * chi_n
                else 0.0
            )
            pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mu_eff) * y_w

            artmp = (sel_norm - xold) / max(sigma, 1e-12)
            c_mat = (
                (1.0 - c1 - cmu) * c_mat
                + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * c_mat)
                + cmu * (artmp.T @ np.diag(weights) @ artmp)
            )
            c_mat = 0.5 * (c_mat + c_mat.T)
            sigma *= math.exp((cs / damps) * (norm_ps / chi_n - 1.0))
            sigma = float(np.clip(sigma, 1e-4, 0.5))

            if count_eval - eigen_eval >= lam / ((c1 + cmu) * dim * 10.0):
                eigen_eval = count_eval
                eigvals, eigvecs = np.linalg.eigh(c_mat)
                eigvals = np.maximum(eigvals, 1e-12)
                d_vec = np.sqrt(eigvals)
                b_mat = eigvecs
                invsqrt_c = eigvecs @ np.diag(1.0 / d_vec) @ eigvecs.T
    except BudgetExhaustedError:
        pass

    return tracker.build_result(
        algorithm="CMA-ES",
        seed=seed,
        extra_info={"lambda": lam, "mu": mu, "use_deb": use_deb, "init_lhs_n": init_lhs_n},
    )
