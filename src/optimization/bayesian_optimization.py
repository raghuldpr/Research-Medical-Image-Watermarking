"""Constrained Bayesian Optimization (Constrained Expected Improvement; Gardner et al., 2014)."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import norm, qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from src.optimization.budget_tracker import (
    BudgetExhaustedError,
    BudgetTracker,
    OptimizationResult,
)
from src.optimization.constraints import (
    DEFAULT_BOUNDS,
    PSNR_MIN_DEFAULT,
    SSIM_MIN_DEFAULT,
    bounds_to_arrays,
    generate_paired_lhs_population,
)


def _constrained_expected_improvement(
    mu_obj: np.ndarray,
    std_obj: np.ndarray,
    mu_psnr: np.ndarray,
    std_psnr: np.ndarray,
    mu_ssim: np.ndarray,
    std_ssim: np.ndarray,
    best_feas_obj: float | None,
    psnr_min: float = PSNR_MIN_DEFAULT,
    ssim_min: float = SSIM_MIN_DEFAULT,
) -> np.ndarray:
    """Compute Constrained EI = EI(x) * P(PSNR >= psnr_min) * P(SSIM >= ssim_min)."""
    p_psnr = norm.sf((psnr_min - mu_psnr) / np.maximum(std_psnr, 1e-9))
    p_ssim = norm.sf((ssim_min - mu_ssim) / np.maximum(std_ssim, 1e-9))
    p_feas = np.clip(p_psnr * p_ssim, 0.0, 1.0)

    if best_feas_obj is None:
        # Before first feasible point, maximize probability of feasibility
        return p_feas

    z = (mu_obj - best_feas_obj - 1e-4) / np.maximum(std_obj, 1e-9)
    ei = (mu_obj - best_feas_obj - 1e-4) * norm.cdf(z) + np.maximum(std_obj, 1e-9) * norm.pdf(z)
    ei = np.maximum(ei, 0.0)
    return ei * p_feas


def run_bayesian_optimization(
    tracker: BudgetTracker,
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    init_n: int = 40,
    batch_q: int = 20,
    n_candidates: int = 2000,
    psnr_min: float = PSNR_MIN_DEFAULT,
    ssim_min: float = SSIM_MIN_DEFAULT,
) -> OptimizationResult:
    """Run Batched Constrained Bayesian Optimization (q-CEI via Kriging Believer).

    Counts ALL evaluations including the initial `init_n` LHS design strictly inside `tracker`.
    Uses Matern-5/2 ARD GP surrogates for objective, PSNR, and SSIM, optimizing kernel
    hyperparameters up to N=300 and freezing tuned lengthscales afterwards for O(n^3) speed.
    """
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)
    span = ub - lb

    init_pop = generate_paired_lhs_population(init_n, bounds=bounds, seed=seed)
    x_obs_norm: list[np.ndarray] = []
    y_obj: list[float] = []
    y_psnr: list[float] = []
    y_ssim: list[float] = []

    try:
        for i in range(init_n):
            if tracker.remaining <= 0:
                break
            rec = tracker.evaluate(init_pop[i])
            x_obs_norm.append((rec.alpha - lb) / span)
            y_obj.append(rec.objective)
            y_psnr.append(rec.psnr_mean)
            y_ssim.append(rec.ssim_mean)

        kernel_obj = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(4) * 0.3, length_scale_bounds=(1e-2, 5.0), nu=2.5
        ) + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-7, 1e-1))
        kernel_psnr = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(4) * 0.3, length_scale_bounds=(1e-2, 5.0), nu=2.5
        ) + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-7, 1.0))
        kernel_ssim = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(4) * 0.3, length_scale_bounds=(1e-2, 5.0), nu=2.5
        ) + WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-8, 1e-1))

        last_opt_n = 0
        batch_idx = 0

        while tracker.remaining > 0:
            batch_idx += 1
            x_mat = np.asarray(x_obs_norm, dtype=np.float64)
            y_o = np.asarray(y_obj, dtype=np.float64)
            y_p = np.asarray(y_psnr, dtype=np.float64)
            y_s = np.asarray(y_ssim, dtype=np.float64)

            should_opt = (len(x_mat) <= 300 and (len(x_mat) - last_opt_n) >= 40) or batch_idx == 1
            opt_mode = "fmin_l_bfgs_b" if should_opt else None
            if should_opt:
                last_opt_n = len(x_mat)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp_obj = GaussianProcessRegressor(
                    kernel=kernel_obj, optimizer=opt_mode, n_restarts_optimizer=1 if should_opt else 0, normalize_y=True, random_state=seed
                ).fit(x_mat, y_o)
                gp_psnr = GaussianProcessRegressor(
                    kernel=kernel_psnr, optimizer=opt_mode, n_restarts_optimizer=1 if should_opt else 0, normalize_y=True, random_state=seed
                ).fit(x_mat, y_p)
                gp_ssim = GaussianProcessRegressor(
                    kernel=kernel_ssim, optimizer=opt_mode, n_restarts_optimizer=1 if should_opt else 0, normalize_y=True, random_state=seed
                ).fit(x_mat, y_s)

            if should_opt:
                kernel_obj = gp_obj.kernel_
                kernel_psnr = gp_psnr.kernel_
                kernel_ssim = gp_ssim.kernel_

            # Candidate pool: global Sobol/LHS + local perturbations around best feasible point
            sampler = qmc.LatinHypercube(d=4, seed=seed + batch_idx * 97)
            cand_norm = sampler.random(n=n_candidates)
            if tracker.best_feasible is not None:
                best_norm = (tracker.best_feasible.alpha - lb) / span
                local = np.clip(best_norm + rng.normal(0.0, 0.08, size=(400, 4)), 0.0, 1.0)
                cand_norm = np.vstack([cand_norm, local])

            # Kriging Believer batch selection
            q_now = min(batch_q, tracker.remaining)
            x_aug = x_mat.copy()
            yo_aug = y_o.copy()
            yp_aug = y_p.copy()
            ys_aug = y_s.copy()
            selected_real: list[np.ndarray] = []

            best_f_obj = tracker.best_feasible.objective if tracker.best_feasible is not None else None

            for _ in range(q_now):
                mu_o, std_o = gp_obj.predict(cand_norm, return_std=True)
                mu_p, std_p = gp_psnr.predict(cand_norm, return_std=True)
                mu_s, std_s = gp_ssim.predict(cand_norm, return_std=True)
                cei = _constrained_expected_improvement(
                    mu_o, std_o, mu_p, std_p, mu_s, std_s, best_f_obj, psnr_min, ssim_min
                )
                # Penalize exact duplicates already chosen in this batch
                best_idx = int(np.argmax(cei))
                chosen_norm = cand_norm[best_idx]
                selected_real.append(lb + chosen_norm * span)

                # Hallucinate Kriging Believer observation (without hyperparameter optimization)
                x_aug = np.vstack([x_aug, chosen_norm])
                yo_aug = np.append(yo_aug, mu_o[best_idx])
                yp_aug = np.append(yp_aug, mu_p[best_idx])
                ys_aug = np.append(ys_aug, mu_s[best_idx])

                if len(selected_real) < q_now:
                    gp_obj = GaussianProcessRegressor(kernel=kernel_obj, optimizer=None, normalize_y=True).fit(x_aug, yo_aug)
                    gp_psnr = GaussianProcessRegressor(kernel=kernel_psnr, optimizer=None, normalize_y=True).fit(x_aug, yp_aug)
                    gp_ssim = GaussianProcessRegressor(kernel=kernel_ssim, optimizer=None, normalize_y=True).fit(x_aug, ys_aug)

            for x_real in selected_real:
                if tracker.remaining <= 0:
                    break
                rec = tracker.evaluate(x_real)
                x_obs_norm.append((rec.alpha - lb) / span)
                y_obj.append(rec.objective)
                y_psnr.append(rec.psnr_mean)
                y_ssim.append(rec.ssim_mean)
    except BudgetExhaustedError:
        pass

    return tracker.build_result(
        algorithm="Constrained-BO",
        seed=seed,
        extra_info={"init_n": init_n, "batch_q": batch_q, "n_candidates": n_candidates},
    )
