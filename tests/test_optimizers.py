"""Unit tests verifying budget parity, determinism, and bounds across all 13 optimization algorithms."""

from __future__ import annotations

import numpy as np
import pytest

from src.optimization.bayesian_optimization import run_bayesian_optimization
from src.optimization.budget_tracker import BudgetTracker, EvaluationRecord
from src.optimization.c_moead_l2 import run_c_moead_l2
from src.optimization.clpso import run_clpso
from src.optimization.cma_es import run_cma_es
from src.optimization.constraints import (
    DEFAULT_BOUNDS,
    bounds_to_arrays,
    compute_constraint_violation,
    static_penalty_score,
)
from src.optimization.de import run_de
from src.optimization.jade import run_jade
from src.optimization.lshade import run_lshade
from src.optimization.moead import run_moead
from src.optimization.mopso import run_mopso
from src.optimization.nsga2 import run_nsga2
from src.optimization.pso import run_pso
from src.optimization.sfc_lshade import run_sfc_lshade
from src.optimization.ss_clpso import run_ss_clpso


def _surrogate_eval(alpha_vec: np.ndarray) -> EvaluationRecord:
    """Fast analytical surrogate preserving realistic curved PSNR/SSIM constraints for unit testing."""
    a = np.asarray(alpha_vec, dtype=np.float64)
    # Emulate L2 PSNR behavior and anisotropic SSIM (LL/LH tighter than HL/HH)
    norm_sq = float(np.sum(a**2))
    psnr = 49.0 - 10.0 * np.log10(max(norm_sq / 1e-4, 1e-6))
    ssim = float(1.0 - 180.0 * (1.25 * a[0] ** 2 + 1.2 * a[1] ** 2 + 0.85 * a[2] ** 2 + 0.95 * a[3] ** 2))
    pnc_clean = float(1.0 - 0.04 * np.exp(-float(np.mean(a)) * 300.0))
    pnc_att = float(0.75 + 0.22 * (1.0 - np.exp(-(3.0 * a[0] + 2.0 * a[1] + 2.5 * a[2] + 1.5 * a[3]) * 18.0)))
    pnc_worst = max(0.0, pnc_att - 0.08)

    psnr_norm = float(np.clip((psnr - 35.0) / 20.0, 0.0, 1.0))
    obj = 0.25 * psnr_norm + 0.25 * ssim + 0.50 * (0.75 * pnc_att + 0.25 * pnc_worst)
    phi = compute_constraint_violation(psnr, ssim)
    feas = phi <= 0.0
    pen = static_penalty_score(obj, phi)
    f_vec = np.array([1.0 - 0.5 * (psnr_norm + ssim), 1.0 - pnc_clean, 1.0 - pnc_att], dtype=np.float64)

    return EvaluationRecord(
        nfe=0,
        alpha=a.copy(),
        objective=obj,
        penalty_score=pen,
        phi=phi,
        feasible=feas,
        psnr_mean=psnr,
        psnr_min=psnr - 0.3,
        ssim_mean=ssim,
        ssim_min=ssim - 0.02,
        pnc_clean_mean=pnc_clean,
        unc_clean_mean=pnc_clean,
        ber_clean_mean=0.001,
        ber_clean_max=0.005,
        pnc_attack_mean=pnc_att,
        pnc_attack_worst=pnc_worst,
        ber_attack_mean=0.05,
        ber_attack_worst=0.12,
        per_attack_pnc={"mock": pnc_att},
        objectives_vec=f_vec,
        eval_time_sec=0.0001,
    )


DUMMY_W_EXP = np.full((64, 64), 255.0 / 2.0, dtype=np.float64)
DUMMY_IMG_SHAPE = (128, 128)


@pytest.mark.parametrize(
    "name,runner",
    [
        ("PSO", lambda tr, sd: run_pso(tr, DEFAULT_BOUNDS, seed=sd)),
        ("DE", lambda tr, sd: run_de(tr, DEFAULT_BOUNDS, seed=sd)),
        ("JADE", lambda tr, sd: run_jade(tr, DEFAULT_BOUNDS, seed=sd)),
        ("L-SHADE", lambda tr, sd: run_lshade(tr, DEFAULT_BOUNDS, seed=sd)),
        ("CLPSO", lambda tr, sd: run_clpso(tr, DEFAULT_BOUNDS, seed=sd)),
        ("CMA-ES", lambda tr, sd: run_cma_es(tr, DEFAULT_BOUNDS, seed=sd)),
        ("NSGA-II", lambda tr, sd: run_nsga2(tr, DEFAULT_BOUNDS, seed=sd)),
        ("MOEA/D", lambda tr, sd: run_moead(tr, DEFAULT_BOUNDS, seed=sd)),
        ("MOPSO", lambda tr, sd: run_mopso(tr, DEFAULT_BOUNDS, seed=sd)),
        ("SFC-LSHADE", lambda tr, sd: run_sfc_lshade(tr, DUMMY_W_EXP, DUMMY_IMG_SHAPE, DEFAULT_BOUNDS, seed=sd)),
        ("SS-CLPSO", lambda tr, sd: run_ss_clpso(tr, DUMMY_W_EXP, DUMMY_IMG_SHAPE, DEFAULT_BOUNDS, seed=sd)),
        ("C-MOEA/D-L2", lambda tr, sd: run_c_moead_l2(tr, DUMMY_W_EXP, DUMMY_IMG_SHAPE, DEFAULT_BOUNDS, seed=sd)),
        ("Constrained-BO", lambda tr, sd: run_bayesian_optimization(tr, DEFAULT_BOUNDS, seed=sd, init_n=20, batch_q=15, n_candidates=400)),
    ],
)
def test_all_13_algorithms_budget_determinism_and_bounds(name, runner) -> None:
    budget = 90
    lb, ub = bounds_to_arrays(DEFAULT_BOUNDS)

    t1 = BudgetTracker(_surrogate_eval, max_nfe=budget)
    r1 = runner(t1, 42)
    t2 = BudgetTracker(_surrogate_eval, max_nfe=budget)
    r2 = runner(t2, 42)

    assert r1.budget_used == budget, f"{name} used {r1.budget_used} != {budget}"
    assert np.all(r1.best_alpha >= lb - 1e-12) and np.all(r1.best_alpha <= ub + 1e-12)
    assert np.allclose(r1.best_alpha, r2.best_alpha, atol=1e-12), f"{name} is not deterministic under seed=42"
    assert r1.feasible_found is True, f"{name} failed to find any feasible point on surrogate"


def test_ablation_configurations_execute_cleanly() -> None:
    for flags in [(False, False, False), (True, False, False), (False, True, False), (True, True, False), (True, True, True)]:
        t = BudgetTracker(_surrogate_eval, max_nfe=70)
        res = run_sfc_lshade(
            t, DUMMY_W_EXP, DUMMY_IMG_SHAPE, DEFAULT_BOUNDS, seed=42,
            use_l2_projection=flags[0], use_deb_selection=flags[1], use_adaptive_search=flags[2]
        )
        assert res.budget_used == 70
        assert res.feasible_found is True
