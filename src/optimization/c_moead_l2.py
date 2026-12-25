"""C-MOEA/D-L2: Physics-Projected Constrained Multi-Objective Evolutionary Algorithm Based on Decomposition."""

from __future__ import annotations

import numpy as np

from src.optimization.budget_tracker import (
    BudgetExhaustedError,
    BudgetTracker,
    OptimizationResult,
)
from src.optimization.constraints import (
    DEFAULT_BOUNDS,
    PSNR_MIN_DEFAULT,
    L2BallProjector,
    bounds_to_arrays,
    clip_to_box,
    generate_paired_lhs_population,
)
from src.optimization.mo_utils import (
    generate_weight_vectors,
    polynomial_mutation,
    update_pareto_archive,
)


def _norm_tchebycheff(
    f_vec: np.ndarray,
    weight: np.ndarray,
    z_star: np.ndarray,
    z_nadir: np.ndarray,
) -> float:
    scale = np.maximum(z_nadir - z_star, 1e-6)
    normed = np.abs(f_vec - z_star) / scale
    return float(np.max(weight * normed)) + 1e-3 * float(np.sum(normed))


def _constrained_tchebycheff_better(
    f_cand: np.ndarray,
    phi_cand: float,
    f_old: np.ndarray,
    phi_old: float,
    weight: np.ndarray,
    z_star: np.ndarray,
    z_nadir: np.ndarray,
    eps_tol: float = 0.0,
) -> bool:
    eff_cand = max(0.0, phi_cand - eps_tol)
    eff_old = max(0.0, phi_old - eps_tol)
    if eff_cand == 0.0 and eff_old > 0.0:
        return True
    if eff_cand > 0.0 and eff_old == 0.0:
        return False
    if eff_cand > 0.0 and eff_old > 0.0:
        return eff_cand < eff_old
    return _norm_tchebycheff(f_cand, weight, z_star, z_nadir) < _norm_tchebycheff(f_old, weight, z_star, z_nadir)


def run_c_moead_l2(
    tracker: BudgetTracker,
    w_exp: np.ndarray,
    image_shape: tuple[int, int],
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    pop_size: int = 30,
    n_neighbors: int = 6,
    max_replace: int = 2,
    delta_nbr: float = 0.9,
    f_de: float = 0.5,
    delta_u8: float = 0.5,
    use_l2_projection: bool = True,
    use_constraint_decomposition: bool = True,
    use_adaptive_epsilon: bool = True,
    algorithm_name: str = "C-MOEA/D-L2",
) -> OptimizationResult:
    """Run C-MOEA/D-L2 (supports modular ablation across L2 projection and constraint decomposition)."""
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)

    projector = (
        L2BallProjector.from_payload(w_exp, image_shape, bounds=bounds, psnr_min=PSNR_MIN_DEFAULT, delta_u8=delta_u8)
        if use_l2_projection
        else None
    )

    weights = generate_weight_vectors(pop_size, n_obj=3)
    dist_mat = np.linalg.norm(weights[:, None, :] - weights[None, :, :], axis=2)
    neighbors = np.argsort(dist_mat, axis=1)[:, :n_neighbors]

    init_x = generate_paired_lhs_population(pop_size, bounds=bounds, seed=seed, projector=None)
    if projector is not None:
        for i in range(pop_size):
            proj_x, was_proj = projector.project(init_x[i])
            init_x[i] = proj_x
            tracker.record_analytical_projection(was_proj)

    pop_recs = []
    archive = []
    z_star = np.full(3, np.inf, dtype=np.float64)
    z_nadir = np.full(3, -np.inf, dtype=np.float64)
    eps0 = 0.0

    try:
        for i in range(pop_size):
            rec = tracker.evaluate(init_x[i])
            pop_recs.append(rec)
            z_star = np.minimum(z_star, rec.objectives_vec)
            z_nadir = np.maximum(z_nadir, rec.objectives_vec)
            archive = update_pareto_archive(archive, rec)

        phis_init = [r.phi for r in pop_recs if r.phi > 0.0]
        eps0 = float(np.median(phis_init)) * 0.5 if (phis_init and use_adaptive_epsilon) else 0.0

        while tracker.remaining > 0:
            progress = float(tracker.nfe) / float(tracker.max_nfe)
            if use_adaptive_epsilon and progress < 0.15:
                eps_tol = eps0 * ((1.0 - progress / 0.15) ** 2)
            else:
                eps_tol = 0.0

            for j in range(pop_size):
                if tracker.remaining <= 0:
                    break
                pool = neighbors[j] if rng.random() < delta_nbr else np.arange(pop_size)
                r1, r2, r3 = rng.choice(pool, size=3, replace=False)
                trial = pop_recs[r1].alpha + f_de * (pop_recs[r2].alpha - pop_recs[r3].alpha)
                trial = clip_to_box(trial, lb, ub)
                trial = polynomial_mutation(trial, lb, ub, rng)
                if projector is not None:
                    trial, was_proj = projector.project(trial)
                    tracker.record_analytical_projection(was_proj)

                cand = tracker.evaluate(trial)
                archive = update_pareto_archive(archive, cand)

                if cand.feasible or not any(r.feasible for r in pop_recs):
                    z_star = np.minimum(z_star, cand.objectives_vec)
                    z_nadir = np.maximum(z_nadir, cand.objectives_vec)

                replaced = 0
                for k in rng.permutation(neighbors[j]):
                    if use_constraint_decomposition:
                        better = _constrained_tchebycheff_better(
                            cand.objectives_vec,
                            cand.phi,
                            pop_recs[k].objectives_vec,
                            pop_recs[k].phi,
                            weights[k],
                            z_star,
                            z_nadir,
                            eps_tol=eps_tol,
                        )
                    else:
                        g_cand = _norm_tchebycheff(cand.objectives_vec, weights[k], z_star, z_nadir) + (
                            10.0 * cand.phi if cand.phi > 0.0 else 0.0
                        )
                        g_old = _norm_tchebycheff(pop_recs[k].objectives_vec, weights[k], z_star, z_nadir) + (
                            10.0 * pop_recs[k].phi if pop_recs[k].phi > 0.0 else 0.0
                        )
                        better = g_cand < g_old

                    if better:
                        pop_recs[k] = cand
                        replaced += 1
                        if replaced >= max_replace:
                            break
    except BudgetExhaustedError:
        pass

    return tracker.build_result(
        algorithm=algorithm_name,
        seed=seed,
        pareto_archive=archive,
        extra_info={
            "pop_size": pop_size,
            "use_l2_projection": use_l2_projection,
            "use_constraint_decomposition": use_constraint_decomposition,
            "use_adaptive_epsilon": use_adaptive_epsilon,
            "archive_size": len(archive),
            "r_max": projector.r_max if projector else None,
        },
    )
