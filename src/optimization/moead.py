"""Standard MOEA/D (Zhang & Li, 2007) multi-objective benchmark optimizer."""

from __future__ import annotations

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
    generate_paired_lhs_population,
)
from src.optimization.mo_utils import (
    generate_weight_vectors,
    polynomial_mutation,
    update_pareto_archive,
)


def _penalized_tchebycheff(
    f_vec: np.ndarray,
    phi: float,
    weight: np.ndarray,
    z_star: np.ndarray,
    penalty_weight: float = 10.0,
) -> float:
    te = float(np.max(weight * np.abs(f_vec - z_star))) + 1e-3 * float(np.sum(np.abs(f_vec - z_star)))
    return te + (penalty_weight * phi if phi > 0.0 else 0.0)


def run_moead(
    tracker: BudgetTracker,
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    pop_size: int = 30,
    n_neighbors: int = 6,
    max_replace: int = 2,
    delta_nbr: float = 0.9,
    f_de: float = 0.5,
) -> OptimizationResult:
    """Run Standard MOEA/D with Tchebycheff decomposition and static constraint penalty."""
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)

    weights = generate_weight_vectors(pop_size, n_obj=3)
    dist_mat = np.linalg.norm(weights[:, None, :] - weights[None, :, :], axis=2)
    neighbors = np.argsort(dist_mat, axis=1)[:, :n_neighbors]

    init_x = generate_paired_lhs_population(pop_size, bounds=bounds, seed=seed)
    pop_recs = []
    archive = []
    z_star = np.full(3, np.inf, dtype=np.float64)

    try:
        for i in range(pop_size):
            rec = tracker.evaluate(init_x[i])
            pop_recs.append(rec)
            z_star = np.minimum(z_star, rec.objectives_vec)
            archive = update_pareto_archive(archive, rec)

        while tracker.remaining > 0:
            for j in range(pop_size):
                if tracker.remaining <= 0:
                    break
                pool = neighbors[j] if rng.random() < delta_nbr else np.arange(pop_size)
                r1, r2, r3 = rng.choice(pool, size=3, replace=False)
                trial = pop_recs[r1].alpha + f_de * (pop_recs[r2].alpha - pop_recs[r3].alpha)
                trial = clip_to_box(trial, lb, ub)
                trial = polynomial_mutation(trial, lb, ub, rng)

                cand = tracker.evaluate(trial)
                z_star = np.minimum(z_star, cand.objectives_vec)
                archive = update_pareto_archive(archive, cand)

                replaced = 0
                for k in rng.permutation(neighbors[j]):
                    g_cand = _penalized_tchebycheff(cand.objectives_vec, cand.phi, weights[k], z_star)
                    g_old = _penalized_tchebycheff(pop_recs[k].objectives_vec, pop_recs[k].phi, weights[k], z_star)
                    if g_cand < g_old:
                        pop_recs[k] = cand
                        replaced += 1
                        if replaced >= max_replace:
                            break
    except BudgetExhaustedError:
        pass

    return tracker.build_result(
        algorithm="MOEA/D",
        seed=seed,
        pareto_archive=archive,
        extra_info={"pop_size": pop_size, "n_neighbors": n_neighbors, "archive_size": len(archive)},
    )
