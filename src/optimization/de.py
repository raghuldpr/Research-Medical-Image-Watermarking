"""Standard Differential Evolution (DE/rand/1/bin) benchmark optimizer."""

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
    deb_is_better,
    generate_paired_lhs_population,
)


def run_de(
    tracker: BudgetTracker,
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    pop_size: int = 30,
    f_scale: float = 0.5,
    cr_prob: float = 0.7,
    use_deb: bool = False,
) -> OptimizationResult:
    """Run canonical DE/rand/1/bin under strict NFE budget parity."""
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)
    pop = generate_paired_lhs_population(pop_size, bounds=bounds, seed=seed)

    objs = np.full(pop_size, -np.inf, dtype=np.float64)
    phis = np.full(pop_size, np.inf, dtype=np.float64)
    pens = np.full(pop_size, -np.inf, dtype=np.float64)

    def _is_better(obj_a: float, phi_a: float, pen_a: float, obj_b: float, phi_b: float, pen_b: float) -> bool:
        if use_deb:
            return deb_is_better(obj_a, phi_a, obj_b, phi_b)
        return pen_a > pen_b

    try:
        for i in range(pop_size):
            rec = tracker.evaluate(pop[i])
            objs[i] = rec.objective
            phis[i] = rec.phi
            pens[i] = rec.penalty_score

        while tracker.remaining > 0:
            for i in range(pop_size):
                if tracker.remaining <= 0:
                    break
                candidates = [idx for idx in range(pop_size) if idx != i]
                r1, r2, r3 = rng.choice(candidates, size=3, replace=False)
                mutant = pop[r1] + f_scale * (pop[r2] - pop[r3])
                mutant = clip_to_box(mutant, lb, ub)

                trial = pop[i].copy()
                j_rand = int(rng.integers(0, 4))
                mask = rng.random(4) < cr_prob
                mask[j_rand] = True
                trial[mask] = mutant[mask]

                rec = tracker.evaluate(trial)
                if _is_better(rec.objective, rec.phi, rec.penalty_score, objs[i], phis[i], pens[i]):
                    pop[i] = trial
                    objs[i] = rec.objective
                    phis[i] = rec.phi
                    pens[i] = rec.penalty_score
    except BudgetExhaustedError:
        pass

    return tracker.build_result(
        algorithm="DE",
        seed=seed,
        extra_info={"pop_size": pop_size, "F": f_scale, "CR": cr_prob, "use_deb": use_deb},
    )
