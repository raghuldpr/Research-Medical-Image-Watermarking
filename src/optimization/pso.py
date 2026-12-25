"""Standard Particle Swarm Optimization (PSO) benchmark optimizer."""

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


def run_pso(
    tracker: BudgetTracker,
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    pop_size: int = 30,
    w_start: float = 0.9,
    w_end: float = 0.4,
    c1: float = 2.0,
    c2: float = 2.0,
    v_max_frac: float = 0.2,
    use_deb: bool = False,
) -> OptimizationResult:
    """Run canonical linearly decaying inertia-weight PSO under strict NFE budget parity."""
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)
    span = ub - lb
    v_max = v_max_frac * span

    pop = generate_paired_lhs_population(pop_size, bounds=bounds, seed=seed)
    vel = np.zeros_like(pop)

    pbest_pos = pop.copy()
    pbest_obj = np.full(pop_size, -np.inf, dtype=np.float64)
    pbest_phi = np.full(pop_size, np.inf, dtype=np.float64)
    pbest_pen = np.full(pop_size, -np.inf, dtype=np.float64)

    def _is_better(obj_a: float, phi_a: float, pen_a: float, obj_b: float, phi_b: float, pen_b: float) -> bool:
        if use_deb:
            return deb_is_better(obj_a, phi_a, obj_b, phi_b)
        return pen_a > pen_b

    gbest_idx = 0
    try:
        for i in range(pop_size):
            rec = tracker.evaluate(pop[i])
            pbest_obj[i] = rec.objective
            pbest_phi[i] = rec.phi
            pbest_pen[i] = rec.penalty_score
            if i == 0 or _is_better(
                pbest_obj[i], pbest_phi[i], pbest_pen[i],
                pbest_obj[gbest_idx], pbest_phi[gbest_idx], pbest_pen[gbest_idx],
            ):
                gbest_idx = i

        gbest_pos = pbest_pos[gbest_idx].copy()
        gbest_obj = float(pbest_obj[gbest_idx])
        gbest_phi = float(pbest_phi[gbest_idx])
        gbest_pen = float(pbest_pen[gbest_idx])

        max_iters = max(1, (tracker.max_nfe - pop_size + pop_size - 1) // pop_size)
        it = 0
        while tracker.remaining > 0:
            it += 1
            frac = min(1.0, float(it) / float(max_iters))
            w = w_start - (w_start - w_end) * frac
            for i in range(pop_size):
                if tracker.remaining <= 0:
                    break
                r1 = rng.random(4)
                r2 = rng.random(4)
                vel[i] = w * vel[i] + c1 * r1 * (pbest_pos[i] - pop[i]) + c2 * r2 * (gbest_pos - pop[i])
                vel[i] = np.clip(vel[i], -v_max, v_max)
                x_new = clip_to_box(pop[i] + vel[i], lb, ub)
                vel[i] = x_new - pop[i]
                pop[i] = x_new

                rec = tracker.evaluate(pop[i])
                if _is_better(rec.objective, rec.phi, rec.penalty_score, pbest_obj[i], pbest_phi[i], pbest_pen[i]):
                    pbest_pos[i] = pop[i].copy()
                    pbest_obj[i] = rec.objective
                    pbest_phi[i] = rec.phi
                    pbest_pen[i] = rec.penalty_score
                    if _is_better(rec.objective, rec.phi, rec.penalty_score, gbest_obj, gbest_phi, gbest_pen):
                        gbest_pos = pop[i].copy()
                        gbest_obj = rec.objective
                        gbest_phi = rec.phi
                        gbest_pen = rec.penalty_score
    except BudgetExhaustedError:
        pass

    return tracker.build_result(
        algorithm="PSO",
        seed=seed,
        extra_info={"pop_size": pop_size, "w_start": w_start, "w_end": w_end, "c1": c1, "c2": c2, "use_deb": use_deb},
    )
