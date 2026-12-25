"""JADE: Adaptive Differential Evolution with Optional External Archive (Zhang & Sanderson, 2009)."""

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
    deb_is_better,
    deb_rank_indices,
    generate_paired_lhs_population,
    midpoint_repair,
)


def _sample_cauchy_positive(rng: np.random.Generator, loc: float, scale: float = 0.1) -> float:
    for _ in range(30):
        val = loc + scale * float(rng.standard_cauchy())
        if val > 0.0:
            return min(1.0, val)
    return float(np.clip(loc, 0.1, 1.0))


def run_jade(
    tracker: BudgetTracker,
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    pop_size: int = 30,
    p_best_frac: float = 0.15,
    c_adapt: float = 0.1,
    use_deb: bool = False,
) -> OptimizationResult:
    """Run JADE (DE/current-to-pbest/1/bin with external archive and adaptive mu_F, mu_CR)."""
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)
    pop = generate_paired_lhs_population(pop_size, bounds=bounds, seed=seed)

    objs = np.full(pop_size, -np.inf, dtype=np.float64)
    phis = np.full(pop_size, np.inf, dtype=np.float64)
    pens = np.full(pop_size, -np.inf, dtype=np.float64)

    mu_f = 0.5
    mu_cr = 0.5
    archive: list[np.ndarray] = []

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
            if use_deb:
                order = deb_rank_indices(objs, phis)
            else:
                order = np.argsort(-pens, kind="mergesort")
            p_num = max(2, math.ceil(p_best_frac * pop_size))
            pbest_pool = order[:p_num]

            s_f: list[float] = []
            s_cr: list[float] = []

            next_pop = pop.copy()
            next_objs = objs.copy()
            next_phis = phis.copy()
            next_pens = pens.copy()

            for i in range(pop_size):
                if tracker.remaining <= 0:
                    break
                f_i = _sample_cauchy_positive(rng, mu_f, 0.1)
                cr_i = float(np.clip(rng.normal(mu_cr, 0.1), 0.0, 1.0))

                pbest_idx = int(rng.choice(pbest_pool))
                r1_choices = [idx for idx in range(pop_size) if idx != i]
                r1 = int(rng.choice(r1_choices))

                union_size = pop_size + len(archive)
                while True:
                    r2 = int(rng.integers(0, union_size))
                    if r2 != i and r2 != r1:
                        break
                x_r2 = pop[r2] if r2 < pop_size else archive[r2 - pop_size]

                mutant = pop[i] + f_i * (pop[pbest_idx] - pop[i]) + f_i * (pop[r1] - x_r2)
                mutant = midpoint_repair(mutant, pop[i], lb, ub)

                trial = pop[i].copy()
                j_rand = int(rng.integers(0, 4))
                mask = rng.random(4) < cr_i
                mask[j_rand] = True
                trial[mask] = mutant[mask]

                rec = tracker.evaluate(trial)
                if _is_better(rec.objective, rec.phi, rec.penalty_score, objs[i], phis[i], pens[i]):
                    archive.append(pop[i].copy())
                    next_pop[i] = trial
                    next_objs[i] = rec.objective
                    next_phis[i] = rec.phi
                    next_pens[i] = rec.penalty_score
                    s_f.append(f_i)
                    s_cr.append(cr_i)

            pop, objs, phis, pens = next_pop, next_objs, next_phis, next_pens
            if len(archive) > pop_size:
                keep_idx = rng.choice(len(archive), size=pop_size, replace=False)
                archive = [archive[idx] for idx in keep_idx]

            if s_cr:
                mu_cr = (1.0 - c_adapt) * mu_cr + c_adapt * float(np.mean(s_cr))
            if s_f:
                f_arr = np.asarray(s_f, dtype=np.float64)
                lehmer = float(np.sum(f_arr**2) / np.sum(f_arr))
                mu_f = (1.0 - c_adapt) * mu_f + c_adapt * lehmer
    except BudgetExhaustedError:
        pass

    return tracker.build_result(
        algorithm="JADE",
        seed=seed,
        extra_info={"pop_size": pop_size, "p_best_frac": p_best_frac, "c_adapt": c_adapt, "use_deb": use_deb},
    )
