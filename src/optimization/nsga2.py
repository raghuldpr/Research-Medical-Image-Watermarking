"""Constrained NSGA-II (Deb et al., 2002) multi-objective benchmark optimizer."""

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
    generate_paired_lhs_population,
)
from src.optimization.mo_utils import (
    constrained_fast_nondominated_sort,
    crowding_distance,
    polynomial_mutation,
    sbx_crossover,
    update_pareto_archive,
)


def _select_survivors(
    records: list,
    target_n: int,
) -> list:
    objs = np.array([r.objectives_vec for r in records], dtype=np.float64)
    phis = np.array([r.phi for r in records], dtype=np.float64)
    fronts, _ = constrained_fast_nondominated_sort(objs, phis)

    selected_idx: list[int] = []
    for front in fronts:
        if len(selected_idx) + len(front) <= target_n:
            selected_idx.extend(front)
        else:
            needed = target_n - len(selected_idx)
            cd = crowding_distance(objs, front)
            order = np.argsort(-cd)
            for pos in order[:needed]:
                selected_idx.append(front[int(pos)])
            break
    return [records[idx] for idx in selected_idx]


def run_nsga2(
    tracker: BudgetTracker,
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    pop_size: int = 30,
) -> OptimizationResult:
    """Run Constrained NSGA-II under strict 1,200 NFE parity."""
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)

    init_x = generate_paired_lhs_population(pop_size, bounds=bounds, seed=seed)
    pop_recs = []
    archive = []

    try:
        for i in range(pop_size):
            rec = tracker.evaluate(init_x[i])
            pop_recs.append(rec)
            archive = update_pareto_archive(archive, rec)

        while tracker.remaining > 0:
            objs = np.array([r.objectives_vec for r in pop_recs], dtype=np.float64)
            phis = np.array([r.phi for r in pop_recs], dtype=np.float64)
            fronts, rank = constrained_fast_nondominated_sort(objs, phis)
            cd_all = np.zeros(len(pop_recs), dtype=np.float64)
            for front in fronts:
                cd_f = crowding_distance(objs, front)
                for pos, idx in enumerate(front):
                    cd_all[idx] = cd_f[pos]

            def _tourney(recs=pop_recs, r_arr=rank, cd_arr=cd_all) -> np.ndarray:
                a, b = rng.choice(len(recs), size=2, replace=False)
                if r_arr[a] < r_arr[b] or (r_arr[a] == r_arr[b] and cd_arr[a] >= cd_arr[b]):
                    return recs[a].alpha
                return recs[b].alpha

            offspring_recs = []
            while len(offspring_recs) < pop_size and tracker.remaining > 0:
                p1, p2 = _tourney(), _tourney()
                c1, c2 = sbx_crossover(p1, p2, lb, ub, rng)
                c1 = polynomial_mutation(c1, lb, ub, rng)
                c2 = polynomial_mutation(c2, lb, ub, rng)
                for child in (c1, c2):
                    if len(offspring_recs) >= pop_size or tracker.remaining <= 0:
                        break
                    rec = tracker.evaluate(child)
                    offspring_recs.append(rec)
                    archive = update_pareto_archive(archive, rec)

            if offspring_recs:
                pop_recs = _select_survivors(pop_recs + offspring_recs, pop_size)
    except BudgetExhaustedError:
        pass

    return tracker.build_result(
        algorithm="NSGA-II",
        seed=seed,
        pareto_archive=archive,
        extra_info={"pop_size": pop_size, "archive_size": len(archive)},
    )
