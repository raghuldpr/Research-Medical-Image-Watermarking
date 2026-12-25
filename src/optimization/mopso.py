"""Constrained Multi-Objective Particle Swarm Optimization (MOPSO; Coello Coello et al., 2004)."""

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
    dominates_constrained,
    generate_paired_lhs_population,
)
from src.optimization.mo_utils import crowding_distance, polynomial_mutation


def _update_mopso_archive(archive: list, cand, max_size: int = 60) -> list:
    """Update external archive using Constrained Domination Principle + crowding pruning."""
    for ex in archive:
        if dominates_constrained(ex.objectives_vec, ex.phi, cand.objectives_vec, cand.phi):
            return archive
        if np.allclose(ex.objectives_vec, cand.objectives_vec, atol=1e-9) and abs(ex.phi - cand.phi) < 1e-12:
            return archive

    kept = [
        ex
        for ex in archive
        if not dominates_constrained(cand.objectives_vec, cand.phi, ex.objectives_vec, ex.phi)
    ]
    kept.append(cand)
    if len(kept) > max_size:
        objs = np.array([r.objectives_vec for r in kept], dtype=np.float64)
        cd = crowding_distance(objs, list(range(len(kept))))
        top = np.argsort(-cd)[:max_size]
        kept = [kept[int(idx)] for idx in top]
    return kept


def _select_leader(archive: list, rng: np.random.Generator) -> np.ndarray:
    if len(archive) == 1:
        return archive[0].alpha
    objs = np.array([r.objectives_vec for r in archive], dtype=np.float64)
    cd = crowding_distance(objs, list(range(len(archive))))
    finite = np.where(np.isfinite(cd), cd, np.max(cd[np.isfinite(cd)]) * 2.0 if np.any(np.isfinite(cd)) else 1.0)
    probs = (finite + 1e-6) / np.sum(finite + 1e-6)
    idx = int(rng.choice(len(archive), p=probs))
    return archive[idx].alpha


def run_mopso(
    tracker: BudgetTracker,
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    pop_size: int = 30,
    w_start: float = 0.7,
    w_end: float = 0.4,
    c1: float = 1.5,
    c2: float = 1.5,
    v_max_frac: float = 0.2,
    mutation_prob: float = 0.15,
) -> OptimizationResult:
    """Run Constrained MOPSO under strict 1,200 NFE parity."""
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)
    v_max = v_max_frac * (ub - lb)

    pop = generate_paired_lhs_population(pop_size, bounds=bounds, seed=seed)
    vel = np.zeros_like(pop)
    pbest_recs = []
    archive: list = []

    try:
        for i in range(pop_size):
            rec = tracker.evaluate(pop[i])
            pbest_recs.append(rec)
            archive = _update_mopso_archive(archive, rec)

        max_iters = max(1, (tracker.max_nfe - pop_size + pop_size - 1) // pop_size)
        it = 0
        while tracker.remaining > 0:
            it += 1
            frac = min(1.0, float(it) / float(max_iters))
            w = w_start - (w_start - w_end) * frac

            for i in range(pop_size):
                if tracker.remaining <= 0:
                    break
                leader = _select_leader(archive, rng)
                r1, r2 = rng.random(4), rng.random(4)
                vel[i] = w * vel[i] + c1 * r1 * (pbest_recs[i].alpha - pop[i]) + c2 * r2 * (leader - pop[i])
                vel[i] = np.clip(vel[i], -v_max, v_max)
                x_new = clip_to_box(pop[i] + vel[i], lb, ub)
                if rng.random() < mutation_prob * (1.0 - 0.7 * frac):
                    x_new = polynomial_mutation(x_new, lb, ub, rng, prob_m=0.25)
                vel[i] = x_new - pop[i]
                pop[i] = x_new

                rec = tracker.evaluate(pop[i])
                archive = _update_mopso_archive(archive, rec)
                if dominates_constrained(rec.objectives_vec, rec.phi, pbest_recs[i].objectives_vec, pbest_recs[i].phi) or (
                    not dominates_constrained(
                        pbest_recs[i].objectives_vec, pbest_recs[i].phi, rec.objectives_vec, rec.phi
                    )
                    and rng.random() < 0.5
                ):
                    pbest_recs[i] = rec
    except BudgetExhaustedError:
        pass

    feasible_archive = [r for r in archive if r.feasible]
    return tracker.build_result(
        algorithm="MOPSO",
        seed=seed,
        pareto_archive=feasible_archive,
        extra_info={"pop_size": pop_size, "archive_size": len(feasible_archive)},
    )
