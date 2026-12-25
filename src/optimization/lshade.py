"""Vanilla L-SHADE (Tanabe & Fukunaga, 2014) benchmark and strict ablation control."""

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
    generate_paired_lhs_population,
    midpoint_repair,
)


def _sample_cauchy_positive(rng: np.random.Generator, loc: float, scale: float = 0.1) -> float:
    for _ in range(30):
        val = loc + scale * float(rng.standard_cauchy())
        if val > 0.0:
            return min(1.0, val)
    return float(np.clip(loc, 0.1, 1.0))


def run_lshade(
    tracker: BudgetTracker,
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    np_init: int = 32,
    np_min: int = 8,
    memory_size: int = 5,
    p_best_frac: float = 0.2,
) -> OptimizationResult:
    """Run Vanilla L-SHADE with static penalty handling (ablation control for SFC-LSHADE)."""
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)

    pop = generate_paired_lhs_population(np_init, bounds=bounds, seed=seed)
    curr_np = np_init
    objs = np.full(curr_np, -np.inf, dtype=np.float64)
    phis = np.full(curr_np, np.inf, dtype=np.float64)
    pens = np.full(curr_np, -np.inf, dtype=np.float64)

    m_f = np.full(memory_size, 0.5, dtype=np.float64)
    m_cr = np.full(memory_size, 0.5, dtype=np.float64)
    mem_ptr = 0
    archive: list[np.ndarray] = []

    try:
        for i in range(curr_np):
            rec = tracker.evaluate(pop[i])
            objs[i] = rec.objective
            phis[i] = rec.phi
            pens[i] = rec.penalty_score

        while tracker.remaining > 0:
            order = np.argsort(-pens, kind="mergesort")
            p_num = max(2, math.ceil(p_best_frac * curr_np))
            pbest_pool = order[:min(p_num, curr_np)]

            s_f: list[float] = []
            s_cr: list[float] = []
            deltas: list[float] = []

            next_pop = pop.copy()
            next_objs = objs.copy()
            next_phis = phis.copy()
            next_pens = pens.copy()

            for i in range(curr_np):
                if tracker.remaining <= 0:
                    break
                r_mem = int(rng.integers(0, memory_size))
                f_i = _sample_cauchy_positive(rng, float(m_f[r_mem]), 0.1)
                if m_cr[r_mem] < 0.0:
                    cr_i = 0.0
                else:
                    cr_i = float(np.clip(rng.normal(float(m_cr[r_mem]), 0.1), 0.0, 1.0))

                pbest_idx = int(rng.choice(pbest_pool))
                r1_choices = [idx for idx in range(curr_np) if idx != i]
                r1 = int(rng.choice(r1_choices))

                union_size = curr_np + len(archive)
                while True:
                    r2 = int(rng.integers(0, union_size))
                    if r2 != i and r2 != r1:
                        break
                x_r2 = pop[r2] if r2 < curr_np else archive[r2 - curr_np]

                mutant = pop[i] + f_i * (pop[pbest_idx] - pop[i]) + f_i * (pop[r1] - x_r2)
                mutant = midpoint_repair(mutant, pop[i], lb, ub)

                trial = pop[i].copy()
                j_rand = int(rng.integers(0, 4))
                mask = rng.random(4) < cr_i
                mask[j_rand] = True
                trial[mask] = mutant[mask]

                rec = tracker.evaluate(trial)
                if rec.penalty_score > pens[i]:
                    deltas.append(float(rec.penalty_score - pens[i]))
                    s_f.append(f_i)
                    s_cr.append(cr_i)
                    archive.append(pop[i].copy())
                    next_pop[i] = trial
                    next_objs[i] = rec.objective
                    next_phis[i] = rec.phi
                    next_pens[i] = rec.penalty_score
                elif rec.penalty_score == pens[i]:
                    next_pop[i] = trial

            pop, objs, phis, pens = next_pop, next_objs, next_phis, next_pens

            if s_f:
                w = np.asarray(deltas, dtype=np.float64)
                w_sum = float(np.sum(w))
                w = (w / w_sum) if w_sum > 0.0 else np.full(len(s_f), 1.0 / len(s_f))
                f_arr = np.asarray(s_f, dtype=np.float64)
                cr_arr = np.asarray(s_cr, dtype=np.float64)
                m_f[mem_ptr] = float(np.sum(w * (f_arr**2)) / np.sum(w * f_arr))
                if np.max(cr_arr) == 0.0:
                    m_cr[mem_ptr] = -1.0
                else:
                    cr_den = float(np.sum(w * cr_arr))
                    m_cr[mem_ptr] = float(np.sum(w * (cr_arr**2)) / cr_den) if cr_den > 0.0 else 0.0
                mem_ptr = (mem_ptr + 1) % memory_size

            # Linear Population Size Reduction (LPSR)
            n_next = max(
                np_min,
                round(((np_min - np_init) / float(tracker.max_nfe)) * tracker.nfe + np_init),
            )
            if n_next < curr_np:
                keep = np.argsort(-pens, kind="mergesort")[:n_next]
                pop = pop[keep]
                objs = objs[keep]
                phis = phis[keep]
                pens = pens[keep]
                curr_np = n_next

            if len(archive) > curr_np:
                keep_arc = rng.choice(len(archive), size=curr_np, replace=False)
                archive = [archive[idx] for idx in keep_arc]
    except BudgetExhaustedError:
        pass

    return tracker.build_result(
        algorithm="L-SHADE",
        seed=seed,
        extra_info={"np_init": np_init, "np_min": np_min, "H": memory_size, "p": p_best_frac},
    )
