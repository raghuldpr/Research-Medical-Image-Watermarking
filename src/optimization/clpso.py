"""Canonical Comprehensive Learning Particle Swarm Optimization (CLPSO; Liang et al., 2006)."""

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
    clip_to_box,
    generate_paired_lhs_population,
)


def _compute_pc_schedule(pop_size: int) -> np.ndarray:
    if pop_size == 1:
        return np.array([0.05])
    idx = np.arange(pop_size, dtype=np.float64)
    return 0.05 + 0.45 * (np.exp(10.0 * idx / float(pop_size - 1)) - 1.0) / (math.exp(10.0) - 1.0)


def _assign_exemplars(
    i: int,
    pc_i: float,
    pop_size: int,
    scores: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    exemplars = np.full(4, i, dtype=int)
    peers = [idx for idx in range(pop_size) if idx != i]
    any_peer = False
    for d in range(4):
        if rng.random() < pc_i and len(peers) >= 2:
            a, b = rng.choice(peers, size=2, replace=False)
            exemplars[d] = int(a if scores[a] >= scores[b] else b)
            any_peer = True
    if not any_peer and peers:
        d_rand = int(rng.integers(0, 4))
        exemplars[d_rand] = int(rng.choice(peers))
    return exemplars


def run_clpso(
    tracker: BudgetTracker,
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    pop_size: int = 30,
    w_start: float = 0.9,
    w_end: float = 0.4,
    c: float = 1.49445,
    refresh_gap: int = 5,
    v_max_frac: float = 0.2,
) -> OptimizationResult:
    """Run canonical CLPSO with static penalty handling under strict 1,200 NFE parity."""
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)
    span = ub - lb
    v_max = v_max_frac * span

    pop = generate_paired_lhs_population(pop_size, bounds=bounds, seed=seed)
    vel = np.zeros_like(pop)
    pbest_pos = pop.copy()
    pbest_pen = np.full(pop_size, -np.inf, dtype=np.float64)

    pc = _compute_pc_schedule(pop_size)
    stagnate = np.zeros(pop_size, dtype=int)

    try:
        for i in range(pop_size):
            rec = tracker.evaluate(pop[i])
            pbest_pen[i] = rec.penalty_score

        exemplars = np.array(
            [_assign_exemplars(i, float(pc[i]), pop_size, pbest_pen, rng) for i in range(pop_size)],
            dtype=int,
        )

        max_iters = max(1, (tracker.max_nfe - pop_size + pop_size - 1) // pop_size)
        it = 0
        while tracker.remaining > 0:
            it += 1
            frac = min(1.0, float(it) / float(max_iters))
            w = w_start - (w_start - w_end) * frac

            for i in range(pop_size):
                if tracker.remaining <= 0:
                    break
                if stagnate[i] >= refresh_gap:
                    exemplars[i] = _assign_exemplars(i, float(pc[i]), pop_size, pbest_pen, rng)
                    stagnate[i] = 0

                target = np.array([pbest_pos[exemplars[i, d], d] for d in range(4)], dtype=np.float64)
                r = rng.random(4)
                vel[i] = np.clip(w * vel[i] + c * r * (target - pop[i]), -v_max, v_max)
                x_new = clip_to_box(pop[i] + vel[i], lb, ub)
                vel[i] = x_new - pop[i]
                pop[i] = x_new

                rec = tracker.evaluate(pop[i])
                if rec.penalty_score > pbest_pen[i]:
                    pbest_pos[i] = pop[i].copy()
                    pbest_pen[i] = rec.penalty_score
                    stagnate[i] = 0
                else:
                    stagnate[i] += 1
    except BudgetExhaustedError:
        pass

    return tracker.build_result(
        algorithm="CLPSO",
        seed=seed,
        extra_info={"pop_size": pop_size, "w_start": w_start, "w_end": w_end, "c": c, "refresh_gap": refresh_gap},
    )
