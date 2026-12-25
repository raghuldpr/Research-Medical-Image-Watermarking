"""SS-CLPSO: Sub-Band-Sensitive Comprehensive Learning Particle Swarm Optimization."""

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
    PSNR_MIN_DEFAULT,
    L2BallProjector,
    bounds_to_arrays,
    clip_to_box,
    deb_is_better,
    deb_rank_indices,
    generate_paired_lhs_population,
)


def _pc_schedule(pop_size: int) -> np.ndarray:
    if pop_size == 1:
        return np.array([0.05])
    idx = np.arange(pop_size, dtype=np.float64)
    return 0.05 + 0.45 * (np.exp(10.0 * idx / float(pop_size - 1)) - 1.0) / (math.exp(10.0) - 1.0)


def _assign_exemplars_ss(
    i: int,
    pc_i: float,
    pop_size: int,
    objs: np.ndarray,
    phis: np.ndarray,
    pens: np.ndarray,
    use_deb: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    exemplars = np.full(4, i, dtype=int)
    peers = [idx for idx in range(pop_size) if idx != i]
    any_peer = False
    for d in range(4):
        if rng.random() < pc_i and len(peers) >= 2:
            a, b = rng.choice(peers, size=2, replace=False)
            if use_deb:
                a_better = deb_is_better(float(objs[a]), float(phis[a]), float(objs[b]), float(phis[b]))
            else:
                a_better = pens[a] >= pens[b]
            exemplars[d] = int(a if a_better else b)
            any_peer = True
    if not any_peer and peers:
        exemplars[int(rng.integers(0, 4))] = int(rng.choice(peers))
    return exemplars


def run_ss_clpso(
    tracker: BudgetTracker,
    w_exp: np.ndarray,
    image_shape: tuple[int, int],
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    pop_size: int = 30,
    c: float = 1.49445,
    delta_u8: float = 0.5,
    use_subband_learning: bool = True,
    use_adaptive_learning: bool = True,
    use_diversity_preservation: bool = True,
    algorithm_name: str = "SS-CLPSO",
) -> OptimizationResult:
    """Run SS-CLPSO (supports modular ablation across sub-band learning, adaptation, and diversity)."""
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)
    span = ub - lb
    v_max = 0.2 * span

    projector = (
        L2BallProjector.from_payload(w_exp, image_shape, bounds=bounds, psnr_min=PSNR_MIN_DEFAULT, delta_u8=delta_u8)
        if use_subband_learning
        else None
    )

    pop = generate_paired_lhs_population(pop_size, bounds=bounds, seed=seed, projector=None)
    if projector is not None:
        for i in range(pop_size):
            proj_x, was_proj = projector.project(pop[i])
            pop[i] = proj_x
            tracker.record_analytical_projection(was_proj)

    vel = np.zeros_like(pop)
    pbest_pos = pop.copy()
    pbest_obj = np.full(pop_size, -np.inf, dtype=np.float64)
    pbest_phi = np.full(pop_size, np.inf, dtype=np.float64)
    pbest_pen = np.full(pop_size, -np.inf, dtype=np.float64)

    pc = _pc_schedule(pop_size)
    stagnate = np.zeros(pop_size, dtype=int)
    refresh_gap = 3 if use_adaptive_learning else 5
    w_start, w_end = (0.75, 0.30) if use_adaptive_learning else (0.9, 0.4)

    def _is_better(obj_a: float, phi_a: float, pen_a: float, obj_b: float, phi_b: float, pen_b: float) -> bool:
        if use_subband_learning:
            return deb_is_better(obj_a, phi_a, obj_b, phi_b)
        return pen_a > pen_b

    try:
        for i in range(pop_size):
            rec = tracker.evaluate(pop[i])
            pbest_obj[i] = rec.objective
            pbest_phi[i] = rec.phi
            pbest_pen[i] = rec.penalty_score

        exemplars = np.array(
            [
                _assign_exemplars_ss(
                    i, float(pc[i]), pop_size, pbest_obj, pbest_phi, pbest_pen, use_subband_learning, rng
                )
                for i in range(pop_size)
            ],
            dtype=int,
        )

        max_iters = max(1, (tracker.max_nfe - pop_size + pop_size - 1) // pop_size)
        it = 0
        while tracker.remaining > 0:
            it += 1
            frac = min(1.0, float(it) / float(max_iters))
            w = w_start - (w_start - w_end) * frac

            if use_subband_learning:
                ranked = deb_rank_indices(pbest_obj, pbest_phi)
            else:
                ranked = np.argsort(-pbest_pen, kind="mergesort")
            elite_pool = ranked[: max(2, math.ceil(0.2 * pop_size))]

            # Measure normalized swarm spread for diversity preservation
            norm_spread = float(np.mean(np.std((pop - lb) / span, axis=0)))

            for i in range(pop_size):
                if tracker.remaining <= 0:
                    break
                if stagnate[i] >= refresh_gap:
                    exemplars[i] = _assign_exemplars_ss(
                        i, float(pc[i]), pop_size, pbest_obj, pbest_phi, pbest_pen, use_subband_learning, rng
                    )
                    stagnate[i] = 0

                target = np.empty(4, dtype=np.float64)
                for d in range(4):
                    if use_adaptive_learning and frac >= 0.75 and rng.random() < 0.5:
                        elite_idx = int(rng.choice(elite_pool))
                        target[d] = pbest_pos[elite_idx, d]
                    else:
                        target[d] = pbest_pos[exemplars[i, d], d]

                r = rng.random(4)
                vel[i] = np.clip(w * vel[i] + c * r * (target - pop[i]), -v_max, v_max)
                x_new = clip_to_box(pop[i] + vel[i], lb, ub)

                # Diversity preservation on collapsed stagnant non-elite particles
                if use_diversity_preservation and norm_spread < 0.03 and stagnate[i] >= 2 and i not in elite_pool[:2]:
                    d_mut = int(rng.integers(0, 4))
                    x_new[d_mut] = clip_to_box(
                        x_new + rng.normal(0.0, 0.08, size=4) * span, lb, ub
                    )[d_mut]

                if projector is not None:
                    x_new, was_proj = projector.project(x_new)
                    tracker.record_analytical_projection(was_proj)

                vel[i] = x_new - pop[i]
                pop[i] = x_new

                rec = tracker.evaluate(pop[i])
                if _is_better(rec.objective, rec.phi, rec.penalty_score, pbest_obj[i], pbest_phi[i], pbest_pen[i]):
                    pbest_pos[i] = pop[i].copy()
                    pbest_obj[i] = rec.objective
                    pbest_phi[i] = rec.phi
                    pbest_pen[i] = rec.penalty_score
                    stagnate[i] = 0
                else:
                    stagnate[i] += 1
    except BudgetExhaustedError:
        pass

    return tracker.build_result(
        algorithm=algorithm_name,
        seed=seed,
        extra_info={
            "pop_size": pop_size,
            "use_subband_learning": use_subband_learning,
            "use_adaptive_learning": use_adaptive_learning,
            "use_diversity_preservation": use_diversity_preservation,
            "r_max": projector.r_max if projector else None,
        },
    )
