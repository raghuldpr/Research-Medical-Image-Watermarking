"""SFC-LSHADE: Physics-Informed Feasibility-Constrained L-SHADE."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.optimization.budget_tracker import (
    BudgetExhaustedError,
    BudgetTracker,
    OptimizationResult,
)
from src.optimization.checkpointing import atomic_read_json, atomic_write_json
from src.optimization.constraints import (
    DEFAULT_BOUNDS,
    PSNR_MIN_DEFAULT,
    L2BallProjector,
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


def run_sfc_lshade(
    tracker: BudgetTracker,
    w_exp: np.ndarray,
    image_shape: tuple[int, int],
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    seed: int = 42,
    np_init: int = 32,
    np_min: int = 8,
    memory_size: int = 5,
    p_best_frac: float = 0.2,
    delta_u8: float = 0.5,
    use_l2_projection: bool = True,
    use_deb_selection: bool = True,
    use_adaptive_search: bool = True,
    algorithm_name: str = "SFC-LSHADE",
    checkpoint_dir: Path | str | None = None,
    checkpoint_freq: int = 100,
    experiment_config: dict[str, object] | None = None,
) -> OptimizationResult:
    """Run Physics-Informed Feasibility-Constrained L-SHADE with optional atomic mid-run resume."""
    rng = np.random.default_rng(seed)
    lb, ub = bounds_to_arrays(bounds)
    span = ub - lb

    projector = (
        L2BallProjector.from_payload(w_exp, image_shape, bounds=bounds, psnr_min=PSNR_MIN_DEFAULT, delta_u8=delta_u8)
        if use_l2_projection
        else None
    )

    def _is_better(obj_a: float, phi_a: float, pen_a: float, obj_b: float, phi_b: float, pen_b: float) -> bool:
        if use_deb_selection:
            return deb_is_better(obj_a, phi_a, obj_b, phi_b)
        return pen_a > pen_b

    mid_ckpt_path = (
        Path(checkpoint_dir) / f"mid_{algorithm_name}_seed{seed}.json"
        if checkpoint_dir is not None
        else None
    )

    resumed = False
    if mid_ckpt_path is not None and mid_ckpt_path.is_file():
        try:
            saved = atomic_read_json(mid_ckpt_path)
            if int(saved.get("completed_nfe", 0)) < tracker.max_nfe:
                tracker.restore_state(saved["tracker_state"])
                rng.bit_generator.state = saved["rng_state"]
                algo_state = saved["algorithm_state"]
                pop = np.asarray(algo_state["pop"], dtype=np.float64)
                curr_np = int(algo_state["curr_np"])
                objs = np.asarray(algo_state["objs"], dtype=np.float64)
                phis = np.asarray(algo_state["phis"], dtype=np.float64)
                pens = np.asarray(algo_state["pens"], dtype=np.float64)
                m_f = np.asarray(algo_state["m_f"], dtype=np.float64)
                m_cr = np.asarray(algo_state["m_cr"], dtype=np.float64)
                mem_ptr = int(algo_state["mem_ptr"])
                archive = [np.asarray(row, dtype=np.float64) for row in algo_state["archive"]]
                stagnant_gens = int(algo_state["stagnant_gens"])
                prev_best_score = float(algo_state["prev_best_score"])
                resumed = True
        except (OSError, KeyError, ValueError, TypeError):
            resumed = False

    if not resumed:
        pop = generate_paired_lhs_population(np_init, bounds=bounds, seed=seed, projector=None)
        if projector is not None:
            for i in range(np_init):
                proj_x, was_proj = projector.project(pop[i])
                pop[i] = proj_x
                tracker.record_analytical_projection(was_proj)

        curr_np = np_init
        objs = np.full(curr_np, -np.inf, dtype=np.float64)
        phis = np.full(curr_np, np.inf, dtype=np.float64)
        pens = np.full(curr_np, -np.inf, dtype=np.float64)

        m_f = np.full(memory_size, 0.5, dtype=np.float64)
        m_cr = np.full(memory_size, 0.5, dtype=np.float64)
        mem_ptr = 0
        archive = []
        stagnant_gens = 0
        prev_best_score = -np.inf

    next_ckpt_nfe = ((tracker.nfe // max(1, checkpoint_freq)) + 1) * max(1, checkpoint_freq)

    def _save_mid_checkpoint() -> None:
        if mid_ckpt_path is None:
            return
        payload_ckpt = {
            "status": "in_progress" if tracker.remaining > 0 else "completed",
            "algorithm": algorithm_name,
            "seed": seed,
            "completed_nfe": tracker.nfe,
            "max_nfe": tracker.max_nfe,
            "experiment_config": experiment_config or {},
            "rng_state": rng.bit_generator.state,
            "tracker_state": tracker.export_state(),
            "algorithm_state": {
                "curr_np": curr_np,
                "pop": pop,
                "objs": objs,
                "phis": phis,
                "pens": pens,
                "m_f": m_f,
                "m_cr": m_cr,
                "mem_ptr": mem_ptr,
                "archive": archive,
                "stagnant_gens": stagnant_gens,
                "prev_best_score": prev_best_score,
            },
        }
        atomic_write_json(mid_ckpt_path, payload_ckpt)

    try:
        if not resumed:
            for i in range(curr_np):
                rec = tracker.evaluate(pop[i])
                objs[i] = rec.objective
                phis[i] = rec.phi
                pens[i] = rec.penalty_score

        while tracker.remaining > 0:
            if use_deb_selection:
                order = deb_rank_indices(objs, phis)
            else:
                order = np.argsort(-pens, kind="mergesort")

            progress = float(tracker.nfe) / float(tracker.max_nfe)
            eff_p = (0.25 - 0.15 * progress) if use_adaptive_search else p_best_frac
            p_num = max(2, math.ceil(eff_p * curr_np))
            pbest_pool = order[: min(p_num, curr_np)]

            s_f: list[float] = []
            s_cr: list[float] = []
            deltas: list[float] = []

            next_pop = pop.copy()
            next_objs = objs.copy()
            next_phis = phis.copy()
            next_pens = pens.copy()

            # Check diversity collapse for adaptive search
            norm_spread = float(np.mean(np.std((pop - lb) / span, axis=0))) if curr_np > 1 else 1.0
            trigger_jitter = use_adaptive_search and stagnant_gens >= 5 and norm_spread < 0.015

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
                if trigger_jitter and i not in pbest_pool[:2]:
                    mutant = mutant + rng.normal(0.0, 0.04, size=4) * span
                mutant = midpoint_repair(mutant, pop[i], lb, ub)

                trial = pop[i].copy()
                j_rand = int(rng.integers(0, 4))
                mask = rng.random(4) < cr_i
                mask[j_rand] = True
                trial[mask] = mutant[mask]

                if projector is not None:
                    trial, was_proj = projector.project(trial)
                    tracker.record_analytical_projection(was_proj)

                rec = tracker.evaluate(trial)
                if _is_better(rec.objective, rec.phi, rec.penalty_score, objs[i], phis[i], pens[i]):
                    if use_deb_selection:
                        if rec.feasible and phis[i] <= 0.0:
                            delta = max(1e-9, rec.objective - objs[i])
                        elif not rec.feasible and phis[i] > 0.0:
                            delta = max(1e-9, phis[i] - rec.phi)
                        else:
                            delta = 1.0 + max(0.0, rec.objective)
                    else:
                        delta = max(1e-9, rec.penalty_score - pens[i])

                    deltas.append(float(delta))
                    s_f.append(f_i)
                    s_cr.append(cr_i)
                    archive.append(pop[i].copy())
                    next_pop[i] = trial
                    next_objs[i] = rec.objective
                    next_phis[i] = rec.phi
                    next_pens[i] = rec.penalty_score

            pop, objs, phis, pens = next_pop, next_objs, next_phis, next_pens

            best_now = tracker.best_feasible.objective if tracker.best_feasible else -np.inf
            if best_now > prev_best_score + 1e-7:
                prev_best_score = best_now
                stagnant_gens = 0
            else:
                stagnant_gens += 1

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
                keep = deb_rank_indices(objs, phis)[:n_next] if use_deb_selection else np.argsort(-pens, kind="mergesort")[:n_next]
                pop = pop[keep]
                objs = objs[keep]
                phis = phis[keep]
                pens = pens[keep]
                curr_np = n_next

            if len(archive) > curr_np:
                keep_arc = rng.choice(len(archive), size=curr_np, replace=False)
                archive = [archive[idx] for idx in keep_arc]

            if mid_ckpt_path is not None and tracker.nfe >= next_ckpt_nfe:
                _save_mid_checkpoint()
                while next_ckpt_nfe <= tracker.nfe:
                    next_ckpt_nfe += max(1, checkpoint_freq)
    except BudgetExhaustedError:
        pass

    return tracker.build_result(
        algorithm=algorithm_name,
        seed=seed,
        extra_info={
            "np_init": np_init,
            "np_min": np_min,
            "use_l2_projection": use_l2_projection,
            "use_deb_selection": use_deb_selection,
            "use_adaptive_search": use_adaptive_search,
            "r_max": projector.r_max if projector else None,
        },
    )
