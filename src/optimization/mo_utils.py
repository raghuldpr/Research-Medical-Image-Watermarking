"""Shared multi-objective evolutionary primitives (CDP sorting, crowding distance, SBX, PM, weights)."""

from __future__ import annotations

import numpy as np

from src.optimization.budget_tracker import EvaluationRecord
from src.optimization.constraints import clip_to_box, dominates_constrained


def constrained_fast_nondominated_sort(
    objectives: np.ndarray,
    phis: np.ndarray,
) -> tuple[list[list[int]], np.ndarray]:
    """Deb et al. (2002) constrained non-dominated sorting (minimization of objectives)."""
    n = len(objectives)
    dom_sets: list[list[int]] = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=int)
    rank = np.zeros(n, dtype=int)
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(p + 1, n):
            if dominates_constrained(objectives[p], float(phis[p]), objectives[q], float(phis[q])):
                dom_sets[p].append(q)
                dom_count[q] += 1
            elif dominates_constrained(objectives[q], float(phis[q]), objectives[p], float(phis[p])):
                dom_sets[q].append(p)
                dom_count[p] += 1

    for p in range(n):
        if dom_count[p] == 0:
            rank[p] = 0
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dom_sets[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    rank[q] = i + 1
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)

    return fronts, rank


def crowding_distance(objectives: np.ndarray, front_indices: list[int]) -> np.ndarray:
    """Compute crowding distance for one Pareto front subset."""
    k = len(front_indices)
    dist = np.zeros(k, dtype=np.float64)
    if k <= 2:
        dist[:] = np.inf
        return dist

    sub = objectives[front_indices]
    m_obj = sub.shape[1]
    for m in range(m_obj):
        order = np.argsort(sub[:, m], kind="mergesort")
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = float(sub[order[-1], m] - sub[order[0], m])
        if span <= 1e-12:
            continue
        for pos in range(1, k - 1):
            if np.isfinite(dist[order[pos]]):
                dist[order[pos]] += (sub[order[pos + 1], m] - sub[order[pos - 1], m]) / span
    return dist


def sbx_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator,
    prob_c: float = 0.9,
    eta_c: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulated Binary Crossover (SBX) bounded inside [lb, ub]."""
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() > prob_c:
        return c1, c2
    for d in range(len(p1)):
        if rng.random() <= 0.5 and abs(p1[d] - p2[d]) > 1e-14:
            x1 = min(p1[d], p2[d])
            x2 = max(p1[d], p2[d])
            u = float(rng.random())
            beta1 = 1.0 + 2.0 * (x1 - lb[d]) / (x2 - x1)
            alpha1 = 2.0 - beta1 ** (-(eta_c + 1.0))
            if u <= 1.0 / alpha1:
                betaq1 = (u * alpha1) ** (1.0 / (eta_c + 1.0))
            else:
                betaq1 = (1.0 / max(1e-12, 2.0 - u * alpha1)) ** (1.0 / (eta_c + 1.0))
            ch1 = 0.5 * ((x1 + x2) - betaq1 * (x2 - x1))

            beta2 = 1.0 + 2.0 * (ub[d] - x2) / (x2 - x1)
            alpha2 = 2.0 - beta2 ** (-(eta_c + 1.0))
            if u <= 1.0 / alpha2:
                betaq2 = (u * alpha2) ** (1.0 / (eta_c + 1.0))
            else:
                betaq2 = (1.0 / max(1e-12, 2.0 - u * alpha2)) ** (1.0 / (eta_c + 1.0))
            ch2 = 0.5 * ((x1 + x2) + betaq2 * (x2 - x1))

            if rng.random() <= 0.5:
                c1[d], c2[d] = ch2, ch1
            else:
                c1[d], c2[d] = ch1, ch2
    return clip_to_box(c1, lb, ub), clip_to_box(c2, lb, ub)


def polynomial_mutation(
    x: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator,
    prob_m: float = 0.25,
    eta_m: float = 20.0,
) -> np.ndarray:
    """Polynomial mutation bounded inside [lb, ub]."""
    out = x.copy()
    for d in range(len(out)):
        if rng.random() < prob_m:
            span = ub[d] - lb[d]
            if span <= 1e-14:
                continue
            delta1 = (out[d] - lb[d]) / span
            delta2 = (ub[d] - out[d]) / span
            u = float(rng.random())
            mut_pow = 1.0 / (eta_m + 1.0)
            if u <= 0.5:
                xy = 1.0 - delta1
                val = 2.0 * u + (1.0 - 2.0 * u) * (xy ** (eta_m + 1.0))
                delta_q = val**mut_pow - 1.0
            else:
                xy = 1.0 - delta2
                val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (eta_m + 1.0))
                delta_q = 1.0 - val**mut_pow
            out[d] = out[d] + delta_q * span
    return clip_to_box(out, lb, ub)


def generate_weight_vectors(n_subproblems: int, n_obj: int = 3) -> np.ndarray:
    """Generate `n_subproblems` well-spread simplex weight vectors (avoiding exact zeros)."""
    if n_obj == 2:
        t = np.linspace(0.0, 1.0, n_subproblems)
        w = np.column_stack([t, 1.0 - t])
        return np.clip(w, 1e-4, 1.0)
    if n_obj == 3:
        # Das-Dennis H=6 gives 28 points; add 2 balanced interior points if n=30
        pts: list[list[float]] = []
        h = 6
        for i in range(h + 1):
            for j in range(h + 1 - i):
                k = h - i - j
                pts.append([i / h, j / h, k / h])
        arr = np.array(pts, dtype=np.float64)
        if n_subproblems == 30:
            extra = np.array([[0.45, 0.15, 0.40], [0.20, 0.35, 0.45]], dtype=np.float64)
            arr = np.vstack([arr, extra])
        elif len(arr) > n_subproblems:
            arr = arr[:n_subproblems]
        elif len(arr) < n_subproblems:
            rng = np.random.default_rng(0)
            extra = rng.dirichlet(np.ones(3), size=n_subproblems - len(arr))
            arr = np.vstack([arr, extra])
        arr = np.maximum(arr, 1e-4)
        arr /= np.sum(arr, axis=1, keepdims=True)
        return arr
    raise ValueError(f"Unsupported objective count: {n_obj}")


def update_pareto_archive(
    archive: list[EvaluationRecord],
    cand: EvaluationRecord,
    max_size: int = 100,
) -> list[EvaluationRecord]:
    """Maintain bounded archive of feasible non-dominated EvaluationRecords."""
    if not cand.feasible:
        return archive
    for ex in archive:
        if np.all(ex.objectives_vec <= cand.objectives_vec) and np.any(ex.objectives_vec < cand.objectives_vec):
            return archive
        if np.allclose(ex.objectives_vec, cand.objectives_vec, atol=1e-9):
            return archive

    kept = [
        ex
        for ex in archive
        if not (np.all(cand.objectives_vec <= ex.objectives_vec) and np.any(cand.objectives_vec < ex.objectives_vec))
    ]
    kept.append(cand)

    if len(kept) > max_size:
        obj_mat = np.array([r.objectives_vec for r in kept], dtype=np.float64)
        cd = crowding_distance(obj_mat, list(range(len(kept))))
        top_idx = np.argsort(-cd)[:max_size]
        kept = [kept[int(idx)] for idx in top_idx]
    return kept
