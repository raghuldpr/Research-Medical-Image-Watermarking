"""Multi-objective metrics, non-parametric statistical tests, and multi-criteria selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from src.optimization.budget_tracker import EvaluationRecord


def extract_feasible_pareto_front(records: list[EvaluationRecord]) -> list[EvaluationRecord]:
    """Filter records to feasible non-dominated solutions in objectives_vec (minimization)."""
    feasible = [r for r in records if r.feasible]
    if not feasible:
        return []
    front: list[EvaluationRecord] = []
    for i, cand in enumerate(feasible):
        dominated = False
        for j, other in enumerate(feasible):
            if i == j:
                continue
            if np.all(other.objectives_vec <= cand.objectives_vec) and np.any(
                other.objectives_vec < cand.objectives_vec
            ):
                dominated = True
                break
        if not dominated and not any(np.allclose(cand.objectives_vec, ex.objectives_vec, atol=1e-9) for ex in front):
            front.append(cand)
    front.sort(key=lambda r: tuple(r.objectives_vec))
    return front


def compute_hypervolume_2d(points: np.ndarray, ref_point: tuple[float, float] = (1.0, 1.0)) -> float:
    """Exact 2D hypervolume dominated by `points` (minimization) bounded above by `ref_point`."""
    if len(points) == 0:
        return 0.0
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[(pts[:, 0] < ref_point[0]) & (pts[:, 1] < ref_point[1])]
    if len(pts) == 0:
        return 0.0
    pts = pts[np.argsort(pts[:, 0])]
    hv = 0.0
    cur_y = float(ref_point[1])
    for x, y in pts:
        if y < cur_y:
            hv += (float(ref_point[0]) - float(x)) * (cur_y - float(y))
            cur_y = float(y)
    return float(hv)


def compute_hypervolume_3d(points: np.ndarray, ref_point: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> float:
    """Exact 3D hypervolume (minimization) via z-slicing + exact 2D hypervolume per slice."""
    if len(points) == 0:
        return 0.0
    pts = np.asarray(points, dtype=np.float64)
    mask = (pts[:, 0] < ref_point[0]) & (pts[:, 1] < ref_point[1]) & (pts[:, 2] < ref_point[2])
    pts = pts[mask]
    if len(pts) == 0:
        return 0.0
    # Sort by z ascending
    order = np.argsort(pts[:, 2])
    pts = pts[order]
    unique_z = np.unique(pts[:, 2])
    hv = 0.0
    for idx, z in enumerate(unique_z):
        next_z = float(unique_z[idx + 1]) if idx + 1 < len(unique_z) else float(ref_point[2])
        dz = next_z - float(z)
        if dz <= 0.0:
            continue
        active_2d = pts[pts[:, 2] <= z + 1e-15][:, :2]
        area_2d = compute_hypervolume_2d(active_2d, (ref_point[0], ref_point[1]))
        hv += dz * area_2d
    return float(hv)


def compute_pareto_spacing(points: np.ndarray) -> float:
    """Compute Schott's spacing metric (std of nearest-neighbor L1 distances on Pareto front)."""
    if len(points) < 2:
        return 0.0
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    dists = np.empty(n, dtype=np.float64)
    for i in range(n):
        other = np.delete(pts, i, axis=0)
        l1 = np.sum(np.abs(other - pts[i]), axis=1)
        dists[i] = float(np.min(l1))
    d_bar = float(np.mean(dists))
    return float(np.sqrt(np.sum((dists - d_bar) ** 2) / max(1, n - 1)))


def select_knee_point(front: list[EvaluationRecord]) -> EvaluationRecord | None:
    """Select Pareto knee point minimizing normalized Euclidean distance to ideal point."""
    if not front:
        return None
    if len(front) == 1:
        return front[0]
    mat = np.array([r.objectives_vec for r in front], dtype=np.float64)
    f_min = np.min(mat, axis=0)
    f_max = np.max(mat, axis=0)
    span = np.where((f_max - f_min) > 1e-12, f_max - f_min, 1.0)
    normed = (mat - f_min) / span
    dists = np.linalg.norm(normed, axis=1)
    return front[int(np.argmin(dists))]


def select_constrained_operating_point(
    front: list[EvaluationRecord],
    psnr_min: float = 41.5,
    ssim_min: float = 0.95,
) -> tuple[EvaluationRecord | None, bool]:
    """Select feasible Pareto point minimizing f_rob subject to diagnostic PSNR/SSIM floors.

    Returns (selected_record, used_fallback) where `used_fallback=True` means no archive
    solution satisfied both quality floors and normalized knee fallback was applied.
    """
    if not front:
        return None, False
    qualified = [r for r in front if r.feasible and r.psnr_mean >= psnr_min and r.ssim_mean >= ssim_min]
    if qualified:
        best = min(qualified, key=lambda r: (float(r.objectives_vec[2]), -float(r.psnr_mean)))
        return best, False
    return select_knee_point(front), True


def holm_bonferroni_correction(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down multiple-testing correction."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(items):
        adj = min(1.0, float(p) * (m - idx))
        running_max = max(running_max, adj)
        adjusted[name] = running_max
    return adjusted


def rank_biserial_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Compute matched-pairs rank-biserial correlation effect size (x - y)."""
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    nonzero = diff[np.abs(diff) > 1e-15]
    n = len(nonzero)
    if n == 0:
        return 0.0
    abs_diff = np.abs(nonzero)
    # Average ranks for ties
    ranks = pd.Series(abs_diff).rank(method="average").to_numpy(dtype=np.float64)
    w_pos = float(np.sum(ranks[nonzero > 0.0]))
    w_neg = float(np.sum(ranks[nonzero < 0.0]))
    denom = float(n * (n + 1) / 2.0)
    return float((w_pos - w_neg) / denom) if denom > 0.0 else 0.0


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan")
    if len(arr) == 1 or np.allclose(arr, arr[0]):
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def run_statistical_comparison(
    perf_df: pd.DataFrame,
    metric_col: str = "best_objective",
    group_col: str = "algorithm",
    block_col: str = "seed",
    reference_algo: str = "SFC-LSHADE",
) -> tuple[dict[str, object], pd.DataFrame]:
    """Perform Friedman test + Holm-Bonferroni + paired Wilcoxon signed-rank tests across paired runs."""
    pivot = perf_df.pivot(index=block_col, columns=group_col, values=metric_col)
    pivot_clean = pivot.dropna(axis=0, how="any")
    algos = list(pivot_clean.columns)
    n_blocks = len(pivot_clean)

    if len(algos) >= 3 and n_blocks >= 2:
        stat, p_friedman = friedmanchisquare(*[pivot_clean[a].to_numpy() for a in algos])
        friedman_info = {
            "statistic": float(stat),
            "p_value": float(p_friedman),
            "n_blocks": int(n_blocks),
            "n_algorithms": len(algos),
        }
    else:
        friedman_info = {
            "statistic": float("nan"),
            "p_value": float("nan"),
            "n_blocks": int(n_blocks),
            "n_algorithms": len(algos),
        }

    # Mean Friedman rank (higher metric is better -> rank 1 is highest)
    ranks_df = pivot_clean.rank(axis=1, ascending=False, method="average")
    mean_ranks = ranks_df.mean(axis=0).to_dict()

    if reference_algo not in algos:
        reference_algo = min(mean_ranks, key=lambda k: mean_ranks[k])

    ref_vals = pivot_clean[reference_algo].to_numpy(dtype=np.float64)
    raw_p: dict[str, float] = {}
    rows: list[dict[str, object]] = []

    for algo in algos:
        vals = pivot_clean[algo].to_numpy(dtype=np.float64)
        ci_lo, ci_hi = bootstrap_mean_ci(vals)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        if algo == reference_algo:
            p_val = 1.0
            w_stat = float("nan")
            eff = 0.0
        else:
            diff = ref_vals - vals
            if np.all(np.abs(diff) <= 1e-15):
                p_val = 1.0
                w_stat = 0.0
            else:
                res = wilcoxon(ref_vals, vals, zero_method="wilcox", alternative="two-sided")
                p_val = float(res.pvalue)
                w_stat = float(res.statistic)
            eff = rank_biserial_correlation(ref_vals, vals)
            raw_p[algo] = p_val

        rows.append(
            {
                "algorithm": algo,
                "reference": reference_algo,
                "n_runs": int(n_blocks),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if n_blocks > 1 else 0.0,
                "median": float(med),
                "iqr": float(q75 - q25),
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "mean_friedman_rank": float(mean_ranks[algo]),
                "wilcoxon_stat_vs_ref": w_stat,
                "wilcoxon_p_raw": p_val,
                "rank_biserial_vs_ref": eff,
            }
        )

    holm = holm_bonferroni_correction(raw_p) if raw_p else {}
    for row in rows:
        algo = str(row["algorithm"])
        row["wilcoxon_p_holm"] = 1.0 if algo == reference_algo else float(holm.get(algo, 1.0))
        row["significant_005_holm"] = bool(row["wilcoxon_p_holm"] < 0.05) if algo != reference_algo else False

    out_df = pd.DataFrame(rows).sort_values("mean_friedman_rank", ascending=True).reset_index(drop=True)
    return friedman_info, out_df


def summarize_optimization_runs(results: list[dict[str, object]]) -> pd.DataFrame:
    """Aggregate per-run summary records into mean/std/median/IQR algorithm comparison table."""
    df = pd.DataFrame(results)
    metrics = [
        "best_objective",
        "test_psnr_mean",
        "test_psnr_min",
        "test_ssim_mean",
        "test_ssim_min",
        "test_pnc_clean",
        "test_unc_clean",
        "test_ber_clean",
        "test_ber_clean_max",
        "test_pnc_attack_mean",
        "test_pnc_attack_worst",
        "test_ber_attack_mean",
        "feasibility_rate",
        "eval_to_first_feasible",
        "wall_time_sec",
    ]
    rows: list[dict[str, object]] = []
    for algo, sub in df.groupby("algorithm", sort=False):
        row: dict[str, object] = {
            "algorithm": algo,
            "n_runs": len(sub),
            "feasible_run_rate": float(sub["feasible_found"].mean()),
            "mean_alpha_LL": float(sub["alpha_LL"].mean()),
            "mean_alpha_LH": float(sub["alpha_LH"].mean()),
            "mean_alpha_HL": float(sub["alpha_HL"].mean()),
            "mean_alpha_HH": float(sub["alpha_HH"].mean()),
        }
        for m in metrics:
            vals = sub[m].dropna().to_numpy(dtype=np.float64)
            if len(vals) == 0:
                row[f"{m}_mean"] = float("nan")
                row[f"{m}_std"] = float("nan")
                row[f"{m}_median"] = float("nan")
                row[f"{m}_iqr"] = float("nan")
            else:
                q25, med, q75 = np.percentile(vals, [25, 50, 75])
                row[f"{m}_mean"] = float(np.mean(vals))
                row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                row[f"{m}_median"] = float(med)
                row[f"{m}_iqr"] = float(q75 - q25)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_candidate_selection_scores(ranking_df: pd.DataFrame) -> pd.DataFrame:
    """Transparent 9-criterion normalized decision matrix for candidate selection (Section 12)."""
    df = ranking_df.copy()

    def _norm_pos(col: str) -> np.ndarray:
        vals = df[col].to_numpy(dtype=np.float64)
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        if not np.isfinite(lo) or not np.isfinite(hi) or (hi - lo) < 1e-12:
            return np.ones_like(vals) * 0.5
        return (vals - lo) / (hi - lo)

    def _norm_neg(col: str) -> np.ndarray:
        return 1.0 - _norm_pos(col)

    df["score_quality"] = 0.5 * _norm_pos("test_psnr_mean_mean") + 0.5 * _norm_pos("test_ssim_mean_mean")
    df["score_recovery"] = 0.5 * _norm_pos("test_pnc_clean_mean") + 0.5 * _norm_neg("test_ber_clean_mean")
    df["score_robustness"] = 0.5 * _norm_pos("test_pnc_attack_mean_mean") + 0.5 * _norm_pos(
        "test_pnc_attack_worst_mean"
    )
    df["score_feasibility"] = 0.5 * _norm_pos("feasible_run_rate") + 0.5 * _norm_pos("feasibility_rate_mean")
    df["score_budget_eff"] = _norm_neg("eval_to_first_feasible_mean")
    df["score_stability"] = _norm_neg("best_objective_std")
    df["score_generalization"] = _norm_pos("test_pnc_attack_mean_mean")
    df["score_runtime"] = _norm_neg("wall_time_sec_mean")
    # Transparent unweighted mean across operational criteria (never hiding trade-offs)
    crit_cols = [
        "score_quality",
        "score_recovery",
        "score_robustness",
        "score_feasibility",
        "score_budget_eff",
        "score_stability",
        "score_generalization",
        "score_runtime",
    ]
    df["composite_reference_score"] = df[crit_cols].mean(axis=1)
    return df.sort_values("composite_reference_score", ascending=False).reset_index(drop=True)
