"""Unit tests for constraints, analytical L2 projection, budget tracking, and statistical comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.dwt import SUBBAND_NAMES
from src.embedding import embed_watermark, precompute_host_svd
from src.metrics import compute_psnr
from src.optimization.budget_tracker import (
    BudgetExhaustedError,
    BudgetTracker,
    EvaluationRecord,
)
from src.optimization.comparison import (
    compute_hypervolume_2d,
    compute_hypervolume_3d,
    holm_bonferroni_correction,
    run_statistical_comparison,
    select_constrained_operating_point,
    select_knee_point,
)
from src.optimization.constraints import (
    DEFAULT_BOUNDS,
    L2BallProjector,
    compute_constraint_violation,
    deb_is_better,
    generate_paired_lhs_population,
)
from src.optimization.objective import ObjectiveEvaluator
from src.watermark import generate_binary_watermark, prepare_watermark_payload


def test_l2_projector_matches_exact_prequantization_psnr() -> None:
    rng = np.random.default_rng(1)
    host = np.clip(120.0 + 30.0 * rng.normal(size=(256, 256)), 0.0, 255.0)
    w_bin = generate_binary_watermark((32, 32), seed=42)
    payload = prepare_watermark_payload(w_bin, subband_shape=(128, 128), scale=255.0)
    ref = precompute_host_svd(host)

    projector = L2BallProjector.from_payload(payload.w_exp, host.shape, bounds=DEFAULT_BOUNDS, delta_u8=0.5)
    alpha_test = np.array([0.015, 0.025, 0.025, 0.025])
    emb_raw = embed_watermark(host, payload, dict(zip(SUBBAND_NAMES, alpha_test)), host_ref=ref)
    pred_psnr = projector.predicted_float_psnr(alpha_test)
    actual_psnr = compute_psnr(host, emb_raw.watermarked_float)
    assert pred_psnr == pytest.approx(actual_psnr, abs=1e-9)

    proj, was_proj = projector.project(alpha_test)
    assert was_proj is True
    assert np.linalg.norm(proj) <= projector.r_max + 1e-10
    assert projector.predicted_float_psnr(proj) >= projector.psnr_cap_db - 1e-6


def test_deb_feasibility_first_and_violation() -> None:
    assert compute_constraint_violation(40.0, 0.95) == 0.0
    assert compute_constraint_violation(36.0, 0.85) > 0.0
    # Feasible always beats infeasible regardless of objective
    assert deb_is_better(0.1, 0.0, 0.99, 0.05) is True
    assert deb_is_better(0.99, 0.05, 0.1, 0.0) is False
    # Between two infeasible, smaller phi wins
    assert deb_is_better(0.1, 0.02, 0.9, 0.10) is True
    # Between two feasible, higher objective wins
    assert deb_is_better(0.8, 0.0, 0.7, 0.0) is True


def test_paired_lhs_prefix_matching() -> None:
    p30 = generate_paired_lhs_population(30, seed=42)
    p32 = generate_paired_lhs_population(32, seed=42)
    assert p30.shape == (30, 4)
    assert p32.shape == (32, 4)
    assert np.allclose(p30, p32[:30])


def test_budget_tracker_hard_stop() -> None:
    def dummy_eval(x: np.ndarray) -> EvaluationRecord:
        return EvaluationRecord(
            nfe=0,
            alpha=x,
            objective=float(np.sum(x)),
            penalty_score=float(np.sum(x)),
            phi=0.0,
            feasible=True,
            psnr_mean=42.0,
            psnr_min=41.0,
            ssim_mean=0.95,
            ssim_min=0.94,
            pnc_clean_mean=0.99,
            unc_clean_mean=0.99,
            ber_clean_mean=0.0,
            ber_clean_max=0.0,
            pnc_attack_mean=0.95,
            pnc_attack_worst=0.90,
            ber_attack_mean=0.01,
            ber_attack_worst=0.05,
            per_attack_pnc={"a": 0.95},
            objectives_vec=np.array([0.1, 0.05, 0.1]),
            eval_time_sec=0.001,
        )

    tracker = BudgetTracker(dummy_eval, max_nfe=5)
    for _ in range(5):
        tracker.evaluate(np.array([0.01, 0.01, 0.01, 0.01]))
    with pytest.raises(BudgetExhaustedError):
        tracker.evaluate(np.array([0.01, 0.01, 0.01, 0.01]))
    assert tracker.nfe == 5


def test_fast_objective_evaluator_matches_baseline_math() -> None:
    rng = np.random.default_rng(12)
    host = np.clip(np.rint(125.0 + 30.0 * rng.normal(size=(128, 128))), 0.0, 255.0)
    w_bin = generate_binary_watermark((16, 16), seed=42)
    payload = prepare_watermark_payload(w_bin, subband_shape=(64, 64), scale=255.0)
    ref = precompute_host_svd(host)
    evaluator = ObjectiveEvaluator([( "syn.png", host, ref)], payload, attacks=(), mode="recovery")
    rec = evaluator.evaluate(np.array([0.01, 0.015, 0.015, 0.015]))
    assert rec.feasible is True
    assert rec.pnc_clean_mean > 0.99


def test_hypervolume_and_statistics() -> None:
    hv2 = compute_hypervolume_2d(np.array([[0.2, 0.5], [0.5, 0.2]]), ref_point=(1.0, 1.0))
    assert hv2 == pytest.approx(0.8 * 0.5 + 0.5 * 0.3)
    hv3 = compute_hypervolume_3d(np.array([[0.5, 0.5, 0.5]]), ref_point=(1.0, 1.0, 1.0))
    assert hv3 == pytest.approx(0.125)

    adj = holm_bonferroni_correction({"A": 0.01, "B": 0.04, "C": 0.03})
    assert adj["A"] == pytest.approx(0.03)
    assert adj["C"] == pytest.approx(0.06)
    assert adj["B"] == pytest.approx(0.06)

    rows = []
    for s in range(42, 48):
        rows.append({"seed": s, "algorithm": "SFC-LSHADE", "best_objective": 0.92 + 0.001 * s})
        rows.append({"seed": s, "algorithm": "PSO", "best_objective": 0.85 + 0.001 * s})
        rows.append({"seed": s, "algorithm": "DE", "best_objective": 0.88 + 0.001 * s})
    f_info, stat_df = run_statistical_comparison(pd.DataFrame(rows), reference_algo="SFC-LSHADE")
    assert f_info["p_value"] < 0.01
    assert stat_df.iloc[0]["algorithm"] == "SFC-LSHADE"


def test_round2_colab_configs_disjoint_and_complete() -> None:
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    c1 = json.loads((root / "notebooks" / "configs" / "colab_account_1.json").read_text(encoding="utf-8"))
    c2 = json.loads((root / "notebooks" / "configs" / "colab_account_2.json").read_text(encoding="utf-8"))

    pairs1 = {(algo, int(s)) for algo, seeds in c1["run_specs"].items() for s in seeds}
    pairs2 = {(algo, int(s)) for algo, seeds in c2["run_specs"].items() for s in seeds}
    assert pairs1.isdisjoint(pairs2)
    assert len(pairs1) == 21
    assert len(pairs2) == 23

    reused1 = {(algo, int(s)) for algo, seeds in c1["reused_existing_checkpoints"].items() for s in seeds}
    reused2 = {(algo, int(s)) for algo, seeds in c2["reused_existing_checkpoints"].items() for s in seeds}
    all_pairs = pairs1 | pairs2 | reused1 | reused2
    expected_algos = {"CMA-ES", "PSO", "SFC-LSHADE", "L-SHADE", "C-MOEA/D-L2", "MOEA/D"}
    assert {a for a, _ in all_pairs} == expected_algos
    for algo in expected_algos:
        assert sorted(s for a, s in all_pairs if a == algo) == list(range(42, 52))


def test_sfc_lshade_adaptive_only_ablation() -> None:
    from src.optimization.sfc_lshade import run_sfc_lshade

    rng = np.random.default_rng(7)
    host = np.clip(np.rint(125.0 + 25.0 * rng.normal(size=(128, 128))), 0.0, 255.0)
    w_bin = generate_binary_watermark((16, 16), seed=42)
    payload = prepare_watermark_payload(w_bin, subband_shape=(64, 64), scale=255.0)
    ref = precompute_host_svd(host)
    evaluator = ObjectiveEvaluator([("syn.png", host, ref)], payload, attacks=(), mode="recovery")
    tracker = BudgetTracker(evaluator.evaluate, max_nfe=40)
    res = run_sfc_lshade(
        tracker,
        payload.w_exp,
        host.shape,
        seed=42,
        np_init=12,
        np_min=6,
        use_l2_projection=False,
        use_deb_selection=False,
        use_adaptive_search=True,
        algorithm_name="Abl_LSHADE_AdaptiveOnly",
    )
    assert res.algorithm == "Abl_LSHADE_AdaptiveOnly"
    assert res.budget_used == 40
    assert res.analytical_projections == 0


def test_select_constrained_operating_point_and_ref_point() -> None:
    def _rec(psnr: float, ssim: float, f_rob: float, feas: bool = True) -> EvaluationRecord:
        psnr_n = float(np.clip((psnr - 35.0) / 20.0, 0.0, 1.0))
        f_qual = 1.0 - 0.5 * (psnr_n + ssim)
        return EvaluationRecord(
            nfe=1,
            alpha=np.array([0.015, 0.01, 0.01, 0.01]),
            objective=0.6,
            penalty_score=0.6,
            phi=0.0 if feas else 0.05,
            feasible=feas,
            psnr_mean=psnr,
            psnr_min=psnr - 0.2,
            ssim_mean=ssim,
            ssim_min=ssim - 0.02,
            pnc_clean_mean=0.998,
            unc_clean_mean=0.999,
            ber_clean_mean=0.0,
            ber_clean_max=0.0,
            pnc_attack_mean=1.0 - f_rob,
            pnc_attack_worst=0.2,
            ber_attack_mean=0.25,
            ber_attack_worst=0.45,
            per_attack_pnc={"a": 1.0 - f_rob},
            objectives_vec=np.array([f_qual, 0.001, f_rob], dtype=np.float64),
            eval_time_sec=0.01,
        )

    front = [_rec(45.5, 0.98, 0.45), _rec(41.8, 0.956, 0.31), _rec(39.0, 0.93, 0.22)]
    assert all(np.all(r.objectives_vec < np.array([1.0, 1.0, 1.0])) for r in front)

    sel, fallback = select_constrained_operating_point(front, psnr_min=41.5, ssim_min=0.95)
    assert fallback is False
    assert sel is not None and sel.psnr_mean == pytest.approx(41.8)

    # Fallback triggers when no point satisfies strict floors and matches normalized knee
    fb_front = [_rec(39.0, 0.93, 0.22), _rec(40.2, 0.94, 0.28)]
    sel_fb, fb_flag = select_constrained_operating_point(fb_front, psnr_min=41.5, ssim_min=0.95)
    knee_fb = select_knee_point(fb_front)
    assert fb_flag is True
    assert sel_fb is not None and knee_fb is not None and np.allclose(sel_fb.alpha, knee_fb.alpha)
