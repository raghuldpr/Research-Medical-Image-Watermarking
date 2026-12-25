"""Unit tests for GPU/CPU equivalence, hardware benchmarking, atomic checkpoints, and mid-run resume."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.attacks import TRAINING_ATTACKS
from src.benchmark_hardware import get_hardware_report
from src.embedding import precompute_host_svd
from src.gpu_backend import (
    GpuObjectiveEvaluator,
    batched_svd_torch,
    detect_torch_device,
)
from src.optimization.budget_tracker import BudgetTracker
from src.optimization.checkpointing import (
    atomic_read_json,
    atomic_write_json,
    is_valid_completed_checkpoint,
    merge_run_csvs_dedup,
)
from src.optimization.constraints import DEFAULT_BOUNDS
from src.optimization.objective import ObjectiveEvaluator
from src.optimization.sfc_lshade import run_sfc_lshade
from src.watermark import generate_binary_watermark, prepare_watermark_payload


def test_gpu_backend_numerical_equivalence_with_cpu_reference() -> None:
    rng = np.random.default_rng(7)
    host = np.clip(np.rint(120.0 + 35.0 * rng.normal(size=(128, 128))), 0.0, 255.0)
    ref = precompute_host_svd(host)
    payload = prepare_watermark_payload(generate_binary_watermark((16, 16), 42), (64, 64), 255.0)
    attacks = (TRAINING_ATTACKS[0], TRAINING_ATTACKS[2], TRAINING_ATTACKS[3], TRAINING_ATTACKS[4])

    cpu_ev = ObjectiveEvaluator([("h.png", host, ref)], payload, attacks=attacks, mode="robustness", attack_seed=42)
    gpu_ev = GpuObjectiveEvaluator(
        [("h.png", host, ref)],
        payload,
        attacks=attacks,
        mode="robustness",
        attack_seed=42,
        device=detect_torch_device(prefer_gpu=True),
    )
    try:
        for a in (np.array([0.010, 0.010, 0.010, 0.010]), np.array([0.014, 0.011, 0.012, 0.009])):
            c = cpu_ev.evaluate(a)
            g = gpu_ev.evaluate(a)
            assert c.psnr_mean == pytest.approx(g.psnr_mean, abs=1e-4)
            assert c.ssim_mean == pytest.approx(g.ssim_mean, abs=1e-4)
            assert c.pnc_clean_mean == pytest.approx(g.pnc_clean_mean, abs=1e-4)
            assert c.pnc_attack_mean == pytest.approx(g.pnc_attack_mean, abs=5e-3)
            assert c.objective == pytest.approx(g.objective, abs=5e-3)
    finally:
        gpu_ev.close()


def test_batched_svd_torch_and_hardware_report() -> None:
    rng = np.random.default_rng(1)
    mats = rng.normal(size=(4, 64, 64))
    u, s, vt = batched_svd_torch(mats, device="cpu")
    recon = np.einsum("nij,nj,njk->nik", u, s, vt)
    assert np.max(np.abs(mats - recon)) < 1e-10

    hw = get_hardware_report()
    assert hw["cpu_logical_cores"] >= 1
    assert "cuda_available" in hw


def test_atomic_checkpoints_and_dedup_merge(tmp_path: Path) -> None:
    p = tmp_path / "ckpt.json"
    atomic_write_json(p, {"summary": {"budget_used": 1200, "best_objective": 0.631}, "arr": np.array([1.0, 2.0])})
    loaded = atomic_read_json(p)
    assert np.allclose(loaded["arr"], np.array([1.0, 2.0]))
    assert is_valid_completed_checkpoint(p, expected_max_nfe=1200) is True
    assert is_valid_completed_checkpoint(p, expected_max_nfe=1500) is False

    c1 = tmp_path / "a.csv"
    c2 = tmp_path / "b.csv"
    out = tmp_path / "merged.csv"
    pd.DataFrame(
        [{"stage": "full", "algorithm": "SFC-LSHADE", "seed": 42, "max_nfe": 1200, "budget_used": 600, "obj": 0.61}]
    ).to_csv(c1, index=False)
    pd.DataFrame(
        [
            {"stage": "full", "algorithm": "SFC-LSHADE", "seed": 42, "max_nfe": 1200, "budget_used": 1200, "obj": 0.63},
            {"stage": "full", "algorithm": "SFC-LSHADE", "seed": 43, "max_nfe": 1200, "budget_used": 1200, "obj": 0.63},
        ]
    ).to_csv(c2, index=False)
    merged = merge_run_csvs_dedup([c1, c2], out)
    assert len(merged) == 2
    row42 = merged[merged["seed"] == 42].iloc[0]
    assert int(row42["budget_used"]) == 1200


def test_sfc_lshade_midrun_checkpoint_and_exact_resume(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    host = np.clip(np.rint(125.0 + 30.0 * rng.normal(size=(128, 128))), 0.0, 255.0)
    ref = precompute_host_svd(host)
    payload = prepare_watermark_payload(generate_binary_watermark((16, 16), 42), (64, 64), 255.0)
    ev = ObjectiveEvaluator([("h.png", host, ref)], payload, attacks=(), mode="recovery")

    ckpt_dir = tmp_path / "mid_ckpts"
    # Uninterrupted reference run (80 NFE)
    r_ref = run_sfc_lshade(BudgetTracker(ev.evaluate, max_nfe=80), payload.w_exp, host.shape, DEFAULT_BOUNDS, seed=42)

    # Simulate disconnect at call 68 of an 80-NFE run after saving mid-checkpoint at ~32..64
    calls_part1 = 0

    def interrupting_eval(x: np.ndarray):
        nonlocal calls_part1
        calls_part1 += 1
        if calls_part1 > 68:
            raise RuntimeError("Simulated Colab disconnect")
        return ev.evaluate(x)

    with pytest.raises(RuntimeError, match="Simulated Colab disconnect"):
        run_sfc_lshade(
            BudgetTracker(interrupting_eval, max_nfe=80),
            payload.w_exp,
            host.shape,
            DEFAULT_BOUNDS,
            seed=42,
            checkpoint_dir=ckpt_dir,
            checkpoint_freq=32,
        )

    mid_file = ckpt_dir / "mid_SFC-LSHADE_seed42.json"
    assert mid_file.is_file()
    saved_nfe = int(atomic_read_json(mid_file)["completed_nfe"])
    assert 32 <= saved_nfe < 80

    # Resume with the exact same max_nfe=80 and verify zero duplicate evaluations past saved_nfe
    new_eval_calls = 0

    def counting_eval(x: np.ndarray):
        nonlocal new_eval_calls
        new_eval_calls += 1
        return ev.evaluate(x)

    r_resumed = run_sfc_lshade(
        BudgetTracker(counting_eval, max_nfe=80),
        payload.w_exp,
        host.shape,
        DEFAULT_BOUNDS,
        seed=42,
        checkpoint_dir=ckpt_dir,
        checkpoint_freq=32,
    )
    assert new_eval_calls == 80 - saved_nfe
    assert r_resumed.budget_used == 80
    assert np.allclose(r_resumed.best_alpha, r_ref.best_alpha, atol=1e-12)
    assert r_resumed.best_record.objective == pytest.approx(r_ref.best_record.objective, abs=1e-12)
