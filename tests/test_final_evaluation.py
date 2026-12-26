"""Unit tests for final evaluation engine, attack curves, key suites, and paired statistics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.attacks import FINAL_COMBINED_ATTACKS, FINAL_CURVE_ATTACKS, apply_attack
from src.decoder_fusion import FUSION_METHODS
from src.final_evaluation import (
    build_final_key_suite,
    compute_final_statistics,
    load_pilot_patient_ids,
    parse_chestxray14_patient_id,
    verify_fast_vs_reference_equivalence,
)


def _synthetic_xray_1024(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:1024, 0:1024]
    cx, cy = 512.0, 512.0
    base = 120.0 + 70.0 * np.exp(-(((x - cx) ** 2) / 56000.0 + ((y - cy) ** 2) / 72000.0))
    ribs = 18.0 * np.sin(y / 56.0) * np.exp(-((x - cx) ** 2) / 96000.0)
    tex = rng.normal(0.0, 4.0, size=(1024, 1024))
    return np.clip(np.rint(base + ribs + tex), 0.0, 255.0)


def test_pilot_exclusion_set_contains_all_20_patients() -> None:
    root = Path(__file__).resolve().parent.parent
    pids = load_pilot_patient_ids(root)
    assert len(pids) == 20
    assert 89 in pids
    assert 1286 in pids
    assert parse_chestxray14_patient_id("00000089_000.png") == 89


def test_final_key_suite_balance_groups() -> None:
    gen, forg = build_final_key_suite()
    assert len(gen) == 20
    assert len(forg) == 20
    groups = [k.balance_group for k in gen]
    assert groups.count("balanced") == 10
    assert groups.count("sparse_20") == 5
    assert groups.count("dense_80") == 5
    for k in gen:
        if k.balance_group == "sparse_20":
            assert 0.16 <= k.actual_ones_frac <= 0.24
        elif k.balance_group == "dense_80":
            assert 0.76 <= k.actual_ones_frac <= 0.84


def test_fast_projection_matches_reference_embed_and_extract() -> None:
    host = _synthetic_xray_1024(seed=13)
    gen, _ = build_final_key_suite()
    alphas = [0.015, 0.010, 0.010, 0.009]
    methods = (*FUSION_METHODS, "single_LL")
    for k in (gen[0], gen[10], gen[15]):  # balanced, sparse_20, dense_80
        diff = verify_fast_vs_reference_equivalence(host, alphas, k, methods, atol=1e-7)
        assert diff < 1e-7


def test_curve_and_combined_attacks_run_deterministically() -> None:
    host = _synthetic_xray_1024(seed=5).astype(np.uint8)
    for spec in (*FINAL_CURVE_ATTACKS, *FINAL_COMBINED_ATTACKS):
        a1, m1 = apply_attack(host, spec, host_u8=host, seed=101)
        a2, _ = apply_attack(host, spec, host_u8=host, seed=101)
        assert a1.shape == host.shape
        assert a1.dtype == np.uint8
        assert np.array_equal(a1, a2)
        assert m1["attack_name"] == spec.name


def test_patient_level_wilcoxon_holm_and_verdict() -> None:
    rows = []
    rng = np.random.default_rng(7)
    for pid in range(1, 31):
        for att_idx in range(3):
            att = f"att_{att_idx}"
            # Simulate D > B > C > A with fusion +0.08, PSO +0.02
            base = 0.60 + rng.normal(0.0, 0.02)
            vals = {
                ("fixed_alpha", "equal"): base,
                ("fixed_alpha", "reliability_fisher_centered"): base + 0.08,
                ("pso_alpha", "equal"): base + 0.02,
                ("pso_alpha", "reliability_fisher_centered"): base + 0.10,
                ("pso_alpha", "equal_centered"): base + 0.03,
                ("pso_alpha", "alpha_sq"): base + 0.025,
                ("pso_alpha", "median"): base + 0.04,
                ("pso_alpha", "trimmed_mean"): base + 0.04,
                ("pso_alpha", "majority_vote"): base + 0.03,
                ("pso_alpha", "reliability_fisher"): base + 0.09,
                ("pso_alpha", "single_LL"): base - 0.02,
            }
            for (aname, dmethod), pnc in vals.items():
                rows.append(
                    {
                        "patient_id": pid,
                        "alpha_name": aname,
                        "decoder_method": dmethod,
                        "attack_name": att,
                        "n_keys": 20,
                        "pnc_mean": float(pnc),
                        "ber_mean": float(max(0.0, 0.5 - 0.4 * pnc)),
                        "detection_rate": 1.0 if pnc >= 0.50 else 0.0,
                    }
                )
    per_pat, stats_df, verdict = compute_final_statistics(pd.DataFrame(rows), best_single_method="single_LL")
    assert len(per_pat["patient_id"].unique()) == 30
    assert verdict["fusion_criterion_passed"] is True
    assert verdict["pso_criterion_passed"] is True
    assert bool(stats_df[stats_df["comparison"].str.startswith("B - A")].iloc[0]["significant_holm_005"])
