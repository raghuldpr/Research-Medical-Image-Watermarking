"""Unit tests for image attack suite and geometric registration alignment."""

from __future__ import annotations

import numpy as np
import pytest

from src.attacks import (
    GEOMETRIC_TEST_ATTACKS,
    TEST_ATTACKS,
    TRAINING_ATTACKS,
    VALIDATION_ATTACKS,
    apply_attack,
    register_to_host,
)


def _synthetic_xray_like(shape: tuple[int, int] = (256, 256), seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]]
    cx, cy = shape[1] / 2.0, shape[0] / 2.0
    base = 120.0 + 70.0 * np.exp(-(((x - cx) ** 2) / 3500.0 + ((y - cy) ** 2) / 4500.0))
    ribs = 18.0 * np.sin(y / 14.0) * np.exp(-((x - cx) ** 2) / 6000.0)
    tex = rng.normal(0.0, 4.0, size=shape)
    return np.clip(np.rint(base + ribs + tex), 0.0, 255.0).astype(np.uint8)


def test_attack_splits_are_disjoint() -> None:
    train_names = {a.name for a in TRAINING_ATTACKS}
    val_names = {a.name for a in VALIDATION_ATTACKS}
    test_names = {a.name for a in TEST_ATTACKS}
    geom_names = {a.name for a in GEOMETRIC_TEST_ATTACKS}
    assert train_names.isdisjoint(val_names)
    assert train_names.isdisjoint(test_names)
    assert val_names.isdisjoint(test_names)
    assert geom_names.isdisjoint(train_names | val_names | test_names)


@pytest.mark.parametrize("spec", [*TRAINING_ATTACKS, *VALIDATION_ATTACKS, *TEST_ATTACKS])
def test_non_geometric_attacks_preserve_shape_dtype_and_determinism(spec) -> None:
    host = _synthetic_xray_like()
    host_copy = host.copy()
    out1, meta1 = apply_attack(host, spec, seed=123)
    out2, meta2 = apply_attack(host, spec, seed=123)
    assert np.array_equal(host, host_copy)
    assert out1.shape == host.shape
    assert out1.dtype == np.uint8
    assert np.array_equal(out1, out2)
    assert meta1["attack_name"] == spec.name
    assert meta2["split"] == spec.split


@pytest.mark.parametrize("spec", GEOMETRIC_TEST_ATTACKS)
def test_geometric_attacks_and_registration_recover_alignment(spec) -> None:
    host = _synthetic_xray_like((256, 256))
    unaligned, _ = apply_attack(host, spec, host_u8=host, register_geometric=False)
    aligned, meta = apply_attack(host, spec, host_u8=host, register_geometric=True)
    assert aligned.shape == host.shape
    assert aligned.dtype == np.uint8
    reg = meta["registration"]
    assert reg["converged"] is True
    # Registration must drastically reduce RMSE relative to unaligned image
    unaligned_rmse = float(np.sqrt(np.mean((unaligned[16:-16, 16:-16].astype(float) - host[16:-16, 16:-16].astype(float)) ** 2)))
    assert reg["registration_interior_rmse"] < unaligned_rmse * 0.5

    aligned_direct, info = register_to_host(unaligned, host)
    assert aligned_direct.shape == host.shape
    assert info["converged"] is True
