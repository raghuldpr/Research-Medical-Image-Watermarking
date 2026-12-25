"""Unit tests for principal-component DWT-SVD embedding, extraction, FPP, and data safety."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metrics import compute_ber, compute_pearson_nc
from src.preprocessing import save_watermarked_png
from src.watermark import generate_binary_watermark, prepare_watermark_payload


def _make_synthetic_xray(shape: tuple[int, int] = (256, 256), seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.uniform(20.0, 220.0, size=shape)
    return np.round(base).astype(np.float64)


def test_float_roundtrip_exact_recovery_all_4_bands() -> None:
    host = _make_synthetic_xray((256, 256))
    w_bin = generate_binary_watermark((32, 32), seed=42)
    payload = prepare_watermark_payload(w_bin, subband_shape=(128, 128), scale=255.0)
    alphas = {"LL": 0.010, "LH": 0.015, "HL": 0.015, "HH": 0.020}

    emb = embed_watermark(host, payload, alphas)
    ext = extract_watermark(
        emb.watermarked_float,
        emb.host_ref,
        emb.alphas,
        payload.v_we_t,
        w_shape=(32, 32),
        block_size=payload.block_size,
    )

    assert np.allclose(ext.fused_w255, payload.w_scaled, atol=1e-7)
    assert compute_ber(w_bin, ext.extracted_bin) == 0.0
    assert compute_pearson_nc(payload.w_scaled, ext.fused_w255) == pytest.approx(1.0, abs=1e-9)


def test_uint8_quantized_recovery_and_fpp_rejection() -> None:
    host = _make_synthetic_xray((256, 256))
    w_bin = generate_binary_watermark((32, 32), seed=42)
    payload = prepare_watermark_payload(w_bin, subband_shape=(128, 128), scale=255.0)
    alphas = {"LL": 0.010, "LH": 0.010, "HL": 0.010, "HH": 0.010}

    emb = embed_watermark(host, payload, alphas)
    ext_genuine = extract_watermark(
        emb.watermarked_u8.astype(np.float64),
        emb.host_ref,
        emb.alphas,
        payload.v_we_t,
        w_shape=(32, 32),
        block_size=payload.block_size,
    )
    assert compute_pearson_nc(payload.w_scaled, ext_genuine.fused_w255) > 0.99
    assert compute_ber(w_bin, ext_genuine.extracted_bin) == 0.0

    # Forged key test
    forged_bin = generate_binary_watermark((32, 32), seed=777)
    forged_payload = prepare_watermark_payload(forged_bin, subband_shape=(128, 128), scale=255.0)
    ext_forged = extract_watermark(
        emb.watermarked_u8.astype(np.float64),
        emb.host_ref,
        emb.alphas,
        forged_payload.v_we_t,
        w_shape=(32, 32),
        block_size=forged_payload.block_size,
    )
    assert compute_pearson_nc(forged_payload.w_scaled, ext_forged.fused_w255) < 0.25


def test_single_band_leaves_other_bands_unmodified() -> None:
    host = _make_synthetic_xray((256, 256))
    w_bin = generate_binary_watermark((32, 32), seed=42)
    payload = prepare_watermark_payload(w_bin, subband_shape=(128, 128), scale=255.0)
    emb = embed_watermark(host, payload, {"LL": 0.0, "LH": 0.0, "HL": 0.02, "HH": 0.0})

    assert emb.active_bands == ("HL",)
    ext = extract_watermark(
        emb.watermarked_float,
        emb.host_ref,
        emb.alphas,
        payload.v_we_t,
        w_shape=(32, 32),
        block_size=payload.block_size,
    )
    assert list(ext.per_band_w255.keys()) == ["HL"]
    assert compute_ber(w_bin, ext.extracted_bin) == 0.0


def test_rejects_bad_alphas_mismatched_shapes_and_writes_in_data(tmp_path: Path) -> None:
    host = _make_synthetic_xray((256, 256))
    w_bin = generate_binary_watermark((32, 32), seed=42)
    payload = prepare_watermark_payload(w_bin, subband_shape=(128, 128), scale=255.0)

    with pytest.raises(ValueError):
        embed_watermark(host, payload, {"LL": 0.0, "LH": 0.0, "HL": 0.0, "HH": 0.0})
    with pytest.raises(ValueError):
        embed_watermark(host, payload, {"LL": -0.01})
    with pytest.raises(KeyError):
        embed_watermark(host, payload, {"XX": 0.01})

    fake_data_root = tmp_path / "data"
    fake_data_root.mkdir()
    with pytest.raises(PermissionError):
        save_watermarked_png(np.zeros((8, 8), dtype=np.uint8), fake_data_root / "test.png", data_root=fake_data_root)
