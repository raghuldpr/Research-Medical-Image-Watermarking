"""Comparison of frozen PC-SVD (`pso_alpha`, `reliability_fisher_centered`) vs. Ganic & Eskicioglu (2004).

Primary paper source:
  `/home/raghuldpr/Downloads/Robust_DWT-SVD_domain_image_watermarking_embedding.pdf`
  Ganic, E., & Eskicioglu, A. M. (2004). "Robust DWT-SVD domain image watermarking:
  embedding data in all frequencies." ACM MM&Sec '04, DOI: 10.1145/1022431.1022461.
  - Page 3, Section 2 ("Watermark embedding", Steps 1-6; unnumbered equations)
  - Page 3, Section 2 ("Watermark extraction", Steps 1-4; unnumbered equations)
  - Page 4, Section 3 ("EXPERIMENTS": Haar wavelet, alpha_LL=0.05, alpha_detail=0.005)

Pre-registered evaluation rule:
  Robustness metrics (pNC, BER, detection) for Ganic & Eskicioglu (2004) must always be
  reported alongside its false-positive acceptance rates (forged watermark FAR and
  unwatermarked-host FAR); high pNC paired with high false acceptance is NOT counted as
  superior robustness.

Does NOT modify `data/`, `configs/`, `src/`, or `results/final_evaluation/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
import pandas as pd
import pywt
import scipy
import skimage
from scipy.stats import wilcoxon

from src.attacks import apply_attack
from src.decoder_fusion import fuse_per_band_batch
from src.dwt import SUBBAND_NAMES, haar_dwt2, haar_idwt2
from src.embedding import HostReference, embed_watermark, precompute_host_svd
from src.final_evaluation import (
    FINAL_EVAL_ATTACKS,
    KeySpec,
    _build_key_spatial_basis,
    _fast_extract_per_band,
    _precompute_patient_bases,
    build_final_key_suite,
    parse_chestxray14_patient_id,
)
from src.metrics import (
    clopper_pearson_ci,
    compute_ber,
    compute_pearson_nc,
    compute_psnr,
    compute_ssim,
    wilson_ci,
)
from src.optimization.checkpointing import atomic_write_csv, atomic_write_json
from src.optimization.comparison import (
    bootstrap_mean_ci,
    holm_bonferroni_correction,
    rank_biserial_correlation,
)
from src.optimization.constraints import alpha_vec_to_dict
from src.optimization.objective import _fast_haar_dwt2_u8
from src.preprocessing import load_grayscale_image, quantize_to_uint8
from src.svd import svd_decompose

GANIC_BANDS: tuple[str, ...] = ("LL", "HL", "LH", "HH")
FORGED_CONDITIONS: tuple[str, ...] = (
    "clean",
    "curve_jpeg_qf50",
    "curve_gnoise_002",
    "comb_jpeg50_gnoise002",
)
PRIMARY_DECISION_RULE = (
    "High pNC with high false acceptance is NOT counted as better robustness; "
    "Ganic & Eskicioglu (2004) robustness must always be evaluated alongside its "
    "forged-watermark FAR and unwatermarked-host FAR."
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def record_environment_versions(out_path: Path, frozen_cfg_path: Path) -> dict[str, Any]:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count_logical": os.cpu_count(),
        "frozen_config_path": str(frozen_cfg_path),
        "frozen_config_sha256": _sha256_file(frozen_cfg_path),
        "libraries": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "pywt": pywt.__version__,
            "opencv": cv2.__version__,
            "scikit_image": skimage.__version__,
        },
        "executable": sys.executable,
    }
    atomic_write_json(out_path, info)
    return info


def _prepare_watermark_svds(keys: list[KeySpec]) -> list[tuple[KeySpec, np.ndarray, np.ndarray, np.ndarray]]:
    out: list[tuple[KeySpec, np.ndarray, np.ndarray, np.ndarray]] = []
    for kspec in keys:
        u_w, s_w_mat, vt_w = svd_decompose(kspec.payload.w_scaled)
        out.append(
            (
                kspec,
                np.ascontiguousarray(u_w),
                np.ascontiguousarray(np.diag(s_w_mat)),
                np.ascontiguousarray(vt_w),
            )
        )
    return out


def save_key_svd_factors(
    path: Path,
    gen_svds: list[tuple[KeySpec, np.ndarray, np.ndarray, np.ndarray]],
    forg_svds: list[tuple[KeySpec, np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """Persist all watermark SVD & PC-SVD factors needed for extraction."""
    payload_dict: dict[str, Any] = {
        "genuine_key_ids": np.array([k.key_id for k, *_ in gen_svds]),
        "forged_key_ids": np.array([k.key_id for k, *_ in forg_svds]),
    }
    for prefix, items in (("gen", gen_svds), ("forg", forg_svds)):
        payload_dict[f"{prefix}_u_w"] = np.stack([u for _, u, _, _ in items], axis=0)
        payload_dict[f"{prefix}_s_w"] = np.stack([s for _, _, s, _ in items], axis=0)
        payload_dict[f"{prefix}_vt_w"] = np.stack([vt for _, _, _, vt in items], axis=0)
        payload_dict[f"{prefix}_p_we"] = np.stack([k.payload.p_we for k, *_ in items], axis=0)
        payload_dict[f"{prefix}_v_we_t"] = np.stack([k.payload.v_we_t for k, *_ in items], axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload_dict)


def save_patient_svd_factors(path: Path, host_ref: HostReference) -> None:
    """Persist all host subband SVD factors (U_k, S_k, V_k^T) needed for extraction."""
    arrays: dict[str, Any] = {"image_shape": np.array(host_ref.image_shape, dtype=np.int64)}
    for b in SUBBAND_NAMES:
        arrays[f"u_{b}"] = host_ref.u_mats[b]
        arrays[f"s_{b}"] = np.diag(host_ref.s_mats[b])
        arrays[f"vt_{b}"] = host_ref.vt_mats[b]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def ganic_embed_direct(
    host_ref: HostReference,
    s_w: np.ndarray,
    s_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct Ganic & Eskicioglu (2004) embedding (Page 3, Section 2, Steps 1-6)."""
    m = len(s_w)
    mod_subbands: dict[str, np.ndarray] = {}
    for band in SUBBAND_NAMES:
        a_k = 10.0 * s_scale if band == "LL" else s_scale
        s_mod = np.diag(host_ref.s_mats[band]).copy()
        s_mod[:m] += a_k * s_w
        mod_subbands[band] = (host_ref.u_mats[band] * s_mod) @ host_ref.vt_mats[band]
    wm_float = haar_idwt2(mod_subbands)
    wm_u8 = quantize_to_uint8(wm_float)
    return wm_float, wm_u8


def ganic_extract_singular_values(
    suspect_img: np.ndarray,
    host_ref: HostReference,
    s_scale: float,
    m: int = 64,
) -> dict[str, np.ndarray]:
    """Ganic & Eskicioglu (2004) Extraction Steps 1-3 (Page 3, Section 2)."""
    arr = np.asarray(suspect_img)
    if arr.dtype == np.uint8:
        ll, lh, hl, hh = _fast_haar_dwt2_u8(arr)
        subbands = {"LL": ll, "LH": lh, "HL": hl, "HH": hh}
    else:
        subbands = haar_dwt2(arr.astype(np.float64))

    sv_out: dict[str, np.ndarray] = {}
    for band in GANIC_BANDS:
        a_k = 10.0 * s_scale if band == "LL" else s_scale
        s_att = np.linalg.svd(subbands[band], compute_uv=False)
        s_host = np.diag(host_ref.s_mats[band])
        sv_out[band] = (s_att[:m] - s_host[:m]) / a_k
    return sv_out


def ganic_reconstruct_watermarks(
    sv_by_band: dict[str, np.ndarray],
    u_w: np.ndarray,
    vt_w: np.ndarray,
    binary_threshold: float = 127.5,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Ganic & Eskicioglu (2004) Extraction Step 4 (Page 3, Section 2) + equal average, uncentered and centered."""
    uncentered: dict[str, np.ndarray] = {}
    centered: dict[str, np.ndarray] = {}
    for band in GANIC_BANDS:
        w_k = (u_w * sv_by_band[band]) @ vt_w
        uncentered[band] = w_k
        centered[band] = w_k + (binary_threshold - float(np.mean(w_k)))

    uncentered["equal"] = 0.25 * (uncentered["LL"] + uncentered["HL"] + uncentered["LH"] + uncentered["HH"])
    centered["equal"] = 0.25 * (centered["LL"] + centered["HL"] + centered["LH"] + centered["HH"])
    return uncentered, centered


def verify_ganic_implementation(host_img: np.ndarray, key_spec: KeySpec, s_scale: float) -> dict[str, float]:
    """Verify exact equation parity: direct vs basis embed, float64 round-trip, svd(compute_uv=False)."""
    ref = precompute_host_svd(host_img)
    u_w, s_w_mat, vt_w = svd_decompose(key_spec.payload.w_scaled)
    s_w = np.diag(s_w_mat)
    m = len(s_w)

    wm_direct_f64, wm_direct_u8 = ganic_embed_direct(ref, s_w, s_scale)
    zeros = np.zeros_like(ref.subbands["LL"])
    d_ll = haar_idwt2(
        {"LL": (ref.u_mats["LL"][:, :m] * s_w) @ ref.vt_mats["LL"][:m, :], "LH": zeros, "HL": zeros, "HH": zeros}
    )
    d_det = haar_idwt2(
        {b: ((ref.u_mats[b][:, :m] * s_w) @ ref.vt_mats[b][:m, :] if b != "LL" else zeros) for b in SUBBAND_NAMES}
    )
    wm_basis_f64 = host_img + (10.0 * s_scale) * d_ll + s_scale * d_det
    wm_basis_u8 = quantize_to_uint8(wm_basis_f64)
    embed_diff = float(np.max(np.abs(wm_direct_f64 - wm_basis_f64)))
    assert embed_diff < 1e-9, f"Embed basis mismatch {embed_diff}"
    assert np.array_equal(wm_direct_u8, wm_basis_u8), "uint8 embed mismatch"

    sv_float = ganic_extract_singular_values(wm_direct_f64, ref, s_scale, m=m)
    recon_u, _ = ganic_reconstruct_watermarks(sv_float, u_w, vt_w)
    max_recon_err = max(float(np.max(np.abs(recon_u[b] - key_spec.payload.w_scaled))) for b in GANIC_BANDS)
    assert max_recon_err < 1e-9, f"Float64 round-trip error {max_recon_err}"

    sb_u8 = _fast_haar_dwt2_u8(wm_direct_u8)
    _, s_full_mat, _ = svd_decompose(sb_u8[0])
    s_fast = np.linalg.svd(sb_u8[0], compute_uv=False)
    sv_diff = float(np.max(np.abs(np.diag(s_full_mat) - s_fast)))
    assert sv_diff < 1e-10, f"SVD singular value mismatch {sv_diff}"

    return {
        "embed_basis_max_diff": embed_diff,
        "float64_roundtrip_max_err": max_recon_err,
        "svd_compute_uv_false_max_diff": sv_diff,
    }


def calibrate_ganic_on_opt_images(
    pilot_dir: Path,
    opt_images: list[str],
    pso_alpha: np.ndarray,
    genuine_svds: list[tuple[KeySpec, np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Calibrate Ganic & Eskicioglu (2004) alpha = (10*s, s, s, s) on opt_images ONLY (89, 121, 583, 731)."""
    a_dict = alpha_vec_to_dict(pso_alpha)
    zeros = np.zeros((512, 512), dtype=np.float64)

    pso_psnrs_all20: list[float] = []
    pso_ssims_all20: list[float] = []
    pso_psnrs_g00: list[float] = []
    ganic_bases: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

    for fname in opt_images:
        img = load_grayscale_image(pilot_dir / fname)
        ref = precompute_host_svd(img)
        for k_idx, (kspec, _u_w, s_w, _vt_w) in enumerate(genuine_svds):
            emb = embed_watermark(img, kspec.payload, a_dict, host_ref=ref)
            wm_f = emb.watermarked_u8.astype(np.float64)
            p_val = compute_psnr(img, wm_f)
            s_val = compute_ssim(img, wm_f)
            pso_psnrs_all20.append(p_val)
            pso_ssims_all20.append(s_val)
            if k_idx == 0:
                pso_psnrs_g00.append(p_val)

            m = len(s_w)
            d_ll = haar_idwt2(
                {
                    "LL": (ref.u_mats["LL"][:, :m] * s_w) @ ref.vt_mats["LL"][:m, :],
                    "LH": zeros,
                    "HL": zeros,
                    "HH": zeros,
                }
            )
            d_det = haar_idwt2(
                {
                    b: ((ref.u_mats[b][:, :m] * s_w) @ ref.vt_mats[b][:m, :] if b != "LL" else zeros)
                    for b in SUBBAND_NAMES
                }
            )
            ganic_bases.append((k_idx, img, d_ll, d_det))

    target_psnr = float(np.mean(pso_psnrs_all20))

    def _eval_s(s_val: float, compute_ssim_flag: bool = False) -> tuple[float, float, float]:
        psnrs_all: list[float] = []
        ssims_all: list[float] = []
        psnrs_g00: list[float] = []
        a_ll = 10.0 * s_val
        for k_idx, img, d_ll, d_det in ganic_bases:
            wm_u8 = quantize_to_uint8(img + a_ll * d_ll + s_val * d_det)
            wm_f = wm_u8.astype(np.float64)
            p_v = compute_psnr(img, wm_f)
            psnrs_all.append(p_v)
            if compute_ssim_flag:
                ssims_all.append(compute_ssim(img, wm_f))
            if k_idx == 0:
                psnrs_g00.append(p_v)
        ssim_mean = float(np.mean(ssims_all)) if compute_ssim_flag else float("nan")
        return float(np.mean(psnrs_all)), ssim_mean, float(np.mean(psnrs_g00))

    lo, hi = 0.0005, 0.05
    for _ in range(38):
        mid = 0.5 * (lo + hi)
        p_mid, _, _ = _eval_s(mid, compute_ssim_flag=False)
        if p_mid > target_psnr:
            lo = mid
        else:
            hi = mid
    s_star = 0.5 * (lo + hi)
    ganic_psnr_all, ganic_ssim_all, ganic_psnr_g00 = _eval_s(s_star, compute_ssim_flag=True)

    return {
        "calibration_partition": "opt_images_only",
        "opt_images": opt_images,
        "opt_patients": [parse_chestxray14_patient_id(f) for f in opt_images],
        "n_keys": len(genuine_svds),
        "paper_ratio_LL_to_detail": 10.0,
        "target_pso_opt_psnr_mean_all20": target_psnr,
        "target_pso_opt_ssim_mean_all20": float(np.mean(pso_ssims_all20)),
        "target_pso_opt_psnr_mean_g00": float(np.mean(pso_psnrs_g00)),
        "s_star": float(s_star),
        "ganic_alpha_LL": float(10.0 * s_star),
        "ganic_alpha_HL": float(s_star),
        "ganic_alpha_LH": float(s_star),
        "ganic_alpha_HH": float(s_star),
        "ganic_opt_psnr_mean_all20": ganic_psnr_all,
        "ganic_opt_ssim_mean_all20": ganic_ssim_all,
        "ganic_opt_psnr_mean_g00": ganic_psnr_g00,
    }


def _evaluate_patient_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    pid, img_path, svd_dir, pso_alpha_list, s_star, attack_seed, threshold_pnc = args
    t0 = time.perf_counter()

    a_vec = np.asarray(pso_alpha_list, dtype=np.float64)
    a_dict = alpha_vec_to_dict(a_vec)
    host_img = load_grayscale_image(img_path)
    host_f64 = np.asarray(host_img, dtype=np.float64)
    host_u8 = np.clip(np.rint(host_img), 0.0, 255.0).astype(np.uint8)
    host_ref = precompute_host_svd(host_img)

    # Save host SVD factors required for extraction (never recompute on another machine)
    save_patient_svd_factors(Path(svd_dir) / f"patient_{pid:08d}.npz", host_ref)

    genuine_keys, forged_keys = build_final_key_suite()
    gen_svds = _prepare_watermark_svds(genuine_keys)
    forg_svds = _prepare_watermark_svds(forged_keys)
    l_mats, gen_projs, forg_projs = _precompute_patient_bases(host_ref, genuine_keys, forged_keys)

    wm_w = genuine_keys[0].payload.w_bin.shape[1]
    g_r_cat = [np.hstack([gp.r_mats[b_i] for gp in gen_projs]) for b_i in range(4)]
    g_hp_cat = [np.hstack([gp.host_projs[b_i] for gp in gen_projs]) for b_i in range(4)]
    f_r_cat = [np.hstack([fp.r_mats[b_i] for fp in forg_projs]) for b_i in range(4)]
    f_hp_cat = [np.hstack([fp.host_projs[b_i] for fp in forg_projs]) for b_i in range(4)]

    zeros = np.zeros((512, 512), dtype=np.float64)
    conditions: list[tuple[str, Any]] = [("clean", None), *[(s.name, s) for s in FINAL_EVAL_ATTACKS]]
    forged_cond_set = set(FORGED_CONDITIONS)

    quality_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    forged_rows: list[dict[str, Any]] = []
    unwm_gen_rows: list[dict[str, Any]] = []

    for k_idx, (kproj, (kspec, u_w, s_w, vt_w)) in enumerate(zip(gen_projs, gen_svds, strict=True)):
        m = len(s_w)
        # 1. Embed PC-SVD (pso_alpha)
        d_stack = _build_key_spatial_basis(host_ref, kspec.payload)
        wm_pso_u8 = quantize_to_uint8(host_f64 + np.tensordot(a_vec, d_stack, axes=(0, 0)))
        wm_pso_f64 = wm_pso_u8.astype(np.float64)

        # 2. Embed Ganic & Eskicioglu (2004)
        d_ll = haar_idwt2(
            {"LL": (host_ref.u_mats["LL"][:, :m] * s_w) @ host_ref.vt_mats["LL"][:m, :], "LH": zeros, "HL": zeros, "HH": zeros}
        )
        d_det = haar_idwt2(
            {
                b: ((host_ref.u_mats[b][:, :m] * s_w) @ host_ref.vt_mats[b][:m, :] if b != "LL" else zeros)
                for b in SUBBAND_NAMES
            }
        )
        wm_ganic_u8 = quantize_to_uint8(host_f64 + (10.0 * s_star) * d_ll + s_star * d_det)
        wm_ganic_f64 = wm_ganic_u8.astype(np.float64)

        quality_rows.append(
            {
                "patient_id": int(pid),
                "method_group": "pc_svd_pso",
                "key_id": kspec.key_id,
                "balance_group": kspec.balance_group,
                "psnr": float(compute_psnr(host_img, wm_pso_f64)),
                "ssim": float(compute_ssim(host_img, wm_pso_f64)),
            }
        )
        quality_rows.append(
            {
                "patient_id": int(pid),
                "method_group": "ganic2004",
                "key_id": kspec.key_id,
                "balance_group": kspec.balance_group,
                "psnr": float(compute_psnr(host_img, wm_ganic_f64)),
                "ssim": float(compute_ssim(host_img, wm_ganic_f64)),
            }
        )

        for cond_idx, (cond_name, spec) in enumerate(conditions):
            if spec is None:
                att_pso_u8 = wm_pso_u8
                att_ganic_u8 = wm_ganic_u8
                family = "clean"
                split = "clean"
            else:
                seed_local = int(attack_seed + pid * 1000 + k_idx * 37 + cond_idx)
                att_pso_u8, _ = apply_attack(wm_pso_u8, spec, host_u8=host_u8, seed=seed_local)
                att_ganic_u8, _ = apply_attack(wm_ganic_u8, spec, host_u8=host_u8, seed=seed_local)
                family = spec.family
                split = spec.split

            # --- PC-SVD Extraction (reliability_fisher_centered) ---
            sub_pso = _fast_haar_dwt2_u8(att_pso_u8)
            pb_pso = _fast_extract_per_band(sub_pso, l_mats, kproj, a_vec)
            fused_pso = fuse_per_band_batch(pb_pso, a_dict, methods=("reliability_fisher_centered",))
            fw, eb, _, _ = fused_pso["reliability_fisher_centered"]
            pnc = compute_pearson_nc(kspec.payload.w_scaled, fw)
            ber = compute_ber(kspec.payload.w_bin, eb)
            metric_rows.append(
                {
                    "patient_id": int(pid),
                    "key_id": kspec.key_id,
                    "balance_group": kspec.balance_group,
                    "attack_name": cond_name,
                    "attack_family": family,
                    "attack_split": split,
                    "method": "pc_svd_pso::reliability_fisher_centered",
                    "pnc": float(pnc),
                    "ber_uncentered": float(ber),
                    "ber_centered": float(ber),
                    "detected": 1.0 if pnc >= threshold_pnc else 0.0,
                }
            )

            # --- Ganic & Eskicioglu (2004) Extraction ---
            sv_ganic = ganic_extract_singular_values(att_ganic_u8, host_ref, s_star, m=m)
            recon_u, recon_c = ganic_reconstruct_watermarks(sv_ganic, u_w, vt_w)
            band_pncs: dict[str, float] = {}
            band_bers_u: dict[str, float] = {}
            band_bers_c: dict[str, float] = {}
            for g_arm in ("LL", "HL", "LH", "HH", "equal"):
                w_u = recon_u[g_arm]
                w_c = recon_c[g_arm]
                g_pnc = compute_pearson_nc(kspec.payload.w_scaled, w_u)
                g_ber_u = compute_ber(kspec.payload.w_bin, (w_u > 127.5).astype(np.float64))
                g_ber_c = compute_ber(kspec.payload.w_bin, (w_c > 127.5).astype(np.float64))
                if g_arm in GANIC_BANDS:
                    band_pncs[g_arm] = float(g_pnc)
                    band_bers_u[g_arm] = float(g_ber_u)
                    band_bers_c[g_arm] = float(g_ber_c)
                metric_rows.append(
                    {
                        "patient_id": int(pid),
                        "key_id": kspec.key_id,
                        "balance_group": kspec.balance_group,
                        "attack_name": cond_name,
                        "attack_family": family,
                        "attack_split": split,
                        "method": f"ganic2004::{g_arm}",
                        "pnc": float(g_pnc),
                        "ber_uncentered": float(g_ber_u),
                        "ber_centered": float(g_ber_c),
                        "detected": 1.0 if g_pnc >= threshold_pnc else 0.0,
                    }
                )
            best_band_trial = max(GANIC_BANDS, key=lambda b: band_pncs[b])
            metric_rows.append(
                {
                    "patient_id": int(pid),
                    "key_id": kspec.key_id,
                    "balance_group": kspec.balance_group,
                    "attack_name": cond_name,
                    "attack_family": family,
                    "attack_split": split,
                    "method": "ganic2004::ORACLE_per_trial",
                    "pnc": float(band_pncs[best_band_trial]),
                    "ber_uncentered": float(band_bers_u[best_band_trial]),
                    "ber_centered": float(band_bers_c[best_band_trial]),
                    "detected": 1.0 if band_pncs[best_band_trial] >= threshold_pnc else 0.0,
                }
            )

            # --- Negative Control A: Forged Watermarks on Watermarked Images ---
            if cond_name in forged_cond_set:
                proj_all_bands = [
                    (l_mats[b_i] @ sub_pso[b_i] @ f_r_cat[b_i] - f_hp_cat[b_i]) / float(a_vec[b_i])
                    for b_i in range(4)
                ]
                for f_idx, (fspec, f_uw, _f_sw, f_vtw) in enumerate(forg_svds):
                    c0 = f_idx * wm_w
                    c1 = c0 + wm_w
                    f_pb = {b_name: proj_all_bands[b_i][:, c0:c1] for b_i, b_name in enumerate(SUBBAND_NAMES)}
                    f_fused = fuse_per_band_batch(f_pb, a_dict, methods=("reliability_fisher_centered",))
                    fw_p, eb_p, _, _ = f_fused["reliability_fisher_centered"]
                    fp_pnc = compute_pearson_nc(fspec.payload.w_scaled, fw_p)
                    fp_ber = compute_ber(fspec.payload.w_bin, eb_p)
                    forged_rows.append(
                        {
                            "patient_id": int(pid),
                            "genuine_key_id": kspec.key_id,
                            "forged_key_id": fspec.key_id,
                            "attack_name": cond_name,
                            "method": "pc_svd_pso::reliability_fisher_centered",
                            "pnc": float(fp_pnc),
                            "ber_uncentered": float(fp_ber),
                            "ber_centered": float(fp_ber),
                            "false_accept": 1.0 if fp_pnc >= threshold_pnc else 0.0,
                        }
                    )

                    fr_u, fr_c = ganic_reconstruct_watermarks(sv_ganic, f_uw, f_vtw)
                    fg_pncs: dict[str, float] = {}
                    fg_bers_u: dict[str, float] = {}
                    fg_bers_c: dict[str, float] = {}
                    for g_arm in ("LL", "HL", "LH", "HH", "equal"):
                        f_pnc = compute_pearson_nc(fspec.payload.w_scaled, fr_u[g_arm])
                        f_ber_u = compute_ber(fspec.payload.w_bin, (fr_u[g_arm] > 127.5).astype(np.float64))
                        f_ber_c = compute_ber(fspec.payload.w_bin, (fr_c[g_arm] > 127.5).astype(np.float64))
                        if g_arm in GANIC_BANDS:
                            fg_pncs[g_arm] = float(f_pnc)
                            fg_bers_u[g_arm] = float(f_ber_u)
                            fg_bers_c[g_arm] = float(f_ber_c)
                        forged_rows.append(
                            {
                                "patient_id": int(pid),
                                "genuine_key_id": kspec.key_id,
                                "forged_key_id": fspec.key_id,
                                "attack_name": cond_name,
                                "method": f"ganic2004::{g_arm}",
                                "pnc": float(f_pnc),
                                "ber_uncentered": float(f_ber_u),
                                "ber_centered": float(f_ber_c),
                                "false_accept": 1.0 if f_pnc >= threshold_pnc else 0.0,
                            }
                        )
                    best_f_band = max(GANIC_BANDS, key=lambda b: fg_pncs[b])
                    forged_rows.append(
                        {
                            "patient_id": int(pid),
                            "genuine_key_id": kspec.key_id,
                            "forged_key_id": fspec.key_id,
                            "attack_name": cond_name,
                            "method": "ganic2004::ORACLE_per_trial",
                            "pnc": float(fg_pncs[best_f_band]),
                            "ber_uncentered": float(fg_bers_u[best_f_band]),
                            "ber_centered": float(fg_bers_c[best_f_band]),
                            "false_accept": 1.0 if fg_pncs[best_f_band] >= threshold_pnc else 0.0,
                        }
                    )

    # --- Negative Control B: Unwatermarked Images (Clean & Attacked) Queried with GENUINE Key Factors ---
    for cond_idx, (cond_name, spec) in enumerate(conditions):
        if spec is None:
            att_unwm_u8 = host_u8
            family = "clean"
            split = "clean"
        else:
            seed_local = int(attack_seed + pid * 1000 + 999 * 37 + cond_idx)
            att_unwm_u8, _ = apply_attack(host_u8, spec, host_u8=host_u8, seed=seed_local)
            family = spec.family
            split = spec.split

        sub_unwm = _fast_haar_dwt2_u8(att_unwm_u8)
        proj_unwm = [
            (l_mats[b_i] @ sub_unwm[b_i] @ g_r_cat[b_i] - g_hp_cat[b_i]) / float(a_vec[b_i])
            for b_i in range(4)
        ]
        sv_unwm_ganic = ganic_extract_singular_values(att_unwm_u8, host_ref, s_star, m=64)

        for k_idx, (kspec, u_w, _s_w, vt_w) in enumerate(gen_svds):
            c0 = k_idx * wm_w
            c1 = c0 + wm_w
            g_pb = {b_name: proj_unwm[b_i][:, c0:c1] for b_i, b_name in enumerate(SUBBAND_NAMES)}
            g_fused = fuse_per_band_batch(g_pb, a_dict, methods=("reliability_fisher_centered",))
            fw_p, eb_p, _, _ = g_fused["reliability_fisher_centered"]
            up_pnc = compute_pearson_nc(kspec.payload.w_scaled, fw_p)
            up_ber = compute_ber(kspec.payload.w_bin, eb_p)
            unwm_gen_rows.append(
                {
                    "patient_id": int(pid),
                    "genuine_key_id": kspec.key_id,
                    "attack_name": cond_name,
                    "attack_family": family,
                    "attack_split": split,
                    "method": "pc_svd_pso::reliability_fisher_centered",
                    "pnc": float(up_pnc),
                    "ber_uncentered": float(up_ber),
                    "ber_centered": float(up_ber),
                    "false_accept": 1.0 if up_pnc >= threshold_pnc else 0.0,
                }
            )

            ur_u, ur_c = ganic_reconstruct_watermarks(sv_unwm_ganic, u_w, vt_w)
            ug_pncs: dict[str, float] = {}
            ug_bers_u: dict[str, float] = {}
            ug_bers_c: dict[str, float] = {}
            for g_arm in ("LL", "HL", "LH", "HH", "equal"):
                u_pnc = compute_pearson_nc(kspec.payload.w_scaled, ur_u[g_arm])
                u_ber_u = compute_ber(kspec.payload.w_bin, (ur_u[g_arm] > 127.5).astype(np.float64))
                u_ber_c = compute_ber(kspec.payload.w_bin, (ur_c[g_arm] > 127.5).astype(np.float64))
                if g_arm in GANIC_BANDS:
                    ug_pncs[g_arm] = float(u_pnc)
                    ug_bers_u[g_arm] = float(u_ber_u)
                    ug_bers_c[g_arm] = float(u_ber_c)
                unwm_gen_rows.append(
                    {
                        "patient_id": int(pid),
                        "genuine_key_id": kspec.key_id,
                        "attack_name": cond_name,
                        "attack_family": family,
                        "attack_split": split,
                        "method": f"ganic2004::{g_arm}",
                        "pnc": float(u_pnc),
                        "ber_uncentered": float(u_ber_u),
                        "ber_centered": float(u_ber_c),
                        "false_accept": 1.0 if u_pnc >= threshold_pnc else 0.0,
                    }
                )
            best_u_band = max(GANIC_BANDS, key=lambda b: ug_pncs[b])
            unwm_gen_rows.append(
                {
                    "patient_id": int(pid),
                    "genuine_key_id": kspec.key_id,
                    "attack_name": cond_name,
                    "attack_family": family,
                    "attack_split": split,
                    "method": "ganic2004::ORACLE_per_trial",
                    "pnc": float(ug_pncs[best_u_band]),
                    "ber_uncentered": float(ug_bers_u[best_u_band]),
                    "ber_centered": float(ug_bers_c[best_u_band]),
                    "false_accept": 1.0 if ug_pncs[best_u_band] >= threshold_pnc else 0.0,
                }
            )

    return {
        "patient_id": int(pid),
        "filename": img_path.name,
        "elapsed_sec": time.perf_counter() - t0,
        "quality_rows": quality_rows,
        "metric_rows": metric_rows,
        "forged_rows": forged_rows,
        "unwm_gen_rows": unwm_gen_rows,
    }


def _select_oracle_best_band_per_attack(metric_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Select the single best Ganic band per attack (max mean pNC) and label as ORACLE_best_band_per_attack."""
    band_df = metric_df[metric_df["method"].isin([f"ganic2004::{b}" for b in GANIC_BANDS])]
    per_att_band = band_df.groupby(["attack_name", "method"], as_index=False)["pnc"].mean()
    best_band_map: dict[str, str] = {}
    for att_name, sub in per_att_band.groupby("attack_name"):
        best_method = str(sub.loc[sub["pnc"].idxmax(), "method"])
        best_band_map[str(att_name)] = best_method.split("::")[1]

    oracle_parts: list[pd.DataFrame] = []
    for att_name, best_band in best_band_map.items():
        sub = band_df[(band_df["attack_name"] == att_name) & (band_df["method"] == f"ganic2004::{best_band}")].copy()
        sub["method"] = "ganic2004::ORACLE_best_band_per_attack"
        oracle_parts.append(sub)

    oracle_df = pd.concat(oracle_parts, ignore_index=True)
    return oracle_df, best_band_map


def _paired_wilcoxon_stats(
    metric_with_oracle_df: pd.DataFrame,
    qual_df: pd.DataFrame,
) -> pd.DataFrame:
    """Paired per-patient Wilcoxon signed-rank tests with Holm correction and 95% CIs."""
    rows: list[dict[str, Any]] = []

    # Quality paired comparisons (PSNR, SSIM)
    pq = qual_df.groupby(["patient_id", "method_group"], as_index=False)[["psnr", "ssim"]].mean()
    pq_piv = pq.pivot(index="patient_id", columns="method_group")
    if {"pc_svd_pso", "ganic2004"}.issubset(set(pq["method_group"])):
        for m_col in ("psnr", "ssim"):
            x = pq_piv[(m_col, "pc_svd_pso")].to_numpy(dtype=np.float64)
            y = pq_piv[(m_col, "ganic2004")].to_numpy(dtype=np.float64)
            diff = x - y
            ci_lo, ci_hi = bootstrap_mean_ci(diff, n_boot=5000, seed=42)
            if len(diff) >= 1 and not np.all(np.abs(diff) <= 1e-15):
                res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
                stat, p_raw = float(res.statistic), float(res.pvalue)
            else:
                stat, p_raw = 0.0, 1.0
            rows.append(
                {
                    "family": "image_quality",
                    "comparison": f"pc_svd_pso vs ganic2004 ({m_col})",
                    "metric": m_col,
                    "n_patients": len(diff),
                    "pc_svd_mean": float(np.mean(x)),
                    "ganic_mean": float(np.mean(y)),
                    "diff_mean": float(np.mean(diff)),
                    "diff_ci95_low": float(ci_lo),
                    "diff_ci95_high": float(ci_hi),
                    "wilcoxon_stat": stat,
                    "p_raw": p_raw,
                    "rank_biserial": float(rank_biserial_correlation(x, y)),
                }
            )

    # Attacked recovery paired comparisons
    att_only = metric_with_oracle_df[metric_with_oracle_df["attack_name"] != "clean"]
    pat_att = att_only.groupby(["patient_id", "method"], as_index=False)[
        ["pnc", "ber_uncentered", "ber_centered", "detected"]
    ].mean()
    piv = pat_att.pivot(index="patient_id", columns="method")

    for g_arm in (
        "ganic2004::LL",
        "ganic2004::ORACLE_best_band_per_attack",
        "ganic2004::equal",
    ):
        label_arm = f"{g_arm} [our adaptation]" if g_arm == "ganic2004::equal" else g_arm
        for col in ("pnc", "ber_uncentered", "ber_centered", "detected"):
            x = piv[(col, "pc_svd_pso::reliability_fisher_centered")].to_numpy(dtype=np.float64)
            y = piv[(col, g_arm)].to_numpy(dtype=np.float64)
            diff = x - y
            ci_lo, ci_hi = bootstrap_mean_ci(diff, n_boot=5000, seed=42)
            if len(diff) >= 1 and not np.all(np.abs(diff) <= 1e-15):
                res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
                stat, p_raw = float(res.statistic), float(res.pvalue)
            else:
                stat, p_raw = 0.0, 1.0
            rows.append(
                {
                    "family": "attacked_recovery",
                    "comparison": f"pc_svd_pso::reliability_fisher_centered vs {label_arm} ({col})",
                    "metric": col,
                    "n_patients": len(diff),
                    "pc_svd_mean": float(np.mean(x)),
                    "ganic_mean": float(np.mean(y)),
                    "diff_mean": float(np.mean(diff)),
                    "diff_ci95_low": float(ci_lo),
                    "diff_ci95_high": float(ci_hi),
                    "wilcoxon_stat": stat,
                    "p_raw": p_raw,
                    "rank_biserial": float(rank_biserial_correlation(x, y)),
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        p_holm = np.ones(len(df), dtype=np.float64)
        for fam in df["family"].unique():
            sub = df[df["family"] == fam]
            adj = holm_bonferroni_correction({str(r["comparison"]): float(r["p_raw"]) for _, r in sub.iterrows()})
            for idx in sub.index:
                p_holm[idx] = adj[str(df.loc[idx, "comparison"])]
        df["p_holm"] = p_holm
        df["significant_holm_005"] = df["p_holm"] < 0.05
    return df


def _summarize_per_patient_rates(df: pd.DataFrame, subset_label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-patient FAR and across-patient summary (accounting for trial clustering)."""
    per_pat = (
        df.groupby(["patient_id", "method"], as_index=False)
        .agg(
            n_trials=("pnc", "count"),
            false_accepts=("false_accept", "sum"),
            far=("false_accept", "mean"),
            pnc_mean=("pnc", "mean"),
            pnc_max=("pnc", "max"),
        )
    )
    per_pat["subset"] = subset_label
    summary_rows: list[dict[str, Any]] = []
    for method, sub in per_pat.groupby("method"):
        vals = sub["far"].to_numpy(dtype=np.float64)
        ci_lo, ci_hi = bootstrap_mean_ci(vals, n_boot=5000, seed=42) if len(vals) > 1 else (float(vals[0]), float(vals[0]))
        summary_rows.append(
            {
                "subset": subset_label,
                "method": str(method),
                "n_patients": int(len(vals)),
                "trials_per_patient": int(sub["n_trials"].iloc[0]),
                "patient_far_mean": float(np.mean(vals)),
                "patient_far_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "patient_far_ci95_low": float(ci_lo),
                "patient_far_ci95_high": float(ci_hi),
                "patient_far_median": float(np.median(vals)),
                "patient_far_min": float(np.min(vals)),
                "patient_far_max": float(np.max(vals)),
                "n_patients_far_gt_0": int(np.sum(vals > 0.0)),
            }
        )
    return per_pat, pd.DataFrame(summary_rows)


def _build_ganic_wins_table(per_attack_df: pd.DataFrame, unwm_by_cond: pd.DataFrame, forged_by_cond: pd.DataFrame) -> pd.DataFrame:
    """List every attack where Ganic (LL, ORACLE, or equal adaptation) beats mine on pNC, BER, or detection."""
    mine_name = "pc_svd_pso::reliability_fisher_centered"
    mine_df = per_attack_df[per_attack_df["method"] == mine_name].set_index("attack_name")
    u_map = unwm_by_cond.set_index(["method", "attack_name"])
    f_map = forged_by_cond.set_index(["method", "attack_name"])

    rows: list[dict[str, Any]] = []
    for g_arm in ("ganic2004::LL", "ganic2004::ORACLE_best_band_per_attack", "ganic2004::equal"):
        sub = per_attack_df[per_attack_df["method"] == g_arm]
        for _, r in sub.iterrows():
            att = str(r["attack_name"])
            if att == "clean" or att not in mine_df.index:
                continue
            m = mine_df.loc[att]
            beats_pnc = float(r["pnc_mean"]) > float(m["pnc_mean"])
            beats_ber_u = float(r["ber_uncentered_mean"]) < float(m["ber_centered_mean"])
            beats_ber_c = float(r["ber_centered_mean"]) < float(m["ber_centered_mean"])
            beats_det = float(r["detection_rate"]) > float(m["detection_rate"])
            if beats_pnc or beats_ber_u or beats_ber_c or beats_det:
                u_far = float(u_map.loc[(g_arm, att), "far"]) if (g_arm, att) in u_map.index else float("nan")
                f_far = float(f_map.loc[(g_arm, att), "far"]) if (g_arm, att) in f_map.index else float("nan")
                rows.append(
                    {
                        "ganic_arm": g_arm,
                        "is_adaptation": g_arm == "ganic2004::equal",
                        "oracle_band": str(r["oracle_selected_band"]),
                        "attack_name": att,
                        "ganic_pnc": float(r["pnc_mean"]),
                        "mine_pnc": float(m["pnc_mean"]),
                        "ganic_ber_uncentered": float(r["ber_uncentered_mean"]),
                        "ganic_ber_centered": float(r["ber_centered_mean"]),
                        "mine_ber": float(m["ber_centered_mean"]),
                        "ganic_det": float(r["detection_rate"]),
                        "mine_det": float(m["detection_rate"]),
                        "beats_pnc": beats_pnc,
                        "beats_ber_uncentered": beats_ber_u,
                        "beats_ber_centered": beats_ber_c,
                        "beats_det": beats_det,
                        "ganic_unwm_attack_far": u_far,
                        "ganic_forged_wm_far_if_tested": f_far,
                    }
                )
    return pd.DataFrame(rows)


def _summarize_rates(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, sub in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        n = int(len(sub))
        acc = int(round(float(sub["false_accept"].sum())))
        w_lo, w_hi = wilson_ci(acc, n)
        cp_lo, cp_hi = clopper_pearson_ci(acc, n)
        row = dict(zip(group_cols, keys, strict=True))
        row.update(
            {
                "n_trials": n,
                "false_accepts": acc,
                "far": acc / float(max(1, n)),
                "far_wilson_ci95_low": float(w_lo),
                "far_wilson_ci95_high": float(w_hi),
                "far_cp_ci95_low": float(cp_lo),
                "far_cp_ci95_high": float(cp_hi),
                "pnc_mean": float(sub["pnc"].mean()),
                "pnc_max": float(sub["pnc"].max()),
                "ber_uncentered_mean": float(sub["ber_uncentered"].mean()),
                "ber_centered_mean": float(sub["ber_centered"].mean()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--fresh-img-dir",
        type=Path,
        default=Path("/home/raghuldpr/Downloads/Medical-Watermarking/data/chestxray14_fresh/images"),
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    frozen_cfg_path = Path("configs/final_evaluation_frozen.json")
    frozen_cfg = json.loads(frozen_cfg_path.read_text())
    splits = json.loads(Path("results/optimization/patient_splits.json").read_text())

    pso_alpha = [float(x) for x in frozen_cfg["alphas"]["pso_alpha"]]
    attack_seed = int(frozen_cfg["attack_seed"])
    threshold_pnc = float(frozen_cfg["threshold_pnc"])

    base_dir = Path("results/comparison_ganic")
    out_dir = base_dir / args.mode
    ckpt_dir = out_dir / "checkpoints"
    svd_dir = out_dir / "svd_factors"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    svd_dir.mkdir(parents=True, exist_ok=True)

    env_info = record_environment_versions(base_dir / "environment_versions.json", frozen_cfg_path)
    record_environment_versions(out_dir / "environment_versions.json", frozen_cfg_path)

    genuine_keys, forged_keys = build_final_key_suite()
    gen_svds = _prepare_watermark_svds(genuine_keys)
    forg_svds = _prepare_watermark_svds(forged_keys)
    key_npz_path = base_dir / "key_svd_factors.npz"
    if not key_npz_path.is_file():
        save_key_svd_factors(key_npz_path, gen_svds, forg_svds)

    # Calibrate Ganic & Eskicioglu (2004) strictly on opt_images (89, 121, 583, 731)
    calib_path = base_dir / "calibration_opt_images.json"
    if calib_path.is_file():
        calib = json.loads(calib_path.read_text())
    else:
        calib = calibrate_ganic_on_opt_images(
            Path("data/chestxray14/images"),
            list(splits["opt_images"]),
            np.asarray(pso_alpha, dtype=np.float64),
            gen_svds,
        )
        atomic_write_json(calib_path, calib)
    s_star = float(calib["s_star"])

    if args.mode == "smoke":
        img_dir = Path("data/chestxray14/images")
        records = [
            {
                "patient_id": parse_chestxray14_patient_id(r["filename"]),
                "filename": r["filename"],
                "sha256": r["sha256"],
            }
            for r in frozen_cfg["smoke_test"]["images"]
        ]
    else:
        manifest = json.loads(Path("results/final_evaluation/fresh_patient_manifest.json").read_text())
        img_dir = args.fresh_img_dir
        records = manifest["patients"]

    # Verify SHA-256 of every input image before processing
    for rec in records:
        p = img_dir / str(rec["filename"])
        if not p.is_file():
            raise FileNotFoundError(f"Missing image: {p}")
        actual_sha = _sha256_file(p)
        if actual_sha != str(rec["sha256"]):
            raise RuntimeError(f"SHA-256 mismatch for {p}: expected {rec['sha256']}, got {actual_sha}")

    # Mandatory implementation parity check (uses pilot image if present, else first verified image)
    pilot_path = Path("data/chestxray14/images") / frozen_cfg["smoke_test"]["images"][0]["filename"]
    verify_path = pilot_path if pilot_path.is_file() else (img_dir / str(records[0]["filename"]))
    verify_img = load_grayscale_image(verify_path)
    parity = verify_ganic_implementation(verify_img, genuine_keys[0], s_star)

    outputs: list[dict[str, Any]] = []
    pending: list[tuple[Any, ...]] = []
    for rec in records:
        pid = int(rec["patient_id"])
        ckpt = ckpt_dir / f"patient_{pid:08d}.json"
        svd_file = svd_dir / f"patient_{pid:08d}.npz"
        if ckpt.is_file() and svd_file.is_file():
            outputs.append(json.loads(ckpt.read_text()))
        else:
            pending.append((pid, img_dir / str(rec["filename"]), str(svd_dir), pso_alpha, s_star, attack_seed, threshold_pnc))

    done = len(outputs)
    if args.workers > 1 and len(pending) > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
            futs = {ex.submit(_evaluate_patient_worker, t): t[0] for t in pending}
            for fut in as_completed(futs):
                res = fut.result()
                pid = int(res["patient_id"])
                atomic_write_json(ckpt_dir / f"patient_{pid:08d}.json", res)
                outputs.append(res)
                done += 1
                print(
                    f"[{done}/{len(records)}] patient={pid:08d} ({res['filename']}) "
                    f"dt={res['elapsed_sec']:.2f}s wall={time.perf_counter() - t_start:.1f}s",
                    flush=True,
                )
    else:
        for t in pending:
            res = _evaluate_patient_worker(t)
            pid = int(res["patient_id"])
            atomic_write_json(ckpt_dir / f"patient_{pid:08d}.json", res)
            outputs.append(res)
            done += 1
            print(
                f"[{done}/{len(records)}] patient={pid:08d} ({res['filename']}) "
                f"dt={res['elapsed_sec']:.2f}s wall={time.perf_counter() - t_start:.1f}s",
                flush=True,
            )

    outputs.sort(key=lambda r: int(r["patient_id"]))

    qual_df = pd.DataFrame([r for o in outputs for r in o["quality_rows"]])
    metric_df = pd.DataFrame([r for o in outputs for r in o["metric_rows"]])
    forged_df = pd.DataFrame([r for o in outputs for r in o["forged_rows"]])
    unwm_gen_df = pd.DataFrame([r for o in outputs for r in o["unwm_gen_rows"]])

    oracle_df, best_band_map = _select_oracle_best_band_per_attack(metric_df)
    metric_all_df = pd.concat([metric_df, oracle_df], ignore_index=True)

    # Also evaluate ORACLE_best_band_per_attack on both negative controls using the same selected band per attack
    def _append_oracle_fpp(df_in: pd.DataFrame) -> pd.DataFrame:
        parts = [df_in]
        for att_name, best_band in best_band_map.items():
            sub = df_in[(df_in["attack_name"] == att_name) & (df_in["method"] == f"ganic2004::{best_band}")].copy()
            if not sub.empty:
                sub["method"] = "ganic2004::ORACLE_best_band_per_attack"
                parts.append(sub)
        return pd.concat(parts, ignore_index=True)

    forged_df = _append_oracle_fpp(forged_df)
    unwm_gen_df = _append_oracle_fpp(unwm_gen_df)

    # Quality summary + >0.1 dB divergence check
    qual_summary = qual_df.groupby("method_group", as_index=False).agg(
        psnr_mean=("psnr", "mean"),
        psnr_std=("psnr", "std"),
        ssim_mean=("ssim", "mean"),
        ssim_std=("ssim", "std"),
    )
    psnr_pso = float(qual_summary.loc[qual_summary["method_group"] == "pc_svd_pso", "psnr_mean"].iloc[0])
    psnr_ganic = float(qual_summary.loc[qual_summary["method_group"] == "ganic2004", "psnr_mean"].iloc[0])
    psnr_diff_abs = abs(psnr_pso - psnr_ganic)

    # Per-attack summary (with oracle_selected_band column)
    per_attack_df = (
        metric_all_df.groupby(["method", "attack_name", "attack_family", "attack_split"], as_index=False)
        .agg(
            n_obs=("pnc", "count"),
            pnc_mean=("pnc", "mean"),
            ber_uncentered_mean=("ber_uncentered", "mean"),
            ber_centered_mean=("ber_centered", "mean"),
            detection_rate=("detected", "mean"),
        )
    )
    per_attack_df["oracle_selected_band"] = np.where(
        per_attack_df["method"] == "ganic2004::ORACLE_best_band_per_attack",
        per_attack_df["attack_name"].map(best_band_map).fillna(""),
        "",
    )

    # False-positive summaries:
    # A) Forged keys on watermarked images (pooled + per-patient)
    forged_overall = _summarize_rates(forged_df, ["method"])
    forged_by_cond = _summarize_rates(forged_df, ["method", "attack_name"])
    forged_pat, forged_pat_summary = _summarize_per_patient_rates(forged_df, "forged_watermark")
    # B) Unwatermarked images (clean and attacked) queried with genuine keys (pooled + per-patient)
    unwm_gen_overall = _summarize_rates(unwm_gen_df, ["method"])
    unwm_gen_clean = _summarize_rates(unwm_gen_df[unwm_gen_df["attack_name"] == "clean"], ["method"])
    unwm_gen_attacked = _summarize_rates(unwm_gen_df[unwm_gen_df["attack_name"] != "clean"], ["method"])
    unwm_gen_by_cond = _summarize_rates(unwm_gen_df, ["method", "attack_name"])
    unwm_pat_all, unwm_pat_all_sum = _summarize_per_patient_rates(unwm_gen_df, "unwm_all")
    unwm_pat_cln, unwm_pat_cln_sum = _summarize_per_patient_rates(unwm_gen_df[unwm_gen_df["attack_name"] == "clean"], "unwm_clean")
    unwm_pat_att, unwm_pat_att_sum = _summarize_per_patient_rates(unwm_gen_df[unwm_gen_df["attack_name"] != "clean"], "unwm_attacked")
    unwm_pat = pd.concat([unwm_pat_all, unwm_pat_cln, unwm_pat_att], ignore_index=True)
    unwm_pat_summary = pd.concat([unwm_pat_all_sum, unwm_pat_cln_sum, unwm_pat_att_sum], ignore_index=True)

    ganic_wins_df = _build_ganic_wins_table(per_attack_df, unwm_gen_by_cond, forged_by_cond)

    # Joint Robustness + FPP summary (never report Ganic robustness alone without FPP rates)
    att_only_summary = (
        per_attack_df[per_attack_df["attack_name"] != "clean"]
        .groupby("method", as_index=False)
        .agg(
            n_attacks=("attack_name", "count"),
            pnc_attack_mean=("pnc_mean", "mean"),
            ber_attack_uncentered=("ber_uncentered_mean", "mean"),
            ber_attack_centered=("ber_centered_mean", "mean"),
            detection_attack_mean=("detection_rate", "mean"),
        )
    )
    clean_only_summary = (
        per_attack_df[per_attack_df["attack_name"] == "clean"]
        .groupby("method", as_index=False)
        .agg(
            pnc_clean_mean=("pnc_mean", "mean"),
            ber_clean_uncentered=("ber_uncentered_mean", "mean"),
            ber_clean_centered=("ber_centered_mean", "mean"),
            detection_clean_mean=("detection_rate", "mean"),
        )
    )
    joint_df = att_only_summary.merge(clean_only_summary, on="method", how="left")
    f_map = forged_overall.set_index("method")
    u_all_map = unwm_gen_overall.set_index("method")
    u_cln_map = unwm_gen_clean.set_index("method")
    u_att_map = unwm_gen_attacked.set_index("method")
    joint_df["forged_wm_far"] = joint_df["method"].map(lambda m: float(f_map.loc[m, "far"]) if m in f_map.index else float("nan"))
    joint_df["forged_wm_pnc_mean"] = joint_df["method"].map(lambda m: float(f_map.loc[m, "pnc_mean"]) if m in f_map.index else float("nan"))
    joint_df["unwm_clean_gen_far"] = joint_df["method"].map(lambda m: float(u_cln_map.loc[m, "far"]) if m in u_cln_map.index else float("nan"))
    joint_df["unwm_attacked_gen_far"] = joint_df["method"].map(lambda m: float(u_att_map.loc[m, "far"]) if m in u_att_map.index else float("nan"))
    joint_df["unwm_all_gen_far"] = joint_df["method"].map(lambda m: float(u_all_map.loc[m, "far"]) if m in u_all_map.index else float("nan"))
    joint_df["robustness_rule_note"] = PRIMARY_DECISION_RULE

    wilcoxon_df = _paired_wilcoxon_stats(metric_all_df, qual_df)

    atomic_write_csv(out_dir / "quality_summary.csv", qual_summary)
    atomic_write_csv(out_dir / "per_attack_summary.csv", per_attack_df)
    atomic_write_csv(out_dir / "joint_robustness_and_fpp.csv", joint_df)
    atomic_write_csv(out_dir / "forged_watermark_fpp_overall.csv", forged_overall)
    atomic_write_csv(out_dir / "forged_watermark_fpp_by_condition.csv", forged_by_cond)
    atomic_write_csv(out_dir / "forged_watermark_fpp_per_patient.csv", forged_pat)
    atomic_write_csv(out_dir / "forged_watermark_fpp_per_patient_summary.csv", forged_pat_summary)
    atomic_write_csv(out_dir / "unwatermarked_genuine_fpp_overall.csv", unwm_gen_overall)
    atomic_write_csv(out_dir / "unwatermarked_genuine_fpp_clean.csv", unwm_gen_clean)
    atomic_write_csv(out_dir / "unwatermarked_genuine_fpp_attacked.csv", unwm_gen_attacked)
    atomic_write_csv(out_dir / "unwatermarked_genuine_fpp_by_condition.csv", unwm_gen_by_cond)
    atomic_write_csv(out_dir / "unwatermarked_genuine_fpp_per_patient.csv", unwm_pat)
    atomic_write_csv(out_dir / "unwatermarked_genuine_fpp_per_patient_summary.csv", unwm_pat_summary)
    atomic_write_csv(out_dir / "attacks_where_ganic_beats_mine.csv", ganic_wins_df)
    atomic_write_csv(out_dir / "wilcoxon_paired_tests.csv", wilcoxon_df)
    atomic_write_json(
        out_dir / "run_summary.json",
        {
            "mode": args.mode,
            "decision_rule": PRIMARY_DECISION_RULE,
            "paper_citation": {
                "file": "/home/raghuldpr/Downloads/Robust_DWT-SVD_domain_image_watermarking_embedding.pdf",
                "doi": "10.1145/1022431.1022461",
                "equations_source": "Page 3, Section 2 (Watermark embedding Steps 1-6; Watermark extraction Steps 1-4; unnumbered)",
                "scaling_factors_source": "Page 4, Section 3 (EXPERIMENTS: alpha_LL=0.05, alpha_other=0.005, Haar wavelet)",
            },
            "n_patients": len(outputs),
            "wall_time_sec": time.perf_counter() - t_start,
            "environment": env_info,
            "calibration": calib,
            "parity_checks": parity,
            "psnr_comparison": {
                "pc_svd_pso_psnr_mean": psnr_pso,
                "ganic2004_psnr_mean": psnr_ganic,
                "abs_diff_db": psnr_diff_abs,
                "differs_more_than_0_1_db": bool(psnr_diff_abs > 0.1),
            },
            "oracle_best_band_per_attack": best_band_map,
        },
    )

    if args.mode == "smoke":
        ref_df = pd.read_csv("results/optimization/stage_a_calibration/local_smoke_test/patient_level_arms.csv")
        cur_att = metric_df[(metric_df["attack_name"] != "clean") & (metric_df["method"] == "pc_svd_pso::reliability_fisher_centered")]
        sub = cur_att.groupby("patient_id", as_index=False)["pnc"].mean()
        ref_sub = ref_df[(ref_df["alpha_name"] == "pso_alpha") & (ref_df["decoder_method"] == "reliability_fisher_centered")]
        merged = sub.merge(ref_sub, on="patient_id")
        diff = float((merged["pnc"] - merged["patient_mean_pnc"]).abs().max())
        print(f"SMOKE PARITY vs local_smoke_test (pc_svd_pso::reliability_fisher_centered): max |delta pNC| = {diff:.3e}", flush=True)
        assert diff < 1e-12

    print("\n=== DECISION RULE ===")
    print(PRIMARY_DECISION_RULE)
    print("\n=== CALIBRATION (opt_images ONLY: 89, 121, 583, 731) ===")
    print(json.dumps(calib, indent=2))
    print("\n=== QUALITY SUMMARY ===")
    print(qual_summary.to_string(index=False))
    print(f"PSNR |delta| = {psnr_diff_abs:.6f} dB (>0.1 dB: {psnr_diff_abs > 0.1})")
    print("\n=== JOINT ROBUSTNESS + FALSE-POSITIVE SUMMARY ===")
    print(joint_df.drop(columns=["robustness_rule_note"]).to_string(index=False))


if __name__ == "__main__":
    main()
