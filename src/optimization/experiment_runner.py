"""Reproducible comparative optimization experimental runner, ablations, statistics, and plots."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import seaborn as sns
import torch

from src.attacks import (
    GEOMETRIC_TEST_ATTACKS,
    TEST_ATTACKS,
    TRAINING_ATTACKS,
    VALIDATION_ATTACKS,
    AttackSpec,
    apply_attack,
)
from src.decoder_fusion import FUSION_METHODS, fuse_per_band_watermarks
from src.dwt import SUBBAND_NAMES
from src.embedding import HostReference, embed_watermark, precompute_host_svd
from src.metrics import (
    compute_ber,
    compute_pearson_nc,
    compute_psnr,
    compute_ssim,
    compute_uncentered_nc,
)
from src.optimization.bayesian_optimization import run_bayesian_optimization
from src.optimization.budget_tracker import BudgetTracker
from src.optimization.c_moead_l2 import run_c_moead_l2
from src.optimization.checkpointing import (
    atomic_read_json,
    atomic_write_csv,
    atomic_write_json,
    is_valid_completed_checkpoint,
)
from src.optimization.clpso import run_clpso
from src.optimization.cma_es import run_cma_es
from src.optimization.comparison import (
    compute_candidate_selection_scores,
    compute_hypervolume_2d,
    compute_hypervolume_3d,
    compute_pareto_spacing,
    extract_feasible_pareto_front,
    run_statistical_comparison,
    select_knee_point,
    summarize_optimization_runs,
)
from src.optimization.constraints import (
    DEFAULT_BOUNDS,
    PSNR_MIN_DEFAULT,
    SSIM_MIN_DEFAULT,
    SYMMETRIC_BOUNDS,
    L2BallProjector,
    alpha_vec_to_dict,
    generate_paired_lhs_population,
)
from src.optimization.de import run_de
from src.optimization.jade import run_jade
from src.optimization.lshade import run_lshade
from src.optimization.moead import run_moead
from src.optimization.mopso import run_mopso
from src.optimization.nsga2 import run_nsga2
from src.optimization.objective import (
    ObjectiveEvaluator,
    ObjectiveMode,
    _fast_haar_dwt2_u8,
)
from src.optimization.pso import run_pso
from src.optimization.sfc_lshade import run_sfc_lshade
from src.optimization.ss_clpso import run_ss_clpso
from src.preprocessing import load_grayscale_image
from src.watermark import (
    WatermarkPayload,
    generate_binary_watermark,
    prepare_watermark_payload,
)

ALL_13_ALGORITHMS: tuple[str, ...] = (
    "PSO",
    "DE",
    "JADE",
    "L-SHADE",
    "CLPSO",
    "CMA-ES",
    "NSGA-II",
    "MOEA/D",
    "MOPSO",
    "SFC-LSHADE",
    "SS-CLPSO",
    "C-MOEA/D-L2",
    "Constrained-BO",
)

FULL_COMPARISON_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46, 47, 48, 49, 50, 51)
SCREENING_SEEDS: tuple[int, ...] = (42, 43, 44)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_patient_wise_splits(project_root: Path) -> dict[str, list[str]]:
    """Create deterministic patient-wise splits (opt / val / test) with zero patient leakage."""
    meta_path = project_root / "data" / "chestxray14" / "metadata.csv"
    df = pd.read_csv(meta_path)
    # Verify 1 unique patient per image or group strictly by Patient ID
    patients = sorted(df["Patient ID"].unique().tolist())
    # Stratified deterministic interleaving by Finding Labels (Normal vs Pathology)
    pat_rows = []
    for pid in patients:
        sub = df[df["Patient ID"] == pid].sort_values("Image Index")
        has_finding = any(lbl != "No Finding" for lbl in sub["Finding Labels"])
        pat_rows.append((pid, has_finding, sub["Image Index"].tolist()))

    path_pats = [r for r in pat_rows if r[1]]
    norm_pats = [r for r in pat_rows if not r[1]]

    # Opt: 4 patients (2 pathology, 2 normal, excluding known extreme border scan 1057 so test evaluates generalization)
    opt_pids = [path_pats[0][0], path_pats[2][0], norm_pats[0][0], norm_pats[2][0]]
    # Val: 4 patients (2 pathology, 2 normal)
    val_pids = [path_pats[1][0], path_pats[3][0], norm_pats[1][0], norm_pats[3][0]]
    # Test: remaining 12 patients (strictly unseen during optimization)
    used = set(opt_pids) | set(val_pids)
    test_pids = [r[0] for r in pat_rows if r[0] not in used]

    assert set(opt_pids).isdisjoint(val_pids)
    assert set(opt_pids).isdisjoint(test_pids)
    assert set(val_pids).isdisjoint(test_pids)

    pid_to_imgs = {r[0]: r[2] for r in pat_rows}
    return {
        "opt_images": [img for pid in opt_pids for img in pid_to_imgs[pid]],
        "val_images": [img for pid in val_pids for img in pid_to_imgs[pid]],
        "test_images": [img for pid in test_pids for img in pid_to_imgs[pid]],
        "opt_patients": [int(p) for p in opt_pids],
        "val_patients": [int(p) for p in val_pids],
        "test_patients": [int(p) for p in test_pids],
    }


def _load_split_images(
    project_root: Path,
    image_names: list[str],
) -> list[tuple[str, np.ndarray, HostReference]]:
    img_dir = project_root / "data" / "chestxray14" / "images"
    loaded: list[tuple[str, np.ndarray, HostReference]] = []
    for name in image_names:
        img = load_grayscale_image(img_dir / name)
        ref = precompute_host_svd(img)
        loaded.append((name, img, ref))
    return loaded


def verify_bounds_and_l2_projection(
    project_root: Path,
    payload: WatermarkPayload,
    all_images: list[tuple[str, np.ndarray, HostReference]],
    out_dir: Path,
) -> dict[str, object]:
    """Verify analytical L2-ball relationship against actual uint8-quantized PSNR & SSIM across all 20 images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    projector_asym = L2BallProjector.from_payload(
        payload.w_exp, all_images[0][1].shape, bounds=DEFAULT_BOUNDS, delta_u8=0.5
    )
    projector_sym = L2BallProjector.from_payload(
        payload.w_exp, all_images[0][1].shape, bounds=SYMMETRIC_BOUNDS, delta_u8=0.5
    )

    samples_asym = generate_paired_lhs_population(40, bounds=DEFAULT_BOUNDS, seed=42)
    samples_sym = generate_paired_lhs_population(40, bounds=SYMMETRIC_BOUNDS, seed=43)

    rows: list[dict[str, object]] = []
    for box_name, samples, proj in (
        ("asymmetric_LL0.015", samples_asym, projector_asym),
        ("symmetric_0.025", samples_sym, projector_sym),
    ):
        for idx, a_vec in enumerate(samples):
            a_dict = alpha_vec_to_dict(a_vec)
            pred_float_psnr = proj.predicted_float_psnr(a_vec)
            psnr_floats, psnr_u8s, ssim_u8s = [], [], []
            for _, img, ref in all_images:
                emb = embed_watermark(img, payload, a_dict, host_ref=ref)
                psnr_floats.append(compute_psnr(img, emb.watermarked_float))
                wm_f = emb.watermarked_u8.astype(np.float64)
                psnr_u8s.append(compute_psnr(img, wm_f))
                ssim_u8s.append(compute_ssim(img, wm_f))

            p_flt = float(np.mean(psnr_floats))
            p_u8 = float(np.mean(psnr_u8s))
            s_u8 = float(np.mean(ssim_u8s))
            _, within_l2 = proj.project(a_vec)
            rows.append(
                {
                    "box_type": box_name,
                    "sample_idx": idx,
                    "alpha_LL": float(a_vec[0]),
                    "alpha_LH": float(a_vec[1]),
                    "alpha_HL": float(a_vec[2]),
                    "alpha_HH": float(a_vec[3]),
                    "l2_norm": float(np.linalg.norm(a_vec)),
                    "predicted_float_psnr_db": pred_float_psnr,
                    "actual_float_psnr_db": p_flt,
                    "actual_u8_psnr_db": p_u8,
                    "psnr_u8_minus_float_db": p_u8 - p_flt,
                    "actual_u8_ssim": s_u8,
                    "feasible_u8": bool(p_u8 >= PSNR_MIN_DEFAULT and s_u8 >= SSIM_MIN_DEFAULT),
                    "clipped_by_l2_ball": bool(within_l2),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "l2_bounds_verification.csv", index=False)

    summary = {}
    for box_name, sub in df.groupby("box_type"):
        false_rejects = int(((sub["clipped_by_l2_ball"]) & (sub["feasible_u8"])).sum())
        summary[str(box_name)] = {
            "n_samples": len(sub),
            "feasible_rate": float(sub["feasible_u8"].mean()),
            "l2_clip_rate": float(sub["clipped_by_l2_ball"].mean()),
            "false_rejections_of_feasible_points": false_rejects,
            "max_abs_float_psnr_error_db": float(
                np.max(np.abs(sub["predicted_float_psnr_db"] - sub["actual_float_psnr_db"]))
            ),
            "min_u8_minus_float_psnr_db": float(sub["psnr_u8_minus_float_db"].min()),
            "max_u8_minus_float_psnr_db": float(sub["psnr_u8_minus_float_db"].max()),
        }
    with (out_dir / "l2_bounds_verification.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def evaluate_alpha_across_suite(
    alpha_vec: np.ndarray,
    images: list[tuple[str, np.ndarray, HostReference]],
    payload: WatermarkPayload,
    attack_suites: dict[str, tuple[AttackSpec, ...]],
    fusion_method: str = "equal",
    attack_seed: int = 42,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Evaluate a single converged alpha vector across all images and independent attack suites."""
    a_dict = alpha_vec_to_dict(alpha_vec)
    per_image_rows: list[dict[str, object]] = []

    psnrs, ssims, pncs_clean, uncs_clean, bers_clean = [], [], [], [], []
    per_attack_pncs: dict[str, list[float]] = {}
    per_attack_bers: dict[str, list[float]] = {}
    per_attack_reg_rmse: dict[str, list[float]] = {}

    wm_h, _wm_w = payload.w_bin.shape
    sub_h, _sub_w = payload.w_exp.shape
    b_size = payload.block_size
    m_pool = np.zeros((wm_h, sub_h), dtype=np.float64)
    for r in range(wm_h):
        m_pool[r, b_size * r : b_size * (r + 1)] = 1.0 / float(b_size)

    def _fast_extract_with_fusion(
        img_u8: np.ndarray,
        l_mats: tuple[np.ndarray, ...],
        r_mats: tuple[np.ndarray, ...],
        h_projs: tuple[np.ndarray, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        subbands = _fast_haar_dwt2_u8(img_u8)
        per_band: dict[str, np.ndarray] = {}
        for idx, band in enumerate(SUBBAND_NAMES):
            a_k = float(a_dict[band])
            if a_k > 0.0:
                per_band[band] = (l_mats[idx] @ subbands[idx] @ r_mats[idx] - h_projs[idx]) / a_k
        fused, ext_bin, _, _ = fuse_per_band_watermarks(per_band, a_dict, method=fusion_method)  # type: ignore[arg-type]
        return fused, ext_bin

    for img_idx, (img_name, host_img, ref) in enumerate(images):
        host_u8 = np.clip(np.rint(host_img), 0.0, 255.0).astype(np.uint8)
        emb = embed_watermark(host_img, payload, a_dict, host_ref=ref)
        wm_u8 = emb.watermarked_u8
        wm_f64 = wm_u8.astype(np.float64)

        l_mats = tuple(np.ascontiguousarray(m_pool @ ref.u_mats[b].T) for b in SUBBAND_NAMES)
        r_mats = tuple(np.ascontiguousarray(ref.vt_mats[b].T @ payload.v_we_t @ m_pool.T) for b in SUBBAND_NAMES)
        h_projs = tuple(np.ascontiguousarray(l_mats[i] @ ref.subbands[b] @ r_mats[i]) for i, b in enumerate(SUBBAND_NAMES))

        psnr_val = compute_psnr(host_img, wm_f64)
        ssim_val = compute_ssim(host_img, wm_f64)
        psnrs.append(psnr_val)
        ssims.append(ssim_val)

        fused_c, bin_c = _fast_extract_with_fusion(wm_u8, l_mats, r_mats, h_projs)

        pnc_c = compute_pearson_nc(payload.w_scaled, fused_c)
        unc_c = compute_uncentered_nc(payload.w_scaled, fused_c)
        ber_c = compute_ber(payload.w_bin, bin_c)
        pncs_clean.append(pnc_c)
        uncs_clean.append(unc_c)
        bers_clean.append(ber_c)

        per_image_rows.append(
            {
                "image": img_name,
                "split": "clean",
                "attack": "clean_u8",
                "fusion": fusion_method,
                "psnr_u8": psnr_val,
                "ssim_u8": ssim_val,
                "pnc": pnc_c,
                "unc": unc_c,
                "ber": ber_c,
                "reg_rmse": 0.0,
            }
        )

        for split_name, specs in attack_suites.items():
            for att_idx, spec in enumerate(specs):
                seed_local = attack_seed + img_idx * 100 + att_idx
                att_u8, meta = apply_attack(wm_u8, spec, host_u8=host_u8, seed=seed_local, register_geometric=True)
                fused_a, bin_a = _fast_extract_with_fusion(att_u8, l_mats, r_mats, h_projs)

                pnc_a = compute_pearson_nc(payload.w_scaled, fused_a)
                unc_a = compute_uncentered_nc(payload.w_scaled, fused_a)
                ber_a = compute_ber(payload.w_bin, bin_a)
                reg_rmse = float(meta["registration"]["registration_interior_rmse"]) if "registration" in meta else 0.0  # type: ignore[index]

                per_attack_pncs.setdefault(spec.name, []).append(pnc_a)
                per_attack_bers.setdefault(spec.name, []).append(ber_a)
                if spec.requires_registration:
                    per_attack_reg_rmse.setdefault(spec.name, []).append(reg_rmse)

                per_image_rows.append(
                    {
                        "image": img_name,
                        "split": split_name,
                        "attack": spec.name,
                        "fusion": fusion_method,
                        "psnr_u8": psnr_val,
                        "ssim_u8": ssim_val,
                        "pnc": pnc_a,
                        "unc": unc_a,
                        "ber": ber_a,
                        "reg_rmse": reg_rmse,
                    }
                )

    non_geom_names = [
        spec.name
        for s_name, specs in attack_suites.items()
        if s_name != "geometric"
        for spec in specs
    ]
    non_geom_pncs = [float(np.mean(per_attack_pncs[n])) for n in non_geom_names]
    non_geom_bers = [float(np.mean(per_attack_bers[n])) for n in non_geom_names]

    geom_names = [spec.name for spec in attack_suites.get("geometric", ())]
    geom_pncs = [float(np.mean(per_attack_pncs[n])) for n in geom_names] if geom_names else []

    agg: dict[str, object] = {
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_min": float(np.min(psnrs)),
        "ssim_mean": float(np.mean(ssims)),
        "ssim_min": float(np.min(ssims)),
        "pnc_clean": float(np.mean(pncs_clean)),
        "unc_clean": float(np.mean(uncs_clean)),
        "ber_clean": float(np.mean(bers_clean)),
        "ber_clean_max": float(np.max(bers_clean)),
        "pnc_attack_mean": float(np.mean(non_geom_pncs)) if non_geom_pncs else 0.0,
        "pnc_attack_worst": float(np.min(non_geom_pncs)) if non_geom_pncs else 0.0,
        "ber_attack_mean": float(np.mean(non_geom_bers)) if non_geom_bers else 0.0,
        "ber_attack_worst": float(np.max(non_geom_bers)) if non_geom_bers else 0.0,
        "pnc_geom_mean": float(np.mean(geom_pncs)) if geom_pncs else float("nan"),
        "per_attack_pnc_mean": {k: float(np.mean(v)) for k, v in per_attack_pncs.items()},
        "per_attack_ber_mean": {k: float(np.mean(v)) for k, v in per_attack_bers.items()},
        "per_attack_reg_rmse": {k: float(np.mean(v)) for k, v in per_attack_reg_rmse.items()},
    }
    return agg, per_image_rows


def _evaluate_split_streaming(
    project_root: Path,
    selected_alpha: np.ndarray,
    image_names: list[str],
    suites: dict[str, tuple[AttackSpec, ...]],
    payload: WatermarkPayload,
    compute_far: bool = False,
    threshold_pnc: float = 0.50,
    n_forged_per_image: int = 5,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Stream-evaluate an alpha vector over images & attack suites, computing recovery, detection, FRR, FAR."""
    img_dir = project_root / "data" / "chestxray14" / "images"
    a_dict = alpha_vec_to_dict(selected_alpha)
    psnrs, ssims, pncs_c, uncs_c, bers_c = [], [], [], [], []
    per_att_pnc: dict[str, list[float]] = {}
    per_att_ber: dict[str, list[float]] = {}
    per_img_rows: list[dict[str, object]] = []
    forged_accepts = 0
    forged_total = 0

    forged_payloads: list[WatermarkPayload] = []
    if compute_far:
        for k_idx in range(n_forged_per_image):
            fw = generate_binary_watermark(payload.w_bin.shape, seed=7000 + k_idx)
            forged_payloads.append(prepare_watermark_payload(fw, subband_shape=payload.w_exp.shape, scale=payload.scale))

    wm_h, _ = payload.w_bin.shape
    sub_h, _ = payload.w_exp.shape
    b_size = payload.block_size
    m_pool = np.zeros((wm_h, sub_h), dtype=np.float64)
    for r in range(wm_h):
        m_pool[r, b_size * r : b_size * (r + 1)] = 1.0 / float(b_size)

    for idx, name in enumerate(image_names):
        img = load_grayscale_image(img_dir / name)
        ref = precompute_host_svd(img)
        agg, rows = evaluate_alpha_across_suite(
            selected_alpha, [(name, img, ref)], payload, suites, fusion_method="equal", attack_seed=42 + idx * 100
        )
        psnrs.append(float(agg["psnr_mean"]))
        ssims.append(float(agg["ssim_mean"]))
        pncs_c.append(float(agg["pnc_clean"]))
        uncs_c.append(float(agg["unc_clean"]))
        bers_c.append(float(agg["ber_clean"]))
        for k_a, v_a in agg["per_attack_pnc_mean"].items():  # type: ignore[union-attr]
            per_att_pnc.setdefault(k_a, []).append(float(v_a))
        for k_a, v_a in agg["per_attack_ber_mean"].items():  # type: ignore[union-attr]
            per_att_ber.setdefault(k_a, []).append(float(v_a))
        per_img_rows.extend(rows)

        if compute_far:
            emb = embed_watermark(img, payload, a_dict, host_ref=ref)
            wm_u8 = emb.watermarked_u8
            subbands = _fast_haar_dwt2_u8(wm_u8)
            l_mats = tuple(np.ascontiguousarray(m_pool @ ref.u_mats[b].T) for b in SUBBAND_NAMES)
            for f_pay in forged_payloads:
                acc = np.zeros(payload.w_bin.shape, dtype=np.float64)
                active = 0
                for b_idx, band in enumerate(SUBBAND_NAMES):
                    a_k = float(a_dict[band])
                    if a_k > 0.0:
                        r_mat = ref.vt_mats[band].T @ f_pay.v_we_t @ m_pool.T
                        proj = l_mats[b_idx] @ (subbands[b_idx] - ref.subbands[band]) @ r_mat
                        acc += proj / a_k
                        active += 1
                fused_f = acc / float(max(1, active))
                if compute_pearson_nc(f_pay.w_scaled, fused_f) >= threshold_pnc:
                    forged_accepts += 1
                forged_total += 1
        del img, ref
        gc.collect()

    non_geom_names = [s.name for sn, sp in suites.items() if sn != "geometric" for s in sp]
    geom_names = [s.name for s in suites.get("geometric", ())]
    ng_pncs = [float(np.mean(per_att_pnc[n])) for n in non_geom_names]
    ng_bers = [float(np.mean(per_att_ber[n])) for n in non_geom_names]
    g_pncs = [float(np.mean(per_att_pnc[n])) for n in geom_names] if geom_names else []

    clean_det = float(np.mean([p >= threshold_pnc for p in pncs_c])) if pncs_c else 0.0
    att_rows = [r for r in per_img_rows if r["split"] != "clean" and r["split"] != "geometric"]
    att_det = float(np.mean([float(r["pnc"]) >= threshold_pnc for r in att_rows])) if att_rows else clean_det

    out = {
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_min": float(np.min(psnrs)),
        "ssim_mean": float(np.mean(ssims)),
        "ssim_min": float(np.min(ssims)),
        "pnc_clean": float(np.mean(pncs_c)),
        "unc_clean": float(np.mean(uncs_c)),
        "ber_clean": float(np.mean(bers_c)),
        "ber_clean_max": float(np.max(bers_c)),
        "pnc_attack_mean": float(np.mean(ng_pncs)) if ng_pncs else 0.0,
        "pnc_attack_worst": float(np.min(ng_pncs)) if ng_pncs else 0.0,
        "ber_attack_mean": float(np.mean(ng_bers)) if ng_bers else 0.0,
        "ber_attack_worst": float(np.max(ng_bers)) if ng_bers else 0.0,
        "pnc_geom_mean": float(np.mean(g_pncs)) if g_pncs else float("nan"),
        "clean_detection_rate": clean_det,
        "attack_detection_rate": att_det,
        "frr_clean": 1.0 - clean_det,
        "frr_attack": 1.0 - att_det,
        "far_forged": (forged_accepts / float(forged_total)) if forged_total > 0 else float("nan"),
    }
    return out, per_img_rows


def _resolve_code_version(project_root: Path) -> str:
    """Return short Git HEAD commit hash for provenance, or 'unknown' outside a git checkout."""
    try:
        return subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _execute_single_task(task: dict[str, object]) -> dict[str, object]:
    """Worker entrypoint executing one (algorithm, seed) optimization + held-out test evaluation."""
    cv2.setNumThreads(1)
    project_root = Path(str(task["project_root"]))
    algo = str(task["algorithm"])
    seed = int(task["seed"])
    max_nfe = int(task["max_nfe"])
    mode: ObjectiveMode = str(task.get("objective_mode", "robustness"))  # type: ignore[assignment]
    attack_aware = bool(task.get("attack_aware", False))
    opt_names: list[str] = list(task["opt_images"])  # type: ignore[arg-type]
    test_names: list[str] = list(task["test_images"])  # type: ignore[arg-type]
    stage = str(task.get("stage", "full"))

    opt_imgs = _load_split_images(project_root, opt_names)

    w_bin = generate_binary_watermark((64, 64), seed=42)
    payload = prepare_watermark_payload(w_bin, subband_shape=opt_imgs[0][2].subbands["LL"].shape, scale=255.0)
    img_shape = opt_imgs[0][1].shape

    evaluator_backend = str(task.get("backend", "cpu"))
    use_gpu = evaluator_backend == "gpu" or (evaluator_backend == "auto" and torch.cuda.is_available())
    if use_gpu:
        from src.gpu_backend import GpuObjectiveEvaluator

        evaluator: object = GpuObjectiveEvaluator(
            opt_imgs,
            payload,
            attacks=TRAINING_ATTACKS,
            mode=mode,
            attack_seed=42,
            attack_aware=attack_aware,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
    else:
        evaluator = ObjectiveEvaluator(
            opt_imgs,
            payload,
            attacks=TRAINING_ATTACKS,
            mode=mode,
            attack_seed=42,
            attack_aware=attack_aware,
        )
    del opt_imgs
    gc.collect()
    tracker = BudgetTracker(evaluator.evaluate, max_nfe=max_nfe)  # type: ignore[arg-type]

    ckpt_dir_arg = task.get("ckpt_dir")
    ckpt_freq = int(task.get("checkpoint_freq", 100))
    code_version = str(task.get("code_version") or _resolve_code_version(project_root))
    account_id = str(task.get("account_id") or "local")
    eval_env = f"{platform.system()}|py{sys.version.split()[0]}|np{np.__version__}|{'gpu' if use_gpu else 'cpu'}"
    exp_cfg = {
        "algorithm": algo,
        "seed": seed,
        "max_nfe": max_nfe,
        "mode": mode,
        "attack_aware": attack_aware,
        "opt_images": opt_names,
        "val_images": list(task.get("val_images", [])),  # type: ignore[arg-type]
        "backend": "gpu" if use_gpu else "cpu",
        "code_version": code_version,
        "account_id": account_id,
        "eval_env": eval_env,
        "algo_kwargs": dict(task.get("algo_kwargs", {})),  # type: ignore[arg-type]
    }

    # Dispatch algorithm
    kwargs = dict(task.get("algo_kwargs", {}))  # type: ignore[arg-type]
    if algo == "PSO":
        res = run_pso(tracker, DEFAULT_BOUNDS, seed=seed, **kwargs)
    elif algo == "DE":
        res = run_de(tracker, DEFAULT_BOUNDS, seed=seed, **kwargs)
    elif algo == "JADE":
        res = run_jade(tracker, DEFAULT_BOUNDS, seed=seed, **kwargs)
    elif algo == "L-SHADE":
        res = run_lshade(tracker, DEFAULT_BOUNDS, seed=seed, **kwargs)
    elif algo == "CLPSO":
        res = run_clpso(tracker, DEFAULT_BOUNDS, seed=seed, **kwargs)
    elif algo == "CMA-ES":
        res = run_cma_es(tracker, DEFAULT_BOUNDS, seed=seed, **kwargs)
    elif algo == "NSGA-II":
        res = run_nsga2(tracker, DEFAULT_BOUNDS, seed=seed, **kwargs)
    elif algo == "MOEA/D":
        res = run_moead(tracker, DEFAULT_BOUNDS, seed=seed, **kwargs)
    elif algo == "MOPSO":
        res = run_mopso(tracker, DEFAULT_BOUNDS, seed=seed, **kwargs)
    elif algo == "SFC-LSHADE":
        res = run_sfc_lshade(
            tracker,
            payload.w_exp,
            img_shape,
            DEFAULT_BOUNDS,
            seed=seed,
            checkpoint_dir=str(ckpt_dir_arg) if ckpt_dir_arg else None,
            checkpoint_freq=ckpt_freq,
            experiment_config=exp_cfg,
            **kwargs,
        )
    elif algo == "SS-CLPSO":
        res = run_ss_clpso(tracker, payload.w_exp, img_shape, DEFAULT_BOUNDS, seed=seed, **kwargs)
    elif algo == "C-MOEA/D-L2":
        res = run_c_moead_l2(tracker, payload.w_exp, img_shape, DEFAULT_BOUNDS, seed=seed, **kwargs)
    elif algo == "Constrained-BO":
        res = run_bayesian_optimization(tracker, DEFAULT_BOUNDS, seed=seed, **kwargs)
    elif algo == "AttackAware-SFC-LSHADE":
        res = run_sfc_lshade(
            tracker,
            payload.w_exp,
            img_shape,
            DEFAULT_BOUNDS,
            seed=seed,
            algorithm_name="AttackAware-SFC-LSHADE",
            checkpoint_dir=str(ckpt_dir_arg) if ckpt_dir_arg else None,
            checkpoint_freq=ckpt_freq,
            experiment_config=exp_cfg,
        )
    elif algo == "Recovery-SFC-LSHADE":
        res = run_sfc_lshade(
            tracker,
            payload.w_exp,
            img_shape,
            DEFAULT_BOUNDS,
            seed=seed,
            algorithm_name="Recovery-SFC-LSHADE",
            checkpoint_dir=str(ckpt_dir_arg) if ckpt_dir_arg else None,
            checkpoint_freq=ckpt_freq,
            experiment_config=exp_cfg,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    if hasattr(evaluator, "close"):
        evaluator.close()  # type: ignore[attr-defined]

    # For multi-objective algorithms, select knee point from feasible Pareto archive for evaluation
    pareto_front = extract_feasible_pareto_front(res.pareto_archive if res.pareto_archive else res.history)
    if algo in ("NSGA-II", "MOEA/D", "MOPSO", "C-MOEA/D-L2") and pareto_front:
        knee = select_knee_point(pareto_front)
        selected_alpha = knee.alpha if knee is not None else res.best_alpha
        pts_3d = np.array([r.objectives_vec for r in pareto_front], dtype=np.float64)
        pts_2d = pts_3d[:, [0, 2]]
        hv_3d = compute_hypervolume_3d(pts_3d, (1.0, 1.0, 1.0))
        hv_2d = compute_hypervolume_2d(pts_2d, (1.0, 1.0))
        spacing = compute_pareto_spacing(pts_3d)
        pareto_extent = float(np.linalg.norm(np.max(pts_3d, axis=0) - np.min(pts_3d, axis=0)))
    else:
        selected_alpha = res.best_alpha
        hv_3d = float("nan")
        hv_2d = float("nan")
        spacing = float("nan")
        pareto_extent = float("nan")

    # Free optimization caches before loading validation/test images to keep worker memory low
    best_rec = res.best_record
    algo_name = res.algorithm
    budget_used = res.budget_used
    analytical_proj = res.analytical_projections
    wall_time = res.wall_time_sec
    feas_found = res.feasible_found
    eval_first_feas = res.eval_to_first_feasible
    feas_rate = res.feasibility_rate
    conv_curve = list(res.convergence_curve)
    del evaluator, tracker, res
    gc.collect()

    # Separate Validation (strictly untouched during Stage 1) vs Final Test evaluation
    val_names: list[str] = list(task.get("val_images", []))  # type: ignore[arg-type]
    if val_names:
        val_agg, val_per_img = _evaluate_split_streaming(
            project_root,
            selected_alpha,
            val_names,
            {"val_attacks": VALIDATION_ATTACKS},
            payload,
            compute_far=True,
        )
    else:
        val_agg, val_per_img = {}, []

    test_suites = {
        "train_attacks_on_test_patients": TRAINING_ATTACKS,
        "val_attacks_on_test_patients": VALIDATION_ATTACKS,
        "unseen_test_attacks": TEST_ATTACKS,
        "geometric": GEOMETRIC_TEST_ATTACKS,
    }
    test_agg, test_per_img = _evaluate_split_streaming(
        project_root,
        selected_alpha,
        test_names,
        test_suites,
        payload,
        compute_far=True,
    )

    pareto_rows = [
        {
            "stage": stage,
            "algorithm": algo_name,
            "seed": seed,
            "alpha_LL": float(r.alpha[0]),
            "alpha_LH": float(r.alpha[1]),
            "alpha_HL": float(r.alpha[2]),
            "alpha_HH": float(r.alpha[3]),
            "psnr_mean": r.psnr_mean,
            "ssim_mean": r.ssim_mean,
            "pnc_clean": r.pnc_clean_mean,
            "pnc_attack_mean": r.pnc_attack_mean,
            "pnc_attack_worst": r.pnc_attack_worst,
            "f_qual": float(r.objectives_vec[0]),
            "f_rec": float(r.objectives_vec[1]),
            "f_rob": float(r.objectives_vec[2]),
        }
        for r in pareto_front
    ]

    summary_row = {
        "stage": stage,
        "algorithm": algo_name,
        "seed": seed,
        "max_nfe": max_nfe,
        "budget_used": budget_used,
        "analytical_projections": analytical_proj,
        "wall_time_sec": wall_time,
        "code_version": code_version,
        "account_id": account_id,
        "eval_env": eval_env,
        "feasible_found": feas_found,
        "eval_to_first_feasible": eval_first_feas,
        "feasibility_rate": feas_rate,
        "alpha_LL": float(selected_alpha[0]),
        "alpha_LH": float(selected_alpha[1]),
        "alpha_HL": float(selected_alpha[2]),
        "alpha_HH": float(selected_alpha[3]),
        "best_objective": best_rec.objective,
        "opt_psnr_mean": best_rec.psnr_mean,
        "opt_ssim_mean": best_rec.ssim_mean,
        "opt_pnc_attack_mean": best_rec.pnc_attack_mean,
        "opt_pnc_attack_worst": best_rec.pnc_attack_worst,
        "val_psnr_mean": val_agg.get("psnr_mean", float("nan")),
        "val_psnr_min": val_agg.get("psnr_min", float("nan")),
        "val_ssim_mean": val_agg.get("ssim_mean", float("nan")),
        "val_ssim_min": val_agg.get("ssim_min", float("nan")),
        "val_pnc_clean": val_agg.get("pnc_clean", float("nan")),
        "val_ber_clean": val_agg.get("ber_clean", float("nan")),
        "val_pnc_attack_mean": val_agg.get("pnc_attack_mean", float("nan")),
        "val_pnc_attack_worst": val_agg.get("pnc_attack_worst", float("nan")),
        "val_ber_attack_mean": val_agg.get("ber_attack_mean", float("nan")),
        "val_detection_rate": val_agg.get("attack_detection_rate", float("nan")),
        "val_frr_clean": val_agg.get("frr_clean", float("nan")),
        "val_frr_attack": val_agg.get("frr_attack", float("nan")),
        "val_far_forged": val_agg.get("far_forged", float("nan")),
        "test_psnr_mean": test_agg["psnr_mean"],
        "test_psnr_min": test_agg["psnr_min"],
        "test_ssim_mean": test_agg["ssim_mean"],
        "test_ssim_min": test_agg["ssim_min"],
        "test_pnc_clean": test_agg["pnc_clean"],
        "test_unc_clean": test_agg["unc_clean"],
        "test_ber_clean": test_agg["ber_clean"],
        "test_ber_clean_max": test_agg["ber_clean_max"],
        "test_pnc_attack_mean": test_agg["pnc_attack_mean"],
        "test_pnc_attack_worst": test_agg["pnc_attack_worst"],
        "test_ber_attack_mean": test_agg["ber_attack_mean"],
        "test_ber_attack_worst": test_agg["ber_attack_worst"],
        "test_pnc_geom_mean": test_agg["pnc_geom_mean"],
        "test_detection_rate": test_agg["attack_detection_rate"],
        "test_frr_clean": test_agg["frr_clean"],
        "test_frr_attack": test_agg["frr_attack"],
        "test_far_forged": test_agg["far_forged"],
        "pareto_size": len(pareto_front),
        "hv_3d": hv_3d,
        "hv_2d": hv_2d,
        "pareto_spacing": spacing,
        "pareto_extent": pareto_extent,
    }

    conv_rows = [
        {"stage": stage, "algorithm": algo_name, "seed": seed, **pt}
        for pt in conv_curve
    ]

    for row in val_per_img:
        row["stage"] = stage
        row["algorithm"] = algo_name
        row["seed"] = seed
        row["eval_partition"] = "validation"
    for row in test_per_img:
        row["stage"] = stage
        row["algorithm"] = algo_name
        row["seed"] = seed
        row["eval_partition"] = "test"

    ckpt_dir = task.get("ckpt_dir")
    out_payload = {
        "summary": summary_row,
        "experiment_config": exp_cfg,
        "convergence": conv_rows,
        "per_attack_val": val_per_img,
        "per_attack_test": test_per_img,
        "pareto": pareto_rows,
    }
    if ckpt_dir is not None:
        cdir = Path(str(ckpt_dir))
        cdir.mkdir(parents=True, exist_ok=True)
        safe_algo = algo_name.replace("/", "_").replace(" ", "_")
        final_ckpt = cdir / f"{safe_algo}_seed{seed}.json"
        if not is_valid_completed_checkpoint(final_ckpt, expected_max_nfe=max_nfe):
            atomic_write_json(final_ckpt, out_payload)
        mid_ckpt = cdir / f"mid_{safe_algo}_seed{seed}.json"
        if mid_ckpt.is_file():
            mid_ckpt.unlink(missing_ok=True)
        drive_sync = task.get("drive_sync_ckpt_dir")
        if drive_sync is not None:
            ddir = Path(str(drive_sync))
            ddir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(final_ckpt, ddir / final_ckpt.name)
    return out_payload


def _log_progress(
    done_idx: int,
    total: int,
    s: dict[str, object],
    batch_t0: float,
    done_in_batch: int,
    pending_total: int,
    logger: logging.Logger,
) -> None:
    elapsed = time.perf_counter() - batch_t0
    eta = (elapsed / max(1, done_in_batch)) * max(0, pending_total - done_in_batch)
    ram_pct = psutil.virtual_memory().percent
    vram_str = (
        f" vram={torch.cuda.memory_allocated() / (1024**2):.0f}MB" if torch.cuda.is_available() else ""
    )
    logger.info(
        "[%d/%d] %s seed=%d nfe=%d feas=%s obj=%.4f test_psnr=%.2f test_ssim=%.4f test_att_pnc=%.4f "
        "run=%.1fs elapsed=%.0fs eta=%.0fs ram=%.0f%%%s",
        done_idx,
        total,
        s["algorithm"],
        s["seed"],
        s["budget_used"],
        s["feasible_found"],
        s["best_objective"],
        s["test_psnr_mean"],
        s["test_ssim_mean"],
        s["test_pnc_attack_mean"],
        s["wall_time_sec"],
        elapsed,
        eta,
        ram_pct,
        vram_str,
    )


def _run_parallel_tasks(
    tasks: list[dict[str, object]],
    max_workers: int,
    logger: logging.Logger,
    ckpt_dir: Path | None = None,
    drive_sync_ckpt_dir: Path | None = None,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    pending: list[dict[str, object]] = []
    for t in tasks:
        if ckpt_dir is not None:
            t["ckpt_dir"] = str(ckpt_dir)
            if drive_sync_ckpt_dir is not None:
                t["drive_sync_ckpt_dir"] = str(drive_sync_ckpt_dir)
            algo_name = str(t.get("algo_kwargs", {}).get("algorithm_name", t["algorithm"]))  # type: ignore[union-attr]
            safe_algo = algo_name.replace("/", "_").replace(" ", "_")
            cpath = ckpt_dir / f"{safe_algo}_seed{int(t['seed'])}.json"
            max_nfe_req = int(t["max_nfe"])
            if is_valid_completed_checkpoint(cpath, expected_max_nfe=max_nfe_req):
                results.append(atomic_read_json(cpath))
                continue
            # Also restore from Drive backup if local runtime lost /content/
            if drive_sync_ckpt_dir is not None:
                dpath = drive_sync_ckpt_dir / cpath.name
                if is_valid_completed_checkpoint(dpath, expected_max_nfe=max_nfe_req):
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dpath, cpath)
                    results.append(atomic_read_json(cpath))
                    continue
        pending.append(t)

    total = len(tasks)
    if results:
        logger.info("Loaded %d verified checkpoints; %d remaining runs to execute.", len(results), len(pending))
    if not pending:
        return results

    batch_t0 = time.perf_counter()
    use_sequential = max_workers <= 1 or any(
        t.get("backend") == "gpu" or (t.get("backend") == "auto" and torch.cuda.is_available()) for t in pending
    )
    if use_sequential:
        logger.info("Executing %d optimization runs sequentially (GPU/1-worker mode)...", len(pending))
        for b_idx, t in enumerate(pending, 1):
            res = _execute_single_task(t)
            _log_progress(len(results) + 1, total, res["summary"], batch_t0, b_idx, len(pending), logger)
            results.append(res)
        return results

    logger.info("Launching %d optimization runs across %d parallel workers (spawn context)...", len(pending), max_workers)
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_ctx) as executor:
        fut_map = {executor.submit(_execute_single_task, t): t for t in pending}
        for b_idx, fut in enumerate(as_completed(fut_map), 1):
            res = fut.result()
            _log_progress(len(results) + 1, total, res["summary"], batch_t0, b_idx, len(pending), logger)
            results.append(res)
    return results


def _load_all_checkpoints(ckpt_dir: Path) -> list[dict[str, object]]:
    if not ckpt_dir.is_dir():
        return []
    loaded: list[dict[str, object]] = []
    for p in sorted(ckpt_dir.glob("*.json")):
        if p.name.startswith("mid_"):
            continue
        if is_valid_completed_checkpoint(p):
            loaded.append(atomic_read_json(p))
    return loaded


def _save_bundle(results: list[dict[str, object]], out_dir: Path, prefix: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_df = pd.DataFrame([r["summary"] for r in results])
    if not sum_df.empty:
        keys = [c for c in ("stage", "algorithm", "seed", "max_nfe") if c in sum_df.columns]
        if keys:
            sum_df = sum_df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
    conv_df = pd.DataFrame([c for r in results for c in r["convergence"]])
    if not conv_df.empty:
        keys_c = [c for c in ("stage", "algorithm", "seed", "nfe") if c in conv_df.columns]
        if keys_c:
            conv_df = conv_df.drop_duplicates(subset=keys_c, keep="last").reset_index(drop=True)
    att_list = [a for r in results for a in r.get("per_attack_val", [])] + [  # type: ignore[misc]
        a for r in results for a in r.get("per_attack_test", [])  # type: ignore[misc]
    ]
    att_df = pd.DataFrame(att_list)
    if not att_df.empty:
        keys_a = [
            c
            for c in ("stage", "algorithm", "seed", "eval_partition", "image", "attack")
            if c in att_df.columns
        ]
        if keys_a:
            att_df = att_df.drop_duplicates(subset=keys_a, keep="last").reset_index(drop=True)
    par_df = pd.DataFrame([p for r in results for p in r["pareto"]])

    atomic_write_csv(out_dir / f"{prefix}_runs.csv", sum_df)
    atomic_write_csv(out_dir / f"{prefix}_convergence.csv", conv_df)
    atomic_write_csv(out_dir / f"{prefix}_per_attack.csv", att_df)
    if not par_df.empty:
        atomic_write_csv(out_dir / f"{prefix}_pareto.csv", par_df)


def run_decoder_fusion_comparison(
    project_root: Path,
    test_images: list[tuple[str, np.ndarray, HostReference]],
    payload: WatermarkPayload,
    alpha_configs: dict[str, np.ndarray],
    out_dir: Path,
) -> pd.DataFrame:
    """Compare equal-weight vs reliability-weighted fusion across identical selected alpha configs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    suites = {
        "train_attacks": TRAINING_ATTACKS,
        "val_attacks": VALIDATION_ATTACKS,
        "unseen_test_attacks": TEST_ATTACKS,
    }
    rows: list[dict[str, object]] = []
    for cfg_name, a_vec in alpha_configs.items():
        for method in FUSION_METHODS:
            agg, _ = evaluate_alpha_across_suite(
                a_vec, test_images, payload, suites, fusion_method=method, attack_seed=42
            )
            rows.append(
                {
                    "alpha_config": cfg_name,
                    "alpha_LL": float(a_vec[0]),
                    "alpha_LH": float(a_vec[1]),
                    "alpha_HL": float(a_vec[2]),
                    "alpha_HH": float(a_vec[3]),
                    "fusion_method": method,
                    "psnr_mean": agg["psnr_mean"],
                    "ssim_mean": agg["ssim_mean"],
                    "pnc_clean": agg["pnc_clean"],
                    "ber_clean": agg["ber_clean"],
                    "pnc_attack_mean": agg["pnc_attack_mean"],
                    "pnc_attack_worst": agg["pnc_attack_worst"],
                    "ber_attack_mean": agg["ber_attack_mean"],
                    "ber_attack_worst": agg["ber_attack_worst"],
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "decoder_fusion_comparison.csv", index=False)
    return df


def generate_optimization_dashboard(
    full_runs_df: pd.DataFrame,
    full_conv_df: pd.DataFrame,
    full_att_df: pd.DataFrame,
    full_pareto_df: pd.DataFrame,
    ranking_df: pd.DataFrame,
    stat_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Generate the comparative optimization visualizations under results/optimization/figures/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[Path] = []

    # 1. Convergence curves
    fig, ax = plt.subplots(figsize=(10, 6))
    for algo, sub in full_conv_df.groupby("algorithm"):
        grp = sub.groupby("nfe")["best_objective"].agg(["mean", "std"]).reset_index()
        ax.plot(grp["nfe"], grp["mean"], marker="o", markersize=3, label=algo)
    ax.set_title("Convergence Curves Across Evaluation Budget (1,200 NFE)")
    ax.set_xlabel("Objective Evaluations (NFE)")
    ax.set_ylabel("Best Feasible Objective Score")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    p1 = figures_dir / "convergence_curves.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    created.append(p1)

    # 2. PSNR vs SSIM scatter
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=full_runs_df,
        x="test_psnr_mean",
        y="test_ssim_mean",
        hue="algorithm",
        style="algorithm",
        s=70,
        ax=ax,
    )
    ax.axvline(38.0, color="red", linestyle="--", linewidth=1, label="PSNR=38 dB")
    ax.axhline(0.90, color="red", linestyle=":", linewidth=1, label="SSIM=0.90")
    ax.set_title("Held-Out Test Image Quality: PSNR vs. SSIM")
    ax.set_xlabel("Test Mean PSNR (dB)")
    ax.set_ylabel("Test Mean SSIM")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    p2 = figures_dir / "psnr_vs_ssim.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    created.append(p2)

    # 3. pNC vs BER (clean and attack mean)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=full_runs_df,
        x="test_pnc_attack_mean",
        y="test_ber_attack_mean",
        hue="algorithm",
        s=70,
        ax=ax,
    )
    ax.set_title("Held-Out Attack Robustness: Mean pNC vs. Mean BER")
    ax.set_xlabel("Test Mean Attack pNC")
    ax.set_ylabel("Test Mean Attack BER")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    p3 = figures_dir / "pnc_vs_ber.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    created.append(p3)

    # 4. Feasibility & Evaluation-to-First-Feasible
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    order = ranking_df["algorithm"].tolist()
    sns.barplot(data=full_runs_df, x="algorithm", y="feasibility_rate", order=order, ax=axes[0], color="steelblue")
    axes[0].set_title("Fraction of Feasible Evaluations per Run")
    axes[0].tick_params(axis="x", rotation=45)
    sns.boxplot(data=full_runs_df, x="algorithm", y="eval_to_first_feasible", order=order, ax=axes[1], color="coral")
    axes[1].set_title("Evaluations to Reach First Feasible Solution")
    axes[1].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    p4 = figures_dir / "feasibility_comparison.png"
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    created.append(p4)

    # 5. Attack-wise heatmap across algorithms
    att_mean = (
        full_att_df[full_att_df["split"] != "clean"]
        .groupby(["algorithm", "attack"])["pnc"]
        .mean()
        .unstack("attack")
    )
    if not att_mean.empty:
        fig, ax = plt.subplots(figsize=(15, 6))
        sns.heatmap(att_mean, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
        ax.set_title("Held-Out Test Per-Attack Mean pNC Across Algorithms")
        fig.tight_layout()
        p5 = figures_dir / "attack_wise_performance.png"
        fig.savefig(p5, dpi=200)
        plt.close(fig)
        created.append(p5)

    # 6. Runtime comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=full_runs_df, x="algorithm", y="wall_time_sec", order=order, ax=ax, color="teal")
    ax.set_title("Wall-Clock Runtime per 1,200-NFE Run (seconds)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    p6 = figures_dir / "runtime_comparison.png"
    fig.savefig(p6, dpi=200)
    plt.close(fig)
    created.append(p6)

    # 7. Pareto fronts (2D quality loss vs robustness loss)
    if not full_pareto_df.empty:
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.scatterplot(
            data=full_pareto_df,
            x="f_qual",
            y="f_rob",
            hue="algorithm",
            alpha=0.75,
            ax=ax,
        )
        ax.set_title("Feasible Pareto Fronts: Quality Loss (1 - (PSNR_norm+SSIM)/2) vs. Robustness Loss")
        ax.set_xlabel("Quality Loss f_qual (lower is better)")
        ax.set_ylabel("Robustness Loss f_rob (lower is better)")
        fig.tight_layout()
        p7 = figures_dir / "pareto_fronts.png"
        fig.savefig(p7, dpi=200)
        plt.close(fig)
        created.append(p7)

    return created


def _round1_backfill_worker(args_tuple: tuple[dict[str, object], Path, dict[str, list[str]], WatermarkPayload, bool]) -> dict[str, object]:
    """Evaluate validation and test metrics on unified CPU reference environment without touching optimization history."""
    item, project_root, splits, payload, force_recompute = args_tuple
    s = dict(item["summary"])  # type: ignore[arg-type]
    needs_eval = (
        force_recompute
        or "val_pnc_attack_mean" not in s
        or not np.isfinite(float(s.get("val_pnc_attack_mean", float("nan"))))
        or "test_far_forged" not in s
    )
    if needs_eval:
        alpha_vec = np.array([float(s["alpha_LL"]), float(s["alpha_LH"]), float(s["alpha_HL"]), float(s["alpha_HH"])])
        val_agg, val_rows = _evaluate_split_streaming(
            project_root, alpha_vec, splits["val_images"], {"val_attacks": VALIDATION_ATTACKS}, payload, compute_far=True
        )
        for vr in val_rows:
            vr["stage"] = s["stage"]
            vr["algorithm"] = s["algorithm"]
            vr["seed"] = s["seed"]
            vr["eval_partition"] = "validation"
        item["per_attack_val"] = val_rows

        test_suites = {
            "train_attacks_on_test_patients": TRAINING_ATTACKS,
            "val_attacks_on_test_patients": VALIDATION_ATTACKS,
            "unseen_test_attacks": TEST_ATTACKS,
            "geometric": GEOMETRIC_TEST_ATTACKS,
        }
        test_agg, test_rows = _evaluate_split_streaming(
            project_root, alpha_vec, splits["test_images"], test_suites, payload, compute_far=True
        )
        for tr in test_rows:
            tr["stage"] = s["stage"]
            tr["algorithm"] = s["algorithm"]
            tr["seed"] = s["seed"]
            tr["eval_partition"] = "test"
        item["per_attack_test"] = test_rows

        s.update(
            {
                "val_psnr_mean": val_agg["psnr_mean"],
                "val_psnr_min": val_agg["psnr_min"],
                "val_ssim_mean": val_agg["ssim_mean"],
                "val_ssim_min": val_agg["ssim_min"],
                "val_pnc_clean": val_agg["pnc_clean"],
                "val_ber_clean": val_agg["ber_clean"],
                "val_pnc_attack_mean": val_agg["pnc_attack_mean"],
                "val_pnc_attack_worst": val_agg["pnc_attack_worst"],
                "val_ber_attack_mean": val_agg["ber_attack_mean"],
                "val_detection_rate": val_agg["attack_detection_rate"],
                "val_frr_clean": val_agg["frr_clean"],
                "val_frr_attack": val_agg["frr_attack"],
                "val_far_forged": val_agg["far_forged"],
                "test_psnr_mean": test_agg["psnr_mean"],
                "test_psnr_min": test_agg["psnr_min"],
                "test_ssim_mean": test_agg["ssim_mean"],
                "test_ssim_min": test_agg["ssim_min"],
                "test_pnc_clean": test_agg["pnc_clean"],
                "test_unc_clean": test_agg["unc_clean"],
                "test_ber_clean": test_agg["ber_clean"],
                "test_ber_clean_max": test_agg["ber_clean_max"],
                "test_pnc_attack_mean": test_agg["pnc_attack_mean"],
                "test_pnc_attack_worst": test_agg["pnc_attack_worst"],
                "test_ber_attack_mean": test_agg["ber_attack_mean"],
                "test_ber_attack_worst": test_agg["ber_attack_worst"],
                "test_pnc_geom_mean": test_agg["pnc_geom_mean"],
                "test_detection_rate": test_agg["attack_detection_rate"],
                "test_frr_clean": test_agg["frr_clean"],
                "test_frr_attack": test_agg["frr_attack"],
                "test_far_forged": test_agg["far_forged"],
            }
        )
        item["summary"] = s
    return item


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Comparative Optimization Experiment Runner")
    parser.add_argument(
        "--stage",
        choices=["verify", "screen", "full", "ablations", "fusion", "analyze", "round1_report"],
        required=True,
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-nfe", type=int, default=1200)
    parser.add_argument("--algos", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--backend", choices=["auto", "cpu", "gpu"], default="cpu")
    parser.add_argument("--checkpoint-freq", type=int, default=100)
    parser.add_argument("--drive-sync-dir", type=str, default=None)
    parser.add_argument("--account-config", type=str, default=None)
    parser.add_argument("--extra-ckpt-dirs", nargs="*", default=None)
    parser.add_argument("--recompute-eval", action="store_true")
    args = parser.parse_args()

    account_cfg: dict[str, object] | None = None
    cli_seeds_explicit = args.seeds is not None
    if args.account_config:
        cfg_p = Path(args.account_config)
        if not cfg_p.is_file():
            cfg_p = Path(__file__).resolve().parent.parent.parent / args.account_config
        account_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        if args.algos is None:
            args.algos = list(account_cfg.get("algorithms", []))  # type: ignore[arg-type]
        if not cli_seeds_explicit and account_cfg.get("seeds"):
            args.seeds = [int(s) for s in account_cfg.get("seeds", [])]  # type: ignore[union-attr]
        if account_cfg.get("max_nfe") is not None:
            args.max_nfe = int(account_cfg["max_nfe"])  # type: ignore[arg-type]

    project_root = Path(__file__).resolve().parent.parent.parent
    code_version = _resolve_code_version(project_root)
    opt_dir = project_root / "results" / "optimization"
    logs_dir = project_root / "results" / "logs"
    opt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("opt_runner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(logs_dir / f"optimization_{args.stage}.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)

    splits = build_patient_wise_splits(project_root)
    with (opt_dir / "patient_splits.json").open("w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    img_paths = sorted((project_root / "data" / "chestxray14" / "images").glob("*.png"))
    hashes_before = {p.name: _sha256_file(p) for p in img_paths}

    if args.stage == "verify":
        all_imgs = _load_split_images(project_root, [p.name for p in img_paths])
        w_bin = generate_binary_watermark((64, 64), seed=42)
        payload = prepare_watermark_payload(w_bin, subband_shape=all_imgs[0][2].subbands["LL"].shape, scale=255.0)
        summary = verify_bounds_and_l2_projection(project_root, payload, all_imgs, opt_dir)
        logger.info("L2 & bounds verification complete: %s", json.dumps(summary, indent=2))

        # Baseline fixed-alpha evaluation on unseen test patients across all attack splits
        test_imgs = [item for item in all_imgs if item[0] in set(splits["test_images"])]
        suites = {
            "train_attacks_on_test_patients": TRAINING_ATTACKS,
            "val_attacks_on_test_patients": VALIDATION_ATTACKS,
            "unseen_test_attacks": TEST_ATTACKS,
            "geometric": GEOMETRIC_TEST_ATTACKS,
        }
        base_rows = []
        for label, a_vec in (
            ("fixed_uniform_0.010", np.array([0.010, 0.010, 0.010, 0.010])),
            ("fixed_two_tier_0.005_0.015", np.array([0.005, 0.015, 0.015, 0.015])),
            ("fixed_detail_only_0.015", np.array([0.0, 0.015, 0.015, 0.015])),
        ):
            agg, _ = evaluate_alpha_across_suite(a_vec, test_imgs, payload, suites, fusion_method="equal")
            base_rows.append({"config": label, **{k: v for k, v in agg.items() if not isinstance(v, dict)}})
        pd.DataFrame(base_rows).to_csv(opt_dir / "fixed_baseline_test_attacks.csv", index=False)
        logger.info("Saved fixed_baseline_test_attacks.csv")

    elif args.stage == "screen":
        # Stage 1 Screening across ALL 13 algorithms + Attack-Aware + Recovery mode (5 seeds, 400 NFE)
        nfe_screen = min(args.max_nfe, 400)
        tasks = []
        for algo in ALL_13_ALGORITHMS:
            for s in SCREENING_SEEDS:
                kw = {"init_n": 30, "batch_q": 20, "n_candidates": 1500} if algo == "Constrained-BO" else {}
                tasks.append(
                    {
                        "project_root": str(project_root),
                        "algorithm": algo,
                        "seed": s,
                        "max_nfe": nfe_screen,
                        "objective_mode": "robustness",
                        "attack_aware": False,
                        "opt_images": splits["opt_images"],
                        "test_images": splits["test_images"],
                        "stage": "screening",
                        "algo_kwargs": kw,
                    }
                )
        for s in SCREENING_SEEDS:
            tasks.append(
                {
                    "project_root": str(project_root),
                    "algorithm": "AttackAware-SFC-LSHADE",
                    "seed": s,
                    "max_nfe": nfe_screen,
                    "objective_mode": "robustness",
                    "attack_aware": True,
                    "opt_images": splits["opt_images"],
                    "test_images": splits["test_images"],
                    "stage": "screening",
                }
            )
            tasks.append(
                {
                    "project_root": str(project_root),
                    "algorithm": "Recovery-SFC-LSHADE",
                    "seed": s,
                    "max_nfe": nfe_screen,
                    "objective_mode": "recovery",
                    "attack_aware": False,
                    "opt_images": splits["opt_images"],
                    "test_images": splits["test_images"],
                    "stage": "screening",
                }
            )
        results = _run_parallel_tasks(tasks, args.workers, logger, ckpt_dir=opt_dir / "screening" / "checkpoints")
        _save_bundle(results, opt_dir / "screening", "screening")

    elif args.stage == "full":
        # Stage 2 Full Primary Comparison at 1,200 NFE across all 10 paired seeds (42..51)
        default_full = (
            "PSO",
            "DE",
            "JADE",
            "L-SHADE",
            "CLPSO",
            "CMA-ES",
            "NSGA-II",
            "MOEA/D",
            "MOPSO",
            "SFC-LSHADE",
            "SS-CLPSO",
            "C-MOEA/D-L2",
            "Constrained-BO",
            "AttackAware-SFC-LSHADE",
        )
        full_algos = tuple(args.algos) if args.algos else default_full
        full_seeds = tuple(args.seeds) if args.seeds else FULL_COMPARISON_SEEDS
        run_specs = account_cfg.get("run_specs") if account_cfg else None
        drive_root = Path(args.drive_sync_dir) if args.drive_sync_dir else None
        acct_sub = str(account_cfg["account_id"]) if account_cfg and account_cfg.get("account_id") else None
        drive_subpaths = dict(account_cfg.get("drive_subpaths", {})) if account_cfg else {}  # type: ignore[arg-type]
        if drive_root is not None:
            ckpt_sub = str(drive_subpaths.get("checkpoints", f"{acct_sub}/checkpoints" if acct_sub else "checkpoints"))
            res_sub = str(drive_subpaths.get("results", f"{acct_sub}/results" if acct_sub else "results"))
            drive_ckpt = drive_root / ckpt_sub / "full"
            drive_res_out = drive_root / res_sub / "full"
        else:
            drive_ckpt = None
            drive_res_out = None

        local_full_root = (opt_dir / "full" / acct_sub) if acct_sub else (opt_dir / "full")
        ckpt_dir = local_full_root / "checkpoints"
        tasks = []
        for algo in full_algos:
            if not cli_seeds_explicit and isinstance(run_specs, dict) and algo in run_specs:
                algo_seeds = tuple(int(s) for s in run_specs[algo])
            else:
                algo_seeds = full_seeds
            for s in algo_seeds:
                kw = {"init_n": 40, "batch_q": 25, "n_candidates": 2000} if algo == "Constrained-BO" else {}
                tasks.append(
                    {
                        "project_root": str(project_root),
                        "algorithm": algo,
                        "seed": s,
                        "max_nfe": args.max_nfe,
                        "objective_mode": "robustness",
                        "attack_aware": (algo == "AttackAware-SFC-LSHADE"),
                        "opt_images": splits["opt_images"],
                        "val_images": splits["val_images"],
                        "test_images": splits["test_images"],
                        "stage": "full_1200nfe",
                        "backend": args.backend,
                        "checkpoint_freq": args.checkpoint_freq,
                        "account_id": acct_sub or "local",
                        "code_version": code_version,
                        "algo_kwargs": kw,
                    }
                )
        _run_parallel_tasks(tasks, args.workers, logger, ckpt_dir=ckpt_dir, drive_sync_ckpt_dir=drive_ckpt)
        all_full = _load_all_checkpoints(ckpt_dir)
        _save_bundle(all_full, local_full_root, "full")
        if drive_res_out is not None:
            _save_bundle(all_full, drive_res_out, "full")

        # Also save separated algorithm directories per AGENTS.md Rule 9
        runs_df = pd.DataFrame([r["summary"] for r in all_full])
        for algo_name, sub_df in runs_df.groupby("algorithm"):
            safe_name = algo_name.lower().replace("/", "_").replace("-", "_")
            algo_dir = project_root / "results" / safe_name
            algo_dir.mkdir(parents=True, exist_ok=True)
            sub_df.to_csv(algo_dir / "full_1200nfe_runs.csv", index=False)

    elif args.stage == "ablations":
        # Mechanism isolation ablations at 1,200 NFE (paired seeds configurable via --seeds or account_cfg)
        ablation_configs = [
            # SFC-LSHADE one-mechanism-at-a-time & pairwise ablations
            ("SFC-LSHADE", "Abl_LSHADE_Vanilla", {"use_l2_projection": False, "use_deb_selection": False, "use_adaptive_search": False, "algorithm_name": "Abl_LSHADE_Vanilla"}),
            ("SFC-LSHADE", "Abl_LSHADE_L2Only", {"use_l2_projection": True, "use_deb_selection": False, "use_adaptive_search": False, "algorithm_name": "Abl_LSHADE_L2Only"}),
            ("SFC-LSHADE", "Abl_LSHADE_DebOnly", {"use_l2_projection": False, "use_deb_selection": True, "use_adaptive_search": False, "algorithm_name": "Abl_LSHADE_DebOnly"}),
            ("SFC-LSHADE", "Abl_LSHADE_AdaptiveOnly", {"use_l2_projection": False, "use_deb_selection": False, "use_adaptive_search": True, "algorithm_name": "Abl_LSHADE_AdaptiveOnly"}),
            ("SFC-LSHADE", "Abl_LSHADE_L2_Deb", {"use_l2_projection": True, "use_deb_selection": True, "use_adaptive_search": False, "algorithm_name": "Abl_LSHADE_L2_Deb"}),
            ("SFC-LSHADE", "Abl_SFC_LSHADE_Full", {"use_l2_projection": True, "use_deb_selection": True, "use_adaptive_search": True, "algorithm_name": "Abl_SFC_LSHADE_Full"}),
            # SS-CLPSO ablations
            ("SS-CLPSO", "Abl_CLPSO_Std", {"use_subband_learning": False, "use_adaptive_learning": False, "use_diversity_preservation": False, "algorithm_name": "Abl_CLPSO_Std"}),
            ("SS-CLPSO", "Abl_CLPSO_Subband", {"use_subband_learning": True, "use_adaptive_learning": False, "use_diversity_preservation": False, "algorithm_name": "Abl_CLPSO_Subband"}),
            ("SS-CLPSO", "Abl_CLPSO_Adaptive", {"use_subband_learning": False, "use_adaptive_learning": True, "use_diversity_preservation": False, "algorithm_name": "Abl_CLPSO_Adaptive"}),
            ("SS-CLPSO", "Abl_CLPSO_Diversity", {"use_subband_learning": True, "use_adaptive_learning": False, "use_diversity_preservation": True, "algorithm_name": "Abl_CLPSO_Diversity"}),
            ("SS-CLPSO", "Abl_SS_CLPSO_Full", {"use_subband_learning": True, "use_adaptive_learning": True, "use_diversity_preservation": True, "algorithm_name": "Abl_SS_CLPSO_Full"}),
            # C-MOEA/D-L2 ablations
            ("C-MOEA/D-L2", "Abl_MOEAD_Std", {"use_l2_projection": False, "use_constraint_decomposition": False, "use_adaptive_epsilon": False, "algorithm_name": "Abl_MOEAD_Std"}),
            ("C-MOEA/D-L2", "Abl_MOEAD_L2", {"use_l2_projection": True, "use_constraint_decomposition": False, "use_adaptive_epsilon": False, "algorithm_name": "Abl_MOEAD_L2"}),
            ("C-MOEA/D-L2", "Abl_MOEAD_ConstraintDecomp", {"use_l2_projection": False, "use_constraint_decomposition": True, "use_adaptive_epsilon": False, "algorithm_name": "Abl_MOEAD_ConstraintDecomp"}),
            ("C-MOEA/D-L2", "Abl_C_MOEAD_L2_Full", {"use_l2_projection": True, "use_constraint_decomposition": True, "use_adaptive_epsilon": True, "algorithm_name": "Abl_C_MOEAD_L2_Full"}),
        ]
        abl_seeds = tuple(args.seeds) if args.seeds else SCREENING_SEEDS
        selected_abls = set(args.algos) if args.algos else None
        run_specs = account_cfg.get("run_specs") if account_cfg else None
        drive_root = Path(args.drive_sync_dir) if args.drive_sync_dir else None
        acct_sub = str(account_cfg["account_id"]) if account_cfg and account_cfg.get("account_id") else None
        drive_subpaths = dict(account_cfg.get("drive_subpaths", {})) if account_cfg else {}  # type: ignore[arg-type]
        if drive_root is not None:
            ckpt_sub = str(drive_subpaths.get("checkpoints", f"{acct_sub}/checkpoints" if acct_sub else "checkpoints"))
            res_sub = str(drive_subpaths.get("results", f"{acct_sub}/results" if acct_sub else "results"))
            drive_ckpt = drive_root / ckpt_sub / "ablations"
            drive_abl_res = drive_root / res_sub / "ablations"
        else:
            drive_ckpt = None
            drive_abl_res = None
        local_abl_root = (opt_dir / "ablations" / acct_sub) if acct_sub else (opt_dir / "ablations")
        tasks = []
        for base_algo, abl_name, kw in ablation_configs:
            if selected_abls is not None and abl_name not in selected_abls:
                continue
            if not cli_seeds_explicit and isinstance(run_specs, dict) and abl_name in run_specs:
                cur_seeds = tuple(int(s) for s in run_specs[abl_name])
            else:
                cur_seeds = abl_seeds
            for s in cur_seeds:
                tasks.append(
                    {
                        "project_root": str(project_root),
                        "algorithm": base_algo,
                        "seed": s,
                        "max_nfe": args.max_nfe,
                        "objective_mode": "robustness",
                        "attack_aware": False,
                        "opt_images": splits["opt_images"],
                        "val_images": splits["val_images"],
                        "test_images": splits["test_images"],
                        "stage": "ablation",
                        "backend": args.backend,
                        "checkpoint_freq": args.checkpoint_freq,
                        "account_id": acct_sub or "local",
                        "code_version": code_version,
                        "algo_kwargs": kw,
                    }
                )
        ckpt_dir = local_abl_root / "checkpoints"
        _run_parallel_tasks(tasks, args.workers, logger, ckpt_dir=ckpt_dir, drive_sync_ckpt_dir=drive_ckpt)
        all_abl = _load_all_checkpoints(ckpt_dir)
        _save_bundle(all_abl, local_abl_root, "ablations")
        if drive_abl_res is not None:
            _save_bundle(all_abl, drive_abl_res, "ablations")

    elif args.stage == "fusion":
        val_imgs = _load_split_images(project_root, splits["val_images"])
        w_bin = generate_binary_watermark((64, 64), seed=42)
        payload = prepare_watermark_payload(w_bin, subband_shape=val_imgs[0][2].subbands["LL"].shape, scale=255.0)
        alpha_configs: dict[str, np.ndarray] = {
            "baseline_uniform_0.010": np.array([0.010, 0.010, 0.010, 0.010]),
            "baseline_two_tier": np.array([0.005, 0.015, 0.015, 0.015]),
        }
        exec_log_path = opt_dir / "stage2_execution_log.csv"
        full_runs_path = exec_log_path if exec_log_path.is_file() else (opt_dir / "full" / "full_runs.csv")
        if full_runs_path.is_file():
            df_full = pd.read_csv(full_runs_path)
            for algo_name in ("CMA-ES", "PSO", "SFC-LSHADE", "L-SHADE", "C-MOEA/D-L2", "MOEA/D", "DE", "SS-CLPSO"):
                sub = df_full[df_full["algorithm"] == algo_name]
                if not sub.empty:
                    alpha_configs[f"mean_{algo_name}"] = sub[["alpha_LL", "alpha_LH", "alpha_HL", "alpha_HH"]].mean().to_numpy()
        fusion_df = run_decoder_fusion_comparison(project_root, val_imgs, payload, alpha_configs, opt_dir)
        logger.info("Saved decoder_fusion_comparison.csv on val_images (%d rows)", len(fusion_df))

    elif args.stage == "analyze":
        runs_df = pd.read_csv(opt_dir / "full" / "full_runs.csv")
        conv_df = pd.read_csv(opt_dir / "full" / "full_convergence.csv")
        att_df = pd.read_csv(opt_dir / "full" / "full_per_attack.csv")
        par_path = opt_dir / "full" / "full_pareto.csv"
        par_df = pd.read_csv(par_path) if par_path.is_file() else pd.DataFrame()

        runs_df.to_csv(opt_dir / "algorithm_performance.csv", index=False)
        conv_df.to_csv(opt_dir / "convergence_data.csv", index=False)

        agg_df = summarize_optimization_runs(runs_df.to_dict("records"))
        ranking_df = compute_candidate_selection_scores(agg_df)
        ranking_df.to_csv(opt_dir / "algorithm_ranking.csv", index=False)

        friedman_obj, stat_obj_df = run_statistical_comparison(
            runs_df, metric_col="best_objective", reference_algo="SFC-LSHADE"
        )
        stat_obj_df["metric"] = "best_objective"
        friedman_att, stat_att_df = run_statistical_comparison(
            runs_df, metric_col="test_pnc_attack_mean", reference_algo="SFC-LSHADE"
        )
        stat_att_df["metric"] = "test_pnc_attack_mean"
        stat_all = pd.concat([stat_obj_df, stat_att_df], ignore_index=True)
        stat_all.to_csv(opt_dir / "statistical_analysis.csv", index=False)

        with (opt_dir / "friedman_summary.json").open("w", encoding="utf-8") as f:
            json.dump({"best_objective": friedman_obj, "test_pnc_attack_mean": friedman_att}, f, indent=2)

        figs = generate_optimization_dashboard(
            runs_df, conv_df, att_df, par_df, ranking_df, stat_all, opt_dir / "figures"
        )
        logger.info("Analysis complete; generated %d figures.", len(figs))

    elif args.stage == "round1_report":
        ckpt_dirs = [
            opt_dir / "full" / "checkpoints",
            opt_dir / "full" / "account_1" / "checkpoints",
            opt_dir / "full" / "account_2" / "checkpoints",
        ]
        if args.extra_ckpt_dirs:
            ckpt_dirs.extend(Path(p) for p in args.extra_ckpt_dirs)

        all_records: list[dict[str, object]] = []
        seen_keys: set[tuple[str, int, int]] = set()
        w_bin = generate_binary_watermark((64, 64), seed=42)
        first_img = load_grayscale_image(img_paths[0])
        sub_shape = (first_img.shape[0] // 2, first_img.shape[1] // 2)
        payload = prepare_watermark_payload(w_bin, subband_shape=sub_shape, scale=255.0)
        del first_img

        raw_items: list[dict[str, object]] = []
        for cdir in ckpt_dirs:
            for item in _load_all_checkpoints(cdir):
                s = dict(item["summary"])  # type: ignore[arg-type]
                key = (str(s["algorithm"]), int(s["seed"]), int(s["max_nfe"]))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                raw_items.append(item)

        work_args = [(item, project_root, splits, payload, bool(args.recompute_eval)) for item in raw_items]
        n_w = min(max(1, int(args.workers)), max(1, len(work_args)))
        if n_w > 1 and len(work_args) > 1:
            ctx = multiprocessing.get_context("spawn")
            ordered: list[dict[str, object] | None] = [None] * len(work_args)
            with ProcessPoolExecutor(max_workers=n_w, mp_context=ctx) as ex:
                futs = {ex.submit(_round1_backfill_worker, wa): idx_i for idx_i, wa in enumerate(work_args)}
                for done_cnt, fut in enumerate(as_completed(futs), 1):
                    ordered[futs[fut]] = fut.result()
                    if done_cnt % 5 == 0 or done_cnt == len(work_args):
                        logger.info("Processed Round 1 report item %d/%d", done_cnt, len(work_args))
            all_records = [r for r in ordered if r is not None]
        else:
            for idx_i, wa in enumerate(work_args, 1):
                all_records.append(_round1_backfill_worker(wa))
                if idx_i % 5 == 0 or idx_i == len(work_args):
                    logger.info("Processed Round 1 report item %d/%d", idx_i, len(work_args))

        if not all_records:
            logger.warning("No completed checkpoints found for round1_report.")
        else:
            runs_df = pd.DataFrame([r["summary"] for r in all_records])
            conv_df = pd.DataFrame([c for r in all_records for c in r.get("convergence", [])])  # type: ignore[misc]
            att_rows = [a for r in all_records for a in r.get("per_attack_val", [])] + [  # type: ignore[misc]
                a for r in all_records for a in r.get("per_attack_test", [])  # type: ignore[misc]
            ]
            att_df = pd.DataFrame(att_rows)
            par_df = pd.DataFrame([p for r in all_records for p in r.get("pareto", [])])  # type: ignore[misc]

            atomic_write_csv(opt_dir / "stage2_execution_log.csv", runs_df)
            atomic_write_csv(opt_dir / "stage2_convergence.csv", conv_df)
            atomic_write_csv(opt_dir / "stage2_attack_results.csv", att_df)

            # Single-objective vs Multi-objective separate comparison tables
            single_df = runs_df[runs_df["algorithm"] != "C-MOEA/D-L2"].copy()
            agg_cols = [
                c
                for c in (
                    "best_objective",
                    "val_psnr_mean",
                    "val_ssim_mean",
                    "val_pnc_clean",
                    "val_pnc_attack_mean",
                    "val_pnc_attack_worst",
                    "val_ber_attack_mean",
                    "val_detection_rate",
                    "val_frr_clean",
                    "val_far_forged",
                    "test_psnr_mean",
                    "test_psnr_min",
                    "test_ssim_mean",
                    "test_ssim_min",
                    "test_pnc_clean",
                    "test_unc_clean",
                    "test_ber_clean",
                    "test_pnc_attack_mean",
                    "test_pnc_attack_worst",
                    "test_ber_attack_mean",
                    "test_pnc_geom_mean",
                    "test_detection_rate",
                    "test_frr_clean",
                    "test_far_forged",
                    "feasibility_rate",
                    "eval_to_first_feasible",
                    "wall_time_sec",
                )
                if c in single_df.columns
            ]
            comp_rows = []
            for algo_name, sub in single_df.groupby("algorithm", sort=False):
                row_c: dict[str, object] = {
                    "algorithm": algo_name,
                    "n_runs": len(sub),
                    "feasible_run_rate": float(sub["feasible_found"].mean()),
                    "mean_alpha_LL": float(sub["alpha_LL"].mean()),
                    "mean_alpha_LH": float(sub["alpha_LH"].mean()),
                    "mean_alpha_HL": float(sub["alpha_HL"].mean()),
                    "mean_alpha_HH": float(sub["alpha_HH"].mean()),
                }
                for m in agg_cols:
                    vals = sub[m].dropna().to_numpy(dtype=np.float64)
                    if len(vals) > 0:
                        row_c[f"{m}_mean"] = float(np.mean(vals))
                        row_c[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                        row_c[f"{m}_median"] = float(np.median(vals))
                comp_rows.append(row_c)
            atomic_write_csv(opt_dir / "stage2_algorithm_comparison.csv", pd.DataFrame(comp_rows))

            # Separate multi-objective Pareto summary
            mo_runs = runs_df[runs_df["algorithm"].isin(["C-MOEA/D-L2", "MOEA/D", "NSGA-II", "MOPSO"])].copy()
            if not mo_runs.empty:
                mo_summary = (
                    mo_runs.groupby("algorithm")
                    .agg(
                        n_runs=("seed", "count"),
                        pareto_size_mean=("pareto_size", "mean"),
                        hv_3d_mean=("hv_3d", "mean"),
                        hv_3d_std=("hv_3d", "std"),
                        hv_2d_mean=("hv_2d", "mean"),
                        pareto_spacing_mean=("pareto_spacing", "mean"),
                        feasibility_rate_mean=("feasibility_rate", "mean"),
                        knee_val_psnr_mean=("val_psnr_mean", "mean"),
                        knee_val_ssim_mean=("val_ssim_mean", "mean"),
                        knee_val_pnc_att_mean=("val_pnc_attack_mean", "mean"),
                        knee_test_pnc_att_mean=("test_pnc_attack_mean", "mean"),
                        wall_time_sec_mean=("wall_time_sec", "mean"),
                    )
                    .reset_index()
                )
                atomic_write_csv(opt_dir / "stage2_pareto_summary.csv", mo_summary)
            else:
                atomic_write_csv(opt_dir / "stage2_pareto_summary.csv", pd.DataFrame())
            logger.info("Generated Round 1 CSV deliverables from %d unique run checkpoints.", len(all_records))

    hashes_after = {p.name: _sha256_file(p) for p in img_paths}
    if hashes_before != hashes_after:
        raise RuntimeError("Dataset integrity check failed: raw files modified!")
    logger.info("Stage '%s' completed cleanly; data/ SHA-256 verified unchanged.", args.stage)


if __name__ == "__main__":
    main()
