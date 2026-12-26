"""Post-hoc comparison of four fusion weight formulations on development images ONLY.

Compares on `val_images` (`results/optimization/patient_splits.json`) using the exact
frozen `pso_alpha` embeddings (`configs/final_evaluation_frozen.json`), 20 genuine keys,
and `FINAL_EVAL_ATTACKS` (+ clean):
  1. alpha^2 * Fisher (current)
  2. Fisher only
  3. alpha^2 only
  4. alpha^2 / estimated noise variance, computed blindly (simplified MRC baseline)

Evaluates both centered and uncentered variants (note: pNC and detection are identical
between centered and uncentered; centering only affects BER).
Does NOT modify `configs/final_evaluation_frozen.json`, `results/final_evaluation/`, or `data/`.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from src.attacks import apply_attack
from src.decoder_fusion import _band_bimodal_fisher_score, fuse_per_band_batch
from src.dwt import SUBBAND_NAMES
from src.embedding import precompute_host_svd
from src.final_evaluation import (
    FINAL_EVAL_ATTACKS,
    _build_key_spatial_basis,
    _fast_extract_per_band,
    _precompute_patient_bases,
    build_final_key_suite,
    parse_chestxray14_patient_id,
)
from src.metrics import compute_ber, compute_pearson_nc
from src.optimization.checkpointing import atomic_write_csv, atomic_write_json
from src.optimization.constraints import alpha_vec_to_dict
from src.optimization.objective import _fast_haar_dwt2_u8
from src.preprocessing import load_grayscale_image

METHODS: tuple[str, ...] = (
    "alpha_sq_fisher_centered",
    "fisher_only_centered",
    "alpha_sq_centered",
    "mrc_blind_centered",
    "alpha_sq_fisher_uncentered",
    "fisher_only_uncentered",
    "alpha_sq_uncentered",
    "mrc_blind_uncentered",
)


def _band_blind_noise_var_ext(w_band: np.ndarray) -> float:
    """Blindly estimate extracted-domain noise variance sigma_ext^2 = sigma_sub^2 / alpha^2.

    Uses the exact same 2-level Lloyd/Otsu split as `_band_bimodal_fisher_score` to separate
    the two watermark modes blindly and compute pooled within-cluster variance.
    """
    vals = np.asarray(w_band, dtype=np.float64).ravel()
    if vals.size == 0 or not np.all(np.isfinite(vals)):
        return float("inf")
    thresh = float(np.mean(vals))
    for _ in range(3):
        hi = vals[vals >= thresh]
        lo = vals[vals < thresh]
        if hi.size < 4 or lo.size < 4:
            return max(float(np.var(vals)), 1e-6)
        thresh = 0.5 * (float(np.mean(hi)) + float(np.mean(lo)))
    hi = vals[vals >= thresh]
    lo = vals[vals < thresh]
    if hi.size < 4 or lo.size < 4:
        return max(float(np.var(vals)), 1e-6)
    pooled_var = float((hi.size * np.var(hi) + lo.size * np.var(lo)) / vals.size)
    return max(pooled_var, 1e-6)


def fuse_four_schemes(
    per_band_w255: dict[str, np.ndarray],
    alpha_vec: np.ndarray,
    binary_threshold: float = 127.5,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute centered and uncentered fusions for all 4 weighting schemes on one extraction."""
    arrays = [np.asarray(per_band_w255[b], dtype=np.float64) for b in SUBBAND_NAMES]
    stack = np.stack(arrays, axis=0)
    centered_stack = np.stack(
        [stack[idx] + (binary_threshold - float(np.mean(stack[idx]))) for idx in range(4)],
        axis=0,
    )

    alpha_sq = alpha_vec**2
    alpha_sq_norm = alpha_sq / np.sum(alpha_sq)

    fisher_scores = np.array([_band_bimodal_fisher_score(arr) for arr in arrays], dtype=np.float64)
    raw_alpha_fisher = alpha_sq * (fisher_scores + 1e-3)
    w_alpha_fisher = alpha_sq_norm if np.sum(raw_alpha_fisher) <= 0.0 else raw_alpha_fisher / np.sum(raw_alpha_fisher)

    raw_fisher = fisher_scores + 1e-3
    w_fisher_only = np.full(4, 0.25) if np.sum(raw_fisher) <= 0.0 else raw_fisher / np.sum(raw_fisher)

    # Simplified blind MRC: subband noise var = alpha_k^2 * var_ext_k => alpha_k^2 / var_sub_k = 1 / var_ext_k
    var_ext = np.array([_band_blind_noise_var_ext(arr) for arr in arrays], dtype=np.float64)
    var_sub = alpha_sq * var_ext
    raw_mrc = np.where(np.isfinite(var_sub) & (var_sub > 0.0), alpha_sq / var_sub, 0.0)
    w_mrc = alpha_sq_norm if np.sum(raw_mrc) <= 0.0 else raw_mrc / np.sum(raw_mrc)

    weights_by_scheme = {
        "alpha_sq_fisher": w_alpha_fisher,
        "fisher_only": w_fisher_only,
        "alpha_sq": alpha_sq_norm,
        "mrc_blind": w_mrc,
    }

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for scheme, w_arr in weights_by_scheme.items():
        fused_c = np.tensordot(w_arr, centered_stack, axes=(0, 0))
        bin_c = (fused_c > binary_threshold).astype(np.float64)
        out[f"{scheme}_centered"] = (fused_c, bin_c, w_arr)

        fused_u = np.tensordot(w_arr, stack, axes=(0, 0))
        bin_u = (fused_u > binary_threshold).astype(np.float64)
        out[f"{scheme}_uncentered"] = (fused_u, bin_u, w_arr)
    return out


def _evaluate_dev_image(args: tuple[int, Path, list[float], int, float]) -> dict[str, Any]:
    pid, img_path, pso_alpha_list, attack_seed, threshold_pnc = args
    t0 = time.perf_counter()
    a_vec = np.asarray(pso_alpha_list, dtype=np.float64)
    a_dict = alpha_vec_to_dict(a_vec)

    host_img = load_grayscale_image(img_path)
    host_f64 = np.asarray(host_img, dtype=np.float64)
    host_u8 = np.clip(np.rint(host_img), 0.0, 255.0).astype(np.uint8)
    host_ref = precompute_host_svd(host_img)

    genuine_keys, _ = build_final_key_suite()
    l_mats, gen_projs, _ = _precompute_patient_bases(host_ref, genuine_keys, [])
    conditions: list[tuple[str, Any]] = [("clean", None), *[(s.name, s) for s in FINAL_EVAL_ATTACKS]]

    rows: list[dict[str, Any]] = []
    parity_checked = False

    for k_idx, kproj in enumerate(gen_projs):
        kspec = kproj.spec
        d_stack = _build_key_spatial_basis(host_ref, kspec.payload)
        wm_f64 = host_f64 + np.tensordot(a_vec, d_stack, axes=(0, 0))
        wm_u8 = np.clip(np.round(wm_f64), 0.0, 255.0).astype(np.uint8)

        for cond_idx, (cond_name, spec) in enumerate(conditions):
            if spec is None:
                att_u8 = wm_u8
                family = "clean"
                split = "clean"
            else:
                seed_local = int(attack_seed + pid * 1000 + k_idx * 37 + cond_idx)
                att_u8, _ = apply_attack(wm_u8, spec, host_u8=host_u8, seed=seed_local)
                family = spec.family
                split = spec.split

            subbands = _fast_haar_dwt2_u8(att_u8)
            per_band = _fast_extract_per_band(subbands, l_mats, kproj, a_vec)
            fused_map = fuse_four_schemes(per_band, a_vec)

            if not parity_checked and cond_name in ("clean", "curve_jpeg_qf50"):
                ref_batch = fuse_per_band_batch(
                    per_band,
                    a_dict,
                    methods=("reliability_fisher_centered", "reliability_fisher", "alpha_sq"),
                )
                assert np.allclose(fused_map["alpha_sq_fisher_centered"][0], ref_batch["reliability_fisher_centered"][0], atol=1e-12)
                assert np.allclose(fused_map["alpha_sq_fisher_uncentered"][0], ref_batch["reliability_fisher"][0], atol=1e-12)
                assert np.allclose(fused_map["alpha_sq_uncentered"][0], ref_batch["alpha_sq"][0], atol=1e-12)
                if cond_name == "curve_jpeg_qf50":
                    parity_checked = True

            for method in METHODS:
                fused_w255, ext_bin, w_arr = fused_map[method]
                pnc = compute_pearson_nc(kspec.payload.w_scaled, fused_w255)
                ber = compute_ber(kspec.payload.w_bin, ext_bin)
                det = 1.0 if pnc >= threshold_pnc else 0.0
                rows.append(
                    {
                        "patient_id": int(pid),
                        "filename": img_path.name,
                        "key_id": kspec.key_id,
                        "balance_group": kspec.balance_group,
                        "attack_name": cond_name,
                        "attack_family": family,
                        "attack_split": split,
                        "method": method,
                        "pnc": float(pnc),
                        "ber": float(ber),
                        "detected": float(det),
                        "w_LL": float(w_arr[0]),
                        "w_LH": float(w_arr[1]),
                        "w_HL": float(w_arr[2]),
                        "w_HH": float(w_arr[3]),
                    }
                )

    return {
        "patient_id": int(pid),
        "filename": img_path.name,
        "elapsed_sec": time.perf_counter() - t0,
        "rows": rows,
    }


def main() -> None:
    t_start = time.perf_counter()
    frozen_cfg = json.loads(Path("configs/final_evaluation_frozen.json").read_text())
    splits = json.loads(Path("results/optimization/patient_splits.json").read_text())

    pso_alpha = [float(x) for x in frozen_cfg["alphas"]["pso_alpha"]]
    attack_seed = int(frozen_cfg["attack_seed"])
    threshold_pnc = float(frozen_cfg["threshold_pnc"])
    val_images = list(splits["val_images"])

    out_dir = Path("results/optimization/fusion_weight_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path("data/chestxray14/images")

    tasks = [
        (parse_chestxray14_patient_id(fname), img_dir / fname, pso_alpha, attack_seed, threshold_pnc)
        for fname in val_images
    ]

    outputs: list[dict[str, Any]] = []
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(4, len(tasks)), mp_context=mp_ctx) as ex:
        futs = {ex.submit(_evaluate_dev_image, t): t[0] for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            outputs.append(res)
            print(
                f"Finished patient={res['patient_id']:08d} ({res['filename']}) in {res['elapsed_sec']:.2f}s",
                flush=True,
            )

    raw_df = pd.DataFrame([r for out in outputs for r in out["rows"]])

    # Per-attack summary across the 4 development images x 20 genuine keys = 80 observations per attack
    per_attack_df = (
        raw_df.groupby(["method", "attack_name", "attack_family", "attack_split"], as_index=False)
        .agg(
            n_obs=("pnc", "count"),
            pnc_mean=("pnc", "mean"),
            ber_mean=("ber", "mean"),
            detection_rate=("detected", "mean"),
            w_LL_mean=("w_LL", "mean"),
            w_LH_mean=("w_LH", "mean"),
            w_HL_mean=("w_HL", "mean"),
            w_HH_mean=("w_HH", "mean"),
        )
    )

    # Overall attacked summary (excluding clean) and clean summary
    att_only = raw_df[raw_df["attack_name"] != "clean"]
    overall_att = (
        att_only.groupby("method", as_index=False)
        .agg(
            n_obs=("pnc", "count"),
            pnc_attack_mean=("pnc", "mean"),
            ber_attack_mean=("ber", "mean"),
            detection_attack_mean=("detected", "mean"),
        )
    )
    clean_only = raw_df[raw_df["attack_name"] == "clean"]
    overall_clean = (
        clean_only.groupby("method", as_index=False)
        .agg(
            pnc_clean_mean=("pnc", "mean"),
            ber_clean_mean=("ber", "mean"),
            detection_clean_mean=("detected", "mean"),
        )
    )
    overall_df = overall_att.merge(overall_clean, on="method")

    # Patient-level summary across the 4 development patients (attacked only)
    patient_df = (
        att_only.groupby(["patient_id", "filename", "method"], as_index=False)
        .agg(
            n_obs=("pnc", "count"),
            pnc_mean=("pnc", "mean"),
            ber_mean=("ber", "mean"),
            detection_rate=("detected", "mean"),
        )
    )

    atomic_write_csv(out_dir / "dev_per_attack_summary.csv", per_attack_df)
    atomic_write_csv(out_dir / "dev_overall_summary.csv", overall_df)
    atomic_write_csv(out_dir / "dev_patient_summary.csv", patient_df)
    atomic_write_json(
        out_dir / "experiment_metadata.json",
        {
            "partition": "val_images (development images only)",
            "dev_images": val_images,
            "pso_alpha": pso_alpha,
            "n_genuine_keys": 20,
            "n_conditions": len(FINAL_EVAL_ATTACKS) + 1,
            "threshold_pnc": threshold_pnc,
            "attack_seed": attack_seed,
            "wall_time_sec": time.perf_counter() - t_start,
            "methods": list(METHODS),
        },
    )
    print(f"\nCompleted all {len(val_images)} development images in {time.perf_counter() - t_start:.2f}s")
    print("\n=== OVERALL SUMMARY (Development Images: val_images) ===")
    print(overall_df.to_string(index=False))


if __name__ == "__main__":
    main()
