"""Reproducible baseline experiment runner, FPP evaluation, and plot generation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import sys
import time
from collections.abc import Mapping
from pathlib import Path

# Ensure matplotlib uses a writable cache directory in sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
import pywt
import scipy
import seaborn as sns
import skimage

from src.dwt import SUBBAND_NAMES
from src.embedding import HostReference, embed_watermark, precompute_host_svd
from src.extraction import extract_watermark
from src.metrics import (
    clopper_pearson_ci,
    compute_ber,
    compute_pearson_nc,
    compute_psnr,
    compute_ssim,
    compute_uncentered_nc,
    wilson_ci,
)
from src.preprocessing import load_grayscale_image, save_watermarked_png
from src.watermark import (
    WatermarkPayload,
    generate_binary_watermark,
    prepare_watermark_payload,
)

UNIFORM_ALPHAS: tuple[float, ...] = (0.002, 0.003, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.050)
ISOLATED_ALPHAS: tuple[float, ...] = (0.003, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050)
MARGINAL_ALPHAS: tuple[float, ...] = (0.003, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030)
DETAIL_ONLY_ALPHAS: tuple[float, ...] = (0.005, 0.010, 0.015, 0.020, 0.025)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_dataset_hashes(image_paths: list[Path]) -> dict[str, str]:
    """Compute SHA-256 digests for all raw dataset image files."""
    return {p.name: sha256_file(p) for p in image_paths}


def evaluate_single_config(
    image_name: str,
    host_img: np.ndarray,
    host_ref: HostReference,
    payload: WatermarkPayload,
    alphas: Mapping[str, float],
    experiment_group: str,
    config_label: str,
    save_png_path: Path | None = None,
    data_root: Path | None = None,
) -> dict[str, object]:
    """Embed and extract on one image for a fixed alpha configuration and return all metrics."""
    emb = embed_watermark(host_img, payload, alphas, host_ref=host_ref)

    if save_png_path is not None:
        save_watermarked_png(emb.watermarked_u8, save_png_path, data_root=data_root)

    # Measure pixel clipping outside [0, 255] prior to uint8 quantization
    clipped_pixels = int(np.sum((emb.watermarked_float < 0.0) | (emb.watermarked_float > 255.0)))
    clip_fraction = clipped_pixels / float(host_img.size)

    # Float64 pre-quantization metrics
    psnr_float = compute_psnr(host_img, emb.watermarked_float)
    ssim_float = compute_ssim(host_img, emb.watermarked_float)
    ext_float = extract_watermark(
        emb.watermarked_float,
        emb.host_ref,
        emb.alphas,
        payload.v_we_t,
        w_shape=payload.w_bin.shape,
        block_size=payload.block_size,
    )
    pnc_float = compute_pearson_nc(payload.w_scaled, ext_float.fused_w255)
    unc_float = compute_uncentered_nc(payload.w_scaled, ext_float.fused_w255)
    ber_float = compute_ber(payload.w_bin, ext_float.extracted_bin)

    # uint8-quantized metrics (realistic 8-bit PNG storage)
    wm_u8_f64 = emb.watermarked_u8.astype(np.float64)
    psnr_u8 = compute_psnr(host_img, wm_u8_f64)
    ssim_u8 = compute_ssim(host_img, wm_u8_f64)
    ext_u8 = extract_watermark(
        wm_u8_f64,
        emb.host_ref,
        emb.alphas,
        payload.v_we_t,
        w_shape=payload.w_bin.shape,
        block_size=payload.block_size,
    )
    pnc_u8 = compute_pearson_nc(payload.w_scaled, ext_u8.fused_w255)
    unc_u8 = compute_uncentered_nc(payload.w_scaled, ext_u8.fused_w255)
    ber_u8 = compute_ber(payload.w_bin, ext_u8.extracted_bin)

    best_band_pnc_u8 = max(
        compute_pearson_nc(payload.w_scaled, w_band) for w_band in ext_u8.per_band_w255.values()
    )

    return {
        "experiment_group": experiment_group,
        "config_label": config_label,
        "image": image_name,
        "alpha_LL": emb.alphas["LL"],
        "alpha_LH": emb.alphas["LH"],
        "alpha_HL": emb.alphas["HL"],
        "alpha_HH": emb.alphas["HH"],
        "active_bands": "+".join(emb.active_bands),
        "psnr_float_db": psnr_float,
        "ssim_float": ssim_float,
        "pnc_float": pnc_float,
        "unc_float": unc_float,
        "ber_float": ber_float,
        "psnr_u8_db": psnr_u8,
        "ssim_u8": ssim_u8,
        "pnc_u8": pnc_u8,
        "unc_u8": unc_u8,
        "ber_u8": ber_u8,
        "best_band_pnc_u8": best_band_pnc_u8,
        "clip_fraction": clip_fraction,
        "embed_time_sec": emb.embed_time_sec,
        "extract_time_sec": ext_u8.extract_time_sec,
    }


def summarize_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Compute aggregate mean, std, min, and max statistics across pilot images."""
    metric_cols = [
        "psnr_u8_db",
        "ssim_u8",
        "pnc_u8",
        "unc_u8",
        "ber_u8",
        "psnr_float_db",
        "ssim_float",
        "ber_float",
        "clip_fraction",
        "embed_time_sec",
        "extract_time_sec",
    ]
    agg_spec = {col: ["mean", "std", "min", "max"] for col in metric_cols}
    grouped = df.groupby(group_cols, sort=False).agg(agg_spec)
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    return grouped.reset_index()


def run_fpp_evaluation(
    images: list[tuple[str, np.ndarray, HostReference]],
    payload: WatermarkPayload,
    baseline_alpha: float = 0.010,
    num_clustered_forged_keys: int = 50,
    threshold_pnc: float = 0.50,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run preliminary FPP verification with genuine, forged (clustered & unique), and negative controls."""
    alphas = {b: baseline_alpha for b in SUBBAND_NAMES}

    # Pre-generate 50 forged watermarks (shared across 20 images -> clustered trials)
    clustered_keys: list[tuple[int, WatermarkPayload]] = []
    for k_idx in range(num_clustered_forged_keys):
        seed_k = 1000 + k_idx
        fw_bin = generate_binary_watermark(shape=payload.w_bin.shape, seed=seed_k)
        f_payload = prepare_watermark_payload(fw_bin, subband_shape=payload.w_exp.shape, scale=payload.scale)
        clustered_keys.append((seed_k, f_payload))

    # Pre-embed watermarked images at baseline alpha
    watermarked_cache: list[tuple[str, np.ndarray, HostReference, np.ndarray]] = []
    for name, img, ref in images:
        emb = embed_watermark(img, payload, alphas, host_ref=ref)
        watermarked_cache.append((name, img, ref, emb.watermarked_u8.astype(np.float64)))

    records: list[dict[str, object]] = []
    n_imgs = len(watermarked_cache)

    for idx, (name, host_img, ref, wm_u8) in enumerate(watermarked_cache):
        # 1. Genuine extraction (true positive test)
        ext_pos = extract_watermark(
            wm_u8, ref, alphas, payload.v_we_t, w_shape=payload.w_bin.shape, block_size=payload.block_size
        )
        records.append(
            {
                "trial_type": "genuine",
                "image": name,
                "reference_image": name,
                "key_seed": 42,
                "pnc": compute_pearson_nc(payload.w_scaled, ext_pos.fused_w255),
                "unc": compute_uncentered_nc(payload.w_scaled, ext_pos.fused_w255),
                "ber": compute_ber(payload.w_bin, ext_pos.extracted_bin),
            }
        )

        # 2. Clustered forged keys (50 shared forged watermarks per image = 1000 trials)
        for seed_k, f_payload in clustered_keys:
            ext_f = extract_watermark(
                wm_u8, ref, alphas, f_payload.v_we_t, w_shape=payload.w_bin.shape, block_size=payload.block_size
            )
            records.append(
                {
                    "trial_type": "forged_clustered",
                    "image": name,
                    "reference_image": name,
                    "key_seed": seed_k,
                    "pnc": compute_pearson_nc(f_payload.w_scaled, ext_f.fused_w255),
                    "unc": compute_uncentered_nc(f_payload.w_scaled, ext_f.fused_w255),
                    "ber": compute_ber(f_payload.w_bin, ext_f.extracted_bin),
                }
            )

        # 3. Unique non-reused forged key (1 unique key per image = 20 independent-image trials)
        uniq_seed = 2000 + idx
        uw_bin = generate_binary_watermark(shape=payload.w_bin.shape, seed=uniq_seed)
        u_payload = prepare_watermark_payload(uw_bin, subband_shape=payload.w_exp.shape, scale=payload.scale)
        ext_u = extract_watermark(
            wm_u8, ref, alphas, u_payload.v_we_t, w_shape=payload.w_bin.shape, block_size=payload.block_size
        )
        records.append(
            {
                "trial_type": "forged_unique_per_image",
                "image": name,
                "reference_image": name,
                "key_seed": uniq_seed,
                "pnc": compute_pearson_nc(u_payload.w_scaled, ext_u.fused_w255),
                "unc": compute_uncentered_nc(u_payload.w_scaled, ext_u.fused_w255),
                "ber": compute_ber(u_payload.w_bin, ext_u.extracted_bin),
            }
        )

        # 4. Negative control: unwatermarked host image with genuine key
        ext_neg_same = extract_watermark(
            host_img, ref, alphas, payload.v_we_t, w_shape=payload.w_bin.shape, block_size=payload.block_size
        )
        records.append(
            {
                "trial_type": "neg_control_unwatermarked",
                "image": name,
                "reference_image": name,
                "key_seed": 42,
                "pnc": compute_pearson_nc(payload.w_scaled, ext_neg_same.fused_w255),
                "unc": compute_uncentered_nc(payload.w_scaled, ext_neg_same.fused_w255),
                "ber": compute_ber(payload.w_bin, ext_neg_same.extracted_bin),
            }
        )

        # 5. Negative control: cross-image mismatch (different watermarked image against host ref i)
        other_idx = (idx + 1) % n_imgs
        other_name, _, _, other_wm_u8 = watermarked_cache[other_idx]
        ext_cross = extract_watermark(
            other_wm_u8, ref, alphas, payload.v_we_t, w_shape=payload.w_bin.shape, block_size=payload.block_size
        )
        records.append(
            {
                "trial_type": "neg_control_cross_image",
                "image": other_name,
                "reference_image": name,
                "key_seed": 42,
                "pnc": compute_pearson_nc(payload.w_scaled, ext_cross.fused_w255),
                "unc": compute_uncentered_nc(payload.w_scaled, ext_cross.fused_w255),
                "ber": compute_ber(payload.w_bin, ext_cross.extracted_bin),
            }
        )

    fpp_df = pd.DataFrame(records)

    def summarize_fpp_subset(trial_type: str, positive_class: bool = False) -> dict[str, object]:
        sub = fpp_df[fpp_df["trial_type"] == trial_type]
        n = len(sub)
        accepted = int((sub["pnc"] >= threshold_pnc).sum())
        if positive_class:
            err_count = n - accepted
            rate_name = "FRR"
        else:
            err_count = accepted
            rate_name = "FAR"
        cp_lo, cp_hi = clopper_pearson_ci(err_count, n)
        w_lo, w_hi = wilson_ci(err_count, n)
        return {
            "n_trials": n,
            "accepted_at_threshold": accepted,
            rate_name: err_count / n,
            f"{rate_name}_clopper_pearson_95ci": [cp_lo, cp_hi],
            f"{rate_name}_wilson_95ci": [w_lo, w_hi],
            "pnc_min": float(sub["pnc"].min()),
            "pnc_mean": float(sub["pnc"].mean()),
            "pnc_max": float(sub["pnc"].max()),
            "unc_max": float(sub["unc"].max()),
            "ber_min": float(sub["ber"].min()),
            "ber_mean": float(sub["ber"].mean()),
        }

    summary = {
        "baseline_alpha": baseline_alpha,
        "threshold_pnc": threshold_pnc,
        "independence_note": (
            "forged_clustered comprises 20 images x 50 shared forged keys = 1000 clustered trials, "
            "NOT 1000 statistically independent Bernoulli draws; nominal 95% CIs are shown alongside "
            "forged_unique_per_image (n=20) and cross-image negative controls."
        ),
        "genuine": summarize_fpp_subset("genuine", positive_class=True),
        "forged_clustered": summarize_fpp_subset("forged_clustered", positive_class=False),
        "forged_unique_per_image": summarize_fpp_subset("forged_unique_per_image", positive_class=False),
        "neg_control_unwatermarked": summarize_fpp_subset("neg_control_unwatermarked", positive_class=False),
        "neg_control_cross_image": summarize_fpp_subset("neg_control_cross_image", positive_class=False),
    }
    return fpp_df, summary


def generate_plots(
    uniform_df: pd.DataFrame,
    indep_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    fpp_df: pd.DataFrame,
    figures_dir: Path,
    threshold_pnc: float = 0.50,
) -> list[Path]:
    """Generate publication-quality diagnostic plots for baseline experiments."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[Path] = []

    # 1. Uniform alpha vs PSNR, SSIM, NC, BER
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    u_sum = uniform_df.groupby("alpha_LL").agg(
        psnr_mean=("psnr_u8_db", "mean"),
        psnr_std=("psnr_u8_db", "std"),
        ssim_mean=("ssim_u8", "mean"),
        ssim_std=("ssim_u8", "std"),
        pnc_mean=("pnc_u8", "mean"),
        pnc_std=("pnc_u8", "std"),
        unc_mean=("unc_u8", "mean"),
        ber_mean=("ber_u8", "mean"),
        ber_std=("ber_u8", "std"),
    ).reset_index()

    x = u_sum["alpha_LL"].to_numpy()
    axes[0, 0].errorbar(x, u_sum["psnr_mean"], yerr=u_sum["psnr_std"], marker="o", capsize=3)
    axes[0, 0].axhline(38.0, color="red", linestyle="--", linewidth=1, label="Feasibility floor (38 dB)")
    axes[0, 0].set_title("Uniform 4-Band Alpha vs. PSNR (uint8)")
    axes[0, 0].set_xlabel("Scaling Factor (alpha)")
    axes[0, 0].set_ylabel("PSNR (dB)")
    axes[0, 0].legend()

    axes[0, 1].errorbar(x, u_sum["ssim_mean"], yerr=u_sum["ssim_std"], marker="o", capsize=3, color="tab:green")
    axes[0, 1].axhline(0.90, color="red", linestyle="--", linewidth=1, label="Feasibility floor (0.90)")
    axes[0, 1].set_title("Uniform 4-Band Alpha vs. SSIM (uint8)")
    axes[0, 1].set_xlabel("Scaling Factor (alpha)")
    axes[0, 1].set_ylabel("SSIM")
    axes[0, 1].legend()

    axes[1, 0].errorbar(x, u_sum["pnc_mean"], yerr=u_sum["pnc_std"], marker="o", capsize=3, label="Pearson NC")
    axes[1, 0].plot(x, u_sum["unc_mean"], marker="s", linestyle="--", label="Uncentered NC")
    axes[1, 0].set_title("Uniform 4-Band Alpha vs. Watermark NC")
    axes[1, 0].set_xlabel("Scaling Factor (alpha)")
    axes[1, 0].set_ylabel("Normalized Correlation")
    axes[1, 0].set_ylim(0.94, 1.005)
    axes[1, 0].legend()

    axes[1, 1].errorbar(x, u_sum["ber_mean"], yerr=u_sum["ber_std"], marker="o", capsize=3, color="tab:orange")
    axes[1, 1].set_title("Uniform 4-Band Alpha vs. Bit Error Rate (BER)")
    axes[1, 1].set_xlabel("Scaling Factor (alpha)")
    axes[1, 1].set_ylabel("BER")

    fig.suptitle("Fixed-Alpha Uniform 4-Band DWT-SVD Baseline (20 ChestX-ray14 Pilot Images)", fontsize=13)
    fig.tight_layout()
    p1 = figures_dir / "uniform_alpha_curves.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    created.append(p1)

    # 2. Isolated single-band comparison (LL, LH, HL, HH)
    iso = indep_df[indep_df["experiment_group"] == "isolated_single_band"].copy()
    iso["varied_alpha"] = iso[["alpha_LL", "alpha_LH", "alpha_HL", "alpha_HH"]].max(axis=1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for band in SUBBAND_NAMES:
        sub = iso[iso["active_bands"] == band].groupby("varied_alpha").mean(numeric_only=True).reset_index()
        axes[0, 0].plot(sub["varied_alpha"], sub["psnr_u8_db"], marker="o", label=band)
        axes[0, 1].plot(sub["varied_alpha"], sub["ssim_u8"], marker="o", label=band)
        axes[1, 0].plot(sub["varied_alpha"], sub["pnc_u8"], marker="o", label=band)
        axes[1, 1].plot(sub["varied_alpha"], sub["ber_u8"], marker="o", label=band)

    axes[0, 0].set_title("Isolated Sub-Band Sweep: PSNR (uint8)")
    axes[0, 0].set_xlabel("alpha_k")
    axes[0, 0].set_ylabel("PSNR (dB)")
    axes[0, 0].legend()

    axes[0, 1].set_title("Isolated Sub-Band Sweep: SSIM (uint8)")
    axes[0, 1].set_xlabel("alpha_k")
    axes[0, 1].set_ylabel("SSIM")
    axes[0, 1].legend()

    axes[1, 0].set_title("Isolated Sub-Band Sweep: Pearson NC")
    axes[1, 0].set_xlabel("alpha_k")
    axes[1, 0].set_ylabel("Pearson NC")
    axes[1, 0].legend()

    axes[1, 1].set_title("Isolated Sub-Band Sweep: BER")
    axes[1, 1].set_xlabel("alpha_k")
    axes[1, 1].set_ylabel("BER")
    axes[1, 1].legend()

    fig.suptitle("Independent Single Sub-Band Sensitivity (LL vs LH vs HL vs HH)", fontsize=13)
    fig.tight_layout()
    p2 = figures_dir / "subband_independent_comparison.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    created.append(p2)

    # 3. Marginal perturbation around 0.010 + Detail-only vs All-4 comparison
    marg = indep_df[indep_df["experiment_group"] == "marginal_around_0.010"].copy()
    marg["varied_band"] = marg["config_label"].str.extract(r"marginal_([A-Z]{2})_")[0]
    marg["varied_alpha"] = marg["config_label"].str.extract(r"_([0-9.]+)$")[0].astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for band in SUBBAND_NAMES:
        sub = marg[marg["varied_band"] == band].groupby("varied_alpha").mean(numeric_only=True).reset_index()
        axes[0].plot(sub["varied_alpha"], sub["ssim_u8"], marker="o", label=f"Vary {band} (others=0.010)")
    axes[0].axhline(0.90, color="red", linestyle="--", linewidth=1, label="SSIM floor (0.90)")
    axes[0].set_title("Marginal SSIM Sensitivity Around alpha=0.010")
    axes[0].set_xlabel("Varied Sub-Band alpha")
    axes[0].set_ylabel("Mean SSIM (uint8)")
    axes[0].legend()

    det = ablation_df[ablation_df["experiment_group"] == "detail_only"].groupby("alpha_LH").mean(numeric_only=True).reset_index()
    u_match = u_sum[u_sum["alpha_LL"].isin(DETAIL_ONLY_ALPHAS)]
    axes[1].plot(u_match["alpha_LL"], u_match["psnr_mean"], marker="o", label="All-4 (LL+LH+HL+HH)")
    axes[1].plot(det["alpha_LH"], det["psnr_u8_db"], marker="s", label="Detail-only (LH+HL+HH)")
    axes[1].axhline(38.0, color="red", linestyle="--", linewidth=1, label="PSNR floor (38 dB)")
    axes[1].set_title("All-4 vs. Detail-Only PSNR Comparison")
    axes[1].set_xlabel("Sub-Band alpha")
    axes[1].set_ylabel("Mean PSNR (dB)")
    axes[1].legend()

    fig.tight_layout()
    p3 = figures_dir / "marginal_and_detail_comparison.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    created.append(p3)

    # 4. FPP correlation distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    order = [
        "genuine",
        "forged_clustered",
        "forged_unique_per_image",
        "neg_control_unwatermarked",
        "neg_control_cross_image",
    ]
    labels_map = {
        "genuine": "Genuine Key\n(n=20)",
        "forged_clustered": "Forged Clustered\n(n=1000)",
        "forged_unique_per_image": "Forged Unique\n(n=20)",
        "neg_control_unwatermarked": "Unwatermarked\n(n=20)",
        "neg_control_cross_image": "Cross-Image\n(n=20)",
    }
    plot_df = fpp_df[fpp_df["trial_type"].isin(order)].copy()
    plot_df["label"] = plot_df["trial_type"].map(labels_map)
    sns.boxplot(
        data=plot_df,
        x="label",
        y="pnc",
        order=[labels_map[k] for k in order],
        ax=ax,
        color="lightblue",
    )
    ax.axhline(threshold_pnc, color="red", linestyle="--", linewidth=1.5, label=f"Threshold tau = {threshold_pnc}")
    ax.set_title("Preliminary FPP Verification (Uniform alpha = 0.010)")
    ax.set_xlabel("Trial Category")
    ax.set_ylabel("Pearson Normalized Correlation (pNC)")
    ax.legend()
    fig.tight_layout()
    p4 = figures_dir / "fpp_correlation_distribution.png"
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    created.append(p4)

    return created


def run_all_baseline_experiments(
    project_root: Path,
    seed: int = 42,
    save_watermarked_images: bool = True,
) -> dict[str, object]:
    """Execute the full fixed-alpha baseline suite, FPP checks, and reporting outputs."""
    data_dir = project_root / "data" / "chestxray14" / "images"
    data_root = project_root / "data"
    results_dir = project_root / "results"
    baseline_dir = results_dir / "baseline"
    figures_dir = results_dir / "figures"
    logs_dir = results_dir / "logs"
    wm_img_dir = baseline_dir / "watermarked_images"

    for d in (baseline_dir, figures_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    log_path = logs_dir / "baseline_run.log"
    logger = logging.getLogger("baseline_runner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(sh)

    t0 = time.perf_counter()
    image_paths = sorted(data_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No PNG images found under {data_dir}")

    hashes_before = snapshot_dataset_hashes(image_paths)
    logger.info("Starting fixed-alpha DWT-SVD baseline on %d pilot images (seed=%d)", len(image_paths), seed)

    # Load images and precompute host DWT-SVD once per image (read-only)
    images: list[tuple[str, np.ndarray, HostReference]] = []
    precompute_times: list[float] = []
    for p in image_paths:
        img = load_grayscale_image(p)
        ts = time.perf_counter()
        ref = precompute_host_svd(img)
        precompute_times.append(time.perf_counter() - ts)
        images.append((p.name, img, ref))
        logger.info("Loaded %s shape=%s min=%.1f max=%.1f", p.name, img.shape, img.min(), img.max())

    subband_shape = images[0][2].subbands["LL"].shape
    w_bin = generate_binary_watermark(shape=(64, 64), seed=seed)
    payload = prepare_watermark_payload(w_bin, subband_shape=subband_shape, scale=255.0)
    logger.info(
        "Prepared watermark payload: w_bin=%s, w_exp=%s, block_size=%d, svd_rank=%d",
        payload.w_bin.shape,
        payload.w_exp.shape,
        payload.block_size,
        payload.svd_rank,
    )

    # 1. Uniform 4-band sweep
    uniform_rows: list[dict[str, object]] = []
    for alpha in UNIFORM_ALPHAS:
        cfg_label = f"uniform_{alpha:.3f}"
        alphas = {b: alpha for b in SUBBAND_NAMES}
        for name, img, ref in images:
            out_png = (wm_img_dir / cfg_label / name) if save_watermarked_images else None
            uniform_rows.append(
                evaluate_single_config(
                    name, img, ref, payload, alphas, "uniform_4band", cfg_label, out_png, data_root
                )
            )
    uniform_df = pd.DataFrame(uniform_rows)
    uniform_summary = summarize_group(uniform_df, ["config_label", "alpha_LL"])
    uniform_df.to_csv(baseline_dir / "uniform_4band_per_image.csv", index=False)
    uniform_summary.to_csv(baseline_dir / "uniform_4band_summary.csv", index=False)
    logger.info("Completed uniform 4-band sweep (%d runs)", len(uniform_df))

    # 2. Two-tier HVS baseline + Detail-only ablation
    ablation_rows: list[dict[str, object]] = []
    two_tier_alphas = {"LL": 0.005, "LH": 0.015, "HL": 0.015, "HH": 0.015}
    for name, img, ref in images:
        out_png = (wm_img_dir / "two_tier_0.005_0.015" / name) if save_watermarked_images else None
        ablation_rows.append(
            evaluate_single_config(
                name, img, ref, payload, two_tier_alphas, "two_tier_4band", "two_tier_0.005_0.015", out_png, data_root
            )
        )
    for alpha in DETAIL_ONLY_ALPHAS:
        cfg_label = f"detail_only_{alpha:.3f}"
        alphas = {"LL": 0.0, "LH": alpha, "HL": alpha, "HH": alpha}
        for name, img, ref in images:
            ablation_rows.append(
                evaluate_single_config(name, img, ref, payload, alphas, "detail_only", cfg_label, None, data_root)
            )
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_summary = summarize_group(
        ablation_df, ["experiment_group", "config_label", "alpha_LL", "alpha_LH", "alpha_HL", "alpha_HH"]
    )
    ablation_df.to_csv(baseline_dir / "subband_ablation_per_image.csv", index=False)
    ablation_summary.to_csv(baseline_dir / "subband_ablation_summary.csv", index=False)
    logger.info("Completed two-tier & detail-only ablations (%d runs)", len(ablation_df))

    # 3. Independent sub-band experiments (isolated single-band, marginal around 0.010, asymmetric corners)
    indep_rows: list[dict[str, object]] = []
    for band in SUBBAND_NAMES:
        for alpha in ISOLATED_ALPHAS:
            alphas = {b: (alpha if b == band else 0.0) for b in SUBBAND_NAMES}
            cfg_label = f"isolated_{band}_{alpha:.3f}"
            for name, img, ref in images:
                indep_rows.append(
                    evaluate_single_config(
                        name, img, ref, payload, alphas, "isolated_single_band", cfg_label, None, data_root
                    )
                )

    for band in SUBBAND_NAMES:
        for alpha in MARGINAL_ALPHAS:
            alphas = {b: (alpha if b == band else 0.010) for b in SUBBAND_NAMES}
            cfg_label = f"marginal_{band}_{alpha:.3f}"
            for name, img, ref in images:
                indep_rows.append(
                    evaluate_single_config(
                        name, img, ref, payload, alphas, "marginal_around_0.010", cfg_label, None, data_root
                    )
                )

    corner_configs = [
        ("corner_LL0.015_detail0.025", {"LL": 0.015, "LH": 0.025, "HL": 0.025, "HH": 0.025}),
        ("corner_LL0.003_detail0.025", {"LL": 0.003, "LH": 0.025, "HL": 0.025, "HH": 0.025}),
        ("corner_LL0.015_detail0.003", {"LL": 0.015, "LH": 0.003, "HL": 0.003, "HH": 0.003}),
    ]
    for cfg_label, alphas in corner_configs:
        for name, img, ref in images:
            indep_rows.append(
                evaluate_single_config(
                    name, img, ref, payload, alphas, "asymmetric_corners", cfg_label, None, data_root
                )
            )

    indep_df = pd.DataFrame(indep_rows)
    indep_summary = summarize_group(
        indep_df, ["experiment_group", "config_label", "alpha_LL", "alpha_LH", "alpha_HL", "alpha_HH", "active_bands"]
    )
    indep_df.to_csv(baseline_dir / "independent_subband_per_image.csv", index=False)
    indep_summary.to_csv(baseline_dir / "independent_subband_summary.csv", index=False)
    logger.info("Completed independent sub-band experiments (%d runs)", len(indep_df))

    # 4. Preliminary FPP verification
    fpp_df, fpp_summary = run_fpp_evaluation(images, payload, baseline_alpha=0.010)
    fpp_df.to_csv(baseline_dir / "fpp_trials.csv", index=False)
    with (baseline_dir / "fpp_summary.json").open("w", encoding="utf-8") as f:
        json.dump(fpp_summary, f, indent=2)
    logger.info("Completed FPP evaluation (%d trial rows)", len(fpp_df))

    # 5. Plots
    plot_paths = generate_plots(uniform_df, indep_df, ablation_df, fpp_df, figures_dir)
    logger.info("Generated %d plots in %s", len(plot_paths), figures_dir)

    # 6. Verify dataset integrity (hashes unchanged)
    hashes_after = snapshot_dataset_hashes(image_paths)
    dataset_unmodified = hashes_before == hashes_after
    if not dataset_unmodified:
        raise RuntimeError("Dataset SHA-256 mismatch detected after experiments!")

    total_time = time.perf_counter() - t0
    config_record = {
        "seed": seed,
        "num_pilot_images": len(images),
        "image_shape": list(images[0][1].shape),
        "watermark_shape": list(payload.w_bin.shape),
        "watermark_scale": payload.scale,
        "kronecker_block_size": payload.block_size,
        "watermark_svd_rank": payload.svd_rank,
        "uniform_alphas": list(UNIFORM_ALPHAS),
        "isolated_alphas": list(ISOLATED_ALPHAS),
        "marginal_alphas": list(MARGINAL_ALPHAS),
        "detail_only_alphas": list(DETAIL_ONLY_ALPHAS),
        "two_tier_alphas": two_tier_alphas,
        "asymmetric_corners": {k: v for k, v in corner_configs},
        "mean_host_dwt_svd_precompute_sec": float(np.mean(precompute_times)),
        "total_runtime_sec": total_time,
        "dataset_sha256_verified_unchanged": dataset_unmodified,
        "software_versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "PyWavelets": pywt.__version__,
            "scikit-image": skimage.__version__,
            "pillow": PIL.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
        },
        "dataset_sha256": hashes_before,
    }
    with (baseline_dir / "experiment_config.json").open("w", encoding="utf-8") as f:
        json.dump(config_record, f, indent=2)

    logger.info("Finished all baseline experiments cleanly in %.2fs", total_time)
    return {
        "config": config_record,
        "uniform_summary": uniform_summary,
        "ablation_summary": ablation_summary,
        "indep_summary": indep_summary,
        "fpp_summary": fpp_summary,
        "plots": [str(p) for p in plot_paths],
    }
