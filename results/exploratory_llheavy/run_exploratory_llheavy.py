"""Exploratory post-hoc comparison of llheavy = [0.016, 0.0105, 0.0105, 0.0105] vs pso_alpha.

Does NOT modify frozen configs, original final_evaluation results, or data/.
"""

from __future__ import annotations

import argparse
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
from scipy.stats import wilcoxon

from src.decoder_fusion import FusionMethod
from src.final_evaluation import (
    FINAL_EVAL_ATTACKS,
    build_final_key_suite,
    evaluate_single_patient,
    parse_chestxray14_patient_id,
)
from src.optimization.checkpointing import atomic_write_csv, atomic_write_json
from src.optimization.comparison import (
    bootstrap_mean_ci,
    holm_bonferroni_correction,
    rank_biserial_correlation,
)

LLHEAVY_ALPHA = [0.016, 0.0105, 0.0105, 0.0105]
DECODERS: tuple[FusionMethod, ...] = ("equal_centered", "reliability_fisher_centered")


def _worker(args: tuple[int, Path, dict[str, list[float]], int, float]) -> dict[str, Any]:
    pid, img_path, alpha_configs, attack_seed, threshold_pnc = args
    genuine_keys, _ = build_final_key_suite()
    return evaluate_single_patient(
        patient_id=pid,
        image_path=img_path,
        alpha_configs=alpha_configs,
        decoder_methods=DECODERS,
        genuine_keys=genuine_keys,
        forged_keys=[],
        attacks=FINAL_EVAL_ATTACKS,
        attack_seed=attack_seed,
        threshold_pnc=threshold_pnc,
        forged_attack_subset=(),
    )


def _paired_stat_row(
    family: str,
    label: str,
    decoder: str,
    metric: str,
    x_llheavy: np.ndarray,
    y_pso: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    diff = np.asarray(x_llheavy, dtype=np.float64) - np.asarray(y_pso, dtype=np.float64)
    ci_lo, ci_hi = bootstrap_mean_ci(diff, n_boot=5000, seed=seed)
    x_lo, x_hi = bootstrap_mean_ci(x_llheavy, n_boot=5000, seed=seed)
    y_lo, y_hi = bootstrap_mean_ci(y_pso, n_boot=5000, seed=seed)
    if np.all(np.abs(diff) <= 1e-15):
        stat, p_raw = 0.0, 1.0
    else:
        res = wilcoxon(x_llheavy, y_pso, zero_method="wilcox", alternative="two-sided")
        stat, p_raw = float(res.statistic), float(res.pvalue)
    return {
        "family": family,
        "comparison": label,
        "decoder_method": decoder,
        "metric": metric,
        "n_patients": len(diff),
        "llheavy_mean": float(np.mean(x_llheavy)),
        "llheavy_std": float(np.std(x_llheavy, ddof=1)) if len(diff) > 1 else 0.0,
        "llheavy_ci95_low": float(x_lo),
        "llheavy_ci95_high": float(x_hi),
        "pso_mean": float(np.mean(y_pso)),
        "pso_std": float(np.std(y_pso, ddof=1)) if len(diff) > 1 else 0.0,
        "pso_ci95_low": float(y_lo),
        "pso_ci95_high": float(y_hi),
        "diff_mean_llheavy_minus_pso": float(np.mean(diff)),
        "diff_median": float(np.median(diff)),
        "diff_ci95_low": float(ci_lo),
        "diff_ci95_high": float(ci_hi),
        "wilcoxon_stat": stat,
        "p_raw": p_raw,
        "rank_biserial": float(rank_biserial_correlation(x_llheavy, y_pso)),
    }


def _summarize_and_save(
    outputs: list[dict[str, Any]],
    out_dir: Path,
    mode_label: str,
) -> dict[str, Any]:
    qual_df = pd.DataFrame([r for p in outputs for r in p["quality_rows"]])
    metric_df = pd.DataFrame([r for p in outputs for r in p["metric_rows"]])
    timing_df = pd.DataFrame(
        [
            {
                "patient_id": p["patient_id"],
                "filename": p["filename"],
                "precompute_time_sec": p["precompute_time_sec"],
                "total_patient_time_sec": p["total_patient_time_sec"],
            }
            for p in outputs
        ]
    )

    # 1. Patient-level image quality (averaged over 20 keys per patient)
    pat_qual = qual_df.groupby(["patient_id", "alpha_name"], as_index=False)[["psnr", "ssim"]].mean()

    # 2. Patient-level recovery (averaged over all 29 attacks & 20 keys per patient)
    att_only = metric_df[metric_df["attack_name"] != "clean"].copy()
    att_only["w_pnc"] = att_only["pnc_mean"] * att_only["n_keys"]
    att_only["w_ber"] = att_only["ber_mean"] * att_only["n_keys"]
    att_only["w_det"] = att_only["detection_rate"] * att_only["n_keys"]

    pat_att = (
        att_only.groupby(["patient_id", "alpha_name", "decoder_method"], as_index=False)
        .agg(n_obs=("n_keys", "sum"), s_pnc=("w_pnc", "sum"), s_ber=("w_ber", "sum"), s_det=("w_det", "sum"))
    )
    pat_att["pnc"] = pat_att["s_pnc"] / pat_att["n_obs"]
    pat_att["ber"] = pat_att["s_ber"] / pat_att["n_obs"]
    pat_att["detection_rate"] = pat_att["s_det"] / pat_att["n_obs"]

    # Clean subset per patient
    clean_only = metric_df[metric_df["attack_name"] == "clean"].copy()
    clean_only["w_pnc"] = clean_only["pnc_mean"] * clean_only["n_keys"]
    clean_only["w_ber"] = clean_only["ber_mean"] * clean_only["n_keys"]
    clean_only["w_det"] = clean_only["detection_rate"] * clean_only["n_keys"]
    pat_clean = (
        clean_only.groupby(["patient_id", "alpha_name", "decoder_method"], as_index=False)
        .agg(n_obs=("n_keys", "sum"), s_pnc=("w_pnc", "sum"), s_ber=("w_ber", "sum"), s_det=("w_det", "sum"))
    )
    pat_clean["pnc"] = pat_clean["s_pnc"] / pat_clean["n_obs"]
    pat_clean["ber"] = pat_clean["s_ber"] / pat_clean["n_obs"]
    pat_clean["detection_rate"] = pat_clean["s_det"] / pat_clean["n_obs"]

    # Per-attack summary across patients
    metric_df["w_pnc"] = metric_df["pnc_mean"] * metric_df["n_keys"]
    metric_df["w_ber"] = metric_df["ber_mean"] * metric_df["n_keys"]
    metric_df["w_det"] = metric_df["detection_rate"] * metric_df["n_keys"]
    per_att = (
        metric_df.groupby(["alpha_name", "decoder_method", "attack_name", "attack_family", "attack_split"], as_index=False)
        .agg(n_obs=("n_keys", "sum"), s_pnc=("w_pnc", "sum"), s_ber=("w_ber", "sum"), s_det=("w_det", "sum"))
    )
    per_att["pnc_mean"] = per_att["s_pnc"] / per_att["n_obs"]
    per_att["ber_mean"] = per_att["s_ber"] / per_att["n_obs"]
    per_att["detection_rate"] = per_att["s_det"] / per_att["n_obs"]

    stat_rows: list[dict[str, Any]] = []
    # Quality paired comparisons
    pq_piv = pat_qual.pivot(index="patient_id", columns="alpha_name")
    for metric in ("psnr", "ssim"):
        stat_rows.append(
            _paired_stat_row(
                "image_quality",
                f"llheavy vs pso_alpha ({metric})",
                "embed",
                metric,
                pq_piv[(metric, "llheavy")].to_numpy(dtype=np.float64),
                pq_piv[(metric, "pso_alpha")].to_numpy(dtype=np.float64),
            )
        )

    # Attacked recovery paired comparisons per decoder
    for dec in DECODERS:
        sub = pat_att[pat_att["decoder_method"] == dec].pivot(index="patient_id", columns="alpha_name")
        for metric in ("pnc", "ber", "detection_rate"):
            stat_rows.append(
                _paired_stat_row(
                    "attacked_recovery",
                    f"{dec}: llheavy vs pso_alpha ({metric})",
                    str(dec),
                    metric,
                    sub[(metric, "llheavy")].to_numpy(dtype=np.float64),
                    sub[(metric, "pso_alpha")].to_numpy(dtype=np.float64),
                )
            )

    # Clean recovery paired comparisons per decoder
    for dec in DECODERS:
        sub = pat_clean[pat_clean["decoder_method"] == dec].pivot(index="patient_id", columns="alpha_name")
        for metric in ("pnc", "ber", "detection_rate"):
            stat_rows.append(
                _paired_stat_row(
                    "clean_recovery",
                    f"{dec} clean: llheavy vs pso_alpha ({metric})",
                    str(dec),
                    metric,
                    sub[(metric, "llheavy")].to_numpy(dtype=np.float64),
                    sub[(metric, "pso_alpha")].to_numpy(dtype=np.float64),
                )
            )

    stats_df = pd.DataFrame(stat_rows)
    p_holm_col = np.ones(len(stats_df), dtype=np.float64)
    for fam in stats_df["family"].unique():
        sub = stats_df[stats_df["family"] == fam]
        adj = holm_bonferroni_correction({str(r["comparison"]): float(r["p_raw"]) for _, r in sub.iterrows()})
        for idx in sub.index:
            p_holm_col[idx] = adj[str(stats_df.loc[idx, "comparison"])]
    stats_df["p_holm"] = p_holm_col
    stats_df["significant_holm_005"] = stats_df["p_holm"] < 0.05

    atomic_write_csv(out_dir / "quality_metrics.csv", qual_df)
    atomic_write_csv(out_dir / "patient_quality.csv", pat_qual)
    atomic_write_csv(out_dir / "patient_attacked_arms.csv", pat_att)
    atomic_write_csv(out_dir / "patient_clean_arms.csv", pat_clean)
    atomic_write_csv(out_dir / "per_attack_summary.csv", per_att)
    atomic_write_csv(out_dir / "paired_statistics.csv", stats_df)
    atomic_write_csv(out_dir / "patient_runtime.csv", timing_df)

    summary = {
        "exploratory_posthoc": True,
        "mode": mode_label,
        "n_patients": len(outputs),
        "llheavy": LLHEAVY_ALPHA,
        "decoders": list(DECODERS),
        "mean_patient_time_sec": float(timing_df["total_patient_time_sec"].mean()),
        "median_patient_time_sec": float(timing_df["total_patient_time_sec"].median()),
        "total_patient_cpu_sec": float(timing_df["total_patient_time_sec"].sum()),
    }
    atomic_write_json(out_dir / "exploratory_summary.json", summary)
    return summary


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

    frozen_cfg = json.loads(Path("configs/final_evaluation_frozen.json").read_text())
    alpha_configs = {
        "pso_alpha": [float(x) for x in frozen_cfg["alphas"]["pso_alpha"]],
        "llheavy": list(LLHEAVY_ALPHA),
    }
    attack_seed = int(frozen_cfg["attack_seed"])
    threshold_pnc = float(frozen_cfg["threshold_pnc"])

    base_out = Path("results/exploratory_llheavy") / args.mode
    ckpt_dir = base_out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "smoke":
        img_dir = Path("data/chestxray14/images")
        records = [
            {"patient_id": parse_chestxray14_patient_id(r["filename"]), "filename": r["filename"]}
            for r in frozen_cfg["smoke_test"]["images"]
        ]
    else:
        manifest = json.loads(Path("results/final_evaluation/fresh_patient_manifest.json").read_text())
        img_dir = args.fresh_img_dir
        records = manifest["patients"]

    outputs: list[dict[str, Any]] = []
    pending: list[tuple[int, Path]] = []
    for rec in records:
        pid = int(rec["patient_id"])
        ckpt = ckpt_dir / f"patient_{pid:08d}.json"
        if ckpt.is_file():
            outputs.append(json.loads(ckpt.read_text()))
        else:
            pending.append((pid, img_dir / str(rec["filename"])))

    t0 = time.perf_counter()
    done = len(outputs)
    if args.workers > 1 and len(pending) > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        tasks = [(pid, p, alpha_configs, attack_seed, threshold_pnc) for pid, p in pending]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
            futs = {ex.submit(_worker, t): t[0] for t in tasks}
            for fut in as_completed(futs):
                res = fut.result()
                pid = int(res["patient_id"])
                atomic_write_json(ckpt_dir / f"patient_{pid:08d}.json", res)
                outputs.append(res)
                done += 1
                print(
                    f"[{done}/{len(records)}] patient={pid:08d} dt={res['total_patient_time_sec']:.2f}s "
                    f"wall={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    else:
        for pid, p in pending:
            res = _worker((pid, p, alpha_configs, attack_seed, threshold_pnc))
            atomic_write_json(ckpt_dir / f"patient_{pid:08d}.json", res)
            outputs.append(res)
            done += 1
            print(
                f"[{done}/{len(records)}] patient={pid:08d} dt={res['total_patient_time_sec']:.2f}s "
                f"wall={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    outputs.sort(key=lambda r: int(r["patient_id"]))
    summary = _summarize_and_save(outputs, base_out, args.mode)

    if args.mode == "smoke":
        # Verify pso_alpha matches prior local smoke test bit-for-bit
        ref_df = pd.read_csv("results/optimization/stage_a_calibration/local_smoke_test/patient_level_arms.csv")
        cur_df = pd.read_csv(base_out / "patient_attacked_arms.csv")
        ref_pso = ref_df[(ref_df["alpha_name"] == "pso_alpha") & (ref_df["decoder_method"].isin(DECODERS))]
        cur_pso = cur_df[cur_df["alpha_name"] == "pso_alpha"]
        merged = cur_pso.merge(ref_pso, on=["patient_id", "alpha_name", "decoder_method"])
        max_pnc_diff = (merged["pnc"] - merged["patient_mean_pnc"]).abs().max()
        print(f"SMOKE PARITY vs local_smoke_test (pso_alpha): max |delta pNC| = {max_pnc_diff:.3e}", flush=True)
        assert max_pnc_diff < 1e-12

    print(f"=== EXPLORATORY ({args.mode}) SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(pd.read_csv(base_out / "paired_statistics.csv").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
